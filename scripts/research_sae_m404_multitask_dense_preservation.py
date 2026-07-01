#!/usr/bin/env python3
"""M404 multitask dense-preservation query adapter.

M404 tests whether broader dense-teacher distillation improves the M403-A
signal.  The learned model is shared across tasks in original dense space:

    adapted_query = query_dense + residual(query_dense)

Each task then applies its own deterministic structural rotation/sketch
projection.  Document postings stay frozen.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    summarize,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    parse_float_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    build_targets,
    dense_listwise_loss,
    dense_pairwise_loss,
    evaluate_routes,
    make_route,
    weighted_standardized_loss,
)
from research_sae_m403_dense_vs_bm25_aware import (
    build_rank_groups,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m404-multitask-dense-preservation')
DEFAULT_TASKS = 'FiQA2018'
TASK_ALIASES = {
    'arguana': 'ArguAna',
    'cqadupstack_gaming': 'CQADupstackGamingRetrieval',
    'cqadupstack-gaming': 'CQADupstackGamingRetrieval',
    'cqadupstackgamingretrieval': 'CQADupstackGamingRetrieval',
    'cqadupstack_unix': 'CQADupstackUnixRetrieval',
    'cqadupstack-unix': 'CQADupstackUnixRetrieval',
    'cqadupstackunixretrieval': 'CQADupstackUnixRetrieval',
    'fiqa': 'FiQA2018',
    'fiqa2018': 'FiQA2018',
    'scidocs': 'SCIDOCS',
    'touche': 'Touche2020Retrieval.v3',
    'touche2020': 'Touche2020Retrieval.v3',
    'trec-covid': 'TRECCOVID',
    'treccovid': 'TRECCOVID',
    'webis-touche2020': 'Touche2020Retrieval.v3',
}


@dataclass
class TaskContext:
    bm25: Any
    doc_ids: Sequence[str]
    doc_matrix: np.ndarray
    doc_texts: Sequence[str]
    eval_qrels: dict[str, dict[str, float]]
    eval_queries: np.ndarray
    groups: Any
    qrels: dict[str, dict[str, float]]
    query_ids: Sequence[str]
    query_matrix: np.ndarray
    query_texts: Sequence[str]
    task: str
    task_root: Path
    targets: Any
    train_queries: np.ndarray


class DenseSpaceQueryAdapter(nn.Module):
    def __init__(
        self,
        *,
        input_dims: int,
        hidden_dims: int,
        residual_scale: float,
    ):
        super().__init__()
        self.residual_scale = residual_scale
        self.scale = nn.Parameter(torch.ones(input_dims))
        self.residual = nn.Sequential(
            nn.Linear(input_dims, hidden_dims),
            nn.GELU(),
            nn.LayerNorm(hidden_dims),
            nn.Linear(hidden_dims, hidden_dims),
            nn.GELU(),
            nn.LayerNorm(hidden_dims),
            nn.Linear(hidden_dims, input_dims, bias=False),
        )
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.scale + self.residual_scale * self.residual(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M404 multitask dense-preservation canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--hidden-dims', type=int, default=768)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10,0.18')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--dense-pool-k', type=int, default=128)
    parser.add_argument('--structural-pool-k', type=int, default=128)
    parser.add_argument('--bm25-pool-k', type=int, default=128)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--learning-rate', type=float, default=1.5e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.35)
    parser.add_argument('--listwise-weight', type=float, default=0.80)
    parser.add_argument('--pairwise-weight', type=float, default=0.35)
    parser.add_argument('--anchor-weight', type=float, default=0.25)
    parser.add_argument('--identity-weight', type=float, default=0.05)
    parser.add_argument('--scale-weight', type=float, default=0.02)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.08)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=6.0)
    parser.add_argument('--residual-scale', type=float, default=0.03)
    parser.add_argument('--seed', type=int, default=404)
    parser.add_argument('--report-name', default='m404_multitask_dense_preservation.md')
    parser.add_argument('--json-name', default='m404_multitask_dense_preservation.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m404] {message}', flush=True)


def normalize_task_name(raw: str) -> str:
    key = raw.strip()
    return TASK_ALIASES.get(key.lower(), key)


def resolve_task_roots(
    task_names: Sequence[str],
    *,
    shared_root: Path,
) -> list[tuple[str, Path]]:
    available = sorted(
        path.name
        for path in shared_root.iterdir()
        if path.is_dir()
    )
    roots = []
    missing = []
    for raw_name in task_names:
        task_name = normalize_task_name(raw_name)
        task_root = shared_root / task_name
        if task_root.exists():
            roots.append((task_name, task_root))
        else:
            missing.append((raw_name, task_name))
    if missing:
        rendered = ', '.join(
            f'{raw}->{resolved}' for raw, resolved in missing
        )
        raise FileNotFoundError(
            f'missing task roots: {rendered}; available: {available}',
        )
    return roots


def load_context(task_root: Path, *, args: argparse.Namespace) -> TaskContext:
    task = task_root.name
    log(f'load {task}')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_qrels = {
        queries.ids[int(index)]: qrels[queries.ids[int(index)]]
        for index in eval_queries.tolist()
        if queries.ids[int(index)] in qrels
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    groups = build_rank_groups(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        targets=targets,
        bm25=bm25,
        query_texts=queries.texts,
        args=args,
        seed=args.seed + len(task),
    )
    return TaskContext(
        bm25=bm25,
        doc_ids=documents.ids,
        doc_matrix=documents.matrix,
        doc_texts=documents.texts,
        eval_qrels=eval_qrels,
        eval_queries=eval_queries,
        groups=groups,
        qrels=qrels,
        query_ids=queries.ids,
        query_matrix=queries.matrix,
        query_texts=queries.texts,
        task=task,
        task_root=task_root,
        targets=targets,
        train_queries=train_queries,
    )


def train_adapter(
    contexts: Sequence[TaskContext],
    *,
    args: argparse.Namespace,
) -> tuple[DenseSpaceQueryAdapter, dict[str, Any]]:
    input_dims = contexts[0].query_matrix.shape[1]
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DenseSpaceQueryAdapter(
        input_dims=input_dims,
        hidden_dims=args.hidden_dims,
        residual_scale=args.residual_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    task_state = [prepare_task_state(context, device=device) for context in contexts]
    traces: dict[str, list[float]] = {
        'anchor': [],
        'identity': [],
        'listwise': [],
        'loss': [],
        'pairwise': [],
        'score': [],
    }
    for epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for state in task_state:
            loader = build_loader(state['groups'], args=args, seed=args.seed + epoch)
            for query_indices, doc_indices, dense_targets, weights in loader:
                query_indices = query_indices.to(device)
                doc_indices = doc_indices.to(device)
                dense_targets = dense_targets.to(device)
                weights = weights.to(device)
                query_dense = state['query_dense'][query_indices]
                adapted = model(query_dense)
                query_rot = adapted @ state['rotation']
                query_sketch = adapted @ state['projection']
                predicted = structural_scores(
                    doc_active=state['doc_active'],
                    doc_sketch=state['doc_sketch'],
                    doc_indices=doc_indices,
                    query_rot=query_rot,
                    query_sketch=query_sketch,
                )
                base_scores = structural_scores(
                    doc_active=state['doc_active'],
                    doc_sketch=state['doc_sketch'],
                    doc_indices=doc_indices,
                    query_rot=state['query_rot'][query_indices],
                    query_sketch=state['query_sketch'][query_indices],
                )
                score_loss = weighted_standardized_loss(
                    predicted,
                    dense_targets,
                    weights,
                )
                listwise_loss = dense_listwise_loss(predicted, dense_targets, args)
                pairwise_loss = dense_pairwise_loss(predicted, dense_targets, args)
                anchor_loss = dense_top_anchor_loss(
                    predicted,
                    base_scores,
                    args.dense_pool_k,
                )
                identity_loss = F.mse_loss(adapted, query_dense)
                scale_loss = ((model.scale - 1.0) ** 2).mean()
                loss = (
                    args.score_weight * score_loss
                    + args.listwise_weight * listwise_loss
                    + args.pairwise_weight * pairwise_loss
                    + args.anchor_weight * anchor_loss
                    + args.identity_weight * identity_loss
                    + args.scale_weight * scale_loss
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_values['anchor'].append(float(anchor_loss.detach().cpu()))
                epoch_values['identity'].append(float(identity_loss.detach().cpu()))
                epoch_values['listwise'].append(float(listwise_loss.detach().cpu()))
                epoch_values['loss'].append(float(loss.detach().cpu()))
                epoch_values['pairwise'].append(float(pairwise_loss.detach().cpu()))
                epoch_values['score'].append(float(score_loss.detach().cpu()))
        for key, values in epoch_values.items():
            traces[key].append(round(float(np.mean(values)), 6))
    return model.cpu(), {
        'device': str(device),
        'epochs': args.epochs,
        'tasks': [context.task for context in contexts],
        **{f'{key}_trace': value for key, value in traces.items()},
    }


def prepare_task_state(context: TaskContext, *, device: torch.device) -> dict[str, Any]:
    groups = context.groups
    return {
        'doc_active': torch.tensor(
            context.targets.doc_active,
            dtype=torch.float32,
            device=device,
        ),
        'doc_sketch': torch.tensor(
            context.targets.doc_sketch,
            dtype=torch.float32,
            device=device,
        ),
        'groups': groups,
        'projection': torch.tensor(
            context.targets.projection,
            dtype=torch.float32,
            device=device,
        ),
        'query_dense': torch.tensor(
            context.query_matrix,
            dtype=torch.float32,
            device=device,
        ),
        'query_rot': torch.tensor(
            context.targets.query_rot,
            dtype=torch.float32,
            device=device,
        ),
        'query_sketch': torch.tensor(
            context.targets.query_sketch,
            dtype=torch.float32,
            device=device,
        ),
        'rotation': torch.tensor(
            context.targets.rotation,
            dtype=torch.float32,
            device=device,
        ),
    }


def build_loader(groups: Any, *, args: argparse.Namespace, seed: int) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(groups.query_indices, dtype=torch.long),
        torch.tensor(groups.doc_indices, dtype=torch.long),
        torch.tensor(groups.dense_targets, dtype=torch.float32),
        torch.tensor(groups.weights, dtype=torch.float32),
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


def structural_scores(
    *,
    doc_active: torch.Tensor,
    doc_sketch: torch.Tensor,
    doc_indices: torch.Tensor,
    query_rot: torch.Tensor,
    query_sketch: torch.Tensor,
) -> torch.Tensor:
    return (
        doc_active[doc_indices] * query_rot[:, None, :]
    ).sum(dim=-1) + (
        doc_sketch[doc_indices] * query_sketch[:, None, :]
    ).sum(dim=-1)


def dense_top_anchor_loss(
    predicted: torch.Tensor,
    base_scores: torch.Tensor,
    dense_pool_k: int,
) -> torch.Tensor:
    width = min(dense_pool_k, predicted.shape[1])
    if width <= 0:
        return torch.zeros((), dtype=predicted.dtype, device=predicted.device)
    weights = torch.ones_like(predicted[:, :width])
    return weighted_standardized_loss(
        predicted[:, :width],
        base_scores[:, :width],
        weights,
    )


def project_queries(
    model: DenseSpaceQueryAdapter,
    query_matrix: np.ndarray,
    targets: Any,
    *,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    rot_chunks = []
    sketch_chunks = []
    with torch.no_grad():
        for start in range(0, len(query_matrix), batch_size):
            batch = torch.tensor(query_matrix[start:start + batch_size])
            batch = batch.to(dtype=torch.float32)
            adapted = model(batch)
            rot = adapted @ torch.tensor(targets.rotation, dtype=torch.float32)
            sketch = adapted @ torch.tensor(targets.projection, dtype=torch.float32)
            rot_chunks.append(rot.cpu().numpy().astype(np.float32))
            sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
    return np.concatenate(rot_chunks, axis=0), np.concatenate(sketch_chunks, axis=0)


def evaluate_context(
    context: TaskContext,
    model: DenseSpaceQueryAdapter,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    query_rot, query_sketch = project_queries(
        model,
        context.query_matrix,
        context.targets,
        batch_size=args.project_batch_size,
    )
    routes = [
        make_route(
            name='m404_teacher_structural_tail',
            doc_rot=context.targets.doc_rot,
            query_rot=context.targets.query_rot,
            doc_sketch=context.targets.doc_sketch,
            query_sketch=context.targets.query_sketch,
            args=args,
        ),
        make_route(
            name='m404_multitask_dense_adapter',
            doc_rot=context.targets.doc_rot,
            query_rot=query_rot,
            doc_sketch=context.targets.doc_sketch,
            query_sketch=query_sketch,
            args=args,
        ),
    ]
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=context.doc_ids,
            query_ids=context.query_ids,
            doc_matrix=context.doc_matrix,
            query_matrix=context.query_matrix,
            eval_queries=context.eval_queries,
            qrels=context.eval_qrels,
            top_k=args.top_k,
        ),
    }
    sources.update(
        evaluate_routes(
            doc_ids=context.doc_ids,
            query_ids=context.query_ids,
            doc_matrix=context.doc_matrix,
            query_matrix=context.query_matrix,
            query_texts=context.query_texts,
            eval_queries=context.eval_queries,
            qrels=context.eval_qrels,
            routes=routes,
            bm25=context.bm25,
            args=args,
        ),
    )
    return {
        'elapsed_seconds': 0.0,
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': context.task,
        'task_root': str(context.task_root),
        'training': {},
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M404 Multitask Dense-Preservation',
        '',
        'M404 trains a shared dense-space query adapter and evaluates it',
        'through each task-specific deterministic structural route.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
        f"- Max train groups: `{payload['config']['max_train_groups']}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 | Recall@100 | MRR@20 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        metrics = row.get('metrics', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
            f"{float(metrics.get('map_at_100', 0.0)):.5f} |",
        )
    lines.extend(['', '## Training', ''])
    training = payload['training']
    lines.append(f"- device: `{training['device']}`")
    lines.append(f"- tasks: `{', '.join(training['tasks'])}`")
    for key in ['loss', 'score', 'listwise', 'pairwise', 'anchor', 'identity']:
        lines.append(f"- {key}: `{training[f'{key}_trace']}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_names = parse_csv(args.tasks)
    task_roots = resolve_task_roots(task_names, shared_root=args.shared_root)
    contexts = [
        load_context(task_root, args=args)
        for _, task_root in task_roots
    ]
    model, training = train_adapter(contexts, args=args)
    units = [evaluate_context(context, model, args=args) for context in contexts]
    for unit in units:
        unit['elapsed_seconds'] = round(time.perf_counter() - started, 3)
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get('teacher_overlap', {})
                    break
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'budget': args.budget,
            'epochs': args.epochs,
            'max_train_groups': args.max_train_groups,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': [task_name for task_name, _ in task_roots],
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'training': training,
        'units': units,
    }
    output_json = args.output_root / args.json_name
    output_md = args.output_root / args.report_name
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
