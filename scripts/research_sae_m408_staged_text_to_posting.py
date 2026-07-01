#!/usr/bin/env python3
"""M408 staged dense-to-posting diagnostic.

M408 deliberately isolates the easy stage first:

    dense embedding -> deterministic posting representation

Raw text training should not start until this stage is proven correct.
"""

from __future__ import annotations

import argparse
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
    top_indices,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    build_targets,
    evaluate_routes,
    hard_topk_values,
    make_route,
)
from research_sae_m404_multitask_dense_preservation import resolve_task_roots


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m408-staged-text-to-posting')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_VARIANTS = 'exact_postprocess,linear_fit'


@dataclass(frozen=True)
class PostingTensors:
    doc_coord: np.ndarray
    query_coord: np.ndarray
    doc_sketch: np.ndarray
    query_sketch: np.ndarray


class DenseToPostingPostprocessor(nn.Module):
    def __init__(
        self,
        *,
        input_dims: int,
        rotation: np.ndarray,
        projection: np.ndarray,
        exact_init: bool,
    ):
        super().__init__()
        self.coord_head = nn.Linear(input_dims, input_dims, bias=False)
        self.register_buffer(
            'projection',
            torch.tensor(projection, dtype=torch.float32),
        )
        if exact_init:
            with torch.no_grad():
                self.coord_head.weight.copy_(
                    torch.tensor(rotation.T, dtype=torch.float32),
                )

    def project_coord(self, values: torch.Tensor) -> torch.Tensor:
        return self.coord_head(values)

    def project_docs(
        self,
        values: torch.Tensor,
        *,
        active_dims: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coord = self.project_coord(values)
        active = hard_topk_values(coord, active_dims)
        sketch = (coord - active) @ self.projection
        return coord, sketch

    def project_queries(
        self,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coord = self.project_coord(values)
        sketch = coord @ self.projection
        return coord, sketch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M408 staged dense-to-posting diagnostic.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--variants', default=DEFAULT_VARIANTS)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-rows', type=int, default=8192)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--project-batch-size', type=int, default=4096)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-6)
    parser.add_argument('--active-weight', type=float, default=2.0)
    parser.add_argument('--inactive-weight', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=408)
    parser.add_argument('--report-name', default='m408_staged_text_to_posting.md')
    parser.add_argument('--json-name', default='m408_staged_text_to_posting.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m408] {message}', flush=True)


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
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
    log(f'{task}: build deterministic posting teacher')
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    routes = [
        make_route(
            name='m408_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
    ]
    diagnostics: dict[str, Any] = {}
    for variant in parse_csv(args.variants):
        log(f'{task}: materialize {variant}')
        tensors, training = materialize_variant(
            variant=variant,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            targets=targets,
            args=args,
            task=task,
        )
        diagnostics[variant] = {
            'representation': representation_metrics(
                tensors=tensors,
                targets=targets,
                args=args,
                seed=args.seed + sum(ord(ch) for ch in variant + task),
            ),
            'training': training,
        }
        routes.append(
            make_route(
                name=f'm408_{variant}',
                doc_rot=tensors.doc_coord,
                query_rot=tensors.query_coord,
                doc_sketch=tensors.doc_sketch,
                query_sketch=tensors.query_sketch,
                args=args,
            ),
        )
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    log(f'{task}: evaluate routes')
    sources.update(
        evaluate_routes(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            routes=routes,
            bm25=bm25,
            args=args,
        ),
    )
    return {
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
    }


def materialize_variant(
    *,
    variant: str,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    targets: Any,
    args: argparse.Namespace,
    task: str,
) -> tuple[PostingTensors, dict[str, Any]]:
    if variant == 'exact_postprocess':
        model = DenseToPostingPostprocessor(
            input_dims=doc_matrix.shape[1],
            rotation=targets.rotation,
            projection=targets.projection,
            exact_init=True,
        )
        tensors = project_all(model, doc_matrix, query_matrix, args=args)
        return tensors, {'variant': variant, 'trained': False}
    if variant == 'linear_fit':
        model, training = train_linear_fit(
            doc_matrix=doc_matrix,
            query_matrix=query_matrix,
            targets=targets,
            args=args,
            seed=args.seed + sum(ord(ch) for ch in task),
        )
        tensors = project_all(model, doc_matrix, query_matrix, args=args)
        return tensors, training
    raise ValueError(f'unknown M408 variant: {variant}')


def train_linear_fit(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    targets: Any,
    args: argparse.Namespace,
    seed: int,
) -> tuple[DenseToPostingPostprocessor, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DenseToPostingPostprocessor(
        input_dims=doc_matrix.shape[1],
        rotation=targets.rotation,
        projection=targets.projection,
        exact_init=False,
    ).to(device)
    values, coord_targets, kinds = build_training_rows(
        doc_matrix=doc_matrix,
        query_matrix=query_matrix,
        doc_targets=targets.doc_rot,
        query_targets=targets.query_rot,
        max_rows=args.max_train_rows,
        rng=rng,
    )
    dataset = TensorDataset(
        torch.tensor(values, dtype=torch.float32),
        torch.tensor(coord_targets, dtype=torch.float32),
        torch.tensor(kinds, dtype=torch.long),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    traces: dict[str, list[float]] = {
        'active': [],
        'coord': [],
        'inactive': [],
        'loss': [],
    }
    model.train()
    for _epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for batch_values, batch_targets, batch_kinds in loader:
            batch_values = batch_values.to(device)
            batch_targets = batch_targets.to(device)
            batch_kinds = batch_kinds.to(device)
            predicted = model.project_coord(batch_values)
            coord_loss = F.mse_loss(predicted, batch_targets)
            active_loss, inactive_loss = support_losses(
                predicted=predicted,
                targets=batch_targets,
                kinds=batch_kinds,
                active_dims=args.active_dims,
            )
            loss = (
                coord_loss
                + args.active_weight * active_loss
                + args.inactive_weight * inactive_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_values['active'].append(float(active_loss.detach().cpu()))
            epoch_values['coord'].append(float(coord_loss.detach().cpu()))
            epoch_values['inactive'].append(float(inactive_loss.detach().cpu()))
            epoch_values['loss'].append(float(loss.detach().cpu()))
        for key, values_for_key in epoch_values.items():
            traces[key].append(round(float(np.mean(values_for_key)), 8))
    return model.cpu(), {
        'device': str(device),
        'epochs': args.epochs,
        'rows': int(len(values)),
        'trained': True,
        'variant': 'linear_fit',
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def build_training_rows(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    doc_targets: np.ndarray,
    query_targets: np.ndarray,
    max_rows: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_rows <= 0:
        doc_indices = np.arange(len(doc_matrix), dtype=np.int64)
        query_indices = np.arange(len(query_matrix), dtype=np.int64)
    else:
        query_count = min(len(query_matrix), max_rows)
        doc_count = min(len(doc_matrix), max_rows - query_count)
        doc_indices = rng.choice(len(doc_matrix), size=doc_count, replace=False)
        query_indices = rng.choice(len(query_matrix), size=query_count, replace=False)
    values = np.concatenate(
        [doc_matrix[doc_indices], query_matrix[query_indices]],
        axis=0,
    ).astype(np.float32)
    targets = np.concatenate(
        [doc_targets[doc_indices], query_targets[query_indices]],
        axis=0,
    ).astype(np.float32)
    kinds = np.concatenate(
        [
            np.zeros((len(doc_indices),), dtype=np.int64),
            np.ones((len(query_indices),), dtype=np.int64),
        ],
        axis=0,
    )
    return values, targets, kinds


def support_losses(
    *,
    predicted: torch.Tensor,
    targets: torch.Tensor,
    kinds: torch.Tensor,
    active_dims: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del kinds
    target_active = hard_topk_values(targets, active_dims)
    mask = (target_active.abs() > 0.0).to(predicted.dtype)
    active_loss = F.mse_loss(predicted * mask, target_active)
    inactive_loss = F.mse_loss(predicted * (1.0 - mask), targets * (1.0 - mask))
    return active_loss, inactive_loss


def project_all(
    model: DenseToPostingPostprocessor,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    *,
    args: argparse.Namespace,
) -> PostingTensors:
    model.eval()
    doc_coord_chunks = []
    doc_sketch_chunks = []
    query_coord_chunks = []
    query_sketch_chunks = []
    with torch.no_grad():
        for start in range(0, len(doc_matrix), args.project_batch_size):
            batch = torch.tensor(
                doc_matrix[start:start + args.project_batch_size],
                dtype=torch.float32,
            )
            coord, sketch = model.project_docs(batch, active_dims=args.active_dims)
            doc_coord_chunks.append(coord.cpu().numpy().astype(np.float32))
            doc_sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
        for start in range(0, len(query_matrix), args.project_batch_size):
            batch = torch.tensor(
                query_matrix[start:start + args.project_batch_size],
                dtype=torch.float32,
            )
            coord, sketch = model.project_queries(batch)
            query_coord_chunks.append(coord.cpu().numpy().astype(np.float32))
            query_sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
    return PostingTensors(
        doc_coord=np.concatenate(doc_coord_chunks, axis=0),
        query_coord=np.concatenate(query_coord_chunks, axis=0),
        doc_sketch=np.concatenate(doc_sketch_chunks, axis=0),
        query_sketch=np.concatenate(query_sketch_chunks, axis=0),
    )


def representation_metrics(
    *,
    tensors: PostingTensors,
    targets: Any,
    args: argparse.Namespace,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    doc_indices = sample_indices(len(tensors.doc_coord), args.eval_rows, rng)
    query_indices = sample_indices(len(tensors.query_coord), args.eval_rows, rng)
    return {
        'doc_active_jaccard': active_jaccard(
            tensors.doc_coord[doc_indices],
            targets.doc_rot[doc_indices],
            args.active_dims,
        ),
        'doc_coord_cosine': row_cosine(
            tensors.doc_coord[doc_indices],
            targets.doc_rot[doc_indices],
        ),
        'doc_coord_mse': mse(
            tensors.doc_coord[doc_indices],
            targets.doc_rot[doc_indices],
        ),
        'doc_sketch_cosine': row_cosine(
            tensors.doc_sketch[doc_indices],
            targets.doc_sketch[doc_indices],
        ),
        'doc_sketch_mse': mse(
            tensors.doc_sketch[doc_indices],
            targets.doc_sketch[doc_indices],
        ),
        'query_active_jaccard': active_jaccard(
            tensors.query_coord[query_indices],
            targets.query_rot[query_indices],
            args.active_dims,
        ),
        'query_coord_cosine': row_cosine(
            tensors.query_coord[query_indices],
            targets.query_rot[query_indices],
        ),
        'query_coord_mse': mse(
            tensors.query_coord[query_indices],
            targets.query_rot[query_indices],
        ),
        'query_sketch_cosine': row_cosine(
            tensors.query_sketch[query_indices],
            targets.query_sketch[query_indices],
        ),
        'query_sketch_mse': mse(
            tensors.query_sketch[query_indices],
            targets.query_sketch[query_indices],
        ),
    }


def sample_indices(
    count: int,
    max_rows: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if max_rows <= 0 or count <= max_rows:
        return np.arange(count, dtype=np.int64)
    return np.asarray(sorted(rng.choice(count, size=max_rows, replace=False)))


def mse(left: np.ndarray, right: np.ndarray) -> float:
    return round(float(np.mean((left.astype(np.float32) - right) ** 2)), 8)


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float32)
    right = right.astype(np.float32)
    numer = np.sum(left * right, axis=1)
    denom = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    denom = np.maximum(denom, 1.0e-12)
    return round(float(np.mean(numer / denom)), 8)


def active_jaccard(
    left: np.ndarray,
    right: np.ndarray,
    active_dims: int,
) -> float:
    left_indices = top_abs_indices(left, active_dims)
    right_indices = top_abs_indices(right, active_dims)
    rows = []
    for left_row, right_row in zip(left_indices, right_indices, strict=True):
        left_set = set(int(index) for index in left_row.tolist())
        right_set = set(int(index) for index in right_row.tolist())
        rows.append(len(left_set & right_set) / float(max(len(left_set | right_set), 1)))
    return round(float(np.mean(rows)), 8)


def top_abs_indices(values: np.ndarray, active_dims: int) -> np.ndarray:
    if active_dims <= 0 or active_dims >= values.shape[1]:
        return np.tile(np.arange(values.shape[1]), (len(values), 1))
    indices = np.argpartition(np.abs(values), -active_dims, axis=1)
    return indices[:, -active_dims:]


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M408 Staged Text-to-Posting Diagnostic',
        '',
        'M408 isolates dense-to-posting imitation before raw-text training.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
        f"- Max train rows: `{payload['config']['max_train_rows']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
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
        '## Representation Diagnostics',
        '',
        '| Task | Variant | Doc Cos | Doc Jaccard | Doc Sketch Cos | Query Cos | Query Jaccard | Query Sketch Cos |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for variant, diagnostics in sorted(unit['diagnostics'].items()):
            row = diagnostics['representation']
            lines.append(
                f"| `{unit['task']}` | `{variant}` | "
                f"{float(row['doc_coord_cosine']):.5f} | "
                f"{float(row['doc_active_jaccard']):.5f} | "
                f"{float(row['doc_sketch_cosine']):.5f} | "
                f"{float(row['query_coord_cosine']):.5f} | "
                f"{float(row['query_active_jaccard']):.5f} | "
                f"{float(row['query_sketch_cosine']):.5f} |",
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
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        for variant, diagnostics in sorted(unit['diagnostics'].items()):
            training = diagnostics['training']
            lines.append(f"- `{variant}`: `{training}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_roots = resolve_task_roots(parse_csv(args.tasks), shared_root=args.shared_root)
    units = [run_task(task_root, args=args) for _name, task_root in task_roots]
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
            'epochs': args.epochs,
            'max_train_rows': args.max_train_rows,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': [name for name, _root in task_roots],
            'variants': parse_csv(args.variants),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
