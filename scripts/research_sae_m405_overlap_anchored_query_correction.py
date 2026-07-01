#!/usr/bin/env python3
"""M405 overlap-anchored structural query correction.

M405 keeps the successful M403-A shape: deterministic document postings and a
learned query-side correction in structural coordinate space.  It adds explicit
anchors to reduce Dense O@100 regression.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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
    QueryCorrectionModel,
    build_rank_groups,
    calibration_regularization,
    project_queries,
)
from research_sae_m404_multitask_dense_preservation import resolve_task_roots


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m405-overlap-anchored-query-correction')
DEFAULT_TASKS = 'FiQA2018'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M405 overlap-anchored query correction.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--hidden-dims', type=int, default=512)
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
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.35)
    parser.add_argument('--listwise-weight', type=float, default=0.80)
    parser.add_argument('--pairwise-weight', type=float, default=0.35)
    parser.add_argument('--dense-anchor-weight', type=float, default=0.35)
    parser.add_argument('--query-anchor-weight', type=float, default=0.15)
    parser.add_argument('--calibration-weight', type=float, default=0.02)
    parser.add_argument('--alpha-prior', type=float, default=0.0)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.08)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=6.0)
    parser.add_argument('--residual-scale', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=405)
    parser.add_argument('--report-name', default='m405_overlap_anchored.md')
    parser.add_argument('--json-name', default='m405_overlap_anchored.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m405] {message}', flush=True)


def train_model(
    *,
    query_matrix: np.ndarray,
    targets: Any,
    groups: Any,
    args: argparse.Namespace,
) -> tuple[QueryCorrectionModel, dict[str, Any]]:
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = QueryCorrectionModel(
        input_dims=query_matrix.shape[1],
        sketch_dims=args.sketch_dims,
        hidden_dims=args.hidden_dims,
        residual_scale=args.residual_scale,
        branch='dense_query_mlp',
        alpha_prior=args.alpha_prior,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(groups.query_indices, dtype=torch.long),
        torch.tensor(groups.doc_indices, dtype=torch.long),
        torch.tensor(groups.dense_targets, dtype=torch.float32),
        torch.tensor(groups.weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    doc_active = torch.tensor(targets.doc_active, dtype=torch.float32, device=device)
    doc_sketch = torch.tensor(targets.doc_sketch, dtype=torch.float32, device=device)
    query_dense = torch.tensor(query_matrix, dtype=torch.float32, device=device)
    query_rot = torch.tensor(targets.query_rot, dtype=torch.float32, device=device)
    query_sketch = torch.tensor(
        targets.query_sketch,
        dtype=torch.float32,
        device=device,
    )
    traces: dict[str, list[float]] = {
        'calibration': [],
        'dense_anchor': [],
        'listwise': [],
        'loss': [],
        'pairwise': [],
        'query_anchor': [],
        'score': [],
    }
    model.train()
    for _epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for query_indices, doc_indices, dense_targets, weights in loader:
            query_indices = query_indices.to(device)
            doc_indices = doc_indices.to(device)
            dense_targets = dense_targets.to(device)
            weights = weights.to(device)
            base_rot = query_rot[query_indices]
            base_sketch = query_sketch[query_indices]
            q_rot, q_sketch = model.correct(
                query_dense[query_indices],
                base_rot,
                base_sketch,
            )
            predicted = structural_scores(
                doc_active=doc_active,
                doc_sketch=doc_sketch,
                doc_indices=doc_indices,
                query_rot=q_rot,
                query_sketch=q_sketch,
            )
            base_scores = structural_scores(
                doc_active=doc_active,
                doc_sketch=doc_sketch,
                doc_indices=doc_indices,
                query_rot=base_rot,
                query_sketch=base_sketch,
            )
            score_loss = weighted_standardized_loss(
                predicted,
                dense_targets,
                weights,
            )
            listwise_loss = dense_listwise_loss(predicted, dense_targets, args)
            pairwise_loss = dense_pairwise_loss(predicted, dense_targets, args)
            dense_anchor_loss = dense_pool_anchor_loss(
                predicted=predicted,
                base_scores=base_scores,
                weights=weights,
                dense_pool_k=args.dense_pool_k,
            )
            query_anchor_loss = F.mse_loss(q_rot, base_rot) + F.mse_loss(
                q_sketch,
                base_sketch,
            )
            calibration_loss = calibration_regularization(model)
            loss = (
                args.score_weight * score_loss
                + args.listwise_weight * listwise_loss
                + args.pairwise_weight * pairwise_loss
                + args.dense_anchor_weight * dense_anchor_loss
                + args.query_anchor_weight * query_anchor_loss
                + args.calibration_weight * calibration_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_values['calibration'].append(
                float(calibration_loss.detach().cpu()),
            )
            epoch_values['dense_anchor'].append(
                float(dense_anchor_loss.detach().cpu()),
            )
            epoch_values['listwise'].append(float(listwise_loss.detach().cpu()))
            epoch_values['loss'].append(float(loss.detach().cpu()))
            epoch_values['pairwise'].append(float(pairwise_loss.detach().cpu()))
            epoch_values['query_anchor'].append(
                float(query_anchor_loss.detach().cpu()),
            )
            epoch_values['score'].append(float(score_loss.detach().cpu()))
        for key, values in epoch_values.items():
            traces[key].append(round(float(np.mean(values)), 6))
    return model.cpu(), {
        'device': str(device),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'epochs': args.epochs,
        'groups': int(len(groups.query_indices)),
        **{f'{key}_trace': values for key, values in traces.items()},
    }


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


def dense_pool_anchor_loss(
    *,
    predicted: torch.Tensor,
    base_scores: torch.Tensor,
    weights: torch.Tensor,
    dense_pool_k: int,
) -> torch.Tensor:
    width = min(dense_pool_k, predicted.shape[1])
    if width <= 0:
        return torch.zeros((), dtype=predicted.dtype, device=predicted.device)
    return weighted_standardized_loss(
        predicted[:, :width],
        base_scores[:, :width],
        weights[:, :width],
    )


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
    log(f'{task}: train overlap anchored correction')
    model, training = train_model(
        query_matrix=queries.matrix,
        targets=targets,
        groups=groups,
        args=args,
    )
    query_rot, query_sketch, _alpha = project_queries(
        model,
        queries.matrix,
        targets.query_rot,
        targets.query_sketch,
        batch_size=args.project_batch_size,
    )
    routes = [
        make_route(
            name='m405_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
        make_route(
            name='m405_overlap_anchored_query',
            doc_rot=targets.doc_rot,
            query_rot=query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=query_sketch,
            args=args,
        ),
    ]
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
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': training,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M405 Overlap-Anchored Query Correction',
        '',
        'M405 keeps deterministic document postings and learns only a',
        'query-side correction with explicit dense-overlap anchors.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- Dense anchor weight: `{payload['config']['dense_anchor_weight']}`",
        f"- Query anchor weight: `{payload['config']['query_anchor_weight']}`",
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
    for unit in payload['units']:
        training = unit['training']
        lines.append(f"### `{unit['task']}`")
        lines.append(f"- device: `{training['device']}`")
        lines.append(f"- groups: `{training['groups']}`")
        for key in [
            'loss',
            'score',
            'listwise',
            'pairwise',
            'dense_anchor',
            'query_anchor',
        ]:
            lines.append(f"- {key}: `{training[f'{key}_trace']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    raw_task_names = parse_csv(args.tasks)
    task_roots = resolve_task_roots(raw_task_names, shared_root=args.shared_root)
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
            'budget': args.budget,
            'dense_anchor_weight': args.dense_anchor_weight,
            'epochs': args.epochs,
            'query_anchor_weight': args.query_anchor_weight,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': [name for name, _root in task_roots],
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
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
