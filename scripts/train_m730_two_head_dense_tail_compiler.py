#!/usr/bin/env python3
"""Train M730 two-head dense-tail query compiler canary.

M730 is a first-stage dense-equivalence probe.  M653-E proved that direct
dense top100 boundary pairs can pass the canary gate, but M729 showed the same
single-head query update spills dense overlap at top256 even on boundary-covered
queries.  M730 tests a minimal geometry change:

- boundary head: learns dense top100 missing-vs-false-P1 swaps;
- tail head: preserves P1/dense top256 tail membership margins;
- frozen document postings;
- query-side compiler only;
- no BM25, reranker, learned gate, or qrels-driven training objective.

Qrels are used only for held-out metric reporting.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    score_ranking,
    write_json,
)
from train_m653_dense_boundary_compiler import (  # noqa: E402
    DEFAULT_P1_ATOM_ROOT,
    DEFAULT_ROWS,
    DEFAULT_SHARED_ROOT,
    K_VALUES,
    TaskData,
    active_support_recall,
    dense_overlap,
    grouped_rows,
    load_rows,
    load_tasks_for_rows,
    make_ranking,
    row_cosine,
    source_metrics,
    top_active_mask,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/m730_two_head_dense_tail_compiler_v1')
DEFAULT_RUN_NAME = 'm730_two_head_dense_tail_seed7301'


@dataclass(frozen=True)
class DenseTailExample:
    boundary_margin: float
    boundary_negative: int
    boundary_positive: int
    dataset: str
    query_id: str
    query_index: int
    split: str
    tail_negative_indices: np.ndarray
    tail_positive_indices: np.ndarray
    tail_target_margins: np.ndarray


class TwoHeadP1ResidualCompiler(nn.Module):
    """Support-constrained query residual with separate boundary/tail heads."""

    uses_p1_base = True

    def __init__(
        self,
        *,
        boundary_scale: float,
        dense_dims: int,
        dropout: float,
        hidden_dims: int,
        tail_scale: float,
    ) -> None:
        super().__init__()
        self.boundary_scale = float(boundary_scale)
        self.tail_scale = float(tail_scale)
        input_dims = dense_dims * 2
        self.boundary = self._head(input_dims, hidden_dims, dense_dims, dropout)
        self.tail = self._head(input_dims, hidden_dims, dense_dims, dropout)

    @staticmethod
    def _head(
        input_dims: int,
        hidden_dims: int,
        output_dims: int,
        dropout: float,
    ) -> nn.Sequential:
        head = nn.Sequential(
            nn.LayerNorm(input_dims),
            nn.Dropout(dropout),
            nn.Linear(input_dims, hidden_dims),
            nn.GELU(),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, output_dims, bias=False),
        )
        with torch.no_grad():
            head[-1].weight.zero_()
        return head

    def forward(self, root: torch.Tensor, p1_query: torch.Tensor) -> torch.Tensor:
        root = root.float()
        p1_query = p1_query.float()
        features = torch.cat([root, p1_query], dim=1)
        support = (p1_query != 0.0).float()
        boundary_delta = self.boundary(features) * support
        tail_delta = self.tail(features) * support
        output = (
            p1_query
            + self.boundary_scale * boundary_delta
            + self.tail_scale * tail_delta
        )
        return F.normalize(output, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M730 two-head dense-tail query compiler.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--rows-jsonl', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--boundary-scale', type=float, default=0.006)
    parser.add_argument('--tail-scale', type=float, default=0.006)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--max-train-steps', type=int, default=160)
    parser.add_argument('--train-batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--boundary-weight', type=float, default=1.0)
    parser.add_argument('--boundary-fit-weight', type=float, default=0.10)
    parser.add_argument('--tail-weight', type=float, default=1.5)
    parser.add_argument('--support-cosine-weight', type=float, default=2.0)
    parser.add_argument('--support-mse-weight', type=float, default=0.5)
    parser.add_argument('--delta-l2-weight', type=float, default=1.0e-4)
    parser.add_argument('--tail-positive-k', type=int, default=256)
    parser.add_argument('--tail-negative-window-k', type=int, default=64)
    parser.add_argument('--tail-positive-tail-k', type=int, default=32)
    parser.add_argument('--tail-max-pairs', type=int, default=64)
    parser.add_argument('--tail-margin-slack', type=float, default=0.0)
    parser.add_argument('--temperature', type=float, default=0.01)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--native-active-dims', type=int, default=512)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--project-batch-size', type=int, default=512)
    parser.add_argument('--overlap-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--cub-regression-tolerance', type=float, default=0.0)
    parser.add_argument('--recall-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--support-cosine-floor', type=float, default=0.9990)
    parser.add_argument('--active-support-floor', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=7301)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m730] {message}', flush=True)


def parse_datasets(args: argparse.Namespace, rows: Sequence[dict[str, Any]]) -> list[str]:
    if args.datasets.strip():
        return [item.strip() for item in args.datasets.split(',') if item.strip()]
    return sorted({str(row['dataset']) for row in rows})


def split_query_ids(rows: Sequence[dict[str, Any]]) -> dict[str, set[tuple[str, str]]]:
    splits: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        splits[str(row['split'])].add((str(row['dataset']), str(row['query_id'])))
    return {split: set(values) for split, values in splits.items()}


def tail_pairs_for_query(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    p1_order: np.ndarray,
    p1_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive_k = max(int(args.tail_positive_k), 1)
    tail_k = max(int(args.tail_positive_tail_k), 1)
    window_k = max(int(args.tail_negative_window_k), 1)
    dense_tail = set(int(item) for item in dense_order[:positive_k].tolist())
    positives = [
        int(item)
        for item in p1_order[:positive_k].tolist()
        if int(item) in dense_tail
    ][-tail_k:]
    negatives = [
        int(item)
        for item in p1_order[positive_k:positive_k + window_k].tolist()
        if int(item) not in dense_tail
    ]
    pairs = []
    slack = float(args.tail_margin_slack)
    for positive in positives:
        for negative in negatives:
            margin = float(p1_scores[positive] - p1_scores[negative])
            if margin <= 0.0:
                continue
            pairs.append((margin, positive, negative, max(margin - slack, 0.0)))
    pairs.sort(key=lambda item: item[0])
    max_pairs = max(int(args.tail_max_pairs), 0)
    if max_pairs:
        pairs = pairs[:max_pairs]
    if not pairs:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_i, empty_f
    return (
        np.asarray([item[1] for item in pairs], dtype=np.int64),
        np.asarray([item[2] for item in pairs], dtype=np.int64),
        np.asarray([item[3] for item in pairs], dtype=np.float32),
    )


def build_examples(
    *,
    args: argparse.Namespace,
    rows: Sequence[dict[str, Any]],
    tasks: dict[str, TaskData],
) -> dict[str, list[DenseTailExample]]:
    grouped: dict[str, list[DenseTailExample]] = defaultdict(list)
    tail_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    skipped = 0
    for row in rows:
        dataset = str(row['dataset'])
        task = tasks[dataset]
        query_id = str(row['query_id'])
        query_index = task.query_index.get(query_id)
        positive = task.doc_index.get(str(row['positive_doc_id']))
        negative = task.doc_index.get(str(row['negative_doc_id']))
        if query_index is None or positive is None or negative is None:
            skipped += 1
            continue
        cache_key = (dataset, int(query_index))
        if cache_key not in tail_cache:
            dense_scores = task.doc_root @ task.query_root[int(query_index)]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
            p1_order = top_indices(p1_scores, top_k=args.eval_top_k)
            tail_cache[cache_key] = tail_pairs_for_query(
                args=args,
                dense_order=dense_order,
                p1_order=p1_order,
                p1_scores=p1_scores,
            )
        tail_positive, tail_negative, tail_targets = tail_cache[cache_key]
        grouped[str(row['split'])].append(DenseTailExample(
            boundary_margin=float(row['target_dense_margin']),
            boundary_negative=int(negative),
            boundary_positive=int(positive),
            dataset=dataset,
            query_id=query_id,
            query_index=int(query_index),
            split=str(row['split']),
            tail_negative_indices=tail_negative,
            tail_positive_indices=tail_positive,
            tail_target_margins=tail_targets,
        ))
    if skipped:
        log(f'skipped {skipped} rows with missing ids')
    return {split: list(items) for split, items in grouped.items()}


def tensor_batch(
    *,
    batch_examples: Sequence[DenseTailExample],
    device: torch.device,
    tasks: dict[str, TaskData],
) -> dict[str, torch.Tensor]:
    roots = []
    p1_queries = []
    for example in batch_examples:
        task = tasks[example.dataset]
        roots.append(task.query_root[example.query_index])
        p1_queries.append(task.query_p1[example.query_index])
    return {
        'query_p1': torch.tensor(
            np.asarray(p1_queries, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ),
        'query_root': torch.tensor(
            np.asarray(roots, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ),
    }


def boundary_loss(
    *,
    args: argparse.Namespace,
    examples: Sequence[DenseTailExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> tuple[torch.Tensor, torch.Tensor]:
    margins = []
    targets = []
    for row_index, example in enumerate(examples):
        task = tasks[example.dataset]
        positive = torch.tensor(
            task.doc_p1[example.boundary_positive],
            dtype=torch.float32,
            device=predicted.device,
        )
        negative = torch.tensor(
            task.doc_p1[example.boundary_negative],
            dtype=torch.float32,
            device=predicted.device,
        )
        margins.append(torch.dot(positive - negative, predicted[row_index]))
        targets.append(float(example.boundary_margin))
    generated = torch.stack(margins)
    target = torch.tensor(targets, dtype=torch.float32, device=predicted.device)
    temperature = max(float(args.temperature), 1.0e-6)
    pairwise = temperature * F.softplus((target - generated) / temperature).mean()
    fit = F.smooth_l1_loss(generated, target)
    return pairwise, fit


def tail_preservation_loss(
    *,
    args: argparse.Namespace,
    examples: Sequence[DenseTailExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    losses = []
    temperature = max(float(args.temperature), 1.0e-6)
    for row_index, example in enumerate(examples):
        if example.tail_positive_indices.size == 0:
            continue
        task = tasks[example.dataset]
        positives = torch.tensor(
            task.doc_p1[example.tail_positive_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        negatives = torch.tensor(
            task.doc_p1[example.tail_negative_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        targets = torch.tensor(
            example.tail_target_margins,
            dtype=torch.float32,
            device=predicted.device,
        )
        margins = (positives @ predicted[row_index]) - (
            negatives @ predicted[row_index]
        )
        losses.append(
            temperature * F.softplus((targets - margins) / temperature).mean()
        )
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def support_losses(
    *,
    predicted: torch.Tensor,
    query_p1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred_norm = F.normalize(predicted, dim=1, eps=1.0e-12)
    p1_norm = F.normalize(query_p1, dim=1, eps=1.0e-12)
    cosine = 1.0 - torch.sum(pred_norm * p1_norm, dim=1).mean()
    mse = F.mse_loss(pred_norm, p1_norm)
    return cosine, mse


def delta_l2(model: nn.Module) -> torch.Tensor:
    values = [
        torch.mean(parameter ** 2)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and ('boundary' in name or 'tail' in name)
    ]
    if not values:
        return next(model.parameters()).sum() * 0.0
    return torch.stack(values).mean()


def train_batch_loss(
    *,
    args: argparse.Namespace,
    batch: dict[str, torch.Tensor],
    batch_examples: Sequence[DenseTailExample],
    model: TwoHeadP1ResidualCompiler,
    tasks: dict[str, TaskData],
) -> dict[str, torch.Tensor]:
    predicted = model(batch['query_root'], batch['query_p1'])
    boundary_pairwise, boundary_fit = boundary_loss(
        args=args,
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    tail = tail_preservation_loss(
        args=args,
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    support_cosine, support_mse = support_losses(
        predicted=predicted,
        query_p1=batch['query_p1'],
    )
    regularizer = delta_l2(model)
    loss = (
        args.boundary_weight * boundary_pairwise
        + args.boundary_fit_weight * boundary_fit
        + args.tail_weight * tail
        + args.support_cosine_weight * support_cosine
        + args.support_mse_weight * support_mse
        + args.delta_l2_weight * regularizer
    )
    return {
        'boundary_fit': boundary_fit,
        'boundary_pairwise': boundary_pairwise,
        'loss': loss,
        'regularizer': regularizer,
        'support_cosine': support_cosine,
        'support_mse': support_mse,
        'tail': tail,
    }


def project_queries(
    *,
    args: argparse.Namespace,
    device: torch.device,
    model: TwoHeadP1ResidualCompiler,
    task: TaskData,
) -> np.ndarray:
    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, task.query_root.shape[0], args.project_batch_size):
            end = min(start + args.project_batch_size, task.query_root.shape[0])
            root = torch.tensor(
                task.query_root[start:end],
                dtype=torch.float32,
                device=device,
            )
            p1 = torch.tensor(
                task.query_p1[start:end],
                dtype=torch.float32,
                device=device,
            )
            rows.append(model(root, p1).cpu().numpy())
    return np.vstack(rows).astype(np.float32, copy=False)


def evaluate_split(
    *,
    args: argparse.Namespace,
    device: torch.device,
    examples: dict[str, list[DenseTailExample]],
    model: TwoHeadP1ResidualCompiler,
    split: str,
    tasks: dict[str, TaskData],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows_by_dataset: dict[str, set[str]] = defaultdict(set)
    for example in examples.get(split, []):
        rows_by_dataset[example.dataset].add(example.query_id)
    task_rows = []
    query_rows = []
    for dataset, query_ids in sorted(rows_by_dataset.items()):
        task = tasks[dataset]
        query_indices = [
            task.query_index[query_id]
            for query_id in sorted(query_ids)
            if query_id in task.query_index and query_id in task.qrels
        ]
        if not query_indices:
            continue
        generated_queries = project_queries(
            args=args,
            device=device,
            model=model,
            task=task,
        )
        target_subset = task.query_p1[query_indices]
        support = {
            'active_support_recall': active_support_recall(
                active_dims=args.active_dims,
                predicted=generated_queries[query_indices],
                target=target_subset,
            ),
            'support_cosine': row_cosine(
                generated_queries[query_indices],
                target_subset,
            ),
        }
        source_scores: dict[str, list[dict[str, float]]] = {
            'dense_root': [],
            'm730_two_head_dense_tail': [],
            'p1_native': [],
        }
        for query_index in query_indices:
            query_id = task.query_ids[int(query_index)]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[int(query_index)]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
            generated_query = top_active_mask(
                generated_queries[int(query_index):int(query_index) + 1],
                args.native_active_dims,
            )[0]
            candidate_scores = task.doc_p1 @ generated_query
            for source, scores in {
                'dense_root': dense_scores,
                'm730_two_head_dense_tail': candidate_scores,
                'p1_native': p1_scores,
            }.items():
                order = top_indices(scores, top_k=args.eval_top_k)
                metrics = score_ranking(
                    ranking=make_ranking(
                        doc_ids=task.doc_ids,
                        order=order,
                        scores=scores,
                    ),
                    qrels=qrels,
                    k_values=K_VALUES,
                )
                for k_value in (10, 50, 100, 256):
                    metrics[f'dense_overlap_at_{k_value}'] = (
                        1.0 if source == 'dense_root'
                        else dense_overlap(order, dense_order, k=k_value)
                    )
                if source != 'dense_root':
                    metrics.update(support)
                source_scores[source].append(metrics)
                query_rows.append({
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dataset': dataset,
                    'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                    'dense_overlap_at_256': metrics['dense_overlap_at_256'],
                    'map_at_100': metrics['map_at_100'],
                    'mrr_at_20': metrics['mrr_at_20'],
                    'ndcg_at_10': metrics['ndcg_at_10'],
                    'query_id': query_id,
                    'recall_at_100': metrics['recall_at_100'],
                    'source': source,
                    'split': split,
                })
        task_rows.append({
            'dataset': dataset,
            'metrics': {
                source: source_metrics(values)
                for source, values in source_scores.items()
            },
            'query_count': len(query_indices),
            'split': split,
        })
    macro: dict[str, dict[str, float]] = {}
    if task_rows:
        sources = sorted(task_rows[0]['metrics'])
        for source in sources:
            keys = sorted(task_rows[0]['metrics'][source])
            macro[source] = {
                key: float(np.mean([
                    float(row['metrics'][source].get(key, 0.0))
                    for row in task_rows
                ]))
                for key in keys
            }
    return {'macro': macro, 'per_dataset': task_rows, 'split': split}, query_rows


def metric_deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def gate_decision(
    *,
    args: argparse.Namespace,
    baseline: dict[str, float],
    candidate: dict[str, float],
    selected_epoch: int,
    selected_step: int,
) -> dict[str, Any]:
    deltas = metric_deltas(baseline, candidate)
    checks = {
        'active_support_floor': (
            candidate.get('active_support_recall', 0.0)
            >= args.active_support_floor
        ),
        'cub_safe': (
            deltas.get('recall_at_1000', 0.0)
            >= -args.cub_regression_tolerance
        ),
        'dense_overlap_100_safe': (
            deltas.get('dense_overlap_at_100', 0.0)
            >= -args.overlap_regression_tolerance
        ),
        'dense_overlap_256_safe': (
            deltas.get('dense_overlap_at_256', 0.0)
            >= -args.overlap_regression_tolerance
        ),
        'recall_safe': (
            deltas.get('recall_at_100', 0.0)
            >= -args.recall_regression_tolerance
        ),
        'support_cosine_floor': (
            candidate.get('support_cosine', 0.0) >= args.support_cosine_floor
        ),
        'trained_checkpoint_selected': selected_step > 0,
    }
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': deltas,
        'failed_checks': failed,
        'selected_epoch': int(selected_epoch),
        'selected_global_step': int(selected_step),
        'status': 'dense_equivalence_gate_passed' if not failed
        else 'dense_equivalence_gate_failed',
    }


def split_source(report: dict[str, Any], source: str) -> dict[str, float]:
    return report.get('macro', {}).get(source, {})


def choose_score(
    *,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> tuple[float, ...]:
    deltas = metric_deltas(baseline, candidate)
    return (
        float(deltas.get('dense_overlap_at_256', 0.0)),
        float(deltas.get('dense_overlap_at_100', 0.0)),
        float(deltas.get('recall_at_100', 0.0)),
        float(deltas.get('map_at_100', 0.0)),
    )


def train(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_rows(args.rows_jsonl)
    if args.datasets.strip():
        allowed = set(parse_datasets(args, rows))
        rows = [row for row in rows if str(row['dataset']) in allowed]
    tasks = load_tasks_for_rows(
        p1_atom_root=args.p1_atom_root,
        rows=rows,
        shared_root=args.shared_root,
    )
    examples = build_examples(args=args, rows=rows, tasks=tasks)
    if not examples.get('train'):
        raise ValueError('no train examples')
    dense_dims = int(next(iter(tasks.values())).doc_root.shape[1])
    device = torch.device(args.device)
    model = TwoHeadP1ResidualCompiler(
        boundary_scale=args.boundary_scale,
        dense_dims=dense_dims,
        dropout=args.dropout,
        hidden_dims=args.hidden_dims,
        tail_scale=args.tail_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score: tuple[float, ...] | None = None
    best_step = 0
    global_step = 0
    trace = []
    train_examples = examples['train']
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.arange(len(train_examples), dtype=np.int64)
        np.random.default_rng(args.seed + epoch).shuffle(order)
        losses_by_name: dict[str, list[float]] = defaultdict(list)
        for start in range(0, len(order), args.train_batch_size):
            global_step += 1
            selected = order[start:start + args.train_batch_size]
            batch_examples = [train_examples[int(index)] for index in selected]
            batch = tensor_batch(
                batch_examples=batch_examples,
                device=device,
                tasks=tasks,
            )
            losses = train_batch_loss(
                args=args,
                batch=batch,
                batch_examples=batch_examples,
                model=model,
                tasks=tasks,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key, value in losses.items():
                losses_by_name[key].append(float(value.detach().cpu()))
            if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                break
        dev_eval, _ = evaluate_split(
            args=args,
            device=device,
            examples=examples,
            model=model,
            split='dev',
            tasks=tasks,
        )
        baseline = split_source(dev_eval, 'p1_native')
        candidate = split_source(dev_eval, 'm730_two_head_dense_tail')
        gate = gate_decision(
            args=args,
            baseline=baseline,
            candidate=candidate,
            selected_epoch=epoch,
            selected_step=global_step,
        )
        score = choose_score(baseline=baseline, candidate=candidate)
        if (
            gate['status'] == 'dense_equivalence_gate_passed'
            and (best_score is None or score > best_score)
        ):
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_score = score
            best_step = global_step
        trace.append({
            'dev_candidate': candidate,
            'dev_gate': gate,
            'dev_selection_score': list(score),
            'epoch': epoch,
            'global_step': global_step,
            'losses': {
                key: float(np.mean(values))
                for key, values in sorted(losses_by_name.items())
            },
        })
        log(
            f'epoch={epoch} step={global_step} '
            f"loss={trace[-1]['losses'].get('loss', 0.0):.6f} "
            f"gate={gate['status']}",
        )
        if args.max_train_steps > 0 and global_step >= args.max_train_steps:
            break
    model.load_state_dict(best_state)
    split_reports = {}
    query_rows = []
    for split in ('dev', 'test'):
        report, rows_for_split = evaluate_split(
            args=args,
            device=device,
            examples=examples,
            model=model,
            split=split,
            tasks=tasks,
        )
        split_reports[split] = report
        query_rows.extend(rows_for_split)
    test_baseline = split_source(split_reports['test'], 'p1_native')
    test_candidate = split_source(split_reports['test'], 'm730_two_head_dense_tail')
    decision = gate_decision(
        args=args,
        baseline=test_baseline,
        candidate=test_candidate,
        selected_epoch=best_epoch,
        selected_step=best_step,
    )
    checkpoint_path = output_root / f'{args.run_name}.query_compiler.pt'
    torch.save({
        'config': serializable_config(args),
        'decision': decision,
        'state_dict': {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
    }, checkpoint_path)
    rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {
            'checkpoint': str(checkpoint_path),
            'query_rows': str(rows_path),
        },
        'baseline_source': 'p1_native',
        'config': serializable_config(args),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'example_counts': {
            split: len(items) for split, items in sorted(examples.items())
        },
        'schema': 'm730_two_head_dense_tail_compiler_v1',
        'splits': split_reports,
        'tasks': sorted(tasks),
        'trace': trace,
        'training': {
            'best_epoch': best_epoch,
            'best_global_step': best_step,
            'best_score': list(best_score) if best_score is not None else None,
            'global_steps': global_step,
            'selected_trained_checkpoint': best_step > 0,
        },
    }
    json_path = output_root / f'{args.run_name}.json'
    write_json(json_path, payload)
    report_path = output_root / f'{args.run_name}.md'
    render_report(report_path, payload=payload)
    render_report(
        args.report_root / 'docs/research-reports/m0700-m0799/ii42-m730-two-head-dense-tail-report.md',
        payload=payload,
    )
    return payload


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def metric_table(macro: dict[str, dict[str, float]]) -> list[str]:
    rows = [
        '| Source | CUB | O@10 | O@50 | O@100 | O@256 | '
        'NDCG@10 | MAP@100 | R@100 | MRR@20 | Support cos |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(macro.items()):
        rows.append(
            f"| `{source}` | {fmt(row.get('recall_at_1000'))} | "
            f"{fmt(row.get('dense_overlap_at_10'))} | "
            f"{fmt(row.get('dense_overlap_at_50'))} | "
            f"{fmt(row.get('dense_overlap_at_100'))} | "
            f"{fmt(row.get('dense_overlap_at_256'))} | "
            f"{fmt(row.get('ndcg_at_10'))} | "
            f"{fmt(row.get('map_at_100'))} | "
            f"{fmt(row.get('recall_at_100'))} | "
            f"{fmt(row.get('mrr_at_20'))} | "
            f"{fmt(row.get('support_cosine'))} |"
        )
    return rows


def split_delta(payload: dict[str, Any], split: str) -> dict[str, float]:
    macro = payload.get('splits', {}).get(split, {}).get('macro', {})
    baseline = macro.get('p1_native', {})
    candidate = macro.get('m730_two_head_dense_tail', {})
    if not baseline or not candidate:
        return {}
    return metric_deltas(baseline, candidate)


def render_report(path: Path, *, payload: dict[str, Any]) -> None:
    decision = payload['decision']
    lines = [
        '# M730 Two-Head Dense-Tail Compiler',
        '',
        f"Status: `{decision['status']}`",
        '',
        'M730 changes the query-side compiler geometry after M729 showed that',
        'the direct dense-boundary objective spills O@256 even on covered',
        'queries.  It uses a boundary head for dense top100 swaps and a tail',
        'head for dense/P1 top256 margin preservation.  It freezes document',
        'postings and uses no BM25, reranker, learned gate, or qrels loss.',
        '',
        '## Example Counts',
        '',
        '```json',
        json.dumps(payload['example_counts'], indent=2, sort_keys=True),
        '```',
        '',
        '## Test Macro',
        '',
        *metric_table(payload['splits']['test']['macro']),
        '',
        '## Test Deltas vs P1',
        '',
        '```json',
        json.dumps(decision.get('deltas', {}), indent=2, sort_keys=True),
        '```',
        '',
        '## Dev Deltas vs P1',
        '',
        '```json',
        json.dumps(split_delta(payload, 'dev'), indent=2, sort_keys=True),
        '```',
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(decision, indent=2, sort_keys=True),
        '```',
        '',
        '## Training',
        '',
        '```json',
        json.dumps(payload['training'], indent=2, sort_keys=True),
        '```',
        '',
        '## Conclusion',
        '',
        conclusion(payload),
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def conclusion(payload: dict[str, Any]) -> str:
    decision = payload['decision']
    deltas = decision.get('deltas', {})
    if decision['status'] == 'dense_equivalence_gate_passed':
        return (
            'The two-head dense-tail compiler passed the canary first-stage '
            'gate.  Replay this checkpoint on full shared15 before promotion.'
        )
    if not payload['training']['selected_trained_checkpoint']:
        return (
            'No trained checkpoint passed the dev dense-equivalence gate.  This '
            'means the current two-head geometry did not make the direct '
            'boundary objective safely learnable under the configured scales.'
        )
    return (
        'A trained two-head checkpoint was selected on dev but failed held-out '
        f"test with dO@100={deltas.get('dense_overlap_at_100', 0.0):+.8f} "
        f"and dO@256={deltas.get('dense_overlap_at_256', 0.0):+.8f}.  The "
        'geometry has signal only if O@256 is less negative than M653-E while '
        'preserving Recall/CUB; otherwise the next probe should isolate doc-side '
        'movement.'
    )


def main() -> int:
    train(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
