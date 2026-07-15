#!/usr/bin/env python3
"""M667 global boundary reranker over M658 top1000 candidates.

M666 showed that M661 mostly moves positives already present below top100.
M667 keeps the candidate set fixed to M658 top1000 and trains a small global
linear scorer over dense/M549/M658/M661 score geometry.  Dataset, query, and
document ids are used for grouping and reporting only, not as model features.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import score_ranking  # noqa: E402
from research_sae_m549u_official_root_compiler import project_matrix  # noqa: E402
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    K_VALUES,
    TaskData,
    load_checkpoint_compiler,
    load_tasks,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m667-m661-boundary-linear-reranker-v1')
DEFAULT_RUN_NAME = 'm667_m661_boundary_linear_seed6671'
DEFAULT_TASKS = 'FiQA2018,SCIDOCS,TRECCOVID,ArguAna'
DEFAULT_SHARED_ROOT = Path(
    '/home/huoju/leask/runs/'
    'mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks'
)
DEFAULT_M658 = Path(
    '/home/huoju/leask/runs/ii42-m658-support-geometry-compiler-reset-v1/'
    'm658_support_geometry_smoke_seed6581/'
    'm658_support_geometry_smoke_seed6581.compiler.pt'
)
DEFAULT_M661 = Path(
    '/home/huoju/leask/runs/ii42-m661-missing-positive-boundary-v1/'
    'm661_missing_boundary_seed6611/'
    'm661_missing_boundary_seed6611.compiler.pt'
)
FEATURES = (
    'dense_qz',
    'm549_qz',
    'm658_qz',
    'm661_qz',
    'dense_rr',
    'm549_rr',
    'm658_rr',
    'm661_rr',
    'dense_rank_pct',
    'm549_rank_pct',
    'm658_rank_pct',
    'm661_rank_pct',
    'm661_minus_m658_qz',
    'm549_minus_m658_qz',
    'dense_minus_m658_qz',
    'm661_minus_m658_rank_pct',
    'm549_minus_m658_rank_pct',
    'dense_minus_m658_rank_pct',
    'is_m658_top20',
    'is_m658_top50',
    'is_m658_top80',
    'is_m658_top100',
    'is_m658_101_150',
    'is_m658_151_300',
    'is_m658_301_1000',
)
METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M667 M661 boundary linear reranker.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=6671)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--max-train-queries-per-task', type=int, default=224)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=96)
    parser.add_argument('--max-test-queries-per-task', type=int, default=128)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--project-batch-size', type=int, default=1024)
    parser.add_argument('--m658-checkpoint', type=Path, default=DEFAULT_M658)
    parser.add_argument('--m661-checkpoint', type=Path, default=DEFAULT_M661)
    parser.add_argument('--learning-rate', type=float, default=0.05)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--steps', type=int, default=350)
    parser.add_argument('--positive-weight-scale', type=float, default=1.0)
    parser.add_argument('--alpha-grid', default='0.0,0.05,0.10,0.20,0.35,0.50,0.75,1.0')
    parser.add_argument('--preserve-top-k-grid', default='0,80,95,98')
    parser.add_argument('--rerank-max-rank-grid', default='150,300,1000')
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--top100-overlap-floor', type=float, default=0.80)
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_float_grid(raw: str) -> list[float]:
    return [float(item) for item in parse_csv(raw)]


def parse_int_grid(raw: str) -> list[int]:
    return [int(item) for item in parse_csv(raw)]


def zscore(values: np.ndarray) -> np.ndarray:
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std <= 1.0e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - mean) / std).astype(np.float32, copy=False)


def rank_positions(scores: np.ndarray) -> np.ndarray:
    order = top_indices(scores, top_k=int(scores.shape[0]))
    ranks = np.empty(scores.shape[0], dtype=np.int64)
    ranks[order] = np.arange(1, scores.shape[0] + 1, dtype=np.int64)
    return ranks


def reciprocal_rank(ranks: np.ndarray) -> np.ndarray:
    return (1.0 / np.maximum(ranks.astype(np.float32), 1.0)).astype(np.float32)


def build_source_matrices(
    *,
    args: argparse.Namespace,
    task: TaskData,
    device: torch.device,
    m658_compiler: torch.nn.Module,
    m661_compiler: torch.nn.Module,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        'dense': (task.doc_root, task.query_root),
        'm549': (task.doc_m549, task.query_m549),
        'm658': (
            project_matrix(
                m658_compiler,
                task.doc_root,
                batch_size=args.project_batch_size,
                device=device,
            ),
            project_matrix(
                m658_compiler,
                task.query_root,
                batch_size=args.project_batch_size,
                device=device,
            ),
        ),
        'm661': (
            project_matrix(
                m661_compiler,
                task.doc_root,
                batch_size=args.project_batch_size,
                device=device,
            ),
            project_matrix(
                m661_compiler,
                task.query_root,
                batch_size=args.project_batch_size,
                device=device,
            ),
        ),
    }


def candidate_features(
    *,
    candidate_indices: np.ndarray,
    ranks: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    candidate_k: int,
) -> np.ndarray:
    qz = {source: zscore(value[candidate_indices]) for source, value in scores.items()}
    feature_columns = [
        qz['dense'],
        qz['m549'],
        qz['m658'],
        qz['m661'],
        reciprocal_rank(ranks['dense'][candidate_indices]),
        reciprocal_rank(ranks['m549'][candidate_indices]),
        reciprocal_rank(ranks['m658'][candidate_indices]),
        reciprocal_rank(ranks['m661'][candidate_indices]),
        ranks['dense'][candidate_indices].astype(np.float32) / candidate_k,
        ranks['m549'][candidate_indices].astype(np.float32) / candidate_k,
        ranks['m658'][candidate_indices].astype(np.float32) / candidate_k,
        ranks['m661'][candidate_indices].astype(np.float32) / candidate_k,
        qz['m661'] - qz['m658'],
        qz['m549'] - qz['m658'],
        qz['dense'] - qz['m658'],
        (
            ranks['m661'][candidate_indices].astype(np.float32)
            - ranks['m658'][candidate_indices].astype(np.float32)
        ) / candidate_k,
        (
            ranks['m549'][candidate_indices].astype(np.float32)
            - ranks['m658'][candidate_indices].astype(np.float32)
        ) / candidate_k,
        (
            ranks['dense'][candidate_indices].astype(np.float32)
            - ranks['m658'][candidate_indices].astype(np.float32)
        ) / candidate_k,
        (ranks['m658'][candidate_indices] <= 20).astype(np.float32),
        (ranks['m658'][candidate_indices] <= 50).astype(np.float32),
        (ranks['m658'][candidate_indices] <= 80).astype(np.float32),
        (ranks['m658'][candidate_indices] <= 100).astype(np.float32),
        (
            (ranks['m658'][candidate_indices] > 100)
            & (ranks['m658'][candidate_indices] <= 150)
        ).astype(np.float32),
        (
            (ranks['m658'][candidate_indices] > 150)
            & (ranks['m658'][candidate_indices] <= 300)
        ).astype(np.float32),
        (
            (ranks['m658'][candidate_indices] > 300)
            & (ranks['m658'][candidate_indices] <= candidate_k)
        ).astype(np.float32),
    ]
    return np.stack(feature_columns, axis=1).astype(np.float32, copy=False)


def query_pack(
    *,
    args: argparse.Namespace,
    query_index: int,
    rels: dict[str, float],
    source_matrices: dict[str, tuple[np.ndarray, np.ndarray]],
    task: TaskData,
) -> dict[str, Any]:
    scores = {
        source: doc_matrix @ query_matrix[int(query_index)]
        for source, (doc_matrix, query_matrix) in source_matrices.items()
    }
    ranks = {source: rank_positions(value) for source, value in scores.items()}
    candidate_indices = top_indices(scores['m658'], top_k=args.candidate_k)
    doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
    labels = np.asarray([
        1.0 if float(rels.get(task.doc_ids[int(index)], 0.0)) > 0.0 else 0.0
        for index in candidate_indices
    ], dtype=np.float32)
    features = candidate_features(
        candidate_indices=candidate_indices,
        candidate_k=args.candidate_k,
        ranks=ranks,
        scores=scores,
    )
    return {
        'candidate_indices': candidate_indices,
        'features': features,
        'labels': labels,
        'm658_scores': scores['m658'][candidate_indices].astype(np.float32),
        'qrels': rels,
        'query_id': task.query_ids[int(query_index)],
        'task': task.task,
    }


def build_packs(
    *,
    args: argparse.Namespace,
    source_by_task: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    tasks: Sequence[TaskData],
) -> dict[str, list[dict[str, Any]]]:
    packs = {'dev': [], 'test': [], 'train': []}
    for task in tasks:
        sources = source_by_task[task.task]
        for split, query_indices in task.splits.items():
            for query_index in query_indices:
                query_id = task.query_ids[int(query_index)]
                rels = task.qrels.get(query_id, {})
                if not rels:
                    continue
                packs[split].append(query_pack(
                    args=args,
                    query_index=int(query_index),
                    rels=rels,
                    source_matrices=sources,
                    task=task,
                ))
    return packs


def fit_standardizer(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(matrix, axis=0, keepdims=True).astype(np.float32)
    std = np.std(matrix, axis=0, keepdims=True).astype(np.float32)
    std[std <= 1.0e-6] = 1.0
    return mean, std


def train_linear_model(
    *,
    args: argparse.Namespace,
    train_packs: Sequence[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    matrix = np.concatenate([pack['features'] for pack in train_packs], axis=0)
    labels = np.concatenate([pack['labels'] for pack in train_packs], axis=0)
    mean, std = fit_standardizer(matrix)
    x = torch.tensor((matrix - mean) / std, dtype=torch.float32, device=device)
    y = torch.tensor(labels[:, None], dtype=torch.float32, device=device)
    model = torch.nn.Linear(x.shape[1], 1).to(device)
    positives = float(labels.sum())
    negatives = float(labels.shape[0] - positives)
    pos_weight_value = max(1.0, negatives / max(positives, 1.0))
    pos_weight = torch.tensor(
        [pos_weight_value * args.positive_weight_scale],
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    losses = []
    for _step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return {
        'feature_mean': mean,
        'feature_std': std,
        'losses': losses,
        'model': model,
        'positive_rows': int(positives),
        'train_rows': int(labels.shape[0]),
    }


def model_scores(
    *,
    model_payload: dict[str, Any],
    features: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    mean = model_payload['feature_mean']
    std = model_payload['feature_std']
    x = torch.tensor((features - mean) / std, dtype=torch.float32, device=device)
    model = model_payload['model']
    with torch.no_grad():
        output = model(x).detach().cpu().numpy().reshape(-1)
    return output.astype(np.float32)


def blended_order(
    *,
    alpha: float,
    model_score: np.ndarray,
    preserve_top_k: int,
    rerank_max_rank: int,
    pack: dict[str, Any],
) -> np.ndarray:
    baseline = zscore(pack['m658_scores'])
    learned = zscore(model_score)
    blend = (1.0 - alpha) * baseline + alpha * learned
    base_order = np.argsort(-pack['m658_scores'], kind='mergesort')
    candidate_ranks = np.empty_like(base_order)
    candidate_ranks[base_order] = np.arange(1, base_order.size + 1)
    protected = base_order[candidate_ranks[base_order] <= preserve_top_k]
    rerank_mask = (
        (candidate_ranks > preserve_top_k)
        & (candidate_ranks <= rerank_max_rank)
    )
    rerank_indices = np.where(rerank_mask)[0]
    reranked = rerank_indices[
        np.argsort(-blend[rerank_indices], kind='mergesort')
    ]
    rest = base_order[candidate_ranks[base_order] > rerank_max_rank]
    return np.concatenate([protected, reranked, rest]).astype(np.int64)


def oracle_order(pack: dict[str, Any]) -> np.ndarray:
    labels = pack['labels']
    baseline = pack['m658_scores']
    return np.lexsort((-baseline, -labels)).astype(np.int64)


def metrics_for_order(
    *,
    order: np.ndarray,
    pack: dict[str, Any],
    task_doc_ids: Sequence[str],
) -> dict[str, float]:
    candidate_indices = pack['candidate_indices']
    global_order = candidate_indices[order]
    ranking = [
        (task_doc_ids[int(index)], float(global_order.size - rank))
        for rank, index in enumerate(global_order)
    ]
    metrics = score_ranking(
        ranking=ranking,
        qrels=pack['qrels'],
        k_values=K_VALUES,
    )
    metrics['candidate_upper_bound'] = metrics['recall_at_1000']
    return metrics


def source_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS} | {'query_count': 0}
    return {
        'candidate_upper_bound': float(np.mean([
            row['candidate_upper_bound'] for row in rows
        ])),
        'dense_overlap_at_100': float(np.mean([
            row['dense_overlap_at_100'] for row in rows
        ])),
        'map_at_100': float(np.mean([row['map_at_100'] for row in rows])),
        'mrr_at_20': float(np.mean([row['mrr_at_20'] for row in rows])),
        'ndcg_at_10': float(np.mean([row['ndcg_at_10'] for row in rows])),
        'query_count': len(rows),
        'recall_at_100': float(np.mean([row['recall_at_100'] for row in rows])),
    }


def evaluate_packs(
    *,
    alpha: float,
    args: argparse.Namespace,
    model_payload: dict[str, Any],
    packs: Sequence[dict[str, Any]],
    preserve_top_k: int,
    rerank_max_rank: int,
    task_docs: dict[str, Sequence[str]],
    device: torch.device,
) -> dict[str, Any]:
    rows_by_source = defaultdict(list)
    by_task = defaultdict(lambda: defaultdict(list))
    for pack in packs:
        scores = model_scores(
            device=device,
            features=pack['features'],
            model_payload=model_payload,
        )
        baseline_order = np.argsort(-pack['m658_scores'], kind='mergesort')
        source_orders = {
            'm658_baseline': baseline_order,
            'm667_reranker': blended_order(
                alpha=alpha,
                model_score=scores,
                pack=pack,
                preserve_top_k=preserve_top_k,
                rerank_max_rank=rerank_max_rank,
            ),
            'oracle_candidate_set': oracle_order(pack),
        }
        for source, order in source_orders.items():
            metrics = metrics_for_order(
                order=order,
                pack=pack,
                task_doc_ids=task_docs[pack['task']],
            )
            overlap_count = len(
                set(order[:100].tolist()) & set(baseline_order[:100].tolist())
            )
            metrics['dense_overlap_at_100'] = overlap_count / 100.0
            rows_by_source[source].append(metrics)
            by_task[pack['task']][source].append(metrics)
    return {
        'macro': {
            source: source_metrics(rows)
            for source, rows in sorted(rows_by_source.items())
        },
        'per_task': {
            task: {
                source: source_metrics(rows)
                for source, rows in sorted(sources.items())
            }
            for task, sources in sorted(by_task.items())
        },
    }


def metric_deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(candidate.get(metric, 0.0) - baseline.get(metric, 0.0))
        for metric in METRICS
    }


def gate_result(
    *,
    args: argparse.Namespace,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, Any]:
    deltas = metric_deltas(baseline, candidate)
    checks = {
        'candidate_upper_bound_unchanged': (
            abs(deltas['candidate_upper_bound']) <= 1.0e-12
        ),
        'map_non_negative': deltas['map_at_100'] >= -1.0e-12,
        'mrr_guard': deltas['mrr_at_20'] >= -args.mrr_regression_tolerance,
        'ndcg_guard': deltas['ndcg_at_10'] >= -args.ndcg_regression_tolerance,
        'recall_positive': deltas['recall_at_100'] > 0.0,
        'top100_overlap_floor': (
            candidate.get('dense_overlap_at_100', 0.0)
            >= args.top100_overlap_floor
        ),
    }
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': deltas,
        'failed_checks': failed,
        'status': 'accepted' if not failed else 'rejected',
    }


def select_grid(
    *,
    args: argparse.Namespace,
    dev_results: list[dict[str, Any]],
) -> dict[str, Any]:
    accepted = [row for row in dev_results if row['gate']['status'] == 'accepted']
    candidates = accepted or dev_results
    return max(
        candidates,
        key=lambda row: (
            row['gate']['deltas']['recall_at_100'],
            row['gate']['deltas']['map_at_100'],
            row['gate']['deltas']['ndcg_at_10'],
            -row['preserve_top_k'],
            -row['rerank_max_rank'],
        ),
    )


def render_float(value: float) -> str:
    return f'{value:+.8f}'


def render_metric_row(label: str, row: dict[str, float]) -> str:
    return (
        f'| `{label}` | {row["candidate_upper_bound"]:.6f} | '
        f'{row["dense_overlap_at_100"]:.6f} | '
        f'{row["recall_at_100"]:.6f} | {row["map_at_100"]:.6f} | '
        f'{row["ndcg_at_10"]:.6f} | {row["mrr_at_20"]:.6f} |'
    )


def render_report(payload: dict[str, Any]) -> str:
    selected = payload['selected_grid']
    test_gate = payload['test_gate']
    lines = [
        '# M667 / M661 Boundary Linear Reranker',
        '',
        f'Status: `{payload["status"]}`',
        '',
        'M667 keeps the M658 top1000 candidate set fixed and trains only a',
        'global linear scorer over dense/M549/M658/M661 score geometry.  It is',
        'a second-stage smoke test for the `present_below_top100` pool found by',
        'M666.',
        '',
        '## Selected Dev Grid',
        '',
        f'- alpha: `{selected["alpha"]}`',
        f'- preserve_top_k: `{selected["preserve_top_k"]}`',
        f'- rerank_max_rank: `{selected["rerank_max_rank"]}`',
        f'- dev status: `{selected["gate"]["status"]}`',
        f'- dev deltas: `{json.dumps(selected["gate"]["deltas"], sort_keys=True)}`',
        '',
        '## Test Gate',
        '',
        f'- status: `{test_gate["status"]}`',
        f'- failed checks: `{test_gate["failed_checks"]}`',
        f'- deltas: `{json.dumps(test_gate["deltas"], sort_keys=True)}`',
        '',
        '## Test Matrix',
        '',
        '`O@100` is top100 overlap against the fixed M658 baseline order.',
        '',
        '| Source | CUB | O@100 | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in payload['test']['macro'].items():
        lines.append(render_metric_row(source, row))
    lines.extend([
        '',
        '## Oracle Gap',
        '',
        'The oracle candidate-set row keeps the same M658 top1000 candidates but',
        'orders known positives first.  It measures ranking headroom, not a',
        'deployable model.',
        '',
        '## Decision',
        '',
    ])
    if payload['status'] == 'm667_test_gate_passed':
        lines.extend([
            'M667 is a positive second-stage signal.  The next step should scale',
            'this scorer to a broader native-engineering surface and add BM25/P1',
            'features before returning to full matrix evaluation.',
        ])
    else:
        lines.extend([
            'M667 did not pass the guarded test gate.  If the oracle row is much',
            'better than M658 but the learned row is not, the blocker is feature',
            'separability/training signal.  If the oracle row is also weak, the',
            'present-below-top100 pool is not enough and first-stage CUB work',
            'must resume.',
        ])
    lines.extend([
        '',
        '## Artifacts',
        '',
        f'- JSON: `{payload["artifacts"]["json"]}`',
        f'- Model JSON: `{payload["artifacts"]["model"]}`',
        '',
    ])
    return '\n'.join(lines)


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tasks = load_tasks(args)
    dense_dims = int(tasks[0].doc_root.shape[1])
    m658 = load_checkpoint_compiler(
        args.m658_checkpoint,
        dense_dims=dense_dims,
        device=device,
    )
    m661 = load_checkpoint_compiler(
        args.m661_checkpoint,
        dense_dims=dense_dims,
        device=device,
    )
    source_by_task = {
        task.task: build_source_matrices(
            args=args,
            device=device,
            m658_compiler=m658,
            m661_compiler=m661,
            task=task,
        )
        for task in tasks
    }
    packs = build_packs(args=args, source_by_task=source_by_task, tasks=tasks)
    model_payload = train_linear_model(
        args=args,
        device=device,
        train_packs=packs['train'],
    )
    task_docs = {task.task: task.doc_ids for task in tasks}
    dev_results = []
    for alpha in parse_float_grid(args.alpha_grid):
        for preserve_top_k in parse_int_grid(args.preserve_top_k_grid):
            for rerank_max_rank in parse_int_grid(args.rerank_max_rank_grid):
                dev_eval = evaluate_packs(
                    alpha=alpha,
                    args=args,
                    device=device,
                    model_payload=model_payload,
                    packs=packs['dev'],
                    preserve_top_k=preserve_top_k,
                    rerank_max_rank=rerank_max_rank,
                    task_docs=task_docs,
                )
                gate = gate_result(
                    args=args,
                    baseline=dev_eval['macro']['m658_baseline'],
                    candidate=dev_eval['macro']['m667_reranker'],
                )
                dev_results.append({
                    'alpha': alpha,
                    'gate': gate,
                    'metrics': dev_eval['macro'],
                    'preserve_top_k': preserve_top_k,
                    'rerank_max_rank': rerank_max_rank,
                })
    selected = select_grid(args=args, dev_results=dev_results)
    test_eval = evaluate_packs(
        alpha=selected['alpha'],
        args=args,
        device=device,
        model_payload=model_payload,
        packs=packs['test'],
        preserve_top_k=selected['preserve_top_k'],
        rerank_max_rank=selected['rerank_max_rank'],
        task_docs=task_docs,
    )
    test_gate = gate_result(
        args=args,
        baseline=test_eval['macro']['m658_baseline'],
        candidate=test_eval['macro']['m667_reranker'],
    )
    output_dir = args.output_root / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f'{args.run_name}.json'
    model_path = output_dir / f'{args.run_name}_model.json'
    report_path = args.report_root / (
        'docs/research-reports/m0600-m0699/'
        'docs/research-reports/m0600-m0699/ii42-m667-m661-boundary-linear-reranker-report.md'
    )
    model = model_payload['model']
    model_data = {
        'bias': model.bias.detach().cpu().numpy().astype(float).tolist(),
        'feature_mean': model_payload['feature_mean'].reshape(-1).astype(float).tolist(),
        'feature_std': model_payload['feature_std'].reshape(-1).astype(float).tolist(),
        'features': FEATURES,
        'weights': model.weight.detach().cpu().numpy().reshape(-1).astype(float).tolist(),
    }
    payload = {
        'artifacts': {
            'json': str(json_path),
            'model': str(model_path),
            'report': str(report_path),
        },
        'config': serializable_config(args),
        'created_at_unix': time.time(),
        'dev_grid': dev_results,
        'model_training': {
            'final_loss': model_payload['losses'][-1],
            'initial_loss': model_payload['losses'][0],
            'positive_rows': model_payload['positive_rows'],
            'train_rows': model_payload['train_rows'],
        },
        'schema': 'm667_m661_boundary_linear_reranker_v1',
        'selected_grid': selected,
        'status': (
            'm667_test_gate_passed'
            if test_gate['status'] == 'accepted'
            else 'm667_test_gate_failed'
        ),
        'test': test_eval,
        'test_gate': test_gate,
    }
    model_path.write_text(
        json.dumps(model_data, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    report_path.write_text(render_report(payload) + '\n', encoding='utf-8')
    return payload


def main() -> None:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'json': payload['artifacts']['json'],
        'model': payload['artifacts']['model'],
        'report': payload['artifacts']['report'],
        'status': payload['status'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
