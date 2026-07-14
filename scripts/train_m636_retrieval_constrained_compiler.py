#!/usr/bin/env python3
"""M636 retrieval-constrained generated-posting compiler.

This trains the generated posting vectors themselves.  It is not a frozen-row
reranker and it does not use BM25, fixed alpha blending, dataset-specific
thresholds, query ids, or document ids as model inputs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    load_qrels,
    score_ranking,
    write_json,
)
from research_sae_m526_corpus_posting_teacher_fit import (  # noqa: E402
    active_recall,
    m549_tail768_support_target,
)
from research_sae_m536_overcomplete_corpus_product_distill import (  # noqa: E402
    support_kl_numpy,
)
from research_sae_m549u_official_root_compiler import (  # noqa: E402
    build_compiler,
    compiler_losses,
    project_matrix,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m636-p1p10-retrieval-compiler-v1')
DEFAULT_TASKS = 'FiQA2018,SCIDOCS,TRECCOVID,ArguAna'
K_VALUES = (10, 20, 100, 1000)


@dataclass(frozen=True)
class TaskData:
    doc_ids: list[str]
    doc_m549: np.ndarray
    doc_root: np.ndarray
    qrels: dict[str, dict[str, float]]
    query_ids: list[str]
    query_m549: np.ndarray
    query_root: np.ndarray
    splits: dict[str, list[int]]
    task: str


@dataclass(frozen=True)
class QueryCase:
    candidate_indices: np.ndarray
    labels: np.ndarray
    query_index: int
    split: str
    task_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M636 retrieval-constrained generated postings.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--compiler-mode', default='active_locked_bucket_delta')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--active-bucket-count', type=int, default=8)
    parser.add_argument('--active-lock-margin', type=float, default=1.0e-8)
    parser.add_argument('--bucket-scale-limit', type=float, default=0.15)
    parser.add_argument('--delta-hidden-dims', type=int, default=8)
    parser.add_argument('--delta-scale', type=float, default=0.03)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--init-gamma', type=float, default=1.0)
    parser.add_argument('--learn-gamma',
                        action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--tail-identity-dims', type=int, default=768)
    parser.add_argument('--candidate-k', type=int, default=256)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--max-train-queries-per-task', type=int, default=256)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=96)
    parser.add_argument('--max-test-queries-per-task', type=int, default=128)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--max-train-steps', type=int, default=400)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=5.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--faithfulness-weight', type=float, default=0.25)
    parser.add_argument('--listwise-weight', type=float, default=1.0)
    parser.add_argument('--pairwise-weight', type=float, default=0.5)
    parser.add_argument('--delta-l2-weight', type=float, default=1.0e-4)
    parser.add_argument('--hard-negatives', type=int, default=48)
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument('--pairwise-margin', type=float, default=0.02)
    parser.add_argument('--support-preservation-weight', type=float, default=0.0)
    parser.add_argument('--support-preservation-core-k', type=int, default=64)
    parser.add_argument('--support-preservation-top-k', type=int, default=100)
    parser.add_argument('--support-preservation-margin', type=float, default=0.0)
    parser.add_argument('--retrieval-safe-slack-window', type=int, default=0)
    parser.add_argument('--retrieval-safe-min-weight', type=float, default=0.0)
    parser.add_argument(
        '--retrieval-safe-rank-mode',
        choices=('best_positive', 'missing_positive'),
        default='best_positive',
    )
    parser.add_argument('--m549-boundary-preservation-weight', type=float,
                        default=0.0)
    parser.add_argument('--m549-boundary-core-k', type=int, default=100)
    parser.add_argument('--m549-boundary-top-k', type=int, default=100)
    parser.add_argument('--m549-boundary-margin', type=float, default=0.0)
    parser.add_argument('--dense-boundary-preservation-weight', type=float,
                        default=0.0)
    parser.add_argument('--dense-boundary-core-k', type=int, default=100)
    parser.add_argument('--dense-boundary-top-k', type=int, default=100)
    parser.add_argument('--dense-boundary-margin', type=float, default=0.0)
    parser.add_argument('--support-cosine-weight', type=float, default=2.0)
    parser.add_argument('--support-mse-weight', type=float, default=0.5)
    parser.add_argument('--soft-support-kl-weight', type=float, default=0.5)
    parser.add_argument('--active-magnitude-weight', type=float, default=1.0)
    parser.add_argument('--active-margin-weight', type=float, default=0.0)
    parser.add_argument('--active-margin', type=float, default=0.0)
    parser.add_argument('--inactive-weight', type=float, default=0.01)
    parser.add_argument('--root-head-preservation-weight', type=float,
                        default=0.25)
    parser.add_argument('--root-head-preservation-top-k-values',
                        default='20,50')
    parser.add_argument('--dense-tail-false-head-weight', type=float,
                        default=0.05)
    parser.add_argument('--dense-tail-false-head-margin', type=float,
                        default=0.0)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--ndcg-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--overlap-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--baseline-checkpoint', type=Path, default=None)
    parser.add_argument('--init-checkpoint', type=Path, default=None)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=6361)
    parser.add_argument('--run-name', default='m636_p1p10_smoke_seed6361')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def log(message: str) -> None:
    print(f'[m636] {message}', flush=True)


def stable_task_seed(task: str, seed: int) -> int:
    return int(seed + sum(ord(ch) for ch in task))


def top_indices(scores: np.ndarray, *, top_k: int) -> np.ndarray:
    limit = min(int(top_k), int(scores.shape[0]))
    if limit <= 0:
        return np.empty((0,), dtype=np.int64)
    if limit == scores.shape[0]:
        selected = np.arange(scores.shape[0], dtype=np.int64)
    else:
        selected = np.argpartition(-scores, limit - 1)[:limit]
    ordered = selected[np.argsort(-scores[selected], kind='mergesort')]
    return ordered.astype(np.int64, copy=False)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms <= 0.0] = 1.0
    return (matrix / norms).astype(np.float32, copy=False)


def split_query_indices(
    *,
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
    seed: int,
    train_fraction: float,
    dev_fraction: float,
) -> dict[str, list[int]]:
    id_to_index = {query_id: index for index, query_id in enumerate(query_ids)}
    indices = [id_to_index[query_id] for query_id in sorted(qrels) if query_id in id_to_index]
    rng = random.Random(seed)
    rng.shuffle(indices)
    if not indices:
        return {'dev': [], 'test': [], 'train': []}
    train_count = max(1, int(len(indices) * train_fraction))
    dev_count = max(1, int(len(indices) * dev_fraction))
    if train_count + dev_count >= len(indices):
        dev_count = max(0, len(indices) - train_count - 1)
    return {
        'train': sorted(indices[:train_count]),
        'dev': sorted(indices[train_count:train_count + dev_count]),
        'test': sorted(indices[train_count + dev_count:]),
    }


def limit_indices(indices: Sequence[int], *, limit: int, seed: int) -> list[int]:
    values = list(indices)
    if limit <= 0 or len(values) <= limit:
        return values
    rng = random.Random(seed)
    rng.shuffle(values)
    return sorted(values[:limit])


def load_tasks(args: argparse.Namespace) -> list[TaskData]:
    tasks = []
    for task in parse_csv(args.tasks):
        task_root = args.shared_root / task
        log(f'load {task}')
        documents = load_matrix_rows(task_root / 'documents.jsonl')
        queries = load_matrix_rows(task_root / 'queries.jsonl')
        qrels = load_qrels(
            task_root / 'quality_qrels.json',
            doc_ids=set(documents.ids),
            query_ids=set(queries.ids),
        )
        splits = split_query_indices(
            qrels=qrels,
            query_ids=queries.ids,
            seed=stable_task_seed(task, args.seed),
            train_fraction=args.train_fraction,
            dev_fraction=args.dev_fraction,
        )
        splits['train'] = limit_indices(
            splits['train'],
            limit=args.max_train_queries_per_task,
            seed=stable_task_seed(task, args.seed + 11),
        )
        splits['dev'] = limit_indices(
            splits['dev'],
            limit=args.max_dev_queries_per_task,
            seed=stable_task_seed(task, args.seed + 17),
        )
        splits['test'] = limit_indices(
            splits['test'],
            limit=args.max_test_queries_per_task,
            seed=stable_task_seed(task, args.seed + 23),
        )
        tasks.append(TaskData(
            doc_ids=documents.ids,
            doc_m549=m549_tail768_support_target(documents.matrix),
            doc_root=documents.matrix,
            qrels=qrels,
            query_ids=queries.ids,
            query_m549=m549_tail768_support_target(queries.matrix),
            query_root=queries.matrix,
            splits=splits,
            task=task,
        ))
    return tasks


def build_cases(
    tasks: Sequence[TaskData],
    *,
    candidate_k: int,
) -> dict[str, list[QueryCase]]:
    cases = {'dev': [], 'test': [], 'train': []}
    for task_index, task in enumerate(tasks):
        doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
        for split, query_indices in task.splits.items():
            for query_index in query_indices:
                query_id = task.query_ids[int(query_index)]
                rels = task.qrels.get(query_id)
                if not rels:
                    continue
                scores = task.doc_root @ task.query_root[int(query_index)]
                selected = list(top_indices(scores, top_k=candidate_k).tolist())
                positive_indices = [
                    doc_index[doc_id]
                    for doc_id in rels
                    if doc_id in doc_index
                ]
                merged = sorted(
                    set(selected + positive_indices),
                    key=lambda index: (-float(scores[int(index)]), int(index)),
                )
                labels = np.asarray([
                    float(rels.get(task.doc_ids[int(index)], 0.0))
                    for index in merged
                ], dtype=np.float32)
                if float(labels.sum()) <= 0.0:
                    continue
                cases[split].append(QueryCase(
                    candidate_indices=np.asarray(merged, dtype=np.int64),
                    labels=labels,
                    query_index=int(query_index),
                    split=split,
                    task_index=task_index,
                ))
    return cases


def compiler_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        active_bucket_count=args.active_bucket_count,
        active_dims=args.active_dims,
        active_lock_margin=args.active_lock_margin,
        bucket_scale_limit=args.bucket_scale_limit,
        compiler_mode=args.compiler_mode,
        delta_hidden_dims=args.delta_hidden_dims,
        delta_scale=args.delta_scale,
        dropout=args.dropout,
        init_gamma=args.init_gamma,
        learn_gamma=args.learn_gamma,
        tail_identity_dims=args.tail_identity_dims,
    )


def load_checkpoint_compiler(
    path: Path,
    *,
    dense_dims: int,
    device: torch.device,
) -> torch.nn.Module:
    payload = torch.load(path, map_location='cpu')
    config = dict(payload.get('config', {}))
    args = argparse.Namespace(
        active_bucket_count=int(config.get('active_bucket_count', 8)),
        active_dims=int(config.get('active_dims', 128)),
        active_lock_margin=float(config.get('active_lock_margin', 1.0e-8)),
        bucket_scale_limit=float(config.get('bucket_scale_limit', 0.2)),
        compiler_mode=str(config.get('compiler_mode', 'active_locked_tail_power')),
        delta_hidden_dims=int(config.get('delta_hidden_dims', 0)),
        delta_scale=float(config.get('delta_scale', 0.1)),
        dropout=float(config.get('dropout', 0.0)),
        init_gamma=float(config.get('init_gamma', 1.0)),
        learn_gamma=bool(config.get('learn_gamma', True)),
        tail_identity_dims=int(config.get('tail_identity_dims', 768)),
    )
    model = build_compiler(args, dense_dims)
    model.load_state_dict(payload['state_dict'])
    model.to(device)
    model.eval()
    return model


def retrieval_losses(
    *,
    hard_negatives: int,
    labels: torch.Tensor,
    margin: float,
    scores: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    positives = labels > 0.0
    negatives = ~positives
    if positives.sum() == 0 or negatives.sum() == 0:
        zero = scores.sum() * 0.0
        return zero, zero
    target = labels / labels.sum().clamp_min(1.0e-12)
    log_probs = F.log_softmax(scores / max(temperature, 1.0e-5), dim=0)
    listwise = -(target * log_probs).sum()
    pos_scores = scores[positives]
    neg_scores = scores[negatives]
    if hard_negatives > 0 and len(neg_scores) > hard_negatives:
        neg_scores = torch.topk(neg_scores, k=hard_negatives).values
    pairwise = F.softplus(
        margin + neg_scores[:, None] - pos_scores[None, :],
    ).mean()
    return listwise, pairwise


def baseline_support_losses(
    *,
    baseline_scores: torch.Tensor,
    core_k: int,
    labels: torch.Tensor,
    margin: float,
    min_weight: float,
    rank_mode: str,
    safe_slack_window: int,
    scores: torch.Tensor,
    top_k: int,
) -> dict[str, torch.Tensor]:
    """Preserve high-confidence baseline support while allowing boundary edits.

    The loss protects the baseline core from being displaced by documents that
    were outside baseline top-k.  Retrieval losses can then be downweighted for
    positives that are far outside the baseline boundary, where promotion is
    likely to damage dense-neighborhood geometry.
    """
    if scores.numel() <= 1:
        zero = scores.sum() * 0.0
        one = zero + 1.0
        return {
            'best_positive_baseline_rank': one,
            'missing_positive_baseline_rank': one,
            'retrieval_weight': one,
            'support_preservation': zero,
        }
    detached = baseline_scores.detach()
    order = torch.argsort(detached, descending=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(order.numel(), device=order.device)
    positive = labels > 0.0
    has_missing = False
    if positive.any():
        positive_ranks = ranks[positive].to(torch.float32) + 1.0
        best_rank = positive_ranks.min()
        missing_ranks = positive_ranks[positive_ranks > float(top_k)]
        if missing_ranks.numel() > 0:
            missing_rank = missing_ranks.min()
            has_missing = True
        else:
            missing_rank = scores.sum() * 0.0 + float(scores.numel() + 1)
    else:
        best_rank = scores.sum() * 0.0 + float(scores.numel() + 1)
        missing_rank = best_rank
    if rank_mode == 'missing_positive':
        safe_rank = missing_rank
    else:
        safe_rank = best_rank
        has_missing = safe_rank <= float(scores.numel())
    if safe_slack_window > 0:
        boundary = float(max(1, top_k))
        slack = float(max(1, safe_slack_window))
        raw_weight = 1.0 - ((safe_rank - boundary).clamp_min(0.0) / slack)
        retrieval_weight = raw_weight.clamp(0.0, 1.0)
        if min_weight > 0.0:
            floor = float(min(max(min_weight, 0.0), 1.0))
            retrieval_weight = floor + (1.0 - floor) * retrieval_weight
        if rank_mode == 'missing_positive' and not has_missing:
            retrieval_weight = retrieval_weight * 0.0
    else:
        retrieval_weight = safe_rank * 0.0 + 1.0
        if rank_mode == 'missing_positive' and not has_missing:
            retrieval_weight = retrieval_weight * 0.0

    keep_count = min(max(1, core_k), int(scores.numel()))
    boundary_count = min(max(1, top_k), int(scores.numel()))
    keep_indices = order[:keep_count]
    outside_indices = order[boundary_count:]
    if outside_indices.numel() == 0:
        preservation = scores.sum() * 0.0
    else:
        keep_scores = scores[keep_indices]
        outside_scores = scores[outside_indices]
        preservation = F.softplus(
            float(margin) + outside_scores[:, None] - keep_scores[None, :],
        ).mean()
    return {
        'best_positive_baseline_rank': best_rank.detach(),
        'missing_positive_baseline_rank': missing_rank.detach(),
        'retrieval_weight': retrieval_weight.detach(),
        'support_preservation': preservation,
    }


def boundary_preservation_loss(
    *,
    core_k: int,
    margin: float,
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Keep teacher topK/core documents above teacher outside-topK rows."""
    if scores.numel() <= 1:
        return scores.sum() * 0.0
    order = torch.argsort(teacher_scores.detach(), descending=True)
    keep_count = min(max(1, core_k), int(scores.numel()))
    boundary_count = min(max(1, top_k), int(scores.numel()))
    keep_indices = order[:keep_count]
    outside_indices = order[boundary_count:]
    if outside_indices.numel() == 0:
        return scores.sum() * 0.0
    keep_scores = scores[keep_indices]
    outside_scores = scores[outside_indices]
    return F.softplus(
        float(margin) + outside_scores[:, None] - keep_scores[None, :],
    ).mean()


def delta_l2(compiler: torch.nn.Module) -> torch.Tensor:
    values = []
    for name, parameter in compiler.named_parameters():
        if 'delta_' in name and parameter.requires_grad:
            values.append(torch.mean(parameter ** 2))
    if not values:
        return next(compiler.parameters()).sum() * 0.0
    return torch.stack(values).mean()


def train_query_loss(
    *,
    args: argparse.Namespace,
    baseline_compiler: torch.nn.Module | None,
    case: QueryCase,
    compiler: torch.nn.Module,
    device: torch.device,
    tasks: Sequence[TaskData],
) -> dict[str, torch.Tensor]:
    task = tasks[case.task_index]
    root_docs = torch.tensor(
        task.doc_root[case.candidate_indices],
        dtype=torch.float32,
        device=device,
    )
    root_query = torch.tensor(
        task.query_root[case.query_index:case.query_index + 1],
        dtype=torch.float32,
        device=device,
    )
    target_docs = torch.tensor(
        task.doc_m549[case.candidate_indices],
        dtype=torch.float32,
        device=device,
    )
    target_query = torch.tensor(
        task.query_m549[case.query_index:case.query_index + 1],
        dtype=torch.float32,
        device=device,
    )
    labels = torch.tensor(case.labels, dtype=torch.float32, device=device)
    pred_docs = compiler(root_docs)
    pred_query = compiler(root_query)
    scores = pred_docs @ pred_query[0]
    dense_scores = root_docs @ root_query[0]
    m549_scores = target_docs @ target_query[0]
    listwise, pairwise = retrieval_losses(
        hard_negatives=args.hard_negatives,
        labels=labels,
        margin=args.pairwise_margin,
        scores=scores,
        temperature=args.temperature,
    )
    if (
        baseline_compiler is not None
        and (
            args.support_preservation_weight > 0.0
            or args.retrieval_safe_slack_window > 0
        )
    ):
        with torch.no_grad():
            baseline_docs = baseline_compiler(root_docs)
            baseline_query = baseline_compiler(root_query)
            baseline_scores = baseline_docs @ baseline_query[0]
        support_losses = baseline_support_losses(
            baseline_scores=baseline_scores,
            core_k=args.support_preservation_core_k,
            labels=labels,
            margin=args.support_preservation_margin,
            min_weight=args.retrieval_safe_min_weight,
            rank_mode=args.retrieval_safe_rank_mode,
            safe_slack_window=args.retrieval_safe_slack_window,
            scores=scores,
            top_k=args.support_preservation_top_k,
        )
    else:
        zero = scores.sum() * 0.0
        support_losses = {
            'best_positive_baseline_rank': zero,
            'missing_positive_baseline_rank': zero,
            'retrieval_weight': zero + 1.0,
            'support_preservation': zero,
        }
    retrieval_weight = support_losses['retrieval_weight']
    if args.m549_boundary_preservation_weight > 0.0:
        m549_boundary = boundary_preservation_loss(
            core_k=args.m549_boundary_core_k,
            margin=args.m549_boundary_margin,
            scores=scores,
            teacher_scores=m549_scores,
            top_k=args.m549_boundary_top_k,
        )
    else:
        m549_boundary = scores.sum() * 0.0
    if args.dense_boundary_preservation_weight > 0.0:
        dense_boundary = boundary_preservation_loss(
            core_k=args.dense_boundary_core_k,
            margin=args.dense_boundary_margin,
            scores=scores,
            teacher_scores=dense_scores,
            top_k=args.dense_boundary_top_k,
        )
    else:
        dense_boundary = scores.sum() * 0.0
    roots = torch.cat([root_query, root_docs], dim=0)
    targets = torch.cat([target_query, target_docs], dim=0)
    predicted = torch.cat([pred_query, pred_docs], dim=0)
    faithfulness = compiler_losses(
        args=args,
        predicted=predicted,
        root=roots,
        target=targets,
    )
    regularizer = delta_l2(compiler)
    loss = (
        retrieval_weight * (
            args.listwise_weight * listwise
            + args.pairwise_weight * pairwise
        )
        + args.faithfulness_weight * faithfulness['loss']
        + args.support_preservation_weight
        * support_losses['support_preservation']
        + args.m549_boundary_preservation_weight * m549_boundary
        + args.dense_boundary_preservation_weight * dense_boundary
        + args.delta_l2_weight * regularizer
    )
    return {
        'best_positive_baseline_rank': (
            support_losses['best_positive_baseline_rank']
        ),
        'dense_boundary_preservation': dense_boundary,
        'faithfulness': faithfulness['loss'],
        'listwise': listwise,
        'loss': loss,
        'm549_boundary_preservation': m549_boundary,
        'missing_positive_baseline_rank': (
            support_losses['missing_positive_baseline_rank']
        ),
        'pairwise': pairwise,
        'regularizer': regularizer,
        'retrieval_weight': retrieval_weight,
        'support_preservation': support_losses['support_preservation'],
    }


def make_ranking(
    *,
    doc_ids: Sequence[str],
    order: np.ndarray,
    scores: np.ndarray,
) -> list[tuple[str, float]]:
    return [(doc_ids[int(index)], float(scores[int(index)])) for index in order]


def dense_overlap(left: np.ndarray, right: np.ndarray, *, k: int = 100) -> float:
    if len(left) == 0 or len(right) == 0:
        return 0.0
    return len(set(left[:k].tolist()) & set(right[:k].tolist())) / float(k)


def source_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {
            'candidate_upper_bound': 0.0,
            'dense_overlap_at_100': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'query_count': 0,
            'recall_at_100': 0.0,
        }
    return {
        'candidate_upper_bound': float(np.mean([
            row['recall_at_1000'] for row in rows
        ])),
        'dense_overlap_at_100': float(np.mean([
            row.get('dense_overlap_at_100', 1.0) for row in rows
        ])),
        'map_at_100': float(np.mean([row['map_at_100'] for row in rows])),
        'mrr_at_20': float(np.mean([row['mrr_at_20'] for row in rows])),
        'ndcg_at_10': float(np.mean([row['ndcg_at_10'] for row in rows])),
        'query_count': len(rows),
        'recall_at_100': float(np.mean([row['recall_at_100'] for row in rows])),
    }


@torch.no_grad()
def evaluate_split(
    *,
    args: argparse.Namespace,
    cases: Sequence[QueryCase],
    compilers: dict[str, torch.nn.Module],
    device: torch.device,
    split: str,
    tasks: Sequence[TaskData],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grouped: dict[int, list[QueryCase]] = {}
    for case in cases:
        grouped.setdefault(case.task_index, []).append(case)
    task_rows = []
    query_rows = []
    for task_index, task_cases in grouped.items():
        task = tasks[task_index]
        source_vectors: dict[str, tuple[np.ndarray, np.ndarray]] = {
            'dense_root': (task.doc_root, task.query_root),
            'm549_target': (task.doc_m549, task.query_m549),
        }
        for name, compiler in compilers.items():
            source_vectors[name] = (
                project_matrix(
                    compiler,
                    task.doc_root,
                    batch_size=args.project_batch_size,
                    device=device,
                ),
                project_matrix(
                    compiler,
                    task.query_root,
                    batch_size=args.project_batch_size,
                    device=device,
                ),
            )
        source_scores: dict[str, list[dict[str, float]]] = {
            source: [] for source in source_vectors
        }
        for case in task_cases:
            query_id = task.query_ids[case.query_index]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[case.query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            for source, (doc_matrix, query_matrix) in source_vectors.items():
                scores = doc_matrix @ query_matrix[case.query_index]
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
                metrics['dense_overlap_at_100'] = (
                    1.0 if source == 'dense_root'
                    else dense_overlap(order, dense_order, k=100)
                )
                source_scores[source].append(metrics)
                query_rows.append({
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                    'map_at_100': metrics['map_at_100'],
                    'mrr_at_20': metrics['mrr_at_20'],
                    'ndcg_at_10': metrics['ndcg_at_10'],
                    'query_id': query_id,
                    'recall_at_100': metrics['recall_at_100'],
                    'source': source,
                    'split': split,
                    'task': task.task,
                })
        task_rows.append({
            'metrics': {
                source: source_metrics(rows)
                for source, rows in source_scores.items()
            },
            'query_count': len(task_cases),
            'split': split,
            'task': task.task,
        })
    macro: dict[str, dict[str, float]] = {}
    if task_rows:
        sources = sorted(task_rows[0]['metrics'])
        for source in sources:
            keys = sorted(task_rows[0]['metrics'][source])
            macro[source] = {
                key: float(np.mean([
                    float(row['metrics'][source][key])
                    for row in task_rows
                ]))
                for key in keys
            }
    return {
        'macro': macro,
        'per_task': task_rows,
        'split': split,
    }, query_rows


def gate_decision(
    *,
    args: argparse.Namespace,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, Any]:
    deltas = {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }
    checks = {
        'dense_overlap_guard': (
            deltas.get('dense_overlap_at_100', 0.0)
            >= -args.overlap_regression_tolerance
        ),
        'map_non_negative': deltas.get('map_at_100', 0.0) >= -1.0e-12,
        'mrr_guard': (
            deltas.get('mrr_at_20', 0.0) >= -args.mrr_regression_tolerance
        ),
        'ndcg_guard': (
            deltas.get('ndcg_at_10', 0.0) >= -args.ndcg_regression_tolerance
        ),
        'recall_positive': deltas.get('recall_at_100', 0.0) > 0.0,
    }
    passed = all(checks.values())
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': deltas,
        'failed_checks': failed,
        'status': 'smoke_gate_passed' if passed else 'smoke_gate_failed',
    }


def final_gate_decision(
    *,
    best_epoch: int,
    best_step: int,
    decision: dict[str, Any],
) -> dict[str, Any]:
    """Require a selected trained checkpoint for promotion.

    The dense-root equivalent epoch0 model is useful as a rollback baseline,
    but it is not evidence that the retrieval-constrained objective worked.
    """
    output = copy.deepcopy(decision)
    output['selected_epoch'] = int(best_epoch)
    output['selected_global_step'] = int(best_step)
    selected = best_step > 0
    output.setdefault('checks', {})['trained_checkpoint_selected'] = selected
    if not selected:
        failed = output.setdefault('failed_checks', [])
        if 'trained_checkpoint_selected' not in failed:
            failed.append('trained_checkpoint_selected')
        output['status'] = 'smoke_gate_failed'
    return output


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    output = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            output[key] = str(value)
        else:
            output[key] = value
    return output


def train(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    cases = build_cases(tasks, candidate_k=args.candidate_k)
    if not cases['train']:
        raise ValueError('no train query cases')
    dense_dims = int(tasks[0].doc_root.shape[1])
    device = torch.device(args.device)
    compiler = build_compiler(compiler_args(args), dense_dims).to(device)
    init_source = None
    if args.init_checkpoint is not None and args.init_checkpoint.exists():
        init_payload = torch.load(args.init_checkpoint, map_location='cpu')
        compiler.load_state_dict(init_payload['state_dict'])
        init_source = str(args.init_checkpoint)
    initial_compiler = copy.deepcopy(compiler).to(device)
    compilers = {'m636_initial': initial_compiler}
    if args.baseline_checkpoint is not None and args.baseline_checkpoint.exists():
        compilers['m635_baseline'] = load_checkpoint_compiler(
            args.baseline_checkpoint,
            dense_dims=dense_dims,
            device=device,
        )
    training_baseline = compilers.get('m635_baseline', initial_compiler)
    optimizer = torch.optim.AdamW(
        [param for param in compiler.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_state = copy.deepcopy(compiler.state_dict())
    best_epoch = 0
    best_step = 0
    trace = []
    global_step = 0
    train_cases = list(cases['train'])
    initial_dev, _ = evaluate_split(
        args=args,
        cases=cases['dev'],
        compilers={'m636_compiler': compiler, **compilers},
        device=device,
        split='dev',
        tasks=tasks,
    )
    baseline_source = 'm635_baseline' if 'm635_baseline' in compilers else 'm636_initial'
    best_baseline = initial_dev['macro'].get(baseline_source, {})
    best_candidate = initial_dev['macro'].get('m636_compiler', {})
    best_gate = gate_decision(
        args=args,
        baseline=best_baseline,
        candidate=best_candidate,
    )
    best_score = (
        float(best_candidate.get('recall_at_100', 0.0)),
        float(best_candidate.get('map_at_100', 0.0)),
    )
    for epoch in range(1, args.epochs + 1):
        compiler.train()
        random.Random(args.seed + epoch).shuffle(train_cases)
        values: dict[str, list[float]] = {
            'best_positive_baseline_rank': [],
            'dense_boundary_preservation': [],
            'faithfulness': [],
            'listwise': [],
            'loss': [],
            'm549_boundary_preservation': [],
            'missing_positive_baseline_rank': [],
            'pairwise': [],
            'regularizer': [],
            'retrieval_weight': [],
            'support_preservation': [],
        }
        for case in train_cases:
            global_step += 1
            losses = train_query_loss(
                args=args,
                baseline_compiler=training_baseline,
                case=case,
                compiler=compiler,
                device=device,
                tasks=tasks,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(compiler.parameters(), 1.0)
            optimizer.step()
            for key, value in losses.items():
                values[key].append(float(value.detach().cpu()))
            if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                break
        eval_due = epoch % max(1, args.eval_every_epochs) == 0
        if eval_due:
            dev_eval, _ = evaluate_split(
                args=args,
                cases=cases['dev'],
                compilers={'m636_compiler': compiler, **compilers},
                device=device,
                split='dev',
                tasks=tasks,
            )
            candidate = dev_eval['macro'].get('m636_compiler', {})
            baseline = dev_eval['macro'].get(baseline_source, {})
            gate = gate_decision(args=args, baseline=baseline, candidate=candidate)
            score = (
                float(candidate.get('recall_at_100', 0.0)),
                float(candidate.get('map_at_100', 0.0)),
            )
            if (
                gate['checks']['dense_overlap_guard']
                and gate['checks']['ndcg_guard']
                and gate['checks']['mrr_guard']
                and score > best_score
            ):
                best_state = copy.deepcopy(compiler.state_dict())
                best_epoch = epoch
                best_step = global_step
                best_score = score
                best_gate = gate
        else:
            gate = {'status': 'not_evaluated'}
            candidate = {}
        trace.append({
            'epoch': epoch,
            'gate': gate,
            'global_step': global_step,
            'losses': {
                key: round(float(np.mean(rows)), 8) if rows else 0.0
                for key, rows in values.items()
            },
            'recall_at_100': round(float(candidate.get('recall_at_100', 0.0)), 8),
        })
        log(
            f'epoch={epoch} step={global_step} '
            f"loss={trace[-1]['losses']['loss']:.6f} "
            f"gate={gate.get('status')}",
        )
        if args.max_train_steps > 0 and global_step >= args.max_train_steps:
            break
    compiler.load_state_dict(best_state)
    final_compilers = {'m636_compiler': compiler, **compilers}
    split_reports = {}
    query_rows = []
    for split in ('dev', 'test'):
        split_report, rows = evaluate_split(
            args=args,
            cases=cases[split],
            compilers=final_compilers,
            device=device,
            split=split,
            tasks=tasks,
        )
        split_reports[split] = split_report
        query_rows.extend(rows)
    test_candidate = split_reports['test']['macro'].get('m636_compiler', {})
    test_baseline = split_reports['test']['macro'].get(baseline_source, {})
    decision = gate_decision(
        args=args,
        baseline=test_baseline,
        candidate=test_candidate,
    )
    decision = final_gate_decision(
        best_epoch=best_epoch,
        best_step=best_step,
        decision=decision,
    )
    checkpoint_path = output_root / f'{args.run_name}.compiler.pt'
    checkpoint = {
        'config': {
            'active_bucket_count': args.active_bucket_count,
            'active_dims': args.active_dims,
            'active_lock_margin': args.active_lock_margin,
            'bucket_scale_limit': args.bucket_scale_limit,
            'compiler_mode': args.compiler_mode,
            'delta_hidden_dims': args.delta_hidden_dims,
            'delta_scale': args.delta_scale,
            'dense_dims': dense_dims,
            'dropout': args.dropout,
            'init_gamma': args.init_gamma,
            'learn_gamma': bool(args.learn_gamma),
            'source': 'm636_retrieval_constrained_compiler',
            'support_prefix': args.support_prefix,
            'tail_identity_dims': args.tail_identity_dims,
        },
        'decision': decision,
        'state_dict': {
            key: value.detach().cpu()
            for key, value in compiler.state_dict().items()
        },
    }
    torch.save(checkpoint, checkpoint_path)
    rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {
            'checkpoint': str(checkpoint_path),
            'query_rows': str(rows_path),
        },
        'baseline_source': baseline_source,
        'case_counts': {key: len(value) for key, value in cases.items()},
        'config': serializable_config(args),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'schema': 'm636_p1p10_retrieval_constrained_smoke_v1',
        'splits': split_reports,
        'tasks': [task.task for task in tasks],
        'trace': trace,
        'training': {
            'best_epoch': best_epoch,
            'best_global_step': best_step,
            'best_gate': best_gate,
            'global_steps': global_step,
            'init_checkpoint': init_source,
            'selected_trained_checkpoint': best_step > 0,
        },
    }
    write_json(output_root / f'{args.run_name}.json', payload)
    render_run_markdown(output_root / f'{args.run_name}.md', payload)
    write_repo_reports(args.report_root, payload)
    return payload


def metric_row(row: dict[str, float]) -> str:
    return (
        f"{float(row.get('candidate_upper_bound', 0.0)):.6f} | "
        f"{float(row.get('dense_overlap_at_100', 0.0)):.6f} | "
        f"{float(row.get('ndcg_at_10', 0.0)):.6f} | "
        f"{float(row.get('map_at_100', 0.0)):.6f} | "
        f"{float(row.get('recall_at_100', 0.0)):.6f} | "
        f"{float(row.get('mrr_at_20', 0.0)):.6f}"
    )


def render_run_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M636 / P1.10 Retrieval-Constrained Compiler Smoke',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '## Test Macro',
        '',
        '| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(payload['splits']['test']['macro'].items()):
        lines.append(f'| `{source}` | {metric_row(row)} |')
    lines.extend([
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_repo_reports(report_root: Path, payload: dict[str, Any]) -> None:
    design = [
        '# M636 / P1.10 Objective Design',
        '',
        'Status: `implemented_smoke_probe`',
        '',
        'M636 changes the M635 boundary from dense target fitting to retrieval',
        'constrained generated posting.  The model still receives only frozen',
        'dense-root embeddings and emits generated posting vectors.  It is not',
        'a frozen-row reranker and does not use BM25, fixed alpha, dataset ids,',
        'query ids, or document ids as model inputs.',
        '',
        'Training uses query-level qrels splits only for retrieval constraints.',
        'Dense faithfulness remains a guard through support cosine, KL, active',
        'membership, and dense overlap metrics.',
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m636-p1p10-objective-design-report.md').write_text(
        '\n'.join(design) + '\n',
        encoding='utf-8',
    )
    training = [
        '# M636 / P1.10 Smoke Training Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        f"- Run: `{payload['config']['run_name']}`",
        f"- Tasks: `{', '.join(payload['tasks'])}`",
        f"- Baseline source: `{payload['baseline_source']}`",
        f"- Checkpoint: `{payload['artifacts']['checkpoint']}`",
        f"- Query rows: `{payload['artifacts']['query_rows']}`",
        f"- Case counts: `{payload['case_counts']}`",
        '- Selected trained checkpoint: '
        f"`{payload['training']['selected_trained_checkpoint']}`",
        '',
        '## Trace',
        '',
        '```json',
        json.dumps(payload['trace'], indent=2, sort_keys=True),
        '```',
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m636-p1p10-smoke-training-report.md').write_text(
        '\n'.join(training) + '\n',
        encoding='utf-8',
    )
    gate = [
        '# M636 / P1.10 Smoke Gate Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '- Selected epoch: '
        f"`{payload['decision'].get('selected_epoch')}`",
        '- Selected global step: '
        f"`{payload['decision'].get('selected_global_step')}`",
        '',
        '## Test Macro',
        '',
        '| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(payload['splits']['test']['macro'].items()):
        gate.append(f'| `{source}` | {metric_row(row)} |')
    gate.extend([
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ])
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m636-p1p10-smoke-gate-report.md').write_text(
        '\n'.join(gate) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    train(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
