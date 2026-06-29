#!/usr/bin/env python3
"""M507 qrels-free learned admission and rerank gate.

M506d/M506f showed that hand fanout control is hard to beat with threshold
rules.  M507 tests whether a small learned gate can use posting-available
features to admit or rerank p768 candidates while fitting only dense-teacher
scores.  Qrels are used only for heldout reporting.
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    score_ranking,
    top_indices,
    topk_sparse,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import (
    K_VALUES,
    average,
    average_metric_rows,
    build_structural_surface,
    dense_rankings,
    evaluate_dense_source,
    evaluate_posting_route,
    overlap_at,
    parse_csv,
    ranking_to_score_rows,
    resolve_task_roots,
    route_scores,
    safe_normalize,
    split_queries,
    teacher_surface,
)
from research_sae_m506b_candidate_support_head import (
    collect_support_groups,
    metric,
    project_support,
    train_support_head,
)
from research_sae_m506d_adaptive_fanout import (
    args_with_prefix,
    evaluate_adaptive_route,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m507-learned-admission-gate')
DEFAULT_TASKS = 'ArguAna,FiQA2018,SCIDOCS,TRECCOVID'
SUPPORT_FEATURES = [
    'support_z',
    'support_rank',
    'in_base',
    'in_mid',
    'base_ratio',
    'mid_ratio',
    'high_ratio',
]
FULL_FEATURES = [
    'route_z',
    'support_z',
    'active_z',
    'sketch_z',
    'route_rank',
    'support_rank',
    'in_base',
    'in_mid',
    'base_ratio',
    'mid_ratio',
    'high_ratio',
]


@dataclass(frozen=True)
class LinearGate:
    coef: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    feature_names: list[str]
    l2: float
    train_rows: int
    train_rmse: float
    train_weighted_rmse: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M507 learned admission/rerank gate.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--variants', default='rotation_residual')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--hidden-dims', type=int, default=1024)
    parser.add_argument('--sketch-dims', type=int, default=128)
    parser.add_argument('--base-prefix', type=int, default=256)
    parser.add_argument('--mid-prefix', type=int, default=512)
    parser.add_argument('--high-prefix', type=int, default=768)
    parser.add_argument('--hand-mid-threshold', type=float, default=0.30)
    parser.add_argument('--hand-high-threshold', type=float, default=0.20)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--positive-k', type=int, default=100)
    parser.add_argument('--teacher-pool-k', type=int, default=512)
    parser.add_argument('--structural-negative-k', type=int, default=256)
    parser.add_argument('--random-negatives', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=256)
    parser.add_argument('--max-gate-queries', type=int, default=256)
    parser.add_argument('--max-eval-queries', type=int, default=128)
    parser.add_argument('--admission-train-candidates', type=int, default=2048)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--project-batch-size', type=int, default=4096)
    parser.add_argument('--learning-rate', type=float, default=4.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--support-temperature', type=float, default=0.08)
    parser.add_argument('--bce-weight', type=float, default=1.0)
    parser.add_argument('--listwise-weight', type=float, default=0.20)
    parser.add_argument('--score-weight', type=float, default=0.75)
    parser.add_argument('--anchor-weight', type=float, default=0.02)
    parser.add_argument('--balance-weight', type=float, default=0.01)
    parser.add_argument('--ridge-l2', type=float, default=1.0e-3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=5070)
    parser.add_argument('--json-name', default='m507_learned_admission_gate.json')
    parser.add_argument('--report-name', default='m507_learned_admission_gate.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m507] {message}', flush=True)


def hand_gate_args(args: argparse.Namespace) -> argparse.Namespace:
    scoped = copy.copy(args)
    scoped.high_threshold = float(args.hand_high_threshold)
    scoped.mid_threshold = float(args.hand_mid_threshold)
    return scoped


def gate_query_subset(
    query_indices: np.ndarray,
    *,
    task_name: str,
    args: argparse.Namespace,
) -> np.ndarray:
    if args.max_gate_queries <= 0 or len(query_indices) <= args.max_gate_queries:
        return query_indices
    rng = np.random.default_rng(
        args.seed + sum(ord(ch) for ch in task_name) + 507,
    )
    return np.asarray(
        sorted(
            rng.choice(
                query_indices,
                size=args.max_gate_queries,
                replace=False,
            ).tolist(),
        ),
        dtype=np.int64,
    )


def zscore(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values.astype(np.float32)
    centered = values.astype(np.float32) - float(np.mean(values))
    scale = float(np.std(centered))
    if scale <= 1.0e-6:
        return np.zeros_like(centered, dtype=np.float32)
    return (centered / scale).astype(np.float32)


def rank_feature(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.ones(len(values), dtype=np.float32)
    order = np.argsort(-values, kind='mergesort')
    ranks = np.empty(len(values), dtype=np.float32)
    ranks[order] = np.arange(len(values), dtype=np.float32)
    return (1.0 - ranks / float(len(values) - 1)).astype(np.float32)


def candidate_feature_block(
    *,
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    doc_sparse: np.ndarray,
    query_sparse: np.ndarray,
    heads_by_prefix: dict[int, Any],
    query_index: int,
    candidates: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    base_candidates = heads_by_prefix[int(args.base_prefix)].candidates(
        query_sparse[query_index],
    )
    mid_candidates = heads_by_prefix[int(args.mid_prefix)].candidates(
        query_sparse[query_index],
    )
    high_candidates = heads_by_prefix[int(args.high_prefix)].candidates(
        query_sparse[query_index],
    )
    base_set = set(int(index) for index in base_candidates.tolist())
    mid_set = set(int(index) for index in mid_candidates.tolist())
    support_scores = (
        doc_sparse[candidates] @ query_sparse[query_index]
    ).astype(np.float32)
    active_scores = (
        doc_active[candidates] @ query_coord[query_index]
    ).astype(np.float32)
    sketch_scores = (
        doc_sketch[candidates] @ query_sketch[query_index]
    ).astype(np.float32)
    route_values = (active_scores + sketch_scores).astype(np.float32)
    base_ratio = len(base_candidates) / float(max(len(doc_sparse), 1))
    mid_ratio = len(mid_candidates) / float(max(len(doc_sparse), 1))
    high_ratio = len(high_candidates) / float(max(len(doc_sparse), 1))
    columns = {
        'active_z': zscore(active_scores),
        'base_ratio': np.full(len(candidates), base_ratio, dtype=np.float32),
        'high_ratio': np.full(len(candidates), high_ratio, dtype=np.float32),
        'in_base': np.asarray(
            [1.0 if int(index) in base_set else 0.0 for index in candidates],
            dtype=np.float32,
        ),
        'in_mid': np.asarray(
            [1.0 if int(index) in mid_set else 0.0 for index in candidates],
            dtype=np.float32,
        ),
        'mid_ratio': np.full(len(candidates), mid_ratio, dtype=np.float32),
        'route_rank': rank_feature(route_values),
        'route_z': zscore(route_values),
        'sketch_z': zscore(sketch_scores),
        'support_rank': rank_feature(support_scores),
        'support_z': zscore(support_scores),
    }
    raw = {
        'active_scores': active_scores,
        'base_candidates': base_candidates,
        'high_candidates': high_candidates,
        'mid_candidates': mid_candidates,
        'route_scores': route_values,
        'support_scores': support_scores,
    }
    ratios = {
        'base_ratio': base_ratio,
        'high_ratio': high_ratio,
        'mid_ratio': mid_ratio,
    }
    return columns, raw, ratios


def stack_features(
    columns: dict[str, np.ndarray],
    feature_names: Sequence[str],
) -> np.ndarray:
    return np.stack([columns[name] for name in feature_names], axis=1).astype(
        np.float32,
    )


def fit_linear_gate(
    *,
    features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    feature_names: Sequence[str],
    l2: float,
) -> LinearGate:
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std <= 1.0e-6, 1.0, std)
    normalized = (features - mean) / std
    design = np.concatenate(
        [normalized, np.ones((len(normalized), 1), dtype=np.float32)],
        axis=1,
    ).astype(np.float64)
    y = targets.astype(np.float64)
    w = weights.astype(np.float64)
    weighted = design * w[:, None]
    gram = design.T @ weighted
    penalty = np.eye(gram.shape[0], dtype=np.float64) * float(l2)
    penalty[-1, -1] = 0.0
    rhs = design.T @ (w * y)
    coef = np.linalg.solve(gram + penalty, rhs)
    pred = design @ coef
    residual = pred - y
    rmse = float(np.sqrt(np.mean(residual * residual)))
    weighted_rmse = float(np.sqrt(np.sum(w * residual * residual) / np.sum(w)))
    return LinearGate(
        coef=coef.astype(np.float32),
        feature_mean=mean.astype(np.float32),
        feature_names=list(feature_names),
        feature_std=std.astype(np.float32),
        l2=float(l2),
        train_rmse=round(rmse, 6),
        train_rows=int(len(features)),
        train_weighted_rmse=round(weighted_rmse, 6),
    )


def apply_linear_gate(
    gate: LinearGate,
    columns: dict[str, np.ndarray],
) -> np.ndarray:
    features = stack_features(columns, gate.feature_names)
    return apply_linear_gate_matrix(gate, features)


def apply_linear_gate_matrix(
    gate: LinearGate,
    features: np.ndarray,
) -> np.ndarray:
    normalized = (features - gate.feature_mean) / gate.feature_std
    design = np.concatenate(
        [normalized, np.ones((len(normalized), 1), dtype=np.float32)],
        axis=1,
    )
    return (design @ gate.coef).astype(np.float32)


def select_training_candidates(
    *,
    candidates: np.ndarray,
    route_values: np.ndarray,
    support_values: np.ndarray,
    teacher_pool: np.ndarray,
    limit: int,
) -> np.ndarray:
    if len(candidates) <= limit:
        return candidates
    half = max(1, limit // 2)
    route_top = candidates[np.argsort(-route_values, kind='mergesort')[:half]]
    support_top = candidates[np.argsort(-support_values, kind='mergesort')[:half]]
    candidate_set = set(int(index) for index in candidates.tolist())
    teacher_kept = [
        int(index)
        for index in teacher_pool.tolist()
        if int(index) in candidate_set
    ]
    selected = sorted(
        set(int(index) for index in route_top.tolist())
        | set(int(index) for index in support_top.tolist())
        | set(teacher_kept),
    )
    if len(selected) > limit:
        priority = {int(index): rank for rank, index in enumerate(teacher_kept)}
        selected = sorted(
            selected,
            key=lambda index: (
                priority.get(index, len(priority) + 1),
                -float(route_values[np.where(candidates == index)[0][0]]),
            ),
        )[:limit]
    return np.asarray(sorted(selected), dtype=np.int64)


def collect_gate_training_rows(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    doc_sparse: np.ndarray,
    query_sparse: np.ndarray,
    heads_by_prefix: dict[int, Any],
    query_indices: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    support_blocks = []
    full_blocks = []
    target_blocks = []
    weight_blocks = []
    candidate_counts = []
    for query_index in query_indices.tolist():
        query_index = int(query_index)
        high_candidates = heads_by_prefix[int(args.high_prefix)].candidates(
            query_sparse[query_index],
        )
        if len(high_candidates) == 0:
            continue
        columns, raw, _ratios = candidate_feature_block(
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            query_coord=query_coord,
            query_sketch=query_sketch,
            doc_sparse=doc_sparse,
            query_sparse=query_sparse,
            heads_by_prefix=heads_by_prefix,
            query_index=query_index,
            candidates=high_candidates,
            args=args,
        )
        dense_scores = doc_matrix @ query_matrix[query_index]
        teacher_pool = top_indices(dense_scores, top_k=args.teacher_pool_k)
        selected = select_training_candidates(
            candidates=high_candidates,
            route_values=raw['route_scores'],
            support_values=raw['support_scores'],
            teacher_pool=teacher_pool,
            limit=int(args.admission_train_candidates),
        )
        position = {int(index): offset for offset, index in enumerate(high_candidates)}
        offsets = np.asarray([position[int(index)] for index in selected], dtype=np.int64)
        selected_columns = {
            name: values[offsets]
            for name, values in columns.items()
        }
        target = zscore(dense_scores[selected].astype(np.float32))
        teacher_rank = {int(index): rank for rank, index in enumerate(teacher_pool)}
        weights = np.asarray(
            [
                5.0 if teacher_rank.get(int(index), 999999) < args.positive_k
                else 2.0 if int(index) in teacher_rank
                else 0.50
                for index in selected.tolist()
            ],
            dtype=np.float32,
        )
        support_blocks.append(stack_features(selected_columns, SUPPORT_FEATURES))
        full_blocks.append(stack_features(selected_columns, FULL_FEATURES))
        target_blocks.append(target)
        weight_blocks.append(weights)
        candidate_counts.append(len(selected))
    if not support_blocks:
        raise ValueError('no admission training rows collected')
    stats = {
        'groups': int(len(support_blocks)),
        'mean_candidates_per_group': round(float(np.mean(candidate_counts)), 2),
        'rows': int(sum(candidate_counts)),
    }
    return (
        np.concatenate(support_blocks, axis=0),
        np.concatenate(full_blocks, axis=0),
        np.concatenate(target_blocks, axis=0),
        np.concatenate(weight_blocks, axis=0),
        np.asarray(candidate_counts, dtype=np.int64),
        stats,
    )


def hand_budget_count(
    *,
    doc_count: int,
    heads_by_prefix: dict[int, Any],
    query_sparse: np.ndarray,
    query_index: int,
    args: argparse.Namespace,
) -> int:
    base_candidates = heads_by_prefix[int(args.base_prefix)].candidates(
        query_sparse[query_index],
    )
    base_ratio = len(base_candidates) / float(max(doc_count, 1))
    if base_ratio < float(args.hand_high_threshold):
        prefix = int(args.high_prefix)
    elif base_ratio < float(args.hand_mid_threshold):
        prefix = int(args.mid_prefix)
    else:
        prefix = int(args.base_prefix)
    return len(heads_by_prefix[prefix].candidates(query_sparse[query_index]))


def evaluate_admitted_rankings(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    doc_sparse: np.ndarray,
    query_sparse: np.ndarray,
    heads_by_prefix: dict[int, Any],
    qrels: dict[str, dict[str, float]],
    eval_queries: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
    materialized_rankings: dict[int, np.ndarray],
    support_gate: LinearGate,
    full_gate: LinearGate,
    mode: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metric_rows = []
    generated_fanouts = []
    touched_fanouts = []
    candidate_recalls = []
    teacher_overlaps = []
    materialized_overlaps = []
    budget_counts = []
    doc_count = float(max(len(doc_ids), 1))
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = str(query_ids[query_index])
        if query_id not in qrels:
            continue
        high_candidates = heads_by_prefix[int(args.high_prefix)].candidates(
            query_sparse[query_index],
        )
        generated_fanouts.append(len(high_candidates) / doc_count)
        if len(high_candidates) == 0:
            metric_rows.append(score_ranking(
                ranking=[],
                qrels=qrels[query_id],
                k_values=K_VALUES,
            ))
            touched_fanouts.append(0.0)
            candidate_recalls.append(0.0)
            teacher_overlaps.append(0.0)
            materialized_overlaps.append(0.0)
            budget_counts.append(0)
            continue
        columns, raw, _ratios = candidate_feature_block(
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            query_coord=query_coord,
            query_sketch=query_sketch,
            doc_sparse=doc_sparse,
            query_sparse=query_sparse,
            heads_by_prefix=heads_by_prefix,
            query_index=query_index,
            candidates=high_candidates,
            args=args,
        )
        if mode == 'support_admit_hand_budget':
            scores = apply_linear_gate(support_gate, columns)
            budget = hand_budget_count(
                doc_count=len(doc_ids),
                heads_by_prefix=heads_by_prefix,
                query_sparse=query_sparse,
                query_index=query_index,
                args=args,
            )
            order = np.argsort(-scores, kind='mergesort')[:budget]
            admitted = high_candidates[order]
            rank_scores = route_scores(
                doc_active=doc_active,
                doc_sketch=doc_sketch,
                query_coord=query_coord,
                query_sketch=query_sketch,
                query_index=query_index,
                doc_indices=admitted,
            )
        elif mode == 'full_admit_hand_budget':
            scores = apply_linear_gate(full_gate, columns)
            budget = hand_budget_count(
                doc_count=len(doc_ids),
                heads_by_prefix=heads_by_prefix,
                query_sparse=query_sparse,
                query_index=query_index,
                args=args,
            )
            order = np.argsort(-scores, kind='mergesort')[:budget]
            admitted = high_candidates[order]
            rank_scores = scores[order]
        elif mode == 'full_rerank_p768':
            admitted = high_candidates
            rank_scores = apply_linear_gate(full_gate, columns)
            budget = len(admitted)
        else:
            raise ValueError(f'unknown mode: {mode}')
        touched_fanouts.append(len(admitted) / doc_count)
        budget_counts.append(int(budget))
        if len(admitted) == 0:
            metric_rows.append(score_ranking(
                ranking=[],
                qrels=qrels[query_id],
                k_values=K_VALUES,
            ))
            candidate_recalls.append(0.0)
            teacher_overlaps.append(0.0)
            materialized_overlaps.append(0.0)
            continue
        ranking_rows = ranking_to_score_rows(
            doc_ids=doc_ids,
            indices=admitted,
            scores=rank_scores,
            top_k=args.top_k,
        )
        metric_rows.append(score_ranking(
            ranking=ranking_rows,
            qrels=qrels[query_id],
            k_values=K_VALUES,
        ))
        order = np.argsort(-rank_scores, kind='mergesort')[:args.top_k]
        ranked_indices = admitted[order]
        teacher_top = teacher_rankings[query_index][:100]
        materialized_top = materialized_rankings[query_index][:100]
        candidate_set = set(int(index) for index in admitted.tolist())
        candidate_recalls.append(
            len(candidate_set & set(int(i) for i in teacher_top.tolist())) / 100.0,
        )
        teacher_overlaps.append(overlap_at(ranked_indices, teacher_top, 100))
        materialized_overlaps.append(overlap_at(ranked_indices, materialized_top, 100))
    return {
        'candidate_recall_at_100': average(candidate_recalls),
        'fanout': {
            'mean_generated_ratio': average(generated_fanouts),
            'mean_touched_docs': round(float(np.mean(touched_fanouts)) * len(doc_ids), 2)
            if touched_fanouts else 0.0,
            'mean_touched_ratio': average(touched_fanouts),
        },
        'metrics': average_metric_rows(metric_rows),
        'mode': mode,
        'overlap_vs_materialized_at_100': average(materialized_overlaps),
        'overlap_vs_teacher_at_100': average(teacher_overlaps),
        'queries': len(metric_rows),
        'selected_budget_mean': average([float(count) for count in budget_counts]),
    }


def run_task(
    task_name: str,
    task_root: Path,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    log(f'{task_name}: load rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = safe_normalize(documents.matrix)
    materialized_queries = safe_normalize(queries.matrix)
    teacher_docs = teacher_surface(args.teacher_surface, materialized_docs)
    teacher_queries = teacher_surface(args.teacher_surface, materialized_queries)
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task_name),
    )
    gate_queries = gate_query_subset(train_queries, task_name=task_name, args=args)
    if args.max_eval_queries > 0 and len(eval_queries) > args.max_eval_queries:
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name) + 1)
        eval_queries = np.asarray(
            sorted(rng.choice(eval_queries, size=args.max_eval_queries, replace=False)),
            dtype=np.int64,
        )
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    log(
        f'{task_name}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train={len(train_queries)} gate={len(gate_queries)} '
        f'eval={len(eval_queries)}',
    )
    structural = build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=args_with_prefix(args, args.base_prefix),
    )
    materialized_rankings = dense_rankings(
        doc_matrix=materialized_docs,
        query_matrix=materialized_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    teacher_rankings = dense_rankings(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    sources: dict[str, Any] = {
        'exact_materialized_dense': evaluate_dense_source(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=materialized_docs,
            query_matrix=materialized_queries,
            eval_queries=eval_queries,
            qrels=qrels,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            top_k=args.top_k,
        ),
        f'teacher_{args.teacher_surface}_dense': evaluate_dense_source(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            eval_queries=eval_queries,
            qrels=qrels,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            top_k=args.top_k,
        ),
        f'm507_structural_fixed_p{args.base_prefix}': evaluate_posting_route(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active,
            doc_coord=structural.doc_coord,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=args_with_prefix(args, args.base_prefix),
        ),
    }
    groups = collect_support_groups(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        structural_doc_coord=structural.doc_coord,
        structural_query_coord=structural.query_coord,
        train_queries=train_queries,
        args=args_with_prefix(args, args.base_prefix),
        seed=args.seed + len(task_name),
    )
    training = {}
    gates = {}
    for variant in parse_csv(args.variants):
        log(f'{task_name}: train support {variant}')
        model, training_row = train_support_head(
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            structural_doc_coord=structural.doc_coord,
            structural_query_coord=structural.query_coord,
            groups=groups,
            rotation=structural.rotation,
            variant=variant,
            args=args_with_prefix(args, args.base_prefix),
        )
        training[variant] = training_row
        log(f'{task_name}: project support {variant}')
        doc_support = project_support(
            model,
            teacher_docs,
            batch_size=args.project_batch_size,
        )
        query_support = project_support(
            model,
            teacher_queries,
            batch_size=args.project_batch_size,
        )
        candidate_doc_coord = (
            structural.doc_coord
            if variant.startswith('query_')
            else doc_support
        )
        doc_sparse = topk_sparse(
            candidate_doc_coord,
            active_dims=args.active_dims,
            normalize=True,
        )
        query_sparse = topk_sparse(
            query_support,
            active_dims=args.active_dims,
            normalize=True,
        )
        heads_by_prefix = {
            int(prefix): build_coordinate_heads(doc_sparse, prefix=int(prefix))
            for prefix in sorted({
                int(args.base_prefix),
                int(args.mid_prefix),
                int(args.high_prefix),
            })
        }
        log(f'{task_name}: collect admission training {variant}')
        (
            support_features,
            full_features,
            targets,
            weights,
            _candidate_counts,
            gate_stats,
        ) = collect_gate_training_rows(
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            doc_active=structural.doc_active,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            doc_sparse=doc_sparse,
            query_sparse=query_sparse,
            heads_by_prefix=heads_by_prefix,
            query_indices=gate_queries,
            args=args,
        )
        support_gate = fit_linear_gate(
            features=support_features,
            targets=targets,
            weights=weights,
            feature_names=SUPPORT_FEATURES,
            l2=args.ridge_l2,
        )
        full_gate = fit_linear_gate(
            features=full_features,
            targets=targets,
            weights=weights,
            feature_names=FULL_FEATURES,
            l2=args.ridge_l2,
        )
        full_predictions = apply_linear_gate_matrix(full_gate, full_features)
        support_distill_gate = fit_linear_gate(
            features=support_features,
            targets=full_predictions,
            weights=weights,
            feature_names=SUPPORT_FEATURES,
            l2=args.ridge_l2,
        )
        gates[variant] = {
            'full_gate': {
                'feature_names': full_gate.feature_names,
                'train_rmse': full_gate.train_rmse,
                'train_rows': full_gate.train_rows,
                'train_weighted_rmse': full_gate.train_weighted_rmse,
            },
            'gate_training': gate_stats,
            'support_gate': {
                'feature_names': support_gate.feature_names,
                'train_rmse': support_gate.train_rmse,
                'train_rows': support_gate.train_rows,
                'train_weighted_rmse': support_gate.train_weighted_rmse,
            },
            'support_distill_gate': {
                'feature_names': support_distill_gate.feature_names,
                'train_rmse': support_distill_gate.train_rmse,
                'train_rows': support_distill_gate.train_rows,
                'train_weighted_rmse': support_distill_gate.train_weighted_rmse,
            },
        }
        log(
            f'{task_name}: gates {variant} '
            f'support_wrmse={support_gate.train_weighted_rmse:.5f} '
            f'distill_wrmse={support_distill_gate.train_weighted_rmse:.5f} '
            f'full_wrmse={full_gate.train_weighted_rmse:.5f}',
        )
        for prefix in [args.base_prefix, args.mid_prefix, args.high_prefix]:
            sources[
                f'm507_{variant}_fixed_p{prefix}'
            ] = evaluate_posting_route(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_active=structural.doc_active,
                doc_coord=structural.doc_coord,
                doc_sketch=structural.doc_sketch,
                query_coord=structural.query_coord,
                query_sketch=structural.query_sketch,
                candidate_doc_coord=candidate_doc_coord,
                candidate_query_coord=query_support,
                qrels=qrels,
                eval_queries=eval_queries,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                args=args_with_prefix(args, prefix),
            )
        sources[
            f'm507_{variant}_hand_count'
        ] = evaluate_adaptive_route(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active,
            doc_coord=structural.doc_coord,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            candidate_doc_coord=candidate_doc_coord,
            candidate_query_coord=query_support,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=hand_gate_args(args),
        )
        for mode in [
            'support_admit_hand_budget',
            'full_admit_hand_budget',
            'full_rerank_p768',
        ]:
            sources[
                f'm507_{variant}_{mode}'
            ] = evaluate_admitted_rankings(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_active=structural.doc_active,
                doc_sketch=structural.doc_sketch,
                query_coord=structural.query_coord,
                query_sketch=structural.query_sketch,
                doc_sparse=doc_sparse,
                query_sparse=query_sparse,
                heads_by_prefix=heads_by_prefix,
                qrels=qrels,
                eval_queries=eval_queries,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                support_gate=support_gate,
                full_gate=full_gate,
                mode=mode,
                args=args,
            )
        sources[
            f'm507_{variant}_support_distill_admit_hand_budget'
        ] = evaluate_admitted_rankings(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            doc_sparse=doc_sparse,
            query_sparse=query_sparse,
            heads_by_prefix=heads_by_prefix,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            support_gate=support_distill_gate,
            full_gate=full_gate,
            mode='support_admit_hand_budget',
            args=args,
        )
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'gates': gates,
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task_name,
        'task_root': str(task_root),
        'training': training,
    }


def summarize_payload(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = {}
    unit_rows = []
    for unit in units:
        for source, row in unit['sources'].items():
            by_source.setdefault(source, []).append(row)
            unit_rows.append({
                'candidate_recall_at_100': row.get('candidate_recall_at_100', 0.0),
                'fanout': row.get('fanout', {}),
                'main_score': metric(row, 'ndcg_at_10'),
                'metrics': row.get('metrics', {}),
                'mode': row.get('mode', ''),
                'overlap_vs_teacher_at_100': row.get(
                    'overlap_vs_teacher_at_100',
                    0.0,
                ),
                'source': source,
                'task': unit['task'],
            })
    source_macro = {}
    for source, rows in sorted(by_source.items()):
        source_macro[source] = {
            'candidate_recall_at_100': average([
                float(row.get('candidate_recall_at_100', 0.0)) for row in rows
            ]),
            'generated_ratio': average([
                float(row.get('fanout', {}).get('mean_generated_ratio', 0.0))
                for row in rows
            ]),
            'main_score': average([metric(row, 'ndcg_at_10') for row in rows]),
            'overlap_vs_teacher_at_100': average([
                float(row.get('overlap_vs_teacher_at_100', 0.0)) for row in rows
            ]),
            'tasks': len(rows),
            'touched_ratio': average([
                float(row.get('fanout', {}).get('mean_touched_ratio', 0.0))
                for row in rows
            ]),
        }
    return {'source_macro': source_macro, 'unit_rows': unit_rows}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M507 Learned Admission Gate',
        '',
        'M507 trains qrels-free linear gates from posting-available features to',
        'fit dense-teacher score shape.  Qrels are used only for heldout',
        'reporting.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Prefixes: base `{payload['config']['base_prefix']}`, "
        f"mid `{payload['config']['mid_prefix']}`, "
        f"high `{payload['config']['high_prefix']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch | Gen |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    source_rows: dict[str, list[dict[str, Any]]] = {}
    for unit in payload['units']:
        for source, row in unit['sources'].items():
            source_rows.setdefault(source, []).append(row)
    for source, rows in sorted(
        source_rows.items(),
        key=lambda item: -average([metric(row, 'ndcg_at_10') for row in item[1]]),
    ):
        lines.append(
            f"| `{source}` | "
            f"{average([metric(row, 'ndcg_at_10') for row in rows]):.5f} | "
            f"{average([metric(row, 'recall_at_100') for row in rows]):.5f} | "
            f"{average([metric(row, 'mrr_at_20') for row in rows]):.5f} | "
            f"{average([metric(row, 'map_at_100') for row in rows]):.5f} | "
            f"{average([float(row.get('overlap_vs_teacher_at_100', 0.0)) for row in rows]):.5f} | "
            f"{average([float(row.get('candidate_recall_at_100', 0.0)) for row in rows]):.5f} | "
            f"{average([float(row.get('fanout', {}).get('mean_touched_ratio', 0.0)) for row in rows]):.5f} | "
            f"{average([float(row.get('fanout', {}).get('mean_generated_ratio', 0.0)) for row in rows]):.5f} |",
        )
    lines.extend(['', '## Learned Gate Rows', ''])
    lines.append(
        '| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Gen |',
    )
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
    for row in payload['summary']['unit_rows']:
        if 'admit' not in row['source'] and 'rerank' not in row['source']:
            continue
        fanout = row.get('fanout', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{row['main_score']:.5f} | "
            f"{row['overlap_vs_teacher_at_100']:.5f} | "
            f"{row['candidate_recall_at_100']:.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(fanout.get('mean_generated_ratio', 0.0)):.5f} |",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_roots = resolve_task_roots(args.tasks, shared_root=args.shared_root)
    units = [run_task(task, root, args=args) for task, root in task_roots]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'hand_high_threshold': args.hand_high_threshold,
            'hand_mid_threshold': args.hand_mid_threshold,
            'high_prefix': args.high_prefix,
            'mid_prefix': args.mid_prefix,
            'ridge_l2': args.ridge_l2,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
            'variants': parse_csv(args.variants),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summarize_payload(units),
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
