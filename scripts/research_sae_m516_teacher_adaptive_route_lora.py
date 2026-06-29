#!/usr/bin/env python3
"""M516 dense-teacher supervised adaptive route controller.

M515 found that simple fanout-count thresholds do not generalize on Broad4.
M516 keeps the baseline route model fixed, then trains a tiny qrels-free
controller on train-query dense-teacher candidate coverage:

    features: p64 touched ratio + query support entropy + max coordinate mass
    label signal: dense-teacher top100 candidate coverage for p64/p96/p128
    policy: choose p64/p96/p128 with a learned threshold rule

Qrels and BM25 are used only for heldout evaluation.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m511_lora_route_gate as m511
import research_sae_m512_route_fanout_lora as m512
import research_sae_m513_route_objective_grid as m513
import research_sae_m514_load_balanced_route_lora as m514
import research_sae_m506d_adaptive_fanout as m506d
from research_sae_m393_mteb_tail_bm25_eval import (
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    top_indices,
    topk_sparse,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m516-teacher-adaptive-route-lora')
DEFAULT_JSON_NAME = 'm516_teacher_adaptive_route_lora.json'
DEFAULT_REPORT_NAME = 'm516_teacher_adaptive_route_lora.md'


@dataclass(frozen=True)
class PolicySpec:
    feature_weights: tuple[float, float, float]
    high_threshold: float
    mid_threshold: float
    name: str
    target_recall: float
    touch_lambda: float
    train_candidate_recall: float
    train_objective: float
    train_prefix_histogram: dict[str, int]
    train_touched_ratio: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--policy-base-prefix', type=int, default=64)
    parser.add_argument('--policy-mid-prefix', type=int, default=96)
    parser.add_argument('--policy-high-prefix', type=int, default=128)
    parser.add_argument('--policy-top-k', type=int, default=3)
    parser.add_argument('--policy-train-queries', type=int, default=64)
    parser.add_argument('--policy-teacher-docs-per-query', type=int, default=100)
    parser.add_argument('--policy-target-recalls', default='0.88,0.90,0.92,0.94')
    parser.add_argument('--policy-touch-lambdas', default='0.02,0.04,0.06,0.08')
    local_args, remaining = parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *remaining]
        args = m512.parse_args()
    finally:
        sys.argv = old_argv

    args.output_root = (
        DEFAULT_OUTPUT_ROOT
        if args.output_root == m512.DEFAULT_OUTPUT_ROOT
        else args.output_root
    )
    args.json_name = (
        DEFAULT_JSON_NAME
        if args.json_name == m512.DEFAULT_JSON_NAME
        else args.json_name
    )
    args.report_name = (
        DEFAULT_REPORT_NAME
        if args.report_name == m512.DEFAULT_REPORT_NAME
        else args.report_name
    )
    args.policy_base_prefix = local_args.policy_base_prefix
    args.policy_high_prefix = local_args.policy_high_prefix
    args.policy_mid_prefix = local_args.policy_mid_prefix
    args.policy_teacher_docs_per_query = local_args.policy_teacher_docs_per_query
    args.policy_top_k = local_args.policy_top_k
    args.policy_train_queries = local_args.policy_train_queries
    args.policy_target_recalls = [
        float(item)
        for item in local_args.policy_target_recalls.split(',')
        if item.strip()
    ]
    args.policy_touch_lambdas = [
        float(item)
        for item in local_args.policy_touch_lambdas.split(',')
        if item.strip()
    ]
    return args


def log(message: str) -> None:
    print(f'[m516] {message}', flush=True)


def sample_policy_queries(
    train_queries: np.ndarray,
    *,
    args: argparse.Namespace,
    seed: int,
) -> np.ndarray:
    if args.policy_train_queries <= 0 or len(train_queries) <= args.policy_train_queries:
        return np.asarray(sorted(train_queries.tolist()), dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.asarray(
        sorted(rng.choice(train_queries, size=args.policy_train_queries, replace=False)),
        dtype=np.int64,
    )


def select_policy_route_docs(
    *,
    doc_ids: Sequence[str],
    eval_queries: np.ndarray,
    policy_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
    teacher_docs: np.ndarray,
    teacher_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> np.ndarray:
    selected: set[int] = set()
    doc_id_to_index = {str(doc_id): index for index, doc_id in enumerate(doc_ids)}
    for query_index in eval_queries.tolist():
        query_id = str(query_ids[int(query_index)])
        for doc_id in qrels.get(query_id, {}):
            if doc_id in doc_id_to_index:
                selected.add(int(doc_id_to_index[doc_id]))
    eval_per_query = max(0, int(args.route_teacher_docs_per_query))
    for query_index in eval_queries.tolist():
        scores = teacher_docs @ teacher_queries[int(query_index)]
        for index in top_indices(scores, top_k=min(eval_per_query, len(doc_ids))):
            selected.add(int(index))
    policy_per_query = max(0, int(args.policy_teacher_docs_per_query))
    for query_index in policy_queries.tolist():
        scores = teacher_docs @ teacher_queries[int(query_index)]
        for index in top_indices(scores, top_k=min(policy_per_query, len(doc_ids))):
            selected.add(int(index))

    rng = np.random.default_rng(seed)
    target = max(int(args.route_doc_limit), len(selected))
    if len(selected) < target:
        selected_array = np.asarray(sorted(selected), dtype=np.int64)
        remaining = np.setdiff1d(
            np.arange(len(doc_ids), dtype=np.int64),
            selected_array,
            assume_unique=False,
        )
        extra_count = min(target - len(selected), len(remaining))
        if extra_count > 0:
            extra = rng.choice(remaining, size=extra_count, replace=False)
            selected.update(int(index) for index in extra.tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def query_features(
    *,
    base_candidates: np.ndarray,
    doc_count: int,
    query_sparse: np.ndarray,
) -> tuple[float, float, float]:
    active = np.flatnonzero(query_sparse)
    if len(active) == 0:
        return 0.0, 0.0, 0.0
    values = np.abs(query_sparse[active]).astype(np.float64)
    total = float(np.sum(values))
    if total <= 1.0e-12:
        entropy = 0.0
        max_mass = 0.0
    else:
        probs = values / total
        entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1.0e-12))))
        entropy /= float(np.log(max(len(probs), 2)))
        max_mass = float(np.max(probs))
    base_ratio = len(base_candidates) / float(max(doc_count, 1))
    flatness = 1.0 - max_mass
    return base_ratio, entropy, flatness


def policy_score(
    features: tuple[float, float, float],
    weights: tuple[float, float, float],
) -> float:
    return float(sum(left * right for left, right in zip(features, weights, strict=True)))


def select_policy_prefix(
    features: tuple[float, float, float],
    *,
    policy: PolicySpec,
    prefixes: tuple[int, int, int],
) -> int:
    score = policy_score(features, policy.feature_weights)
    if score < policy.high_threshold:
        return prefixes[2]
    if score < policy.mid_threshold:
        return prefixes[1]
    return prefixes[0]


def prefix_histogram(prefixes: Sequence[int]) -> dict[str, int]:
    return {
        str(prefix): int(sum(1 for item in prefixes if int(item) == int(prefix)))
        for prefix in sorted(set(int(item) for item in prefixes))
    }


def train_policy_specs(
    *,
    args: argparse.Namespace,
    doc_count: int,
    heads_by_prefix: dict[int, Any],
    policy_queries: np.ndarray,
    query_sparse: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
) -> list[PolicySpec]:
    prefixes = (
        int(args.policy_base_prefix),
        int(args.policy_mid_prefix),
        int(args.policy_high_prefix),
    )
    feature_rows = []
    recall_rows = []
    fanout_rows = []
    for query_index in policy_queries.tolist():
        query_index = int(query_index)
        query = query_sparse[query_index]
        candidates_by_prefix = {
            prefix: heads_by_prefix[prefix].candidates(query)
            for prefix in prefixes
        }
        feature_rows.append(query_features(
            base_candidates=candidates_by_prefix[prefixes[0]],
            doc_count=doc_count,
            query_sparse=query,
        ))
        teacher_top = set(int(index) for index in teacher_rankings[query_index][:100])
        recall_rows.append([
            len(set(int(index) for index in candidates_by_prefix[prefix].tolist())
                & teacher_top) / 100.0
            for prefix in prefixes
        ])
        fanout_rows.append([
            len(candidates_by_prefix[prefix]) / float(max(doc_count, 1))
            for prefix in prefixes
        ])
    features = np.asarray(feature_rows, dtype=np.float32)
    recalls = np.asarray(recall_rows, dtype=np.float32)
    fanouts = np.asarray(fanout_rows, dtype=np.float32)
    weight_grid = [
        (1.0, 0.0, 0.0),
        (0.8, 0.2, 0.0),
        (0.7, 0.2, 0.1),
        (0.6, 0.3, 0.1),
        (0.6, 0.2, 0.2),
        (0.5, 0.3, 0.2),
    ]
    candidates: list[PolicySpec] = []
    for weights in weight_grid:
        scores = np.asarray([
            policy_score(tuple(row.tolist()), weights)
            for row in features
        ], dtype=np.float32)
        quantiles = sorted(set(
            float(np.quantile(scores, value))
            for value in np.linspace(0.15, 0.85, 8)
        ))
        for high_threshold in quantiles:
            for mid_threshold in quantiles:
                if high_threshold > mid_threshold:
                    continue
                selected = np.zeros((len(features),), dtype=np.int64)
                selected[scores < high_threshold] = 2
                selected[(scores >= high_threshold) & (scores < mid_threshold)] = 1
                selected_recalls = recalls[np.arange(len(features)), selected]
                selected_fanouts = fanouts[np.arange(len(features)), selected]
                selected_prefixes = [prefixes[int(index)] for index in selected.tolist()]
                for target in args.policy_target_recalls:
                    shortfall = np.maximum(0.0, target - selected_recalls)
                    for touch_lambda in args.policy_touch_lambdas:
                        objective = (
                            25.0 * float(np.mean(shortfall * shortfall))
                            + float(touch_lambda) * float(np.mean(selected_fanouts))
                        )
                        candidates.append(PolicySpec(
                            feature_weights=weights,
                            high_threshold=round(float(high_threshold), 6),
                            mid_threshold=round(float(mid_threshold), 6),
                            name=(
                                f'policy_r{target:.2f}_l{touch_lambda:.2f}_'
                                f'w{len(candidates)}'
                            ),
                            target_recall=float(target),
                            touch_lambda=float(touch_lambda),
                            train_candidate_recall=round(
                                float(np.mean(selected_recalls)),
                                5,
                            ),
                            train_objective=round(objective, 8),
                            train_prefix_histogram=prefix_histogram(selected_prefixes),
                            train_touched_ratio=round(
                                float(np.mean(selected_fanouts)),
                                5,
                            ),
                        ))
    candidates.sort(key=lambda item: (
        item.train_objective,
        item.train_touched_ratio,
        -item.train_candidate_recall,
    ))
    selected_specs: list[PolicySpec] = []
    seen: set[tuple[Any, ...]] = set()
    for policy in candidates:
        key = (
            policy.feature_weights,
            policy.high_threshold,
            policy.mid_threshold,
            tuple(sorted(policy.train_prefix_histogram.items())),
        )
        if key in seen:
            continue
        seen.add(key)
        selected_specs.append(copy.copy(policy))
        if len(selected_specs) >= int(args.policy_top_k):
            break
    return [
        PolicySpec(
            feature_weights=policy.feature_weights,
            high_threshold=policy.high_threshold,
            mid_threshold=policy.mid_threshold,
            name=f'policy_rank{rank}',
            target_recall=policy.target_recall,
            touch_lambda=policy.touch_lambda,
            train_candidate_recall=policy.train_candidate_recall,
            train_objective=policy.train_objective,
            train_prefix_histogram=policy.train_prefix_histogram,
            train_touched_ratio=policy.train_touched_ratio,
        )
        for rank, policy in enumerate(selected_specs)
    ]


def evaluate_policy_route(
    *,
    args: argparse.Namespace,
    doc_active: np.ndarray,
    doc_coord: np.ndarray,
    doc_ids: Sequence[str],
    doc_sketch: np.ndarray,
    eval_queries: np.ndarray,
    heads_by_prefix: dict[int, Any],
    materialized_rankings: dict[int, np.ndarray],
    policies: Sequence[PolicySpec],
    qrels: dict[str, dict[str, float]],
    query_coord: np.ndarray,
    query_ids: Sequence[str],
    query_sketch: np.ndarray,
    query_sparse: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
) -> dict[str, dict[str, Any]]:
    prefixes = (
        int(args.policy_base_prefix),
        int(args.policy_mid_prefix),
        int(args.policy_high_prefix),
    )
    outputs: dict[str, dict[str, Any]] = {}
    for policy in policies:
        metric_rows = []
        fanouts = []
        candidate_recalls = []
        teacher_overlaps = []
        materialized_overlaps = []
        selected_prefixes = []
        doc_count = float(max(len(doc_ids), 1))
        for query_index in eval_queries.tolist():
            query_index = int(query_index)
            query_id = str(query_ids[query_index])
            if query_id not in qrels:
                continue
            base_candidates = heads_by_prefix[prefixes[0]].candidates(
                query_sparse[query_index],
            )
            features = query_features(
                base_candidates=base_candidates,
                doc_count=len(doc_ids),
                query_sparse=query_sparse[query_index],
            )
            prefix = select_policy_prefix(
                features,
                policy=policy,
                prefixes=prefixes,
            )
            selected_prefixes.append(prefix)
            candidates = heads_by_prefix[prefix].candidates(query_sparse[query_index])
            fanouts.append(len(candidates) / doc_count)
            if len(candidates) == 0:
                metric_rows.append(m506d.score_ranking(
                    ranking=[],
                    qrels=qrels[query_id],
                    k_values=m506d.K_VALUES,
                ))
                candidate_recalls.append(0.0)
                teacher_overlaps.append(0.0)
                materialized_overlaps.append(0.0)
                continue
            scores = m506d.route_scores(
                doc_active=doc_active,
                doc_sketch=doc_sketch,
                query_coord=query_coord,
                query_sketch=query_sketch,
                query_index=query_index,
                doc_indices=candidates,
            )
            ranking_rows = m506d.ranking_to_score_rows(
                doc_ids=doc_ids,
                indices=candidates,
                scores=scores,
                top_k=args.top_k,
            )
            metric_rows.append(m506d.score_ranking(
                ranking=ranking_rows,
                qrels=qrels[query_id],
                k_values=m506d.K_VALUES,
            ))
            order = np.argsort(-scores, kind='mergesort')[:args.top_k]
            ranked_indices = candidates[order]
            teacher_top = teacher_rankings[query_index][:100]
            materialized_top = materialized_rankings[query_index][:100]
            candidate_set = set(int(index) for index in candidates.tolist())
            candidate_recalls.append(
                len(candidate_set & set(int(i) for i in teacher_top.tolist())) / 100.0,
            )
            teacher_overlaps.append(m506d.overlap_at(ranked_indices, teacher_top, 100))
            materialized_overlaps.append(
                m506d.overlap_at(ranked_indices, materialized_top, 100),
            )
        outputs[f'm516_lora_{policy.name}'] = {
            'candidate_recall_at_100': m506d.average(candidate_recalls),
            'fanout': {
                'mean_touched_docs': round(float(np.mean(fanouts)) * len(doc_ids), 2)
                if fanouts else 0.0,
                'mean_touched_ratio': m506d.average(fanouts),
            },
            'metrics': m506d.average_metric_rows(metric_rows),
            'overlap_vs_materialized_at_100': m506d.average(materialized_overlaps),
            'overlap_vs_teacher_at_100': m506d.average(teacher_overlaps),
            'policy': policy.__dict__,
            'prefix_histogram': prefix_histogram(selected_prefixes),
            'queries': len(metric_rows),
            'selected_prefix_mean': m506d.average([
                float(item) for item in selected_prefixes
            ]),
        }
    return outputs


def evaluate_teacher_adaptive_task(
    task_name: str,
    task_root: Path,
    *,
    args: argparse.Namespace,
    model: m509.PplxDirectPostingEncoder,
    target: m509.DirectTaskTargets,
    task_index: int,
    tokenizer: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = m511.m506.safe_normalize(documents.matrix)
    materialized_queries = m511.m506.safe_normalize(queries.matrix)
    teacher_docs = m511.m506.teacher_surface(args.teacher_surface, materialized_docs)
    teacher_queries = m511.m506.teacher_surface(
        args.teacher_surface,
        materialized_queries,
    )
    train_queries, eval_queries = m511.m506.split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task_name),
    )
    if args.max_eval_queries > 0 and len(eval_queries) > args.max_eval_queries:
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name) + 91)
        eval_queries = np.asarray(
            sorted(rng.choice(eval_queries, size=args.max_eval_queries, replace=False)),
            dtype=np.int64,
        )
    policy_queries = sample_policy_queries(
        train_queries,
        args=args,
        seed=args.seed + sum(ord(ch) for ch in task_name) + 516,
    )
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    doc_indices = select_policy_route_docs(
        doc_ids=documents.ids,
        eval_queries=eval_queries,
        policy_queries=policy_queries,
        qrels=qrels,
        query_ids=queries.ids,
        teacher_docs=teacher_docs,
        teacher_queries=teacher_queries,
        args=args,
        seed=args.seed + task_index + 516,
    )
    log(
        f'{task_name}: route docs={len(doc_indices)}/{len(documents.ids)} '
        f'policy_queries={len(policy_queries)} eval_queries={len(eval_queries)}',
    )
    route_args = m511.args_with_prefix(args, args.base_prefix)
    structural = m511.m506.build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=route_args,
    )
    pred_doc_dense, pred_doc_support, pred_query_dense, pred_query_support = (
        m511.project_route_support(
            model=model,
            tokenizer=tokenizer,
            doc_indices=doc_indices,
            documents=documents,
            queries=queries,
            args=args,
        )
    )
    subset_doc_ids = [documents.ids[int(index)] for index in doc_indices.tolist()]
    subset_materialized_docs = materialized_docs[doc_indices]
    subset_teacher_docs = teacher_docs[doc_indices]
    materialized_rankings = m511.m506.dense_rankings(
        doc_matrix=subset_materialized_docs,
        query_matrix=materialized_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    teacher_rankings = m511.m506.dense_rankings(
        doc_matrix=subset_teacher_docs,
        query_matrix=teacher_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    train_teacher_rankings = m511.m506.dense_rankings(
        doc_matrix=subset_teacher_docs,
        query_matrix=teacher_queries,
        query_indices=policy_queries,
        top_k=args.top_k,
    )
    doc_sparse = topk_sparse(
        pred_doc_support,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        pred_query_support,
        active_dims=args.active_dims,
        normalize=True,
    )
    prefixes = [
        int(args.policy_base_prefix),
        int(args.policy_mid_prefix),
        int(args.policy_high_prefix),
    ]
    heads_by_prefix = {
        prefix: build_coordinate_heads(doc_sparse, prefix=prefix)
        for prefix in sorted(set(prefixes))
    }
    policies = train_policy_specs(
        args=args,
        doc_count=len(subset_doc_ids),
        heads_by_prefix=heads_by_prefix,
        policy_queries=policy_queries,
        query_sparse=query_sparse,
        teacher_rankings=train_teacher_rankings,
    )
    sources: dict[str, Any] = {
        'route_subset_materialized_dense': m511.m506.evaluate_dense_source(
            doc_ids=subset_doc_ids,
            query_ids=queries.ids,
            doc_matrix=subset_materialized_docs,
            query_matrix=materialized_queries,
            eval_queries=eval_queries,
            qrels=qrels,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            top_k=args.top_k,
        ),
        f'route_subset_teacher_{args.teacher_surface}_dense': (
            m511.m506.evaluate_dense_source(
                doc_ids=subset_doc_ids,
                query_ids=queries.ids,
                doc_matrix=subset_teacher_docs,
                query_matrix=teacher_queries,
                eval_queries=eval_queries,
                qrels=qrels,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                top_k=args.top_k,
            )
        ),
    }
    for prefix in [int(value) for value in m511.m506.parse_csv(args.route_prefixes)]:
        prefix_args = m511.args_with_prefix(args, prefix)
        sources[f'm516_lora_fixed_p{prefix}'] = (
            m511.m506.evaluate_posting_route(
                doc_ids=subset_doc_ids,
                query_ids=queries.ids,
                doc_active=structural.doc_active[doc_indices],
                doc_coord=structural.doc_coord[doc_indices],
                doc_sketch=structural.doc_sketch[doc_indices],
                query_coord=structural.query_coord,
                query_sketch=structural.query_sketch,
                candidate_doc_coord=pred_doc_support,
                candidate_query_coord=pred_query_support,
                qrels=qrels,
                eval_queries=eval_queries,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                args=prefix_args,
            )
        )
    sources.update(evaluate_policy_route(
        args=args,
        doc_active=structural.doc_active[doc_indices],
        doc_coord=structural.doc_coord[doc_indices],
        doc_ids=subset_doc_ids,
        doc_sketch=structural.doc_sketch[doc_indices],
        eval_queries=eval_queries,
        heads_by_prefix=heads_by_prefix,
        materialized_rankings=materialized_rankings,
        policies=policies,
        qrels=qrels,
        query_coord=structural.query_coord,
        query_ids=queries.ids,
        query_sketch=structural.query_sketch,
        query_sparse=query_sparse,
        teacher_rankings=teacher_rankings,
    ))
    diagnostics = {
        'doc_dense_cosine': m509.row_cosine(
            pred_doc_dense,
            target.doc_dense[doc_indices],
        ),
        'doc_support_active_jaccard': m509.active_jaccard(
            pred_doc_support,
            target.doc_support[doc_indices],
            args.active_dims,
        ),
        'doc_support_cosine': m509.row_cosine(
            pred_doc_support,
            target.doc_support[doc_indices],
        ),
        'query_dense_cosine': m509.row_cosine(pred_query_dense, target.query_dense),
        'query_support_active_jaccard': m509.active_jaccard(
            pred_query_support,
            target.query_support,
            args.active_dims,
        ),
        'query_support_cosine': m509.row_cosine(
            pred_query_support,
            target.query_support,
        ),
    }
    return {
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'eval_queries': len(eval_queries),
        'policy_queries': len(policy_queries),
        'route_docs': int(len(doc_indices)),
        'route_docs_total': len(documents.ids),
        'sources': sources,
        'split': 'heldout_query_canary',
        'task': task_name,
        'target_training': target.training,
    }


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = m511.summarize_payload(units)
    source_details: dict[str, dict[str, Any]] = {}
    for unit in units:
        for source, row in unit['sources'].items():
            detail: dict[str, Any] = {}
            if 'prefix_histogram' in row:
                detail['prefix_histogram'] = row.get('prefix_histogram', {})
                detail['selected_prefix_mean'] = row.get('selected_prefix_mean', 0.0)
            if 'policy' in row:
                detail['policy'] = row.get('policy', {})
            if detail:
                source_details[source] = detail
    base['source_details'] = source_details
    return base


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M516 Teacher-Adaptive Route LoRA',
        '',
        'M516 trains a tiny qrels-free fanout controller from dense-teacher',
        'candidate coverage on train queries, then evaluates heldout qrels.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Fixed prefixes: `{payload['config']['route_prefixes']}`",
        f"- Policy prefixes: `{payload['config']['policy_prefixes']}`",
        f"- Policy train queries/task: `{payload['config']['policy_train_queries']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch | Prefix Hist |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    details = payload['summary']['source_details']
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (
            0 if item[0].startswith('m516_lora') else 1,
            -float(item[1].get('ndcg_at_10', 0.0)),
        ),
    ):
        if not source.startswith('m516_lora'):
            continue
        detail = details.get(source, {})
        lines.append(
            f"| `{source}` | "
            f"{float(row['ndcg_at_10']):.5f} | "
            f"{float(row['recall_at_100']):.5f} | "
            f"{float(row['mrr_at_20']):.5f} | "
            f"{float(row['map_at_100']):.5f} | "
            f"{float(row['candidate_recall_at_100']):.5f} | "
            f"{float(row['touched_ratio']):.5f} | "
            f"`{detail.get('prefix_histogram', {})}` |",
        )
    lines.extend([
        '',
        '## Learned Policies',
        '',
    ])
    for source, detail in sorted(details.items()):
        if not source.startswith('m516_lora_policy'):
            continue
        lines.append(f"- `{source}`: `{detail.get('policy', {})}`")
    lines.extend([
        '',
        '## Route Training',
        '',
        f"`{payload['route_training']}`",
        '',
        '## Base Training',
        '',
        f"`{payload['base_training']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m509.m508.resolve_task_roots(args.tasks, shared_root=args.shared_root)
    targets = [
        m509.build_direct_targets(task, root, index, args=args)
        for index, (task, root) in enumerate(task_roots)
    ]
    rows = m509.build_training_rows(targets, args=args)
    if not rows:
        raise ValueError('no training rows collected')
    dense_dims = int(targets[0].doc_dense.shape[1])
    log(f'train base LoRA rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, base_training = m510.train_model(
        rows,
        args=args,
        dense_dims=dense_dims,
    )
    base_state = m513.trainable_state(model)
    baseline_args = m514.args_for_preset(args, m514.PRESETS['baseline'])
    m513.restore_trainable_state(model, base_state)
    groups = m512.collect_route_groups(targets, args=baseline_args)
    route_training = m514.train_load_balanced_route_phase(
        args=baseline_args,
        groups=groups,
        model=model,
        targets=targets,
        tokenizer=tokenizer,
    )
    units = [
        evaluate_teacher_adaptive_task(
            task,
            root,
            args=baseline_args,
            model=model,
            target=targets[index],
            task_index=index,
            tokenizer=tokenizer,
        )
        for index, (task, root) in enumerate(task_roots)
    ]
    payload = {
        'base_training': base_training,
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'model_name': args.model_name,
            'policy_prefixes': [
                args.policy_base_prefix,
                args.policy_mid_prefix,
                args.policy_high_prefix,
            ],
            'policy_target_recalls': args.policy_target_recalls,
            'policy_teacher_docs_per_query': args.policy_teacher_docs_per_query,
            'policy_top_k': args.policy_top_k,
            'policy_touch_lambdas': args.policy_touch_lambdas,
            'policy_train_queries': args.policy_train_queries,
            'route_doc_limit': args.route_doc_limit,
            'route_prefixes': m511.m506.parse_csv(args.route_prefixes),
            'route_teacher_docs_per_query': args.route_teacher_docs_per_query,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'route_training': route_training,
        'summary': summarize(units),
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
