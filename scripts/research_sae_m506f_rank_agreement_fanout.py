#!/usr/bin/env python3
"""M506f qrels-free dense-rank-agreement fanout gate.

M506e showed that calibrating on dense Top100 coverage alone over-expands
fanout without reliably improving NDCG.  M506f keeps qrels out of gate fitting
and instead fits thresholds on train-query agreement between the route ranking
and the dense-teacher ranking.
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


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m506f-rank-agreement-fanout')
DEFAULT_TASKS = 'ArguAna,FiQA2018,SCIDOCS,TRECCOVID'


@dataclass(frozen=True)
class RankAgreementGate:
    high_threshold: float
    mid_threshold: float
    target_agreement: float
    train_agreement: float
    train_touch: float
    train_prefix_histogram: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M506f dense-rank-agreement fanout gate.',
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
    parser.add_argument('--agreement-gap', type=float, default=0.03)
    parser.add_argument('--agreement-k', type=int, default=100)
    parser.add_argument('--max-gate-queries', type=int, default=256)
    parser.add_argument('--max-calibrated-touch', type=float, default=0.65)
    parser.add_argument('--touch-penalty', type=float, default=0.04)
    parser.add_argument('--shortfall-penalty', type=float, default=20.0)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--positive-k', type=int, default=100)
    parser.add_argument('--teacher-pool-k', type=int, default=512)
    parser.add_argument('--structural-negative-k', type=int, default=256)
    parser.add_argument('--random-negatives', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=256)
    parser.add_argument('--max-eval-queries', type=int, default=128)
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
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=5062)
    parser.add_argument('--json-name', default='m506f_rank_agreement_fanout.json')
    parser.add_argument('--report-name', default='m506f_rank_agreement_fanout.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m506f] {message}', flush=True)


def gate_query_subset(
    query_indices: np.ndarray,
    *,
    task_name: str,
    args: argparse.Namespace,
) -> np.ndarray:
    if args.max_gate_queries <= 0 or len(query_indices) <= args.max_gate_queries:
        return query_indices
    rng = np.random.default_rng(
        args.seed + sum(ord(ch) for ch in task_name) + 506,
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


def select_prefix(
    base_ratio: float,
    *,
    gate: RankAgreementGate,
    args: argparse.Namespace,
) -> int:
    if base_ratio < gate.high_threshold:
        return int(args.high_prefix)
    if base_ratio < gate.mid_threshold:
        return int(args.mid_prefix)
    return int(args.base_prefix)


def ranked_prefix_agreement(
    *,
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    query_index: int,
    candidates: np.ndarray,
    teacher_top: np.ndarray,
    args: argparse.Namespace,
) -> float:
    if len(candidates) == 0:
        return 0.0
    scores = route_scores(
        doc_active=doc_active,
        doc_sketch=doc_sketch,
        query_coord=query_coord,
        query_sketch=query_sketch,
        query_index=query_index,
        doc_indices=candidates,
    )
    order = np.argsort(-scores, kind='mergesort')[:args.agreement_k]
    ranked_indices = candidates[order]
    return overlap_at(ranked_indices, teacher_top, int(args.agreement_k))


def rank_agreement_stats(
    *,
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    doc_sparse: np.ndarray,
    query_sparse: np.ndarray,
    query_indices: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    prefixes = [int(args.base_prefix), int(args.mid_prefix), int(args.high_prefix)]
    heads_by_prefix = {
        prefix: build_coordinate_heads(doc_sparse, prefix=prefix)
        for prefix in prefixes
    }
    doc_count = float(max(len(doc_sparse), 1))
    rows = []
    for query_index in query_indices.tolist():
        query_index = int(query_index)
        teacher_top = teacher_rankings[query_index][:args.agreement_k]
        ratios = {}
        agreements = {}
        candidate_recalls = {}
        teacher_set = set(int(index) for index in teacher_top.tolist())
        for prefix in prefixes:
            candidates = heads_by_prefix[prefix].candidates(
                query_sparse[query_index],
            )
            candidate_set = set(int(index) for index in candidates.tolist())
            ratios[prefix] = len(candidates) / doc_count
            candidate_recalls[prefix] = (
                len(candidate_set & teacher_set) / float(args.agreement_k)
            )
            agreements[prefix] = ranked_prefix_agreement(
                doc_active=doc_active,
                doc_sketch=doc_sketch,
                query_coord=query_coord,
                query_sketch=query_sketch,
                query_index=query_index,
                candidates=candidates,
                teacher_top=teacher_top,
                args=args,
            )
        rows.append({
            'agreements': agreements,
            'candidate_recalls': candidate_recalls,
            'query_index': query_index,
            'ratios': ratios,
        })
    return rows


def threshold_grid(base_ratios: Sequence[float]) -> list[float]:
    values = set(float(value) for value in np.linspace(0.01, 0.95, 48))
    ratios = np.asarray(list(base_ratios), dtype=np.float32)
    if len(ratios) > 0:
        for quantile in np.linspace(0.0, 1.0, 33):
            value = float(np.quantile(ratios, quantile))
            values.add(value)
            values.add(value + 1.0e-6)
    values.update({0.20, 0.30})
    return sorted(value for value in values if 0.0 < value < 1.0)


def calibrate_rank_gate(
    *,
    rows: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> RankAgreementGate:
    base_prefix = int(args.base_prefix)
    mid_prefix = int(args.mid_prefix)
    high_prefix = int(args.high_prefix)
    high_agreement = average([
        float(row['agreements'][high_prefix])
        for row in rows
    ])
    target_agreement = max(0.0, high_agreement - float(args.agreement_gap))
    base_ratios = [float(row['ratios'][base_prefix]) for row in rows]
    candidates: list[
        tuple[float, float, float, float, dict[str, int], float, float]
    ] = []
    for high_threshold in threshold_grid(base_ratios):
        for mid_threshold in threshold_grid(base_ratios):
            if high_threshold > mid_threshold:
                continue
            selected_agreements = []
            selected_touches = []
            selected_prefixes = []
            for row in rows:
                base_ratio = float(row['ratios'][base_prefix])
                if base_ratio < high_threshold:
                    prefix = high_prefix
                elif base_ratio < mid_threshold:
                    prefix = mid_prefix
                else:
                    prefix = base_prefix
                selected_prefixes.append(prefix)
                selected_agreements.append(float(row['agreements'][prefix]))
                selected_touches.append(float(row['ratios'][prefix]))
            train_agreement = average(selected_agreements)
            train_touch = average(selected_touches)
            shortfall = max(0.0, target_agreement - train_agreement)
            score = (
                train_agreement
                - float(args.touch_penalty) * train_touch
                - float(args.shortfall_penalty) * shortfall * shortfall
            )
            histogram = {
                str(prefix): int(sum(1 for item in selected_prefixes if item == prefix))
                for prefix in sorted(set(selected_prefixes))
            }
            candidate = (
                score,
                train_agreement,
                -train_touch,
                -abs(mid_threshold - high_threshold),
                histogram,
                high_threshold,
                mid_threshold,
            )
            candidates.append(candidate)
    if not candidates:
        raise ValueError('failed to calibrate rank-agreement gate')
    min_touch = min(float(-candidate[2]) for candidate in candidates)
    touch_limit = max(float(args.max_calibrated_touch), min_touch + 1.0e-6)
    feasible = [
        candidate
        for candidate in candidates
        if float(-candidate[2]) <= touch_limit
    ]
    best = max(feasible or candidates, key=lambda candidate: candidate[:4])
    _score, train_agreement, neg_touch, _spread, histogram, high_th, mid_th = best
    return RankAgreementGate(
        high_threshold=round(float(high_th), 6),
        mid_threshold=round(float(mid_th), 6),
        target_agreement=target_agreement,
        train_agreement=train_agreement,
        train_touch=round(float(-neg_touch), 5),
        train_prefix_histogram=histogram,
    )


def evaluate_rank_gate_route(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_active: np.ndarray,
    doc_coord: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    candidate_doc_coord: np.ndarray,
    candidate_query_coord: np.ndarray,
    qrels: dict[str, dict[str, float]],
    eval_queries: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
    materialized_rankings: dict[int, np.ndarray],
    gate: RankAgreementGate,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_sparse = topk_sparse(
        candidate_doc_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        candidate_query_coord,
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
    metric_rows = []
    fanouts = []
    base_fanouts = []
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
        base_candidates = heads_by_prefix[int(args.base_prefix)].candidates(
            query_sparse[query_index],
        )
        base_ratio = len(base_candidates) / doc_count
        prefix = select_prefix(base_ratio, gate=gate, args=args)
        candidates = heads_by_prefix[prefix].candidates(query_sparse[query_index])
        selected_prefixes.append(prefix)
        base_fanouts.append(base_ratio)
        fanouts.append(len(candidates) / doc_count)
        if len(candidates) == 0:
            metric_rows.append(score_ranking(
                ranking=[],
                qrels=qrels[query_id],
                k_values=K_VALUES,
            ))
            candidate_recalls.append(0.0)
            teacher_overlaps.append(0.0)
            materialized_overlaps.append(0.0)
            continue
        scores = route_scores(
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            query_coord=query_coord,
            query_sketch=query_sketch,
            query_index=query_index,
            doc_indices=candidates,
        )
        ranking_rows = ranking_to_score_rows(
            doc_ids=doc_ids,
            indices=candidates,
            scores=scores,
            top_k=args.top_k,
        )
        metric_rows.append(score_ranking(
            ranking=ranking_rows,
            qrels=qrels[query_id],
            k_values=K_VALUES,
        ))
        order = np.argsort(-scores, kind='mergesort')[:args.top_k]
        ranked_indices = candidates[order]
        teacher_top = teacher_rankings[query_index][:100]
        materialized_top = materialized_rankings[query_index][:100]
        candidate_set = set(int(index) for index in candidates.tolist())
        candidate_recalls.append(
            len(candidate_set & set(int(i) for i in teacher_top.tolist())) / 100.0,
        )
        teacher_overlaps.append(overlap_at(ranked_indices, teacher_top, 100))
        materialized_overlaps.append(overlap_at(ranked_indices, materialized_top, 100))
    prefix_histogram = {
        str(prefix): int(sum(1 for item in selected_prefixes if item == prefix))
        for prefix in sorted(set(selected_prefixes))
    }
    return {
        'candidate_recall_at_100': average(candidate_recalls),
        'fanout': {
            'mean_base_touched_ratio': average(base_fanouts),
            'mean_touched_docs': round(float(np.mean(fanouts)) * len(doc_ids), 2)
            if fanouts else 0.0,
            'mean_touched_ratio': average(fanouts),
        },
        'metrics': average_metric_rows(metric_rows),
        'overlap_vs_materialized_at_100': average(materialized_overlaps),
        'overlap_vs_teacher_at_100': average(teacher_overlaps),
        'prefix_histogram': prefix_histogram,
        'queries': len(metric_rows),
        'rank_agreement_gate': {
            'high_threshold': gate.high_threshold,
            'mid_threshold': gate.mid_threshold,
            'target_agreement': gate.target_agreement,
            'train_agreement': gate.train_agreement,
            'train_prefix_histogram': gate.train_prefix_histogram,
            'train_touch': gate.train_touch,
        },
        'selected_prefix_mean': average([float(item) for item in selected_prefixes]),
    }


def hand_gate_args(args: argparse.Namespace) -> argparse.Namespace:
    scoped = copy.copy(args)
    scoped.high_threshold = float(args.hand_high_threshold)
    scoped.mid_threshold = float(args.hand_mid_threshold)
    return scoped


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
    gate_teacher_rankings = dense_rankings(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        query_indices=gate_queries,
        top_k=max(args.top_k, args.agreement_k),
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
        f'm506f_structural_fixed_p{args.base_prefix}': evaluate_posting_route(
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
        stats = rank_agreement_stats(
            doc_active=structural.doc_active,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            doc_sparse=doc_sparse,
            query_sparse=query_sparse,
            query_indices=gate_queries,
            teacher_rankings=gate_teacher_rankings,
            args=args,
        )
        gate = calibrate_rank_gate(rows=stats, args=args)
        gates[variant] = gate
        log(
            f'{task_name}: rank gate {variant} '
            f'high<{gate.high_threshold:.4f} mid<{gate.mid_threshold:.4f} '
            f'train_agree={gate.train_agreement:.5f} '
            f'train_touch={gate.train_touch:.5f}',
        )
        for prefix in [args.base_prefix, args.mid_prefix, args.high_prefix]:
            sources[
                f'm506f_{variant}_fixed_p{prefix}'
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
            f'm506f_{variant}_hand_count'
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
        sources[
            f'm506f_{variant}_rank_agreement_count'
        ] = evaluate_rank_gate_route(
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
            gate=gate,
            args=args,
        )
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'gates': {
            variant: {
                'high_threshold': gate.high_threshold,
                'mid_threshold': gate.mid_threshold,
                'target_agreement': gate.target_agreement,
                'train_agreement': gate.train_agreement,
                'train_prefix_histogram': gate.train_prefix_histogram,
                'train_touch': gate.train_touch,
            }
            for variant, gate in gates.items()
        },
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
                'overlap_vs_teacher_at_100': row.get(
                    'overlap_vs_teacher_at_100',
                    0.0,
                ),
                'prefix_histogram': row.get('prefix_histogram', {}),
                'rank_agreement_gate': row.get('rank_agreement_gate', {}),
                'selected_prefix_mean': row.get('selected_prefix_mean', 0.0),
                'source': source,
                'task': unit['task'],
            })
    source_macro = {}
    for source, rows in sorted(by_source.items()):
        source_macro[source] = {
            'candidate_recall_at_100': average([
                float(row.get('candidate_recall_at_100', 0.0)) for row in rows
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
        '# M506f Rank Agreement Fanout',
        '',
        'M506f calibrates count thresholds from train-query agreement between',
        'the route ranking and dense-teacher TopK. Qrels are used only for',
        'heldout reporting.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Prefixes: base `{payload['config']['base_prefix']}`, "
        f"mid `{payload['config']['mid_prefix']}`, "
        f"high `{payload['config']['high_prefix']}`",
        f"- Agreement K: `{payload['config']['agreement_k']}`",
        f"- Agreement gap: `{payload['config']['agreement_gap']}`",
        f"- Max calibrated touch: `{payload['config']['max_calibrated_touch']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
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
            f"{average([float(row.get('fanout', {}).get('mean_touched_ratio', 0.0)) for row in rows]):.5f} |",
        )
    lines.extend(['', '## Per Task Rank Gate Rows', ''])
    lines.append(
        '| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Prefix Hist | Gate |',
    )
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | --- | --- |')
    for row in payload['summary']['unit_rows']:
        if not row['source'].endswith('_rank_agreement_count'):
            continue
        gate = row.get('rank_agreement_gate', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{row['main_score']:.5f} | "
            f"{row['overlap_vs_teacher_at_100']:.5f} | "
            f"{row['candidate_recall_at_100']:.5f} | "
            f"{float(row.get('fanout', {}).get('mean_touched_ratio', 0.0)):.5f} | "
            f"`{row.get('prefix_histogram', {})}` | "
            f"`high<{gate.get('high_threshold')} mid<{gate.get('mid_threshold')}` |",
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
            'agreement_gap': args.agreement_gap,
            'agreement_k': args.agreement_k,
            'base_prefix': args.base_prefix,
            'hand_high_threshold': args.hand_high_threshold,
            'hand_mid_threshold': args.hand_mid_threshold,
            'high_prefix': args.high_prefix,
            'max_calibrated_touch': args.max_calibrated_touch,
            'max_gate_queries': args.max_gate_queries,
            'mid_prefix': args.mid_prefix,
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
