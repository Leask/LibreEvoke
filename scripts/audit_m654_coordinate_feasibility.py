#!/usr/bin/env python3
"""M654 coordinate feasibility audit.

M654 audits whether query-side generated postings contain coordinates that can
raise boundary positives without damaging protected dense/P1 top100 support.
It does not train a model.  It first scores coordinate-level feasibility, then
simulates small single-coordinate query deltas on the best candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m638_boundary_positive_query_compiler as m638  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
    score_ranking,
    write_json,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    K_VALUES,
    QueryCase,
    dense_overlap,
    load_tasks,
    make_ranking,
    source_metrics,
    top_indices,
)
from probe_m653_support_safe_query_update import (  # noqa: E402
    _accept_update,
    _boundary_and_protected,
    _query_ranking_metrics,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m654-coordinate-feasibility-v1')
DEFAULT_RUN_NAME = 'm654_coordinate_feasibility_seed6541'
DEFAULT_TASKS = 'FiQA2018,ArguAna'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M654 coordinate feasibility.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--coordinate-rows', type=Path)
    parser.add_argument('--scale-rows', type=Path)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=256)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=96)
    parser.add_argument('--max-test-queries-per-task', type=int, default=128)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--replaceable-tail-width', type=int, default=32)
    parser.add_argument('--outside-risk-width', type=int, default=128)
    parser.add_argument('--max-probe-dims', type=int, default=24)
    parser.add_argument('--probe-scales', default='0.01,0.02,0.05,0.10,0.20')
    parser.add_argument('--min-unit-gain', type=float, default=1.0e-5)
    parser.add_argument('--max-protected-drop', type=float, default=1.0e-8)
    parser.add_argument('--max-intruder-risk', type=float, default=1.0e-4)
    parser.add_argument('--protected-drop-weight', type=float, default=2.0)
    parser.add_argument('--intruder-risk-weight', type=float, default=1.0)
    parser.add_argument('--accept-overlap-drop', type=float, default=0.0)
    parser.add_argument('--accept-map-drop', type=float, default=0.0)
    parser.add_argument('--accept-ndcg-drop', type=float, default=0.0)
    parser.add_argument('--accept-mrr-drop', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=6541)
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m654] {message}', flush=True)


def parse_scales(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.split(',') if item.strip()]
    if not values:
        raise ValueError('probe-scales must not be empty')
    return values


def _positive_indices(
    *,
    doc_index: dict[str, int],
    qrels: dict[str, float],
) -> set[int]:
    return {
        doc_index[doc_id]
        for doc_id, value in qrels.items()
        if value > 0.0 and doc_id in doc_index
    }


def replaceable_indices(
    *,
    baseline_order: np.ndarray,
    positive_set: set[int],
    tail_width: int,
    top_k: int,
) -> list[int]:
    edge = baseline_order[max(0, top_k - tail_width):top_k].tolist()
    replaceable = [int(index) for index in edge if int(index) not in positive_set]
    if replaceable:
        return replaceable
    return [
        int(index) for index in baseline_order[:top_k].tolist()
        if int(index) not in positive_set
    ]


def outside_risk_indices(
    *,
    baseline_order: np.ndarray,
    positive_set: set[int],
    protected: Sequence[int],
    risk_width: int,
    top_k: int,
) -> list[int]:
    protected_set = set(int(index) for index in protected)
    values = []
    for index in baseline_order[top_k:].tolist():
        index = int(index)
        if index in protected_set or index in positive_set:
            continue
        values.append(index)
        if len(values) >= risk_width:
            break
    return values


def coordinate_stats(
    *,
    args: argparse.Namespace,
    boundary_positives: Sequence[int],
    doc_matrix: np.ndarray,
    outside_indices: Sequence[int],
    protected_indices: Sequence[int],
    replaceable: Sequence[int],
) -> list[dict[str, float]]:
    if not boundary_positives or not replaceable:
        return []
    positive = doc_matrix[np.asarray(boundary_positives, dtype=np.int64)]
    replace = doc_matrix[np.asarray(replaceable, dtype=np.int64)]
    protected = doc_matrix[np.asarray(protected_indices, dtype=np.int64)]
    outside = (
        doc_matrix[np.asarray(outside_indices, dtype=np.int64)]
        if outside_indices else np.zeros((0, doc_matrix.shape[1]), dtype=np.float32)
    )
    pos_mean = positive.mean(axis=0)
    replace_mean = replace.mean(axis=0)
    raw = pos_mean - replace_mean
    signs = np.where(raw >= 0.0, 1.0, -1.0).astype(np.float32)
    unit_gain = np.abs(raw)
    protected_signed = protected * signs[None, :]
    protected_drop = np.maximum(0.0, -protected_signed).mean(axis=0)
    if outside.shape[0] > 0:
        outside_signed = outside * signs[None, :]
        pos_signed = pos_mean * signs
        intruder_risk = np.maximum(
            0.0,
            outside_signed.max(axis=0) - pos_signed,
        )
    else:
        intruder_risk = np.zeros_like(unit_gain)
    score = (
        unit_gain
        - args.protected_drop_weight * protected_drop
        - args.intruder_risk_weight * intruder_risk
    )
    rows = []
    for dim in np.argsort(-score)[:max(1, args.max_probe_dims * 4)].tolist():
        dim = int(dim)
        safe = (
            float(unit_gain[dim]) > args.min_unit_gain
            and float(protected_drop[dim]) <= args.max_protected_drop
            and float(intruder_risk[dim]) <= args.max_intruder_risk
        )
        rows.append({
            'dim': dim,
            'direction': float(signs[dim]),
            'feasibility_score': float(score[dim]),
            'intruder_risk': float(intruder_risk[dim]),
            'protected_drop': float(protected_drop[dim]),
            'safe_coord': bool(safe),
            'unit_gain': float(unit_gain[dim]),
        })
    return rows


def query_metrics(
    *,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    qrels: dict[str, float],
    scores: np.ndarray,
) -> dict[str, float]:
    order = top_indices(scores, top_k=1000)
    return _query_ranking_metrics(
        dense_order=dense_order,
        doc_ids=doc_ids,
        order=order,
        qrels=qrels,
        scores=scores,
    )


def score_context_features(
    baseline_scores: np.ndarray,
    candidate_scores: np.ndarray,
) -> dict[str, float]:
    n_docs = int(baseline_scores.shape[0])
    base_sorted = np.sort(baseline_scores)[::-1]
    cand_sorted = np.sort(candidate_scores)[::-1]
    features: dict[str, float] = {
        'ctx_score_mean_delta': float(candidate_scores.mean() - baseline_scores.mean()),
        'ctx_score_std_delta': float(candidate_scores.std() - baseline_scores.std()),
    }
    for k in (10, 20, 50, 100, 128, 256):
        k_eff = min(k, n_docs)
        if k_eff <= 0:
            continue
        base_top = set(top_indices(baseline_scores, top_k=k_eff).tolist())
        cand_top = set(top_indices(candidate_scores, top_k=k_eff).tolist())
        base_mean = float(base_sorted[:k_eff].mean())
        cand_mean = float(cand_sorted[:k_eff].mean())
        threshold_index = k_eff - 1
        next_index = min(k_eff, n_docs - 1)
        base_margin = float(base_sorted[threshold_index] - base_sorted[next_index])
        cand_margin = float(cand_sorted[threshold_index] - cand_sorted[next_index])
        features.update({
            f'ctx_margin_at_{k}': cand_margin,
            f'ctx_margin_delta_at_{k}': cand_margin - base_margin,
            f'ctx_overlap_at_{k}': len(base_top & cand_top) / float(k_eff),
            f'ctx_threshold_delta_at_{k}': (
                float(cand_sorted[threshold_index])
                - float(base_sorted[threshold_index])
            ),
            f'ctx_top_mean_delta_at_{k}': cand_mean - base_mean,
        })
    return features


def simulate_coordinate_updates(
    *,
    args: argparse.Namespace,
    baseline_metrics: dict[str, float],
    baseline_scores: np.ndarray,
    coord_rows: Sequence[dict[str, float]],
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    doc_matrix: np.ndarray,
    qrels: dict[str, float],
    scales: Sequence[float],
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    best = {
        'accepted': False,
        'dim': None,
        'direction': 0.0,
        'failed_checks': [],
        'metrics': baseline_metrics,
        'scale': 0.0,
        'score': (-1.0, -1.0, -1.0),
    }
    candidate_scores = baseline_scores
    attempts = []
    for coord in coord_rows[:args.max_probe_dims]:
        dim = int(coord['dim'])
        direction = float(coord['direction'])
        column = doc_matrix[:, dim].astype(np.float32, copy=False)
        for scale in scales:
            scores = baseline_scores + float(scale) * direction * column
            metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=doc_ids,
                qrels=qrels,
                scores=scores,
            )
            accepted, failed = _accept_update(
                args=args,
                baseline_metrics=baseline_metrics,
                candidate_metrics=metrics,
            )
            score = (
                metrics['recall_at_100'] - baseline_metrics['recall_at_100'],
                metrics['map_at_100'] - baseline_metrics['map_at_100'],
                metrics['dense_overlap_at_100'],
            )
            context = score_context_features(baseline_scores, scores)
            attempts.append({
                'accepted': bool(accepted),
                'candidate_upper_bound': float(metrics['recall_at_1000']),
                'dense_overlap_at_100': float(metrics['dense_overlap_at_100']),
                'dim': dim,
                'direction': direction,
                'failed_checks': failed,
                'map_at_100': float(metrics['map_at_100']),
                'mrr_at_20': float(metrics['mrr_at_20']),
                'ndcg_at_10': float(metrics['ndcg_at_10']),
                'recall_at_100': float(metrics['recall_at_100']),
                'scale': float(scale),
                'score': [float(value) for value in score],
                **context,
            })
            if accepted and score > best['score']:
                best = {
                    'accepted': True,
                    'dim': dim,
                    'direction': direction,
                    'failed_checks': [],
                    'metrics': metrics,
                    'scale': float(scale),
                    'score': score,
                }
                candidate_scores = scores
            elif not best['accepted'] and score > best['score']:
                best = {
                    'accepted': False,
                    'dim': dim,
                    'direction': direction,
                    'failed_checks': failed,
                    'metrics': metrics,
                    'scale': float(scale),
                    'score': score,
                }
    return candidate_scores, best, attempts


def audit_cases(
    *,
    args: argparse.Namespace,
    cases: Sequence[QueryCase],
    split: str,
    tasks: Sequence[Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    Counter[int],
    list[dict[str, Any]],
]:
    grouped: dict[int, list[QueryCase]] = defaultdict(list)
    for case in cases:
        grouped[case.task_index].append(case)
    task_rows = []
    query_rows = []
    coordinate_rows = []
    scale_rows = []
    top_dims: Counter[int] = Counter()
    counters = {
        'accepted': 0,
        'attempted': 0,
        'boundary_positive_queries': 0,
        'queries_with_positive_gain': 0,
        'queries_with_safe_coord': 0,
        'queries_without_boundary_positive': 0,
    }
    scales = parse_scales(args.probe_scales)
    for task_index, task_cases in grouped.items():
        task = tasks[task_index]
        doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
        source_scores: dict[str, list[dict[str, float]]] = {
            'dense_root': [],
            'm549_frozen': [],
            'm654_coord_safe': [],
        }
        for case in task_cases:
            query_id = task.query_ids[case.query_index]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            positive_set = _positive_indices(doc_index=doc_index, qrels=qrels)
            dense_scores = task.doc_root @ task.query_root[case.query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            baseline_query = task.query_m549[case.query_index]
            baseline_scores = task.doc_m549 @ baseline_query
            baseline_order = top_indices(baseline_scores, top_k=args.eval_top_k)
            dense_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=dense_scores,
            )
            dense_metrics['dense_overlap_at_100'] = 1.0
            baseline_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=baseline_scores,
            )
            boundary, protected = _boundary_and_protected(
                baseline_order=baseline_order,
                dense_order=dense_order,
                doc_index=doc_index,
                eval_top_k=args.eval_top_k,
                qrels=qrels,
                top_k=args.boundary_top_k,
            )
            status = 'no_boundary_positive'
            best: dict[str, Any] = {
                'accepted': False,
                'dim': None,
                'failed_checks': [],
                'metrics': baseline_metrics,
                'scale': 0.0,
            }
            candidate_scores = baseline_scores
            safe_coord_count = 0
            positive_gain_count = 0
            if boundary:
                counters['boundary_positive_queries'] += 1
                counters['attempted'] += 1
                replaceable = replaceable_indices(
                    baseline_order=baseline_order,
                    positive_set=positive_set,
                    tail_width=args.replaceable_tail_width,
                    top_k=args.boundary_top_k,
                )
                outside = outside_risk_indices(
                    baseline_order=baseline_order,
                    positive_set=positive_set,
                    protected=protected,
                    risk_width=args.outside_risk_width,
                    top_k=args.boundary_top_k,
                )
                coord_rows = coordinate_stats(
                    args=args,
                    boundary_positives=boundary,
                    doc_matrix=task.doc_m549,
                    outside_indices=outside,
                    protected_indices=protected,
                    replaceable=replaceable,
                )
                positive_gain_count = sum(
                    row['unit_gain'] > args.min_unit_gain for row in coord_rows
                )
                safe_coord_count = sum(row['safe_coord'] for row in coord_rows)
                if positive_gain_count:
                    counters['queries_with_positive_gain'] += 1
                if safe_coord_count:
                    counters['queries_with_safe_coord'] += 1
                for row in coord_rows[:args.max_probe_dims]:
                    top_dims[int(row['dim'])] += 1
                candidate_scores, best, attempts = simulate_coordinate_updates(
                    args=args,
                    baseline_metrics=baseline_metrics,
                    baseline_scores=baseline_scores,
                    coord_rows=coord_rows,
                    dense_order=dense_order,
                    doc_ids=task.doc_ids,
                    doc_matrix=task.doc_m549,
                    qrels=qrels,
                    scales=scales,
                )
                if best['accepted']:
                    counters['accepted'] += 1
                    status = 'accepted'
                else:
                    candidate_scores = baseline_scores
                    status = 'no_safe_simulated_update'
                best_dim = best.get('dim')
                for rank, coord in enumerate(coord_rows, start=1):
                    dim = int(coord['dim'])
                    coordinate_rows.append({
                        'best_dim': best_dim,
                        'best_failed_checks': best.get('failed_checks', []),
                        'best_scale': best.get('scale', 0.0),
                        'boundary_positive_count': len(boundary),
                        'coord_rank': rank,
                        'dim': dim,
                        'direction': float(coord['direction']),
                        'feasibility_score': float(
                            coord['feasibility_score'],
                        ),
                        'intruder_risk': float(coord['intruder_risk']),
                        'is_best_dim': bool(best_dim is not None and dim == best_dim),
                        'positive_gain_coord_count': positive_gain_count,
                        'protected_drop': float(coord['protected_drop']),
                        'query_id': query_id,
                        'safe_coord': bool(coord['safe_coord']),
                        'safe_coord_count': safe_coord_count,
                        'selected_accepted': bool(
                            best.get('accepted') and dim == best_dim
                        ),
                        'split': split,
                        'task': task.task,
                        'unit_gain': float(coord['unit_gain']),
                        'update_status': status,
                    })
                best_dim = best.get('dim')
                best_scale = float(best.get('scale', 0.0))
                for attempt in attempts:
                    is_best = (
                        best.get('accepted')
                        and int(attempt['dim']) == best_dim
                        and abs(float(attempt['scale']) - best_scale) < 1.0e-12
                    )
                    coord = next(
                        item for item in coord_rows
                        if int(item['dim']) == int(attempt['dim'])
                    )
                    scale_rows.append({
                        'accepted': bool(attempt['accepted']),
                        'best_dim': best_dim,
                        'best_failed_checks': best.get('failed_checks', []),
                        'best_scale': best_scale,
                        'boundary_positive_count': len(boundary),
                        'candidate_upper_bound': attempt['candidate_upper_bound'],
                        'dense_overlap_at_100': attempt['dense_overlap_at_100'],
                        'dim': int(attempt['dim']),
                        'direction': float(attempt['direction']),
                        'failed_checks': attempt['failed_checks'],
                        'feasibility_score': float(coord['feasibility_score']),
                        'intruder_risk': float(coord['intruder_risk']),
                        'is_best_scale': bool(is_best),
                        'map_at_100': attempt['map_at_100'],
                        'mrr_at_20': attempt['mrr_at_20'],
                        'ndcg_at_10': attempt['ndcg_at_10'],
                        'positive_gain_coord_count': positive_gain_count,
                        'protected_drop': float(coord['protected_drop']),
                        'query_id': query_id,
                        'recall_at_100': attempt['recall_at_100'],
                        'safe_coord': bool(coord['safe_coord']),
                        'safe_coord_count': safe_coord_count,
                        'scale': float(attempt['scale']),
                        'selected_accepted_scale': bool(is_best),
                        'split': split,
                        'task': task.task,
                        'unit_gain': float(coord['unit_gain']),
                        'update_status': status,
                        **{
                            key: value for key, value in attempt.items()
                            if key.startswith('ctx_')
                        },
                    })
            else:
                counters['queries_without_boundary_positive'] += 1
            candidate_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=candidate_scores,
            )
            rows = {
                'dense_root': dense_metrics,
                'm549_frozen': baseline_metrics,
                'm654_coord_safe': candidate_metrics,
            }
            for source, metrics in rows.items():
                source_scores[source].append(metrics)
                query_rows.append({
                    'best_dim': best.get('dim') if source == 'm654_coord_safe' else None,
                    'best_failed_checks': best.get('failed_checks', [])
                    if source == 'm654_coord_safe' else [],
                    'best_scale': best.get('scale', 0.0)
                    if source == 'm654_coord_safe' else 0.0,
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                    'map_at_100': metrics['map_at_100'],
                    'mrr_at_20': metrics['mrr_at_20'],
                    'ndcg_at_10': metrics['ndcg_at_10'],
                    'positive_gain_coord_count': positive_gain_count,
                    'query_id': query_id,
                    'recall_at_100': metrics['recall_at_100'],
                    'safe_coord_count': safe_coord_count,
                    'source': source,
                    'split': split,
                    'task': task.task,
                    'update_status': status if source == 'm654_coord_safe' else '',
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
    return (
        {'macro': macro, 'per_task': task_rows, 'split': split},
        query_rows,
        coordinate_rows,
        counters,
        top_dims,
        scale_rows,
    )


def metric_table(macro: dict[str, dict[str, float]]) -> list[str]:
    rows = [
        '| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(macro.items()):
        rows.append(
            f"| `{source}` | {row.get('candidate_upper_bound', 0.0):.5f} | "
            f"{row.get('dense_overlap_at_100', 0.0):.5f} | "
            f"{row.get('ndcg_at_10', 0.0):.5f} | "
            f"{row.get('map_at_100', 0.0):.5f} | "
            f"{row.get('recall_at_100', 0.0):.5f} | "
            f"{row.get('mrr_at_20', 0.0):.5f} |"
        )
    return rows


def deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def decision(payload: dict[str, Any]) -> dict[str, Any]:
    all_delta = deltas(
        payload['splits']['test']['macro'].get('m549_frozen', {}),
        payload['splits']['test']['macro'].get('m654_coord_safe', {}),
    )
    boundary_delta = deltas(
        payload['boundary_splits']['test']['macro'].get('m549_frozen', {}),
        payload['boundary_splits']['test']['macro'].get('m654_coord_safe', {}),
    )
    counters = payload['counters']['test_boundary']
    checks = {
        'accepted_safe_update': counters.get('accepted', 0) > 0,
        'all_dense_overlap_safe': all_delta.get('dense_overlap_at_100', 0.0) >= -0.001,
        'all_map_non_negative': all_delta.get('map_at_100', 0.0) >= -1.0e-12,
        'all_ndcg_non_negative': all_delta.get('ndcg_at_10', 0.0) >= -1.0e-12,
        'boundary_recall_positive': boundary_delta.get('recall_at_100', 0.0) > 0.0,
        'safe_coordinate_exists': (
            counters.get('queries_with_safe_coord', 0) > 0
        ),
    }
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': {'all': all_delta, 'boundary': boundary_delta},
        'failed_checks': failed,
        'status': 'coordinate_feasible' if not failed else 'coordinate_not_feasible',
    }


def render_reports(
    *,
    output_md: Path,
    payload: dict[str, Any],
    report_root: Path,
) -> None:
    lines = [
        '# M654 / Coordinate Feasibility Audit',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '## Counters',
        '',
        '```json',
        json.dumps(payload['counters'], indent=2, sort_keys=True),
        '```',
        '',
        '## Test Boundary Macro',
        '',
        *metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *metric_table(payload['splits']['test']['macro']),
        '',
        '## Top Dims',
        '',
        '```json',
        json.dumps(payload['top_dims'], indent=2, sort_keys=True),
        '```',
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ]
    output_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    report = [
        '# M654 / Coordinate Feasibility Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'M654 audits whether individual posting coordinates can promote',
        'boundary positives without harming protected dense/P1 top100 support.',
        'It is a feasibility audit, not a trained compiler.',
        '',
        '## Counters',
        '',
        '```json',
        json.dumps(payload['counters'], indent=2, sort_keys=True),
        '```',
        '',
        '## Test Boundary Macro',
        '',
        *metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *metric_table(payload['splits']['test']['macro']),
        '',
        '## Top Candidate Dimensions',
        '',
        '```json',
        json.dumps(payload['top_dims'], indent=2, sort_keys=True),
        '```',
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
        '',
        '## Conclusion',
        '',
        conclusion(payload),
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m654-coordinate-feasibility-report.md').write_text(
        '\n'.join(report) + '\n',
        encoding='utf-8',
    )


def conclusion(payload: dict[str, Any]) -> str:
    counters = payload['counters']['test_boundary']
    if payload['decision']['status'] == 'coordinate_feasible':
        return (
            'M654 found safe coordinate-level movement.  The next step is a '
            'masked query compiler over the discovered coordinates.'
        )
    if counters.get('queries_with_safe_coord', 0) == 0:
        return (
            'M654 found no safe-positive coordinate set on boundary test '
            'queries.  This is a stop signal for the current query-side '
            'coordinate family.'
        )
    return (
        'M654 found some safe-looking coordinates, but single-coordinate '
        'ranking simulation still failed the aggregate gate.  The next step '
        'would need support-set composition, not scalar coordinate movement.'
    )


def main() -> int:
    started = time.perf_counter()
    args = parse_args()
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    if args.coordinate_rows is not None:
        args.coordinate_rows.parent.mkdir(parents=True, exist_ok=True)
        args.coordinate_rows.write_text('', encoding='utf-8')
    if args.scale_rows is not None:
        args.scale_rows.parent.mkdir(parents=True, exist_ok=True)
        args.scale_rows.write_text('', encoding='utf-8')
    tasks = load_tasks(args)
    all_cases, boundary_cases, audit = m638.build_boundary_cases(tasks, args=args)
    split_reports = {}
    boundary_reports = {}
    counters: dict[str, Any] = {}
    query_rows = []
    top_dims_total: Counter[int] = Counter()
    for split in ('dev', 'test'):
        (
            split_report,
            rows,
            coord_rows,
            split_counters,
            top_dims,
            scale_rows,
        ) = audit_cases(
            args=args,
            cases=all_cases[split],
            split=split,
            tasks=tasks,
        )
        (
            boundary_report,
            boundary_rows,
            boundary_coord_rows,
            boundary_counters,
            boundary_dims,
            boundary_scale_rows,
        ) = audit_cases(
            args=args,
            cases=boundary_cases[split],
            split=f'{split}_boundary',
            tasks=tasks,
        )
        split_reports[split] = split_report
        boundary_reports[split] = boundary_report
        counters[split] = split_counters
        counters[f'{split}_boundary'] = boundary_counters
        query_rows.extend(rows)
        query_rows.extend(boundary_rows)
        if args.coordinate_rows is not None:
            coord_path_rows = coord_rows + boundary_coord_rows
            with args.coordinate_rows.open('a', encoding='utf-8') as handle:
                for row in coord_path_rows:
                    handle.write(json.dumps(row, sort_keys=True) + '\n')
        if args.scale_rows is not None:
            scale_path_rows = scale_rows + boundary_scale_rows
            with args.scale_rows.open('a', encoding='utf-8') as handle:
                for row in scale_path_rows:
                    handle.write(json.dumps(row, sort_keys=True) + '\n')
        top_dims_total.update(top_dims)
        top_dims_total.update(boundary_dims)
    rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {'query_rows': str(rows_path)},
        'audit': audit,
        'baseline_source': 'm549_frozen',
        'case_counts': {
            'all': {key: len(value) for key, value in all_cases.items()},
            'boundary': {key: len(value) for key, value in boundary_cases.items()},
        },
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'counters': counters,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'schema': 'm654_coordinate_feasibility_v1',
        'splits': split_reports,
        'boundary_splits': boundary_reports,
        'tasks': [task.task for task in tasks],
        'top_dims': {
            str(dim): count for dim, count in top_dims_total.most_common(25)
        },
    }
    payload['decision'] = decision(payload)
    json_path = output_root / f'{args.run_name}.json'
    md_path = output_root / f'{args.run_name}.md'
    write_json(json_path, payload)
    render_reports(output_md=md_path, payload=payload, report_root=args.report_root)
    log(f'wrote {json_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
