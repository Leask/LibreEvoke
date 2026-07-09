#!/usr/bin/env python3
"""M790 vector-delta target oracle.

M787-M789 stopped row-mixed generated deltas for boundary recovery.  M790 asks
the next question before training a new compiler: if we directly construct a
query-side vector delta from relevant documents and top100 false positives,
can any dense-constrained clean target cross Recall@100 boundaries?

This is an oracle/feasibility audit, not a deployable model.  Qrels are used to
construct and choose per-query targets.  A positive result means there is a
model-level output target worth distilling; a negative result means more
selector/policy training is unlikely to fix the first-stage boundary problem.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m654_coordinate_feasibility import query_metrics  # noqa: E402
from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    load_tasks,
    top_indices,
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=7901)
    parser.add_argument('--split', default='test')
    parser.add_argument('--scales', default='0.002,0.005,0.01,0.02,0.04,0.08')
    parser.add_argument(
        '--modes',
        default='support_masked,full_vector',
        help='Comma-separated delta modes.',
    )
    parser.add_argument('--hard-negative-count', type=int, default=32)
    parser.add_argument('--renormalize', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--title', default='M790 Vector Delta Target Oracle')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_floats(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(',') if item.strip()]


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-12:
        return vector.astype(np.float32, copy=True)
    return (vector / norm).astype(np.float32, copy=False)


def metric_delta(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(candidate.get(metric, 0.0)) - float(baseline.get(metric, 0.0))
        for metric in METRICS
    }


def canonical_metrics(metrics: dict[str, float]) -> dict[str, float]:
    output = dict(metrics)
    if 'candidate_upper_bound' not in output:
        output['candidate_upper_bound'] = float(output.get('recall_at_1000', 0.0))
    return output


def utility(delta: dict[str, float]) -> float:
    return (
        delta['map_at_100']
        + delta['ndcg_at_10']
        + 0.2 * delta['mrr_at_20']
        + 0.5 * delta['candidate_upper_bound']
    )


def clean(delta: dict[str, float]) -> bool:
    return all(value >= -1.0e-12 for value in delta.values())


def positive_indices(
    *,
    doc_index: dict[str, int],
    qrels: dict[str, float],
) -> set[int]:
    return {
        int(doc_index[doc_id])
        for doc_id, value in qrels.items()
        if value > 0.0 and doc_id in doc_index
    }


def construct_delta(
    *,
    baseline_order: np.ndarray,
    doc_m549: np.ndarray,
    hard_negative_count: int,
    mode: str,
    positive_set: set[int],
    query: np.ndarray,
) -> np.ndarray | None:
    top100 = [int(index) for index in baseline_order[:100].tolist()]
    outside_positive = [
        index for index in sorted(positive_set)
        if index not in set(top100)
    ]
    if not outside_positive:
        return None
    hard_negatives = [
        index for index in top100
        if index not in positive_set
    ][:max(1, int(hard_negative_count))]
    if not hard_negatives:
        return None
    positive_center = doc_m549[outside_positive].mean(axis=0)
    negative_center = doc_m549[hard_negatives].mean(axis=0)
    delta = (positive_center - negative_center).astype(np.float32)
    if mode == 'support_masked':
        delta = delta * (query != 0.0)
    elif mode == 'full_vector':
        pass
    else:
        raise ValueError(f'unsupported mode: {mode}')
    if float(np.linalg.norm(delta)) <= 1.0e-12:
        return None
    return normalize(delta)


def evaluate_query(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    doc_m549: np.ndarray,
    mode: str,
    qrels: dict[str, float],
    query: np.ndarray,
    scales: Sequence[float],
) -> dict[str, Any] | None:
    baseline_scores = doc_m549 @ query
    baseline = query_metrics(
        dense_order=dense_order,
        doc_ids=doc_ids,
        qrels=qrels,
        scores=baseline_scores,
    )
    baseline = canonical_metrics(baseline)
    doc_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    positive_set = positive_indices(doc_index=doc_index, qrels=qrels)
    if not positive_set:
        return None
    baseline_order = top_indices(baseline_scores, top_k=args.eval_top_k)
    delta_vector = construct_delta(
        baseline_order=baseline_order,
        doc_m549=doc_m549,
        hard_negative_count=args.hard_negative_count,
        mode=mode,
        positive_set=positive_set,
        query=query,
    )
    if delta_vector is None:
        return None
    candidates = []
    for scale in scales:
        candidate_query = query.astype(np.float32, copy=True) + float(scale) * delta_vector
        if args.renormalize:
            candidate_query = normalize(candidate_query)
        scores = doc_m549 @ candidate_query
        metrics = query_metrics(
            dense_order=dense_order,
            doc_ids=doc_ids,
            qrels=qrels,
            scores=scores,
        )
        metrics = canonical_metrics(metrics)
        delta = metric_delta(baseline, metrics)
        candidates.append({
            'clean': clean(delta),
            'delta': delta,
            'metrics': metrics,
            'scale': float(scale),
            'utility': utility(delta),
        })
    clean_boundary = [
        row for row in candidates
        if row['clean'] and row['delta']['recall_at_100'] > 1.0e-12
    ]
    clean_utility = [
        row for row in candidates
        if row['clean'] and row['utility'] > 1.0e-12
    ]
    any_boundary = [
        row for row in candidates
        if row['delta']['recall_at_100'] > 1.0e-12
    ]
    if clean_boundary:
        best = max(clean_boundary, key=lambda row: row['utility'])
        selection = 'clean_boundary'
    elif clean_utility:
        best = max(clean_utility, key=lambda row: row['utility'])
        selection = 'clean_utility'
    elif any_boundary:
        best = max(any_boundary, key=lambda row: row['utility'])
        selection = 'unsafe_boundary'
    else:
        best = max(candidates, key=lambda row: row['utility'])
        selection = 'best_utility'
    return {
        'baseline': baseline,
        'best': best,
        'candidate_count': len(candidates),
        'selection': selection,
    }


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in METRICS
    }


def evaluate_mode(
    *,
    args: argparse.Namespace,
    mode: str,
    scales: Sequence[float],
) -> dict[str, Any]:
    tasks = load_tasks(args)
    query_rows = []
    task_summary = defaultdict(lambda: {
        'best_utility': 0,
        'clean_boundary': 0,
        'clean_utility': 0,
        'eligible': 0,
        'unsafe_boundary': 0,
    })
    for task in tasks:
        for query_index in task.splits.get(args.split, []):
            query_id = task.query_ids[int(query_index)]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[int(query_index)]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            result = evaluate_query(
                args=args,
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                doc_m549=task.doc_m549,
                mode=mode,
                qrels=qrels,
                query=task.query_m549[int(query_index)],
                scales=scales,
            )
            if result is None:
                continue
            best = result['best']
            row = {
                'baseline': result['baseline'],
                'best': best,
                'mode': mode,
                'query_id': query_id,
                'selection': result['selection'],
                'task': task.task,
            }
            query_rows.append(row)
            task_summary[task.task]['eligible'] += 1
            task_summary[task.task][result['selection']] += 1
    selected_metrics = [row['best']['metrics'] for row in query_rows]
    baseline_metrics = [row['baseline'] for row in query_rows]
    selected = mean_metrics(selected_metrics)
    baseline = mean_metrics(baseline_metrics)
    delta = metric_delta(baseline, selected)
    counts = {
        'clean_boundary': sum(
            1 for row in query_rows
            if row['selection'] == 'clean_boundary'
        ),
        'clean_utility': sum(
            1 for row in query_rows
            if row['selection'] == 'clean_utility'
        ),
        'eligible': len(query_rows),
        'unsafe_boundary': sum(
            1 for row in query_rows
            if row['selection'] == 'unsafe_boundary'
        ),
    }
    return {
        'baseline': baseline,
        'counts': counts,
        'delta': delta,
        'mode': mode,
        'selected': selected,
        'task_summary': dict(task_summary),
        'utility': utility(delta),
    }


def make_decision(results: list[dict[str, Any]]) -> str:
    clean_boundary = sum(
        int(row['counts']['clean_boundary'])
        for row in results
    )
    clean_utility = sum(
        int(row['counts']['clean_utility'])
        for row in results
    )
    if clean_boundary > 0:
        return (
            'M790 found clean vector-level boundary targets. Next step: train '
            'a constrained model-level posting compiler to distill these '
            'targets, with dense-overlap/support floors as gates.'
        )
    if clean_utility > 0:
        return (
            'M790 found clean vector-level ranking targets but no clean '
            'boundary targets. Treat this as ranking-side supervision only; '
            'do not claim first-stage boundary recovery.'
        )
    return (
        'M790 found no clean vector-level target. Stop this compiler target '
        'shape and revisit the teacher construction.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M790 directly constructs a query-vector delta target from qrels',
        'positives outside P1 top100 and hard top100 false positives. It',
        'tests whether a model-level compiler has a clean target before any',
        'training is attempted.',
        '',
        '## Summary',
        '',
        '| Mode | Eligible | Clean Boundary | Clean Utility | Unsafe Boundary | '
        'dMAP | dNDCG | dRecall | dMRR | dCUB | dO@100 | Utility |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for row in payload['results']:
        counts = row['counts']
        delta = row['delta']
        lines.append(
            '| {mode} | {eligible} | {cb} | {cu} | {ub} | {dmap} | '
            '{dndcg} | {drecall} | {dmrr} | {dcub} | {doverlap} | '
            '{utility} |'.format(
                mode=row['mode'],
                eligible=counts['eligible'],
                cb=counts['clean_boundary'],
                cu=counts['clean_utility'],
                ub=counts['unsafe_boundary'],
                dmap=fmt(delta['map_at_100']),
                dndcg=fmt(delta['ndcg_at_10']),
                drecall=fmt(delta['recall_at_100']),
                dmrr=fmt(delta['mrr_at_20']),
                dcub=fmt(delta['candidate_upper_bound']),
                doverlap=fmt(delta['dense_overlap_at_100']),
                utility=fmt(row['utility']),
            )
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines))


def run(args: argparse.Namespace) -> dict[str, Any]:
    scales = parse_floats(args.scales)
    results = [
        evaluate_mode(args=args, mode=mode, scales=scales)
        for mode in parse_csv(args.modes)
    ]
    payload = {
        'config': {
            'hard_negative_count': args.hard_negative_count,
            'renormalize': bool(args.renormalize),
            'scales': scales,
            'split': args.split,
        },
        'decision': make_decision(results),
        'results': results,
        'schema': 'm790_vector_delta_target_oracle_v1',
    }
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
