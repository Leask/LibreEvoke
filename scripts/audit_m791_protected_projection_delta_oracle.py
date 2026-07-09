#!/usr/bin/env python3
"""M791 protected-projection vector-delta oracle.

M790 showed vector-level qrels deltas can move retrieval metrics, but they buy
that movement by spending dense/P1 overlap.  M791 tests a structural fix:
project the delta away from protected top-support document subspaces before
scaling it.  If this yields clean boundary targets, the next trainable
compiler should learn protected projected deltas rather than raw row mixes.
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
from audit_m790_vector_delta_target_oracle import (  # noqa: E402
    METRICS,
    canonical_metrics,
    clean,
    construct_delta,
    metric_delta,
    normalize,
    parse_csv,
    parse_floats,
    positive_indices,
    utility,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    load_tasks,
    top_indices,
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
    parser.add_argument('--seed', type=int, default=7911)
    parser.add_argument('--split', default='test')
    parser.add_argument('--scales', default='0.002,0.005,0.01,0.02,0.04,0.08')
    parser.add_argument('--modes', default='support_masked,full_vector')
    parser.add_argument('--hard-negative-count', type=int, default=32)
    parser.add_argument('--protected-counts', default='8,16,32,64')
    parser.add_argument(
        '--protected-source',
        choices=('p1', 'dense', 'union'),
        default='union',
    )
    parser.add_argument('--renormalize', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--title', default='M791 Protected Projection Delta Oracle')
    return parser.parse_args()


def parse_ints(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(',') if item.strip()]


def protected_indices(
    *,
    dense_order: np.ndarray,
    p1_order: np.ndarray,
    protected_count: int,
    source: str,
) -> list[int]:
    count = max(1, int(protected_count))
    if source == 'p1':
        return [int(index) for index in p1_order[:count].tolist()]
    if source == 'dense':
        return [int(index) for index in dense_order[:count].tolist()]
    if source == 'union':
        seen = []
        used = set()
        for index in list(p1_order[:count]) + list(dense_order[:count]):
            value = int(index)
            if value in used:
                continue
            used.add(value)
            seen.append(value)
        return seen
    raise ValueError(f'unsupported protected source: {source}')


def project_away(delta: np.ndarray, protected_vectors: np.ndarray) -> np.ndarray:
    if protected_vectors.size == 0:
        return delta
    matrix = protected_vectors.astype(np.float64, copy=False)
    norms = np.linalg.norm(matrix, axis=1)
    matrix = matrix[norms > 1.0e-12]
    if matrix.size == 0:
        return delta
    # QR on the transposed protected matrix gives an orthonormal basis for the
    # protected document span in coordinate space.
    basis, _ = np.linalg.qr(matrix.T, mode='reduced')
    projected = delta.astype(np.float64, copy=False)
    projected = projected - basis @ (basis.T @ projected)
    return projected.astype(np.float32)


def evaluate_query(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    doc_m549: np.ndarray,
    mode: str,
    protected_count: int,
    qrels: dict[str, float],
    query: np.ndarray,
    scales: Sequence[float],
) -> dict[str, Any] | None:
    baseline_scores = doc_m549 @ query
    baseline = canonical_metrics(query_metrics(
        dense_order=dense_order,
        doc_ids=doc_ids,
        qrels=qrels,
        scores=baseline_scores,
    ))
    doc_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    positive_set = positive_indices(doc_index=doc_index, qrels=qrels)
    if not positive_set:
        return None
    p1_order = top_indices(baseline_scores, top_k=args.eval_top_k)
    delta = construct_delta(
        baseline_order=p1_order,
        doc_m549=doc_m549,
        hard_negative_count=args.hard_negative_count,
        mode=mode,
        positive_set=positive_set,
        query=query,
    )
    if delta is None:
        return None
    protected = protected_indices(
        dense_order=dense_order,
        p1_order=p1_order,
        protected_count=protected_count,
        source=args.protected_source,
    )
    delta = project_away(delta, doc_m549[protected])
    if mode == 'support_masked':
        delta = delta * (query != 0.0)
    if float(np.linalg.norm(delta)) <= 1.0e-12:
        return None
    delta = normalize(delta)
    candidates = []
    for scale in scales:
        candidate_query = query.astype(np.float32, copy=True) + float(scale) * delta
        if args.renormalize:
            candidate_query = normalize(candidate_query)
        metrics = canonical_metrics(query_metrics(
            dense_order=dense_order,
            doc_ids=doc_ids,
            qrels=qrels,
            scores=doc_m549 @ candidate_query,
        ))
        delta_metrics = metric_delta(baseline, metrics)
        candidates.append({
            'clean': clean(delta_metrics),
            'delta': delta_metrics,
            'metrics': metrics,
            'protected_count': int(protected_count),
            'scale': float(scale),
            'utility': utility(delta_metrics),
        })
    clean_boundary = [
        row for row in candidates
        if row['clean'] and row['delta']['recall_at_100'] > 1.0e-12
    ]
    clean_utility = [
        row for row in candidates
        if row['clean'] and row['utility'] > 1.0e-12
    ]
    unsafe_boundary = [
        row for row in candidates
        if row['delta']['recall_at_100'] > 1.0e-12
    ]
    if clean_boundary:
        return {
            'baseline': baseline,
            'best': max(clean_boundary, key=lambda row: row['utility']),
            'selection': 'clean_boundary',
        }
    if clean_utility:
        return {
            'baseline': baseline,
            'best': max(clean_utility, key=lambda row: row['utility']),
            'selection': 'clean_utility',
        }
    if unsafe_boundary:
        return {
            'baseline': baseline,
            'best': max(unsafe_boundary, key=lambda row: row['utility']),
            'selection': 'unsafe_boundary',
        }
    return {
        'baseline': baseline,
        'best': max(candidates, key=lambda row: row['utility']),
        'selection': 'best_utility',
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
    protected_count: int,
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
                protected_count=protected_count,
                qrels=qrels,
                query=task.query_m549[int(query_index)],
                scales=scales,
            )
            if result is None:
                continue
            query_rows.append(result)
            task_summary[task.task]['eligible'] += 1
            task_summary[task.task][result['selection']] += 1
    selected = mean_metrics([row['best']['metrics'] for row in query_rows])
    baseline = mean_metrics([row['baseline'] for row in query_rows])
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
        'protected_count': int(protected_count),
        'selected': selected,
        'task_summary': dict(task_summary),
        'utility': utility(delta),
    }


def make_decision(results: list[dict[str, Any]]) -> str:
    clean_boundary = sum(row['counts']['clean_boundary'] for row in results)
    if clean_boundary > 0:
        return (
            'M791 found clean protected-projection boundary targets. Next '
            'step: train a protected projected query-output compiler.'
        )
    clean_utility = sum(row['counts']['clean_utility'] for row in results)
    if clean_utility > 0:
        return (
            'M791 still only finds clean ranking targets. Protected projection '
            'reduces damage but does not solve first-stage boundary recovery.'
        )
    return (
        'M791 found no clean protected-projection target. Stop this vector '
        'projection shape.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M791 projects vector-level qrels deltas away from protected P1/dense',
        'top-support document spans, then repeats the M790 clean-target audit.',
        '',
        '## Summary',
        '',
        '| Mode | Protected | Eligible | Clean Boundary | Clean Utility | '
        'Unsafe Boundary | dMAP | dNDCG | dRecall | dMRR | dCUB | dO@100 | '
        'Utility |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for row in payload['results']:
        counts = row['counts']
        delta = row['delta']
        lines.append(
            '| {mode} | {protected} | {eligible} | {cb} | {cu} | {ub} | '
            '{dmap} | {dndcg} | {drecall} | {dmrr} | {dcub} | '
            '{doverlap} | {utility} |'.format(
                mode=row['mode'],
                protected=row['protected_count'],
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
        evaluate_mode(
            args=args,
            mode=mode,
            protected_count=protected_count,
            scales=scales,
        )
        for mode in parse_csv(args.modes)
        for protected_count in parse_ints(args.protected_counts)
    ]
    payload = {
        'config': {
            'hard_negative_count': args.hard_negative_count,
            'protected_counts': parse_ints(args.protected_counts),
            'protected_source': args.protected_source,
            'renormalize': bool(args.renormalize),
            'scales': scales,
            'split': args.split,
        },
        'decision': make_decision(results),
        'results': results,
        'schema': 'm791_protected_projection_delta_oracle_v1',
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
