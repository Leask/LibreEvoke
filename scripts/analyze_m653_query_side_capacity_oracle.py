#!/usr/bin/env python3
"""Oracle-test query-side capacity under frozen P1 document postings.

This is a diagnostic first-stage probe.  It fits a per-query ridge vector on
the original P1 query support to mimic dense scores over dense/P1 topK
candidates.  It does not train a deployable model and does not use qrels for
the fit.  Qrels are only used for reporting retrieval metrics.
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    score_ranking,
    write_json,
)
from train_m653_dense_boundary_compiler import (  # noqa: E402
    DEFAULT_P1_ATOM_ROOT,
    DEFAULT_SHARED_ROOT,
    K_VALUES,
    dense_overlap,
    load_task,
    make_ranking,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/m653_query_side_capacity_oracle_v1')
DEFAULT_RUN_NAME = 'm653g_query_side_capacity_oracle_shared15'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Analyze fixed-support query-side capacity oracle.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--candidate-k', type=int, default=256)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--ridge-values', default='0.001,0.01,0.1,1.0,10.0')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m653g] {message}', flush=True)


def parse_float_list(value: str) -> list[float]:
    values = []
    for item in value.split(','):
        stripped = item.strip()
        if stripped:
            values.append(float(stripped))
    if not values:
        raise ValueError('empty float list')
    return values


def dataset_names(args: argparse.Namespace) -> list[str]:
    if args.datasets.strip():
        return [item.strip() for item in args.datasets.split(',') if item.strip()]
    return sorted(path.name for path in args.shared_root.iterdir() if path.is_dir())


def source_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in keys
    }


def union_top_indices(
    left: np.ndarray,
    right: np.ndarray,
    *,
    top_k: int,
) -> np.ndarray:
    values = list(dict.fromkeys(
        [int(item) for item in left[:top_k].tolist()]
        + [int(item) for item in right[:top_k].tolist()],
    ))
    return np.asarray(values, dtype=np.int64)


def fit_supported_query(
    *,
    candidate_docs: np.ndarray,
    dense_scores: np.ndarray,
    doc_p1: np.ndarray,
    query_p1: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, dict[str, float]]:
    support = np.flatnonzero(query_p1 != 0.0)
    if support.size == 0:
        return query_p1.copy(), {
            'support_size': 0.0,
            'query_delta_l2': 0.0,
            'query_p1_cosine': 1.0,
        }
    x0 = query_p1[support].astype(np.float64, copy=False)
    x = doc_p1[candidate_docs][:, support].astype(np.float64, copy=False)
    y = dense_scores[candidate_docs].astype(np.float64, copy=False)
    xtx = x.T @ x
    rhs = x.T @ y
    penalty = max(float(ridge), 0.0)
    if penalty > 0.0:
        xtx = xtx + penalty * np.eye(xtx.shape[0], dtype=np.float64)
        rhs = rhs + penalty * x0
    try:
        fitted = np.linalg.solve(xtx, rhs)
    except np.linalg.LinAlgError:
        fitted = np.linalg.lstsq(xtx, rhs, rcond=None)[0]
    query = np.zeros_like(query_p1, dtype=np.float32)
    query[support] = fitted.astype(np.float32)
    denom = max(
        float(np.linalg.norm(query) * np.linalg.norm(query_p1)),
        1.0e-12,
    )
    return query, {
        'support_size': float(support.size),
        'query_delta_l2': float(np.linalg.norm(query - query_p1)),
        'query_p1_cosine': float(np.dot(query, query_p1) / denom),
    }


def metric_row(
    *,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    qrels: dict[str, float],
    scores: np.ndarray,
) -> dict[str, float]:
    order = top_indices(scores, top_k=1000)
    metrics = score_ranking(
        ranking=make_ranking(doc_ids=doc_ids, order=order, scores=scores),
        qrels=qrels,
        k_values=K_VALUES,
    )
    metrics['dense_overlap_at_10'] = dense_overlap(order, dense_order, k=10)
    metrics['dense_overlap_at_50'] = dense_overlap(order, dense_order, k=50)
    metrics['dense_overlap_at_100'] = dense_overlap(order, dense_order, k=100)
    metrics['dense_overlap_at_256'] = dense_overlap(order, dense_order, k=256)
    metrics['candidate_upper_bound'] = metrics['recall_at_1000']
    return metrics


def evaluate_dataset(
    *,
    args: argparse.Namespace,
    dataset: str,
    ridge_values: Sequence[float],
) -> dict[str, Any]:
    task = load_task(args.shared_root, args.p1_atom_root, dataset)
    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    query_count = 0
    for query_id, qrels in sorted(task.qrels.items()):
        query_index = task.query_index.get(query_id)
        if query_index is None or not qrels:
            continue
        query_count += 1
        dense_scores = task.doc_root @ task.query_root[int(query_index)]
        dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
        p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
        p1_order = top_indices(p1_scores, top_k=args.eval_top_k)
        rows['p1_native'].append(metric_row(
            dense_order=dense_order,
            doc_ids=task.doc_ids,
            qrels=qrels,
            scores=p1_scores,
        ))
        rows['dense_root'].append({
            **metric_row(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=dense_scores,
            ),
            'dense_overlap_at_10': 1.0,
            'dense_overlap_at_50': 1.0,
            'dense_overlap_at_100': 1.0,
            'dense_overlap_at_256': 1.0,
        })
        candidates = union_top_indices(
            dense_order,
            p1_order,
            top_k=args.candidate_k,
        )
        for ridge in ridge_values:
            query, diagnostics = fit_supported_query(
                candidate_docs=candidates,
                dense_scores=dense_scores,
                doc_p1=task.doc_p1,
                query_p1=task.query_p1[int(query_index)],
                ridge=ridge,
            )
            oracle_scores = task.doc_p1 @ query
            metrics = metric_row(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=oracle_scores,
            )
            metrics.update(diagnostics)
            rows[f'ridge_{ridge:g}'].append(metrics)
    return {
        'dataset': dataset,
        'metrics': {source: source_metrics(items) for source, items in rows.items()},
        'query_count': query_count,
    }


def metric_deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def macro_metrics(per_dataset: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    sources = sorted({
        source
        for row in per_dataset
        for source in row['metrics']
    })
    macro = {}
    for source in sources:
        keys = sorted({
            key
            for row in per_dataset
            for key in row['metrics'].get(source, {})
        })
        macro[source] = {
            key: float(np.mean([
                row['metrics'].get(source, {}).get(key, 0.0)
                for row in per_dataset
            ]))
            for key in keys
        }
    return macro


def decide(macro: dict[str, dict[str, float]]) -> dict[str, Any]:
    baseline = macro.get('p1_native', {})
    rows = []
    for source, values in sorted(macro.items()):
        if not source.startswith('ridge_'):
            continue
        deltas = metric_deltas(baseline, values)
        passed = (
            deltas.get('dense_overlap_at_100', 0.0) >= 0.0
            and deltas.get('dense_overlap_at_256', 0.0) >= 0.0
            and deltas.get('candidate_upper_bound', 0.0) >= 0.0
            and deltas.get('recall_at_100', 0.0) >= 0.0
        )
        rows.append({
            'deltas': deltas,
            'passed_dense_equivalence': passed,
            'source': source,
        })
    passed_rows = [row for row in rows if row['passed_dense_equivalence']]
    return {
        'candidates': rows,
        'passed_sources': [row['source'] for row in passed_rows],
        'status': 'oracle_capacity_exists' if passed_rows
        else 'oracle_capacity_not_found',
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_report(path: Path, *, payload: dict[str, Any]) -> None:
    lines = [
        '# M653G Query-Side Capacity Oracle',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'This is not a deployable model.  It is a per-query oracle that fits',
        'dense scores inside the frozen P1 query support and frozen P1 document',
        'posting space.  Qrels are used only for reporting.',
        '',
        '## Macro',
        '',
        '| Source | CUB | O@100 | O@256 | NDCG@10 | MAP@100 | R@100 | MRR@20 | Query cos | Delta L2 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(payload['macro'].items()):
        lines.append(
            f"| `{source}` | {fmt(row.get('candidate_upper_bound'))} | "
            f"{fmt(row.get('dense_overlap_at_100'))} | "
            f"{fmt(row.get('dense_overlap_at_256'))} | "
            f"{fmt(row.get('ndcg_at_10'))} | "
            f"{fmt(row.get('map_at_100'))} | "
            f"{fmt(row.get('recall_at_100'))} | "
            f"{fmt(row.get('mrr_at_20'))} | "
            f"{fmt(row.get('query_p1_cosine'))} | "
            f"{fmt(row.get('query_delta_l2'))} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    ridge_values = parse_float_list(args.ridge_values)
    per_dataset = []
    for dataset in dataset_names(args):
        log(f'evaluating {dataset}')
        per_dataset.append(evaluate_dataset(
            args=args,
            dataset=dataset,
            ridge_values=ridge_values,
        ))
    macro = macro_metrics(per_dataset)
    payload = {
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decide(macro),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'macro': macro,
        'per_dataset': per_dataset,
        'schema': 'm653_query_side_capacity_oracle_v1',
    }
    write_json(output_root / f'{args.run_name}.json', payload)
    render_report(output_root / f'{args.run_name}.md', payload=payload)
    render_report(
        args.report_root / 'docs/research-reports/m0600-m0699/ii42-m653g-query-side-capacity-oracle-report.md',
        payload=payload,
    )
    return payload


def main() -> int:
    run(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
