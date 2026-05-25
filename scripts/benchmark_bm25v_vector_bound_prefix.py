#!/usr/bin/env python3
"""Evaluate certified vector-bound exact source prefixes for BM25v."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_pq_gate as pq
import numpy as np
import psycopg
from psycopg import sql
from psycopg.rows import dict_row


DEFAULT_DSN = 'dbname=bm25v_snowflake_full user=leask'
DEFAULT_SOURCE_SCHEMA = 'bm25v'
DEFAULT_TARGET_SCHEMA = 'bm25v_product_eval'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-vector-bound-prefix-current.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Test whether BM25v vector codes plus residual error bounds can '
            'recover exact vector source prefixes with fewer full-vector '
            'reads.'
        ),
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--source-schema', default=DEFAULT_SOURCE_SCHEMA)
    parser.add_argument('--target-schema', default=DEFAULT_TARGET_SCHEMA)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument(
        '--bound-source',
        choices=('pq', 'scalar'),
        default='pq',
        help='Vector bound representation to test.',
    )
    parser.add_argument('--pq-subvectors', type=int, default=16)
    parser.add_argument('--pq-centroids', type=int, default=64)
    parser.add_argument('--pq-iterations', type=int, default=2)
    parser.add_argument('--scalar-levels', type=int, default=256)
    parser.add_argument('--seed', type=int, default=20260424)
    return parser.parse_args()


def vector_values(text: str) -> tuple[float, ...]:
    value = text.strip()
    if value.startswith('[') and value.endswith(']'):
        value = value[1:-1]
    if not value:
        return ()
    return tuple(float(part) for part in value.split(','))


def safe_name(value: str) -> str:
    chars = [
        char.lower() if char.isalnum() else '_'
        for char in value
    ]
    name = ''.join(chars).strip('_')
    while '__' in name:
        name = name.replace('__', '_')
    if name and name[0].isdigit():
        return f'ds_{name}'
    if not name:
        raise ValueError(f'empty safe name for {value!r}')
    return name


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def load_window_documents(
    conn: psycopg.Connection[Any],
    table_name: str,
) -> list[oracle.Document]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            sql.SQL(
                """
                SELECT bm25v_doc_id, embedding::text AS embedding
                FROM {}
                ORDER BY bm25v_doc_id
                """
            ).format(sql.Identifier(*table_name.split('.', 1)))
        )
        documents = []
        for row in cur.fetchall():
            documents.append(
                oracle.Document(
                    doc_id=int(row['bm25v_doc_id']),
                    title_tokens=(),
                    body_tokens=(),
                    vector=vector_values(str(row['embedding'])),
                    year=0,
                    category='',
                )
            )
        return documents


def load_query_vectors(
    conn: psycopg.Connection[Any],
    source_schema: str,
    dataset_id: int,
    source_query_ids: list[str],
) -> dict[str, tuple[float, ...]]:
    if not source_query_ids:
        return {}
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            sql.SQL(
                """
                SELECT source_query_id, embedding::text AS embedding
                FROM {}.queries
                WHERE dataset_id = %s
                  AND source_query_id = ANY(%s)
                """
            ).format(sql.Identifier(source_schema)),
            (dataset_id, source_query_ids),
        )
        return {
            str(row['source_query_id']): vector_values(str(row['embedding']))
            for row in cur.fetchall()
        }


def exact_top_prefix(
    distances: np.ndarray,
    prefix_count: int,
) -> np.ndarray:
    if prefix_count >= distances.shape[0]:
        return np.arange(distances.shape[0], dtype=np.int64)
    unordered = np.argpartition(distances, prefix_count - 1)[:prefix_count]
    return unordered[np.argsort(distances[unordered], kind='stable')]


def build_bound_model(
    documents: list[oracle.Document],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if args.bound_source == 'pq':
        index = pq.build_pq_index(
            documents,
            subvector_count=args.pq_subvectors,
            centroid_count=args.pq_centroids,
            iterations=args.pq_iterations,
            seed=args.seed,
        )
        return {
            'kind': 'pq',
            'index': index,
            'vectors': index.vectors,
            'build_ms': index.build_ms,
            'code_bytes_per_record': index.code_bytes_per_record,
            'error_bytes_per_record': index.error_bytes_per_record,
            'full_vector_bytes_per_record': (
                index.full_vector_bytes_per_record
            ),
        }

    index = oracle.build_scalar_quantized_vector_index(
        documents,
        levels=args.scalar_levels,
    )
    vectors = np.asarray(
        [record.doc.vector for record in index.records],
        dtype=np.float32,
    )
    reconstructed = np.asarray(
        [record.reconstructed_vector for record in index.records],
        dtype=np.float32,
    )
    errors = np.asarray(
        [record.error for record in index.records],
        dtype=np.float32,
    )
    return {
        'kind': 'scalar',
        'index': index,
        'vectors': vectors,
        'reconstructed': reconstructed,
        'errors': errors,
        'build_ms': index.build_ms,
        'code_bytes_per_record': index.code_bytes_per_record,
        'error_bytes_per_record': 4,
        'full_vector_bytes_per_record': index.full_vector_bytes_per_record,
    }


def model_l2_bounds(
    model: dict[str, Any],
    query_vector: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    if model['kind'] == 'pq':
        return pq.pq_l2_bounds(model['index'], query_vector)

    query = np.asarray(query_vector, dtype=np.float32)
    reconstructed = model['reconstructed']
    errors = model['errors']
    deltas = reconstructed - query
    approximate = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
    return np.maximum(0.0, approximate - errors), approximate + errors


def certified_prefix_case(
    model: dict[str, Any],
    query_vector: tuple[float, ...],
    target_prefix: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    vectors = model['vectors']
    prefix_count = max(1, min(target_prefix, vectors.shape[0]))
    lower, upper = model_l2_bounds(model, query_vector)
    upper_gate = float(np.partition(upper, prefix_count - 1)[prefix_count - 1])
    candidate_indexes = np.flatnonzero(lower <= upper_gate)
    query = np.asarray(query_vector, dtype=np.float32)
    exact_distances = np.sqrt(
        np.einsum('ij,ij->i', vectors - query, vectors - query)
    )
    exact_prefix = exact_top_prefix(exact_distances, prefix_count)
    candidate_set = set(int(row) for row in candidate_indexes)
    exact_set = set(int(row) for row in exact_prefix)
    missing = exact_set - candidate_set
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    candidate_count = int(candidate_indexes.size)
    total_rows = int(vectors.shape[0])
    return {
        'target_prefix': prefix_count,
        'candidate_count': candidate_count,
        'total_rows': total_rows,
        'candidate_ratio': candidate_count / total_rows,
        'candidate_multiplier': candidate_count / prefix_count,
        'full_vector_read_reduction': 1.0 - candidate_count / total_rows,
        'exact_prefix_covered': not missing,
        'missing_exact_prefix_rows': sorted(missing)[:10],
        'upper_gate': upper_gate,
        'elapsed_ms': elapsed_ms,
    }


def summarize_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    numeric_keys = [
        'target_prefix',
        'candidate_count',
        'total_rows',
        'candidate_ratio',
        'candidate_multiplier',
        'full_vector_read_reduction',
        'elapsed_ms',
    ]
    summary: dict[str, Any] = {
        'queries': len(cases),
        'coverage_failures': sum(
            0 if case['exact_prefix_covered'] else 1
            for case in cases
        ),
    }
    for key in numeric_keys:
        values = [float(case[key]) for case in cases if case.get(key) is not None]
        summary[f'{key}_mean'] = mean_or_none(values)
        summary[f'{key}_p50'] = percentile(values, 0.50)
        summary[f'{key}_p95'] = percentile(values, 0.95)
    return summary


def benchmark_dataset(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    dataset_payload: dict[str, Any],
) -> dict[str, Any]:
    dataset = str(dataset_payload['dataset'])
    dataset_id = int(dataset_payload['dataset_id'])
    storage_table = str(dataset_payload['storage_table'])
    table_name = storage_table.removesuffix('_storage')
    documents = load_window_documents(conn, table_name)
    model = build_bound_model(documents, args)
    query_rows = list(dataset_payload.get('queries') or [])
    if args.query_limit > 0:
        query_rows = query_rows[:args.query_limit]
    query_vectors = load_query_vectors(
        conn,
        args.source_schema,
        dataset_id,
        [str(row['source_query_id']) for row in query_rows],
    )
    cases = []
    for row in query_rows:
        source_query_id = str(row['source_query_id'])
        explain = row.get('explain') or {}
        target_prefix = int(explain.get('vector_order_count') or args.pq_centroids)
        query_vector = query_vectors[source_query_id]
        case = certified_prefix_case(model, query_vector, target_prefix)
        case['source_query_id'] = source_query_id
        cases.append(case)
    return {
        'dataset': dataset,
        'dataset_id': dataset_id,
        'table': table_name,
        'build_ms': model['build_ms'],
        'documents': len(documents),
        'bound_index': {
            'kind': model['kind'],
            'code_bytes_per_record': model['code_bytes_per_record'],
            'error_bytes_per_record': model['error_bytes_per_record'],
            'full_vector_bytes_per_record': (
                model['full_vector_bytes_per_record']
            ),
        },
        'summary': summarize_cases(cases),
        'queries': cases,
    }


def aggregate(datasets: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = [dataset['summary'] for dataset in datasets]
    query_total = sum(int(summary['queries']) for summary in summaries)
    out: dict[str, Any] = {
        'datasets': len(datasets),
        'queries': query_total,
        'coverage_failures': sum(
            int(summary['coverage_failures'])
            for summary in summaries
        ),
    }
    keys = [
        key for key in summaries[0].keys()
        if key.endswith('_mean') and key != 'queries'
    ] if summaries else []
    for key in keys:
        weighted = [
            (int(summary['queries']), float(summary[key]))
            for summary in summaries
            if summary.get(key) is not None and int(summary['queries']) > 0
        ]
        out[key] = (
            sum(weight * value for weight, value in weighted) /
            sum(weight for weight, _value in weighted)
        ) if weighted else None
    return out


def main() -> int:
    args = parse_args()
    source = json.loads(args.input.read_text('utf-8'))
    datasets = list(source.get('datasets') or [])
    if args.datasets:
        wanted = {item.strip() for item in args.datasets.split(',') if item.strip()}
        datasets = [
            dataset for dataset in datasets
            if str(dataset.get('dataset')) in wanted
        ]
    payload: dict[str, Any] = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'input': str(args.input),
        'config': {
            'bound_source': args.bound_source,
            'pq_subvectors': args.pq_subvectors,
            'pq_centroids': args.pq_centroids,
            'pq_iterations': args.pq_iterations,
            'scalar_levels': args.scalar_levels,
            'seed': args.seed,
        },
        'datasets': [],
        'failures': [],
    }
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            try:
                payload['datasets'].append(benchmark_dataset(conn, args, dataset))
            except Exception as exc:  # noqa: BLE001 - benchmark diagnostics.
                payload['failures'].append({
                    'dataset': dataset.get('dataset'),
                    'error': str(exc),
                })
    payload['aggregate'] = aggregate(payload['datasets'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    print(json.dumps({
        'output': str(args.output),
        'datasets': len(payload['datasets']),
        'failures': len(payload['failures']),
        'coverage_failures': payload['aggregate'].get('coverage_failures'),
    }, indent=2))
    return 1 if payload['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
