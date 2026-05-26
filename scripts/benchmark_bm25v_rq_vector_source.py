#!/usr/bin/env python3
"""Evaluate RabitQ-style BM25v vector-source bounds.

This is a readiness harness, not a public SQL path. It tests whether a
generation-owned byte-code vector source can preserve exact vector-prefix
coverage while reading fewer full vectors than the current scalar-bound path.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import numpy as np
import psycopg

from benchmark_bm25v_vector_bound_prefix import DEFAULT_DSN
from benchmark_bm25v_vector_bound_prefix import DEFAULT_SOURCE_SCHEMA
from benchmark_bm25v_vector_bound_prefix import load_query_vectors
from benchmark_bm25v_vector_bound_prefix import load_window_documents


DEFAULT_INPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-beir15-product-index-q100-vw32-wrapper-scalar-bound-current.json'
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-rq-vector-source-current.json'
)
DEFAULT_MODELS = (
    'scalar_global,rq_affine,scalar_global+rq_affine,'
    'rq_symmetric+rq_affine,scalar_global+rq_symmetric+rq_affine'
)
BASE_MODEL_NAMES = {
    'scalar_global',
    'rq_symmetric',
    'rq_affine',
    'rq_rotated_symmetric',
}


@dataclass(frozen=True)
class BoundModel:
    name: str
    vectors: np.ndarray
    reconstructed: np.ndarray
    errors: np.ndarray
    build_ms: float
    code_bytes_per_record: int
    metadata_bytes_per_record: int
    transform_signs: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v internal RabitQ-style vector bounds.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--source-schema', default=DEFAULT_SOURCE_SCHEMA)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--models', default=DEFAULT_MODELS)
    parser.add_argument('--seed', type=int, default=20260525)
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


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


def documents_to_matrix(documents: list[oracle.Document]) -> np.ndarray:
    return np.asarray(
        [document.vector for document in documents],
        dtype=np.float32,
    )


def fwht_inplace(matrix: np.ndarray) -> np.ndarray:
    """Apply a normalized Walsh-Hadamard transform to each row."""

    rows, dimensions = matrix.shape
    if dimensions <= 0 or dimensions & (dimensions - 1):
        raise ValueError('Hadamard transform requires power-of-two dimensions')
    out = np.asarray(matrix, dtype=np.float32).copy()
    width = 1
    while width < dimensions:
        step = width * 2
        for start in range(0, dimensions, step):
            left = out[:, start:start + width].copy()
            right = out[:, start + width:start + step].copy()
            out[:, start:start + width] = left + right
            out[:, start + width:start + step] = left - right
        width = step
    out *= np.float32(1.0 / math.sqrt(dimensions))
    if out.shape != (rows, dimensions):
        raise AssertionError('Hadamard transform changed matrix shape')
    return out


def apply_rotation(vectors: np.ndarray, signs: np.ndarray) -> np.ndarray:
    return fwht_inplace(vectors * signs.reshape(1, -1))


def build_scalar_global_model(vectors: np.ndarray) -> BoundModel:
    started = time.perf_counter()
    lower = np.min(vectors, axis=0)
    upper = np.max(vectors, axis=0)
    span = upper - lower
    safe_span = np.where(span > 0.0, span, 1.0).astype(np.float32)
    codes = np.rint((vectors - lower) / safe_span * 255.0)
    codes = np.clip(codes, 0.0, 255.0).astype(np.uint8)
    reconstructed = (
        lower.reshape(1, -1) +
        codes.astype(np.float32) / 255.0 * safe_span.reshape(1, -1)
    )
    reconstructed[:, span <= 0.0] = lower[span <= 0.0]
    residual = vectors - reconstructed
    errors = np.linalg.norm(residual, axis=1)
    exact_vectors = (reconstructed + residual).astype(np.float32)
    build_ms = (time.perf_counter() - started) * 1000.0
    return BoundModel(
        name='scalar_global',
        vectors=exact_vectors,
        reconstructed=reconstructed.astype(np.float32),
        errors=errors.astype(np.float32),
        build_ms=build_ms,
        code_bytes_per_record=int(vectors.shape[1]),
        metadata_bytes_per_record=4,
    )


def build_rq_symmetric_model(
    vectors: np.ndarray,
    name: str,
    signs: np.ndarray | None = None,
) -> BoundModel:
    started = time.perf_counter()
    working = apply_rotation(vectors, signs) if signs is not None else vectors
    exact_vectors = np.asarray(working, dtype=np.float32).copy()
    max_abs = np.max(np.abs(exact_vectors), axis=1).astype(np.float32)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0)
    codes = np.rint(exact_vectors / scales.reshape(-1, 1))
    codes = np.clip(codes, -127.0, 127.0).astype(np.int8)
    reconstructed = codes.astype(np.float32) * scales.reshape(-1, 1)
    residual = exact_vectors - reconstructed
    errors = np.linalg.norm(residual, axis=1)
    exact_vectors = (reconstructed + residual).astype(np.float32)
    build_ms = (time.perf_counter() - started) * 1000.0
    return BoundModel(
        name=name,
        vectors=exact_vectors,
        reconstructed=reconstructed.astype(np.float32),
        errors=errors.astype(np.float32),
        build_ms=build_ms,
        code_bytes_per_record=int(vectors.shape[1]),
        metadata_bytes_per_record=8,
        transform_signs=signs,
    )


def build_rq_affine_model(vectors: np.ndarray) -> BoundModel:
    started = time.perf_counter()
    lower = np.min(vectors, axis=1).astype(np.float32)
    upper = np.max(vectors, axis=1).astype(np.float32)
    span = upper - lower
    scales = np.where(span > 0.0, span / 255.0, 1.0)
    codes = np.rint((vectors - lower.reshape(-1, 1)) / scales.reshape(-1, 1))
    codes = np.clip(codes, 0.0, 255.0).astype(np.uint8)
    reconstructed = (
        lower.reshape(-1, 1) +
        codes.astype(np.float32) * scales.reshape(-1, 1)
    )
    reconstructed[span <= 0.0, :] = lower[span <= 0.0].reshape(-1, 1)
    residual = vectors - reconstructed
    errors = np.linalg.norm(residual, axis=1)
    exact_vectors = (reconstructed + residual).astype(np.float32)
    build_ms = (time.perf_counter() - started) * 1000.0
    return BoundModel(
        name='rq_affine',
        vectors=exact_vectors,
        reconstructed=reconstructed.astype(np.float32),
        errors=errors.astype(np.float32),
        build_ms=build_ms,
        code_bytes_per_record=int(vectors.shape[1]),
        metadata_bytes_per_record=12,
    )


def build_models(
    vectors: np.ndarray,
    model_names: list[str],
    seed: int,
) -> dict[str, BoundModel]:
    rng = np.random.default_rng(seed)
    signs = rng.choice(
        np.asarray([-1.0, 1.0], dtype=np.float32),
        size=vectors.shape[1],
    )
    builders = {
        'scalar_global': lambda: build_scalar_global_model(vectors),
        'rq_symmetric': lambda: build_rq_symmetric_model(
            vectors,
            'rq_symmetric',
        ),
        'rq_affine': lambda: build_rq_affine_model(vectors),
        'rq_rotated_symmetric': lambda: build_rq_symmetric_model(
            vectors,
            'rq_rotated_symmetric',
            signs=signs,
        ),
    }
    requested_base_names = sorted({
        component
        for name in model_names
        for component in name.split('+')
    })
    unknown = sorted(set(requested_base_names) - set(builders))
    if unknown:
        raise ValueError(f'unknown vector model(s): {unknown}')
    return {name: builders[name]() for name in requested_base_names}


def transform_query(model: BoundModel, query_vector: tuple[float, ...]) -> np.ndarray:
    query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
    if model.transform_signs is not None:
        query = apply_rotation(query, model.transform_signs)
    return query.reshape(-1)


def exact_top_prefix(distances: np.ndarray, prefix_count: int) -> np.ndarray:
    if prefix_count >= distances.shape[0]:
        return np.arange(distances.shape[0], dtype=np.int64)
    unordered = np.argpartition(distances, prefix_count - 1)[:prefix_count]
    return unordered[np.argsort(distances[unordered], kind='stable')]


def model_bound_arrays(
    model: BoundModel,
    query_vector: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query = transform_query(model, query_vector)
    approximate = np.linalg.norm(model.reconstructed - query, axis=1)
    lower = np.maximum(0.0, approximate - model.errors)
    upper = approximate + model.errors
    exact_distances = np.linalg.norm(model.vectors - query, axis=1)
    return lower, upper, exact_distances


def evaluate_case(
    models: list[BoundModel],
    query_vector: tuple[float, ...],
    target_prefix: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    prefix_count = max(1, min(target_prefix, models[0].vectors.shape[0]))
    candidate_mask = np.ones(models[0].vectors.shape[0], dtype=bool)
    upper_gates = []
    exact_distances: np.ndarray | None = None
    for model in models:
        lower, upper, current_distances = model_bound_arrays(
            model,
            query_vector,
        )
        upper_gate = float(
            np.partition(upper, prefix_count - 1)[prefix_count - 1],
        )
        candidate_mask &= lower <= upper_gate
        upper_gates.append(upper_gate)
        if exact_distances is None:
            exact_distances = current_distances
    if exact_distances is None:
        raise ValueError('at least one bound model is required')
    candidate_indexes = np.flatnonzero(candidate_mask)
    exact_prefix = exact_top_prefix(exact_distances, prefix_count)
    candidate_set = set(int(row) for row in candidate_indexes)
    exact_set = set(int(row) for row in exact_prefix)
    missing = exact_set - candidate_set
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    candidate_count = int(candidate_indexes.size)
    total_rows = int(model.vectors.shape[0])
    return {
        'target_prefix': prefix_count,
        'candidate_count': candidate_count,
        'total_rows': total_rows,
        'candidate_ratio': candidate_count / total_rows,
        'candidate_multiplier': candidate_count / prefix_count,
        'full_vector_read_reduction': 1.0 - candidate_count / total_rows,
        'exact_prefix_covered': not missing,
        'missing_exact_prefix_rows': sorted(missing)[:10],
        'upper_gates': upper_gates,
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
        values = [float(case[key]) for case in cases if key in case]
        summary[f'{key}_mean'] = mean_or_none(values)
        summary[f'{key}_p50'] = percentile(values, 0.50)
        summary[f'{key}_p95'] = percentile(values, 0.95)
    return summary


def relative_to_baseline(model_summaries: dict[str, dict[str, Any]]) -> None:
    baseline = model_summaries.get('scalar_global')
    if not baseline:
        return
    base_candidates = baseline['summary'].get('candidate_count_mean')
    if not base_candidates:
        return
    for payload in model_summaries.values():
        candidates = payload['summary'].get('candidate_count_mean')
        payload['relative_to_scalar_global'] = {
            'candidate_count_ratio': (
                float(candidates) / float(base_candidates)
                if candidates is not None else None
            ),
            'candidate_count_delta': (
                float(candidates) - float(base_candidates)
                if candidates is not None else None
            ),
        }


def benchmark_dataset(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    dataset_payload: dict[str, Any],
    model_names: list[str],
) -> dict[str, Any]:
    dataset = str(dataset_payload['dataset'])
    dataset_id = int(dataset_payload['dataset_id'])
    storage_table = str(dataset_payload['storage_table'])
    table_name = storage_table.removesuffix('_storage')
    documents = load_window_documents(conn, table_name)
    vectors = documents_to_matrix(documents)
    base_models = build_models(vectors, model_names, args.seed + dataset_id)
    query_rows = list(dataset_payload.get('queries') or [])
    if args.query_limit > 0:
        query_rows = query_rows[:args.query_limit]
    query_vectors = load_query_vectors(
        conn,
        args.source_schema,
        dataset_id,
        [str(row['source_query_id']) for row in query_rows],
    )

    model_summaries: dict[str, Any] = {}
    for model_name in model_names:
        components = model_name.split('+')
        models = [base_models[component] for component in components]
        cases = []
        for row in query_rows:
            source_query_id = str(row['source_query_id'])
            explain = row.get('explain') or {}
            target_prefix = int(explain.get('vector_order_count') or 400)
            case = evaluate_case(
                models,
                query_vectors[source_query_id],
                target_prefix,
            )
            case['source_query_id'] = source_query_id
            cases.append(case)
        model_summaries[model_name] = {
            'model': {
                'name': model_name,
                'components': components,
                'build_ms': sum(model.build_ms for model in models),
                'code_bytes_per_record': sum(
                    model.code_bytes_per_record for model in models
                ),
                'metadata_bytes_per_record': sum(
                    model.metadata_bytes_per_record for model in models
                ),
                'total_bytes_per_record': (
                    sum(model.code_bytes_per_record for model in models) +
                    sum(model.metadata_bytes_per_record for model in models)
                ),
            },
            'summary': summarize_cases(cases),
            'queries': cases,
        }
    relative_to_baseline(model_summaries)
    return {
        'dataset': dataset,
        'dataset_id': dataset_id,
        'table': table_name,
        'documents': len(documents),
        'models': model_summaries,
    }


def aggregate_model(
    datasets: list[dict[str, Any]],
    model_name: str,
) -> dict[str, Any]:
    summaries = []
    for dataset in datasets:
        model_payload = dataset['models'].get(model_name)
        if model_payload:
            summaries.append(model_payload['summary'])
    query_total = sum(int(summary['queries']) for summary in summaries)
    out: dict[str, Any] = {
        'queries': query_total,
        'coverage_failures': sum(
            int(summary['coverage_failures']) for summary in summaries
        ),
    }
    if not summaries:
        return out
    keys = [
        key for key in summaries[0]
        if key.endswith('_mean') and key != 'queries'
    ]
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


def aggregate(
    datasets: list[dict[str, Any]],
    model_names: list[str],
) -> dict[str, Any]:
    by_model = {
        model_name: aggregate_model(datasets, model_name)
        for model_name in model_names
    }
    baseline = by_model.get('scalar_global')
    if baseline and baseline.get('candidate_count_mean'):
        base = float(baseline['candidate_count_mean'])
        for payload in by_model.values():
            value = payload.get('candidate_count_mean')
            payload['candidate_count_ratio_to_scalar_global'] = (
                float(value) / base if value is not None else None
            )
    return {
        'datasets': len(datasets),
        'models': by_model,
    }


def main() -> int:
    args = parse_args()
    source = json.loads(args.input.read_text('utf-8'))
    datasets = list(source.get('datasets') or [])
    if args.datasets:
        wanted = set(split_csv(args.datasets))
        datasets = [
            dataset for dataset in datasets
            if str(dataset.get('dataset')) in wanted
        ]
    model_names = split_csv(args.models)
    payload: dict[str, Any] = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'input': str(args.input),
        'config': {
            'models': model_names,
            'seed': args.seed,
        },
        'datasets': [],
        'failures': [],
    }
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            try:
                payload['datasets'].append(
                    benchmark_dataset(conn, args, dataset, model_names),
                )
            except Exception as exc:  # noqa: BLE001 - diagnostic runner.
                payload['failures'].append({
                    'dataset': dataset.get('dataset'),
                    'error': str(exc),
                })
    payload['aggregate'] = aggregate(payload['datasets'], model_names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'output': str(args.output),
        'datasets': len(payload['datasets']),
        'failures': len(payload['failures']),
        'models': payload['aggregate']['models'],
    }, indent=2))
    return 1 if payload['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
