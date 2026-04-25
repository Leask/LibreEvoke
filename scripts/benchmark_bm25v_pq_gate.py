#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import time
import uuid
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import numpy as np


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-pq-gate-gist1m-current.json'
)
DEFAULT_SUBVECTOR_COUNTS = (16, 32, 64)
DEFAULT_CENTROIDS = 256
DEFAULT_SEED = 20260424
FLOAT32_BYTES = 4
FULL_VECTOR_DIMENSION_BYTES = 4


@dataclass(frozen=True)
class PqSubspace:
    start: int
    end: int
    centroids: np.ndarray


@dataclass(frozen=True)
class PqIndex:
    docs: list[oracle.Document]
    vectors: np.ndarray
    subspaces: tuple[PqSubspace, ...]
    codes: np.ndarray
    errors: np.ndarray
    build_ms: float
    subvector_count: int
    centroid_count: int
    iterations: int
    code_bytes_per_record: int
    error_bytes_per_record: int
    full_vector_bytes_per_record: int


@dataclass(frozen=True)
class PqResult:
    query_name: str
    k: int
    hits: list[oracle.Hit]
    elapsed_ms: float
    bounded_documents: int
    exact_rerank_count: int
    compressed_passes: int
    compressed_bytes_scanned: int
    full_vector_bytes_reranked: int
    upper_bound_gate: float | None
    lower_bound_frontier: float | None
    topk_distance_threshold: float | None
    certified: bool
    stop_reason: str


def parse_csv_ints(raw_value: str) -> tuple[int, ...]:
    values = []
    for item in raw_value.split(','):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise argparse.ArgumentTypeError('integer list cannot be empty')
    return tuple(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v product-quantized exact gate.',
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'docs.jsonl',
        help='Document fixture JSONL.',
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'queries.jsonl',
        help='Query fixture JSONL.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=5000,
        help='Maximum documents loaded from the fixture.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=5,
        help='Maximum fixture queries loaded.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=10,
        help='Top-k target.',
    )
    parser.add_argument(
        '--subvector-counts',
        type=parse_csv_ints,
        default=DEFAULT_SUBVECTOR_COUNTS,
        help='Comma-separated subvector counts to test.',
    )
    parser.add_argument(
        '--centroids',
        type=int,
        default=DEFAULT_CENTROIDS,
        help='Centroids per subvector codebook.',
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=3,
        help='Lloyd refinement iterations per subvector.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help='Deterministic centroid initialization seed.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='Output JSON path.',
    )
    return parser.parse_args()


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def subvector_ranges(
    dimensions: int,
    subvector_count: int,
) -> tuple[tuple[int, int], ...]:
    if subvector_count < 1:
        raise ValueError('subvector_count must be >= 1')
    if dimensions % subvector_count != 0:
        raise ValueError(
            'dimensions must be divisible by subvector_count for this '
            'first PQ harness'
        )
    width = dimensions // subvector_count
    return tuple(
        (start, start + width)
        for start in range(0, dimensions, width)
    )


def squared_distances(
    vectors: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    vector_norms = np.einsum('ij,ij->i', vectors, vectors)[:, None]
    centroid_norms = np.einsum('ij,ij->i', centroids, centroids)[None, :]
    return vector_norms + centroid_norms - 2.0 * vectors @ centroids.T


def initialize_centroids(
    vectors: np.ndarray,
    centroid_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    count = min(max(centroid_count, 1), vectors.shape[0])
    indexes = rng.choice(vectors.shape[0], size=count, replace=False)
    return vectors[indexes].copy()


def train_subspace_codebook(
    vectors: np.ndarray,
    centroid_count: int,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    centroids = initialize_centroids(vectors, centroid_count, rng)
    assignments = np.argmin(squared_distances(vectors, centroids), axis=1)
    for _ in range(max(iterations, 0)):
        for centroid_id in range(centroids.shape[0]):
            mask = assignments == centroid_id
            if np.any(mask):
                centroids[centroid_id] = vectors[mask].mean(axis=0)
        assignments = np.argmin(
            squared_distances(vectors, centroids),
            axis=1,
        )
    return centroids, assignments


def code_dtype(centroid_count: int) -> np.dtype[Any]:
    if centroid_count <= 256:
        return np.dtype(np.uint8)
    if centroid_count <= 65536:
        return np.dtype(np.uint16)
    return np.dtype(np.uint32)


def build_pq_index(
    docs: list[oracle.Document],
    subvector_count: int,
    centroid_count: int,
    iterations: int,
    seed: int,
) -> PqIndex:
    started = time.perf_counter()
    active = oracle.active_documents(docs)
    vectors = np.asarray([doc.vector for doc in active], dtype=np.float32)
    ranges = subvector_ranges(vectors.shape[1], subvector_count)
    dtype = code_dtype(centroid_count)
    codes = np.zeros((vectors.shape[0], len(ranges)), dtype=dtype)
    errors = np.zeros((vectors.shape[0], len(ranges)), dtype=np.float32)
    subspaces: list[PqSubspace] = []
    rng = np.random.default_rng(seed + subvector_count + centroid_count)

    for subspace_id, (start, end) in enumerate(ranges):
        sub_vectors = vectors[:, start:end]
        centroids, assignments = train_subspace_codebook(
            sub_vectors,
            centroid_count,
            iterations,
            rng,
        )
        reconstructed = centroids[assignments]
        deltas = sub_vectors - reconstructed
        distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
        codes[:, subspace_id] = assignments.astype(dtype, copy=False)
        errors[:, subspace_id] = distances.astype(np.float32, copy=False)
        subspaces.append(
            PqSubspace(
                start=start,
                end=end,
                centroids=centroids.astype(np.float32, copy=False),
            )
        )

    return PqIndex(
        docs=active,
        vectors=vectors,
        subspaces=tuple(subspaces),
        codes=codes,
        errors=errors,
        build_ms=(time.perf_counter() - started) * 1000.0,
        subvector_count=subvector_count,
        centroid_count=min(centroid_count, vectors.shape[0]),
        iterations=iterations,
        code_bytes_per_record=int(codes.shape[1] * codes.dtype.itemsize),
        error_bytes_per_record=int(errors.shape[1] * FLOAT32_BYTES),
        full_vector_bytes_per_record=int(
            vectors.shape[1] * FULL_VECTOR_DIMENSION_BYTES
        ),
    )


def pq_l2_bounds(index: PqIndex, query_vector: tuple[float, ...]) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    query = np.asarray(query_vector, dtype=np.float32)
    lower_squared = np.zeros(index.codes.shape[0], dtype=np.float32)
    upper_squared = np.zeros(index.codes.shape[0], dtype=np.float32)
    for subspace_id, subspace in enumerate(index.subspaces):
        query_slice = query[subspace.start:subspace.end]
        centroid_rows = subspace.centroids[index.codes[:, subspace_id]]
        deltas = centroid_rows - query_slice
        centroid_distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
        errors = index.errors[:, subspace_id]
        lower = np.maximum(0.0, centroid_distances - errors)
        upper = centroid_distances + errors
        lower_squared += lower * lower
        upper_squared += upper * upper
    return np.sqrt(lower_squared), np.sqrt(upper_squared)


def exact_hits_for_candidates(
    index: PqIndex,
    query: oracle.QuerySpec,
    candidate_indexes: np.ndarray,
) -> list[oracle.Hit]:
    if candidate_indexes.size == 0:
        return []
    query_vector = np.asarray(query.query_vector, dtype=np.float32)
    candidate_vectors = index.vectors[candidate_indexes]
    deltas = candidate_vectors - query_vector
    distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
    hits: list[oracle.Hit] = []
    for local_index, distance in zip(
        candidate_indexes,
        distances,
        strict=True,
    ):
        doc = index.docs[int(local_index)]
        hits.append(
            oracle.make_fixed_hit_from_raw_components(
                doc,
                query,
                0.0,
                float(distance),
                0.0,
                0.0,
                'l2',
                oracle.DEFAULT_BM25_FIXED_PIVOT,
            )
        )
    return sorted(hits, key=lambda hit: (-hit.score, hit.doc_id))[:query.k]


def query_pq_index(index: PqIndex, query: oracle.QuerySpec) -> PqResult:
    started = time.perf_counter()
    lower_bounds, upper_bounds = pq_l2_bounds(index, query.query_vector)
    if upper_bounds.shape[0] < query.k:
        upper_bound_gate = float(np.max(upper_bounds))
    else:
        upper_bound_gate = float(
            np.partition(upper_bounds, query.k - 1)[query.k - 1]
        )
    candidate_indexes = np.flatnonzero(lower_bounds <= upper_bound_gate)
    hits = exact_hits_for_candidates(index, query, candidate_indexes)
    if hits and len(hits) >= query.k:
        threshold = hits[-1].vector_score
        outside = lower_bounds[lower_bounds > upper_bound_gate]
        frontier = float(np.min(outside)) if outside.size else None
        stop_reason = 'pq_upper_gate_certified'
    else:
        threshold = None
        frontier = None
        stop_reason = 'all_candidates_scored'

    compressed_record_bytes = (
        index.code_bytes_per_record + index.error_bytes_per_record
    )
    return PqResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        bounded_documents=index.codes.shape[0],
        exact_rerank_count=int(candidate_indexes.size),
        compressed_passes=2,
        compressed_bytes_scanned=int(
            index.codes.shape[0] * compressed_record_bytes * 2
        ),
        full_vector_bytes_reranked=int(
            candidate_indexes.size * index.full_vector_bytes_per_record
        ),
        upper_bound_gate=upper_bound_gate,
        lower_bound_frontier=frontier,
        topk_distance_threshold=threshold,
        certified=True,
        stop_reason=stop_reason,
    )


def result_candidate(result: PqResult) -> oracle.CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return oracle.CandidateWindowResult(
        query_name=result.query_name,
        candidate_k=result.exact_rerank_count,
        k=result.k,
        hits=result.hits,
        candidate_ids=returned_ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=result.elapsed_ms,
        candidate_count=result.exact_rerank_count,
    )


def summarize_results(
    results: list[PqResult],
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    failures = sum(
        1 for metric in metrics
        if metric['oracle_miss_count'] > 0
    )
    return {
        'query_ms': {
            'mean': statistics.fmean(r.elapsed_ms for r in results),
            'min': min(r.elapsed_ms for r in results),
            'max': max(r.elapsed_ms for r in results),
        },
        'executor': {
            'mean_bounded_documents': statistics.fmean(
                r.bounded_documents for r in results
            ),
            'mean_exact_rerank_count': statistics.fmean(
                r.exact_rerank_count for r in results
            ),
            'mean_compressed_passes': statistics.fmean(
                r.compressed_passes for r in results
            ),
            'mean_compressed_bytes_scanned': statistics.fmean(
                r.compressed_bytes_scanned for r in results
            ),
            'mean_full_vector_bytes_reranked': statistics.fmean(
                r.full_vector_bytes_reranked for r in results
            ),
            'certified_count': sum(
                1 for r in results
                if r.stop_reason == 'pq_upper_gate_certified'
            ),
        },
        'quality': oracle.aggregate_quality(metrics),
        'certification': {
            'certified_count': sum(1 for r in results if r.certified),
            'certification_failure_count': failures,
            'certification_rate': (
                sum(1 for r in results if r.certified) /
                max(len(results), 1)
            ),
        },
    }


def run_subvector_count(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    exact_results: dict[str, oracle.QueryResult],
    args: argparse.Namespace,
    subvector_count: int,
) -> dict[str, Any]:
    print(
        f'building pq subvector_count={subvector_count} '
        f'centroids={args.centroids} iterations={args.iterations}',
        flush=True,
    )
    index = build_pq_index(
        docs,
        subvector_count,
        args.centroids,
        args.iterations,
        args.seed,
    )
    results: list[PqResult] = []
    metrics: list[dict[str, Any]] = []
    queries_payload: dict[str, Any] = {}
    for query in queries:
        result = query_pq_index(index, query)
        metric = oracle.quality_metrics(
            exact_results[query.name],
            result_candidate(result),
        )
        results.append(result)
        metrics.append(metric)
        queries_payload[query.name] = {
            'elapsed_ms': result.elapsed_ms,
            'bounded_documents': result.bounded_documents,
            'exact_rerank_count': result.exact_rerank_count,
            'compressed_bytes_scanned': result.compressed_bytes_scanned,
            'full_vector_bytes_reranked': result.full_vector_bytes_reranked,
            'stop_reason': result.stop_reason,
            'recall_at_k': metric['recall_at_k'],
            'oracle_miss_count': metric['oracle_miss_count'],
        }

    summary = summarize_results(results, metrics)
    summary.update(
        {
            'config': {
                'subvector_count': subvector_count,
                'centroids': index.centroid_count,
                'iterations': args.iterations,
            },
            'metadata': {
                'build_ms': index.build_ms,
                'subvector_count': index.subvector_count,
                'centroid_count': index.centroid_count,
                'code_bytes_per_record': index.code_bytes_per_record,
                'error_bytes_per_record': index.error_bytes_per_record,
                'compressed_bytes_per_record': (
                    index.code_bytes_per_record +
                    index.error_bytes_per_record
                ),
                'full_vector_bytes_per_record': (
                    index.full_vector_bytes_per_record
                ),
            },
            'queries': queries_payload,
        }
    )
    return summary


def best_configs(configs: list[dict[str, Any]]) -> dict[str, Any]:
    safe = [
        item for item in configs
        if item['certification']['certification_failure_count'] == 0
    ]
    pool = safe or configs
    if not pool:
        return {}
    return {
        'by_exact_rerank_count': min(
            pool,
            key=lambda item: (
                float(item['executor']['mean_exact_rerank_count']),
                float(item['executor']['mean_compressed_bytes_scanned']),
            ),
        )['config'],
        'by_compressed_bytes': min(
            pool,
            key=lambda item: float(
                item['executor']['mean_compressed_bytes_scanned']
            ),
        )['config'],
        'by_latency': min(
            pool,
            key=lambda item: float(item['query_ms']['mean']),
        )['config'],
    }


def load_vector_only_fixture(
    args: argparse.Namespace,
) -> tuple[list[oracle.Document], list[oracle.QuerySpec], str, str]:
    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    queries = [
        replace(
            query,
            k=args.k,
            query_tokens=(),
            bm25_weight=0.0,
            vector_weight=1.0,
        )
        for query in queries
    ]
    return oracle.validate_dataset(docs, queries, dataset_name, 'l2')


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    docs, queries, dataset_name, vector_metric = load_vector_only_fixture(args)
    stats = oracle.build_bm25_stats(docs)
    exact_results = {
        query.name: oracle.fixed_oracle(docs, query, stats, vector_metric)
        for query in queries
    }
    started = time.perf_counter()
    configs = [
        run_subvector_count(
            docs,
            queries,
            exact_results,
            args,
            subvector_count,
        )
        for subvector_count in args.subvector_counts
    ]
    return {
        'run': {
            'id': str(uuid.uuid4()),
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'elapsed_ms': (time.perf_counter() - started) * 1000.0,
            'git_commit': git_commit(),
            'python': platform.python_version(),
            'platform': platform.platform(),
        },
        'dataset': oracle.dataset_payload(
            docs,
            queries,
            dataset_name,
            vector_metric,
        ),
        'parameters': {
            'subvector_counts': list(args.subvector_counts),
            'centroids': args.centroids,
            'iterations': args.iterations,
            'k': args.k,
            'contract': (
                'exact l2 top-k after certified product-quantized '
                'document pruning'
            ),
        },
        'oracle': {
            'query_ms': {
                'mean': statistics.fmean(
                    result.elapsed_ms for result in exact_results.values()
                ),
                'min': min(
                    result.elapsed_ms for result in exact_results.values()
                ),
                'max': max(
                    result.elapsed_ms for result in exact_results.values()
                ),
            },
        },
        'best': best_configs(configs),
        'configs': configs,
    }


def main() -> int:
    args = parse_args()
    payload = run_benchmark(args)
    write_json(args.output, payload)
    print(json.dumps({
        'output': str(args.output),
        'elapsed_ms': payload['run']['elapsed_ms'],
        'best': payload['best'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
