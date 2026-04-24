#!/usr/bin/env python3

from __future__ import annotations

import argparse
import heapq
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
    'bm25v-ivf-gate-gist1m-current.json'
)
DEFAULT_CELL_COUNTS = (16, 32, 64, 128)
DEFAULT_ASSIGNMENT_MODES = ('nearest', 'balanced')
VALID_ASSIGNMENT_MODES = ('nearest', 'balanced')


@dataclass(frozen=True)
class IvfCell:
    cell_id: int
    doc_indices: np.ndarray
    centroid: np.ndarray
    radius: float


@dataclass(frozen=True)
class IvfIndex:
    docs: list[oracle.Document]
    vectors: np.ndarray
    cells: tuple[IvfCell, ...]
    build_ms: float
    cell_count: int
    iterations: int
    assignment_mode: str


@dataclass(frozen=True)
class IvfResult:
    query_name: str
    k: int
    hits: list[oracle.Hit]
    elapsed_ms: float
    cells_total: int
    cells_scored: int
    cells_skipped: int
    scored_documents: int
    scanned_documents: int
    topk_distance_threshold: float | None
    frontier_lower_bound: float | None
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


def parse_csv_values(raw_value: str) -> tuple[str, ...]:
    values = tuple(
        item.strip()
        for item in raw_value.split(',')
        if item.strip()
    )
    if not values:
        raise argparse.ArgumentTypeError('value list cannot be empty')
    return values


def validate_assignment_modes(modes: tuple[str, ...]) -> tuple[str, ...]:
    valid = set(VALID_ASSIGNMENT_MODES)
    unknown = [mode for mode in modes if mode not in valid]
    if unknown:
        raise argparse.ArgumentTypeError(
            f'unknown assignment mode: {unknown[0]}'
        )
    return modes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark a BM25v IVF/codebook exact gate prototype.',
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
        '--cell-counts',
        type=parse_csv_ints,
        default=DEFAULT_CELL_COUNTS,
        help='Comma-separated IVF cell counts to test.',
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=2,
        help='Lloyd refinement iterations after farthest-first seeding.',
    )
    parser.add_argument(
        '--assignment-modes',
        type=lambda value: validate_assignment_modes(
            parse_csv_values(value)
        ),
        default=DEFAULT_ASSIGNMENT_MODES,
        help='Comma-separated assignment modes to test.',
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


def squared_l2_to_seed(vectors: np.ndarray, seed: np.ndarray) -> np.ndarray:
    delta = vectors - seed
    return np.einsum('ij,ij->i', delta, delta)


def choose_farthest_first_seeds(
    vectors: np.ndarray,
    cell_count: int,
) -> np.ndarray:
    if vectors.shape[0] == 0:
        raise ValueError('cannot seed an empty vector set')
    target = min(max(cell_count, 1), vectors.shape[0])
    seed_indices = [0]
    min_distances = squared_l2_to_seed(vectors, vectors[0])
    while len(seed_indices) < target:
        next_index = int(np.argmax(min_distances))
        seed_indices.append(next_index)
        min_distances = np.minimum(
            min_distances,
            squared_l2_to_seed(vectors, vectors[next_index]),
        )
    return vectors[seed_indices].copy()


def assign_cells(
    vectors: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    distances = squared_distances_to_centroids(vectors, centroids)
    return np.argmin(distances, axis=1)


def squared_distances_to_centroids(
    vectors: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    squared_norms = np.einsum('ij,ij->i', vectors, vectors)[:, None]
    centroid_norms = np.einsum('ij,ij->i', centroids, centroids)[None, :]
    return squared_norms + centroid_norms - 2.0 * vectors @ centroids.T


def assign_cells_balanced(
    vectors: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    distances = squared_distances_to_centroids(vectors, centroids)
    preferences = np.argsort(distances, axis=1)
    nearest = preferences[:, 0]
    second = preferences[:, 1] if centroids.shape[0] > 1 else nearest
    row_indexes = np.arange(vectors.shape[0])
    margins = distances[row_indexes, second] - distances[row_indexes, nearest]
    order = np.argsort(-margins)
    capacity = int(math.ceil(vectors.shape[0] / centroids.shape[0]))
    counts = np.zeros(centroids.shape[0], dtype=np.int32)
    assignments = np.full(vectors.shape[0], -1, dtype=np.int32)
    for doc_index in order:
        for cell_id in preferences[doc_index]:
            if counts[cell_id] < capacity:
                assignments[doc_index] = int(cell_id)
                counts[cell_id] += 1
                break
        if assignments[doc_index] < 0:
            cell_id = int(np.argmin(counts))
            assignments[doc_index] = cell_id
            counts[cell_id] += 1
    return assignments


def refine_centroids(
    vectors: np.ndarray,
    centroids: np.ndarray,
    iterations: int,
    assignment_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    assign = (
        assign_cells_balanced
        if assignment_mode == 'balanced'
        else assign_cells
    )
    assignments = assign(vectors, centroids)
    for _ in range(max(iterations, 0)):
        next_centroids = centroids.copy()
        for cell_id in range(centroids.shape[0]):
            mask = assignments == cell_id
            if np.any(mask):
                next_centroids[cell_id] = vectors[mask].mean(axis=0)
        centroids = next_centroids
        assignments = assign(vectors, centroids)
    return centroids, assignments


def build_ivf_index(
    docs: list[oracle.Document],
    cell_count: int,
    iterations: int,
    assignment_mode: str,
) -> IvfIndex:
    started = time.perf_counter()
    active = oracle.active_documents(docs)
    vectors = np.asarray(
        [doc.vector for doc in active],
        dtype=np.float32,
    )
    centroids = choose_farthest_first_seeds(vectors, cell_count)
    centroids, assignments = refine_centroids(
        vectors,
        centroids,
        iterations,
        assignment_mode,
    )
    cells: list[IvfCell] = []
    for cell_id in range(centroids.shape[0]):
        doc_indices = np.flatnonzero(assignments == cell_id)
        if doc_indices.size == 0:
            continue
        cell_vectors = vectors[doc_indices]
        distances = np.sqrt(
            np.einsum(
                'ij,ij->i',
                cell_vectors - centroids[cell_id],
                cell_vectors - centroids[cell_id],
            )
        )
        cells.append(
            IvfCell(
                cell_id=cell_id,
                doc_indices=doc_indices,
                centroid=centroids[cell_id].copy(),
                radius=float(np.max(distances)),
            )
        )
    return IvfIndex(
        docs=active,
        vectors=vectors,
        cells=tuple(cells),
        build_ms=(time.perf_counter() - started) * 1000.0,
        cell_count=cell_count,
        iterations=iterations,
        assignment_mode=assignment_mode,
    )


def cell_lower_bound(cell: IvfCell, query_vector: np.ndarray) -> float:
    distance = float(np.linalg.norm(cell.centroid - query_vector))
    return max(0.0, distance - cell.radius)


def heap_threshold_distance(
    heap: list[tuple[tuple[float, int], oracle.Hit]],
    k: int,
) -> float:
    if len(heap) < k:
        return math.inf
    return heap[0][1].vector_score


def query_ivf_index(
    index: IvfIndex,
    query: oracle.QuerySpec,
) -> IvfResult:
    started = time.perf_counter()
    query_vector = np.asarray(query.query_vector, dtype=np.float32)
    cell_bounds = [
        (cell_lower_bound(cell, query_vector), cell.cell_id, cell)
        for cell in index.cells
    ]
    ordered_cells = sorted(cell_bounds)
    heap: list[tuple[tuple[float, int], oracle.Hit]] = []
    cells_scored = 0
    scored_documents = 0
    frontier_lower_bound: float | None = None
    topk_distance_threshold: float | None = None
    stop_reason = 'all_cells_scored'

    for cell_index, (lower_bound, _, cell) in enumerate(ordered_cells):
        threshold = heap_threshold_distance(heap, query.k)
        if len(heap) >= query.k and lower_bound > threshold:
            frontier_lower_bound = lower_bound
            topk_distance_threshold = threshold
            stop_reason = 'ivf_cell_bound_certified'
            cells_skipped = len(ordered_cells) - cell_index
            break

        cells_scored += 1
        cell_vectors = index.vectors[cell.doc_indices]
        deltas = cell_vectors - query_vector
        distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
        for local_index, distance in zip(
            cell.doc_indices,
            distances,
            strict=True,
        ):
            doc = index.docs[int(local_index)]
            scored_documents += 1
            hit = oracle.make_fixed_hit_from_raw_components(
                doc,
                query,
                0.0,
                float(distance),
                0.0,
                0.0,
                'l2',
                oracle.DEFAULT_BM25_FIXED_PIVOT,
            )
            heap_key = (hit.score, -doc.doc_id)
            if len(heap) < query.k:
                heapq.heappush(heap, (heap_key, hit))
            elif heap_key > heap[0][0]:
                heapq.heapreplace(heap, (heap_key, hit))
    else:
        cells_skipped = 0
        threshold = heap_threshold_distance(heap, query.k)
        if math.isfinite(threshold):
            topk_distance_threshold = threshold

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return IvfResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        cells_total=len(index.cells),
        cells_scored=cells_scored,
        cells_skipped=cells_skipped,
        scored_documents=scored_documents,
        scanned_documents=len(index.docs),
        topk_distance_threshold=topk_distance_threshold,
        frontier_lower_bound=frontier_lower_bound,
        certified=True,
        stop_reason=stop_reason,
    )


def result_candidate(result: IvfResult) -> oracle.CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return oracle.CandidateWindowResult(
        query_name=result.query_name,
        candidate_k=result.scored_documents,
        k=result.k,
        hits=result.hits,
        candidate_ids=returned_ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=result.elapsed_ms,
        candidate_count=result.scored_documents,
    )


def summarize_results(
    results: list[IvfResult],
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    cells_total = statistics.fmean(r.cells_total for r in results)
    cells_scored = statistics.fmean(r.cells_scored for r in results)
    docs_scored = statistics.fmean(r.scored_documents for r in results)
    docs_scanned = statistics.fmean(r.scanned_documents for r in results)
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
            'mean_cells_total': cells_total,
            'mean_cells_scored': cells_scored,
            'mean_cells_skipped': statistics.fmean(
                r.cells_skipped for r in results
            ),
            'mean_cell_skip_ratio': (
                1.0 - cells_scored / cells_total
                if cells_total > 0.0
                else 0.0
            ),
            'mean_scored_documents': docs_scored,
            'mean_document_score_ratio': (
                docs_scored / docs_scanned
                if docs_scanned > 0.0
                else 0.0
            ),
            'cell_bound_certified_count': sum(
                1 for r in results
                if r.stop_reason == 'ivf_cell_bound_certified'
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


def run_cell_count(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    exact_results: dict[str, oracle.QueryResult],
    cell_count: int,
    iterations: int,
    assignment_mode: str,
) -> dict[str, Any]:
    print(
        f'building ivf cell_count={cell_count} '
        f'iterations={iterations} assignment={assignment_mode}',
        flush=True,
    )
    index = build_ivf_index(
        docs,
        cell_count,
        iterations,
        assignment_mode,
    )
    results: list[IvfResult] = []
    metrics: list[dict[str, Any]] = []
    queries_payload: dict[str, Any] = {}
    for query in queries:
        result = query_ivf_index(index, query)
        metric = oracle.quality_metrics(
            exact_results[query.name],
            result_candidate(result),
        )
        results.append(result)
        metrics.append(metric)
        queries_payload[query.name] = {
            'elapsed_ms': result.elapsed_ms,
            'cells_total': result.cells_total,
            'cells_scored': result.cells_scored,
            'cells_skipped': result.cells_skipped,
            'scored_documents': result.scored_documents,
            'stop_reason': result.stop_reason,
            'recall_at_k': metric['recall_at_k'],
            'oracle_miss_count': metric['oracle_miss_count'],
        }

    summary = summarize_results(results, metrics)
    summary.update(
        {
            'config': {
                'cell_count': cell_count,
                'iterations': iterations,
                'assignment_mode': assignment_mode,
            },
            'metadata': {
                'build_ms': index.build_ms,
                'cell_count': len(index.cells),
                'assignment_mode': index.assignment_mode,
                'mean_cell_size': (
                    statistics.fmean(
                        len(cell.doc_indices) for cell in index.cells
                    )
                    if index.cells
                    else 0.0
                ),
                'max_cell_size': max(
                    (len(cell.doc_indices) for cell in index.cells),
                    default=0,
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
        'by_document_score_ratio': min(
            pool,
            key=lambda item: (
                float(item['executor']['mean_document_score_ratio']),
                float(item['query_ms']['mean']),
            ),
        )['config'],
        'by_latency': min(
            pool,
            key=lambda item: float(item['query_ms']['mean']),
        )['config'],
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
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
    docs, queries, dataset_name, vector_metric = oracle.validate_dataset(
        docs,
        queries,
        dataset_name,
        'l2',
    )
    if vector_metric != 'l2':
        raise ValueError('the IVF gate prototype currently supports l2 only')
    stats = oracle.build_bm25_stats(docs)
    exact_results = {
        query.name: oracle.fixed_oracle(docs, query, stats, vector_metric)
        for query in queries
    }
    started = time.perf_counter()
    configs = []
    for assignment_mode in args.assignment_modes:
        for cell_count in args.cell_counts:
            configs.append(
                run_cell_count(
                    docs,
                    queries,
                    exact_results,
                    cell_count,
                    args.iterations,
                    assignment_mode,
                )
            )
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
            'cell_counts': list(args.cell_counts),
            'iterations': args.iterations,
            'assignment_modes': list(args.assignment_modes),
            'k': args.k,
            'contract': 'exact l2 top-k after certified cell pruning',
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
