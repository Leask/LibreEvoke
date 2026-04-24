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

import benchmark_bm25v_ivf_gate as ivf
import benchmark_bm25v_oracle as oracle
import numpy as np


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-hivf-gate-gist1m-current.json'
)
DEFAULT_CONFIGS = (
    '8x2x32',
    '8x3x16',
    '16x2x16',
)


@dataclass(frozen=True)
class HivfConfig:
    branch_factor: int
    max_depth: int
    leaf_size: int


@dataclass(frozen=True)
class HivfNode:
    node_id: int
    depth: int
    doc_indices: np.ndarray
    centroid: np.ndarray
    radius: float
    children: tuple['HivfNode', ...]
    subtree_node_count: int
    leaf_count: int


@dataclass(frozen=True)
class HivfIndex:
    docs: list[oracle.Document]
    vectors: np.ndarray
    root: HivfNode
    build_ms: float
    config: HivfConfig


@dataclass(frozen=True)
class HivfResult:
    query_name: str
    k: int
    hits: list[oracle.Hit]
    elapsed_ms: float
    nodes_total: int
    nodes_popped: int
    nodes_skipped: int
    leaves_total: int
    leaves_scored: int
    docs_scored: int
    docs_total: int
    topk_distance_threshold: float | None
    frontier_lower_bound: float | None
    certified: bool
    stop_reason: str


def parse_config(raw_value: str) -> HivfConfig:
    parts = raw_value.lower().split('x')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            'config must use branchxdepthxleaf_size, for example 8x3x16'
        )
    branch_factor, max_depth, leaf_size = (int(part) for part in parts)
    if branch_factor < 2:
        raise argparse.ArgumentTypeError('branch factor must be >= 2')
    if max_depth < 1:
        raise argparse.ArgumentTypeError('max depth must be >= 1')
    if leaf_size < 1:
        raise argparse.ArgumentTypeError('leaf size must be >= 1')
    return HivfConfig(branch_factor, max_depth, leaf_size)


def parse_configs(raw_value: str) -> tuple[HivfConfig, ...]:
    configs = tuple(
        parse_config(item.strip())
        for item in raw_value.split(',')
        if item.strip()
    )
    if not configs:
        raise argparse.ArgumentTypeError('config list cannot be empty')
    return configs


def config_label(config: HivfConfig) -> str:
    return (
        f'{config.branch_factor}x'
        f'{config.max_depth}x'
        f'{config.leaf_size}'
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark a BM25v hierarchical IVF exact gate prototype.',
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
        '--configs',
        type=parse_configs,
        default=tuple(parse_config(item) for item in DEFAULT_CONFIGS),
        help=(
            'Comma-separated branchxdepthxleaf_size configs, '
            'for example 8x3x16,16x2x16.'
        ),
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=1,
        help='Lloyd refinement iterations per node.',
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


def node_radius(vectors: np.ndarray, centroid: np.ndarray) -> float:
    if vectors.shape[0] == 0:
        return 0.0
    deltas = vectors - centroid
    distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
    return float(np.max(distances))


def make_leaf(
    node_id: int,
    depth: int,
    doc_indices: np.ndarray,
    vectors: np.ndarray,
) -> HivfNode:
    local_vectors = vectors[doc_indices]
    centroid = local_vectors.mean(axis=0)
    return HivfNode(
        node_id=node_id,
        depth=depth,
        doc_indices=doc_indices,
        centroid=centroid,
        radius=node_radius(local_vectors, centroid),
        children=(),
        subtree_node_count=1,
        leaf_count=1,
    )


def build_node(
    node_id_counter: list[int],
    vectors: np.ndarray,
    doc_indices: np.ndarray,
    config: HivfConfig,
    depth: int,
    iterations: int,
) -> HivfNode:
    node_id = node_id_counter[0]
    node_id_counter[0] += 1
    if (
        depth >= config.max_depth or
        doc_indices.size <= config.leaf_size or
        doc_indices.size <= config.branch_factor
    ):
        return make_leaf(node_id, depth, doc_indices, vectors)

    local_vectors = vectors[doc_indices]
    centroids = ivf.choose_farthest_first_seeds(
        local_vectors,
        min(config.branch_factor, doc_indices.size),
    )
    centroids, assignments = ivf.refine_centroids(
        local_vectors,
        centroids,
        iterations,
        'nearest',
    )
    children: list[HivfNode] = []
    for cell_id in range(centroids.shape[0]):
        local_indexes = np.flatnonzero(assignments == cell_id)
        if local_indexes.size == 0 or local_indexes.size == doc_indices.size:
            continue
        children.append(
            build_node(
                node_id_counter,
                vectors,
                doc_indices[local_indexes],
                config,
                depth + 1,
                iterations,
            )
        )
    if not children:
        return make_leaf(node_id, depth, doc_indices, vectors)

    centroid = local_vectors.mean(axis=0)
    return HivfNode(
        node_id=node_id,
        depth=depth,
        doc_indices=doc_indices,
        centroid=centroid,
        radius=node_radius(local_vectors, centroid),
        children=tuple(children),
        subtree_node_count=1 + sum(
            child.subtree_node_count for child in children
        ),
        leaf_count=sum(child.leaf_count for child in children),
    )


def build_hivf_index(
    docs: list[oracle.Document],
    config: HivfConfig,
    iterations: int,
) -> HivfIndex:
    started = time.perf_counter()
    active = oracle.active_documents(docs)
    vectors = np.asarray(
        [doc.vector for doc in active],
        dtype=np.float32,
    )
    root = build_node(
        [0],
        vectors,
        np.arange(vectors.shape[0], dtype=np.int32),
        config,
        0,
        iterations,
    )
    return HivfIndex(
        docs=active,
        vectors=vectors,
        root=root,
        build_ms=(time.perf_counter() - started) * 1000.0,
        config=config,
    )


def node_lower_bound(node: HivfNode, query_vector: np.ndarray) -> float:
    distance = float(np.linalg.norm(node.centroid - query_vector))
    return max(0.0, distance - node.radius)


def heap_threshold_distance(
    heap: list[tuple[tuple[float, int], oracle.Hit]],
    k: int,
) -> float:
    if len(heap) < k:
        return math.inf
    return heap[0][1].vector_score


def scan_leaf(
    index: HivfIndex,
    query: oracle.QuerySpec,
    query_vector: np.ndarray,
    node: HivfNode,
    heap: list[tuple[tuple[float, int], oracle.Hit]],
) -> int:
    cell_vectors = index.vectors[node.doc_indices]
    deltas = cell_vectors - query_vector
    distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
    scored = 0
    for local_index, distance in zip(
        node.doc_indices,
        distances,
        strict=True,
    ):
        doc = index.docs[int(local_index)]
        scored += 1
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
    return scored


def query_hivf_index(
    index: HivfIndex,
    query: oracle.QuerySpec,
) -> HivfResult:
    started = time.perf_counter()
    query_vector = np.asarray(query.query_vector, dtype=np.float32)
    frontier: list[tuple[float, int, HivfNode]] = [
        (node_lower_bound(index.root, query_vector), index.root.node_id,
         index.root)
    ]
    heap: list[tuple[tuple[float, int], oracle.Hit]] = []
    nodes_popped = 0
    leaves_scored = 0
    docs_scored = 0
    frontier_lower_bound: float | None = None
    topk_distance_threshold: float | None = None
    stop_reason = 'all_nodes_scored'
    nodes_skipped = 0

    while frontier:
        lower_bound, _, node = heapq.heappop(frontier)
        threshold = heap_threshold_distance(heap, query.k)
        if len(heap) >= query.k and lower_bound > threshold:
            frontier_lower_bound = lower_bound
            topk_distance_threshold = threshold
            stop_reason = 'hivf_node_bound_certified'
            nodes_skipped = node.subtree_node_count + sum(
                item[2].subtree_node_count for item in frontier
            )
            break

        nodes_popped += 1
        if node.children:
            for child in node.children:
                heapq.heappush(
                    frontier,
                    (
                        node_lower_bound(child, query_vector),
                        child.node_id,
                        child,
                    ),
                )
        else:
            leaves_scored += 1
            docs_scored += scan_leaf(
                index,
                query,
                query_vector,
                node,
                heap,
            )
    else:
        threshold = heap_threshold_distance(heap, query.k)
        if math.isfinite(threshold):
            topk_distance_threshold = threshold

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return HivfResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        nodes_total=index.root.subtree_node_count,
        nodes_popped=nodes_popped,
        nodes_skipped=nodes_skipped,
        leaves_total=index.root.leaf_count,
        leaves_scored=leaves_scored,
        docs_scored=docs_scored,
        docs_total=len(index.docs),
        topk_distance_threshold=topk_distance_threshold,
        frontier_lower_bound=frontier_lower_bound,
        certified=True,
        stop_reason=stop_reason,
    )


def result_candidate(result: HivfResult) -> oracle.CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return oracle.CandidateWindowResult(
        query_name=result.query_name,
        candidate_k=result.docs_scored,
        k=result.k,
        hits=result.hits,
        candidate_ids=returned_ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=result.elapsed_ms,
        candidate_count=result.docs_scored,
    )


def summarize_results(
    results: list[HivfResult],
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    docs_scored = statistics.fmean(r.docs_scored for r in results)
    docs_total = statistics.fmean(r.docs_total for r in results)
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
            'mean_nodes_total': statistics.fmean(
                r.nodes_total for r in results
            ),
            'mean_nodes_popped': statistics.fmean(
                r.nodes_popped for r in results
            ),
            'mean_nodes_skipped': statistics.fmean(
                r.nodes_skipped for r in results
            ),
            'mean_leaves_total': statistics.fmean(
                r.leaves_total for r in results
            ),
            'mean_leaves_scored': statistics.fmean(
                r.leaves_scored for r in results
            ),
            'mean_docs_scored': docs_scored,
            'mean_document_score_ratio': (
                docs_scored / docs_total if docs_total > 0.0 else 0.0
            ),
            'node_bound_certified_count': sum(
                1 for r in results
                if r.stop_reason == 'hivf_node_bound_certified'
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


def run_config(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    exact_results: dict[str, oracle.QueryResult],
    config: HivfConfig,
    iterations: int,
) -> dict[str, Any]:
    print(
        f'building hivf config={config_label(config)} '
        f'iterations={iterations}',
        flush=True,
    )
    index = build_hivf_index(docs, config, iterations)
    results: list[HivfResult] = []
    metrics: list[dict[str, Any]] = []
    queries_payload: dict[str, Any] = {}
    for query in queries:
        result = query_hivf_index(index, query)
        metric = oracle.quality_metrics(
            exact_results[query.name],
            result_candidate(result),
        )
        results.append(result)
        metrics.append(metric)
        queries_payload[query.name] = {
            'elapsed_ms': result.elapsed_ms,
            'nodes_total': result.nodes_total,
            'nodes_popped': result.nodes_popped,
            'nodes_skipped': result.nodes_skipped,
            'leaves_total': result.leaves_total,
            'leaves_scored': result.leaves_scored,
            'docs_scored': result.docs_scored,
            'stop_reason': result.stop_reason,
            'recall_at_k': metric['recall_at_k'],
            'oracle_miss_count': metric['oracle_miss_count'],
        }

    summary = summarize_results(results, metrics)
    summary.update(
        {
            'config': {
                'label': config_label(config),
                'branch_factor': config.branch_factor,
                'max_depth': config.max_depth,
                'leaf_size': config.leaf_size,
                'iterations': iterations,
            },
            'metadata': {
                'build_ms': index.build_ms,
                'nodes_total': index.root.subtree_node_count,
                'leaves_total': index.root.leaf_count,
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
        run_config(docs, queries, exact_results, config, args.iterations)
        for config in args.configs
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
            'configs': [config_label(config) for config in args.configs],
            'iterations': args.iterations,
            'k': args.k,
            'contract': 'exact l2 top-k after certified subtree pruning',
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
