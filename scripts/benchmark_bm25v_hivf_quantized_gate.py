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

import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_oracle as oracle


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-hivf-quantized-gate-gist1m-current.json'
)


@dataclass(frozen=True)
class HivfQuantizedResult:
    query_name: str
    k: int
    hits: list[oracle.Hit]
    elapsed_ms: float
    nodes_total: int
    nodes_popped: int
    leaves_total: int
    leaves_opened: int
    bounded_doc_indexes: tuple[int, ...]
    quantized_docs_bounded: int
    exact_docs_scored: int
    docs_total: int
    topk_distance_threshold: float | None
    frontier_lower_bound: float | None
    certified: bool
    stop_reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Benchmark BM25v hierarchical IVF plus quantized doc gate.'
        ),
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
        type=hivf.parse_configs,
        default=tuple(hivf.parse_config(item) for item in hivf.DEFAULT_CONFIGS),
        help='Comma-separated branchxdepthxleaf_size configs.',
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=1,
        help='Lloyd refinement iterations per node.',
    )
    parser.add_argument(
        '--levels',
        type=int,
        default=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        help='Scalar quantization levels.',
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


def heap_threshold_distance(
    heap: list[tuple[tuple[float, int], oracle.Hit]],
    k: int,
) -> float:
    if len(heap) < k:
        return math.inf
    return heap[0][1].vector_score


def exact_score_doc(
    doc: oracle.Document,
    query: oracle.QuerySpec,
) -> oracle.Hit:
    vector_score = oracle.vector_raw_value(
        doc.vector,
        query.query_vector,
        'l2',
    )
    return oracle.make_fixed_hit_from_raw_components(
        doc,
        query,
        0.0,
        vector_score,
        0.0,
        0.0,
        'l2',
        oracle.DEFAULT_BM25_FIXED_PIVOT,
    )


def query_hivf_quantized(
    index: hivf.HivfIndex,
    quantized: oracle.QuantizedVectorIndex,
    query: oracle.QuerySpec,
) -> HivfQuantizedResult:
    started = time.perf_counter()
    frontier: list[tuple[float, int, str, Any]] = []
    next_id = 0
    heapq.heappush(
        frontier,
        (
            hivf.node_lower_bound(
                index.root,
                hivf.np.asarray(query.query_vector, dtype=hivf.np.float32),
            ),
            next_id,
            'node',
            index.root,
        ),
    )
    next_id += 1

    heap: list[tuple[tuple[float, int], oracle.Hit]] = []
    nodes_popped = 0
    leaves_opened = 0
    bounded_doc_indexes: list[int] = []
    quantized_docs_bounded = 0
    exact_docs_scored = 0
    frontier_lower_bound: float | None = None
    topk_distance_threshold: float | None = None
    stop_reason = 'all_bounds_scored'

    while frontier:
        lower_bound, _, kind, payload = heapq.heappop(frontier)
        threshold = heap_threshold_distance(heap, query.k)
        if len(heap) >= query.k and lower_bound > threshold:
            frontier_lower_bound = lower_bound
            topk_distance_threshold = threshold
            stop_reason = 'hivf_quantized_bound_certified'
            break

        if kind == 'node':
            node = payload
            nodes_popped += 1
            if node.children:
                query_vector = hivf.np.asarray(
                    query.query_vector,
                    dtype=hivf.np.float32,
                )
                for child in node.children:
                    heapq.heappush(
                        frontier,
                        (
                            hivf.node_lower_bound(child, query_vector),
                            next_id,
                            'node',
                            child,
                        ),
                    )
                    next_id += 1
            else:
                leaves_opened += 1
                for local_index in node.doc_indices:
                    record = quantized.records[int(local_index)]
                    doc_lower, _ = oracle.quantized_l2_bounds(
                        record,
                        query.query_vector,
                    )
                    heapq.heappush(
                        frontier,
                        (
                            doc_lower,
                            next_id,
                            'doc',
                            int(local_index),
                        ),
                    )
                    next_id += 1
                    bounded_doc_indexes.append(int(local_index))
                    quantized_docs_bounded += 1
            continue

        local_index = int(payload)
        doc = index.docs[local_index]
        hit = exact_score_doc(doc, query)
        exact_docs_scored += 1
        heap_key = (hit.score, -doc.doc_id)
        if len(heap) < query.k:
            heapq.heappush(heap, (heap_key, hit))
        elif heap_key > heap[0][0]:
            heapq.heapreplace(heap, (heap_key, hit))

    else:
        threshold = heap_threshold_distance(heap, query.k)
        if math.isfinite(threshold):
            topk_distance_threshold = threshold

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return HivfQuantizedResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        nodes_total=index.root.subtree_node_count,
        nodes_popped=nodes_popped,
        leaves_total=index.root.leaf_count,
        leaves_opened=leaves_opened,
        bounded_doc_indexes=tuple(bounded_doc_indexes),
        quantized_docs_bounded=quantized_docs_bounded,
        exact_docs_scored=exact_docs_scored,
        docs_total=len(index.docs),
        topk_distance_threshold=topk_distance_threshold,
        frontier_lower_bound=frontier_lower_bound,
        certified=True,
        stop_reason=stop_reason,
    )


def result_candidate(
    result: HivfQuantizedResult,
) -> oracle.CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return oracle.CandidateWindowResult(
        query_name=result.query_name,
        candidate_k=result.exact_docs_scored,
        k=result.k,
        hits=result.hits,
        candidate_ids=returned_ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=result.elapsed_ms,
        candidate_count=result.exact_docs_scored,
    )


def summarize_results(
    results: list[HivfQuantizedResult],
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    docs_total = statistics.fmean(r.docs_total for r in results)
    bounded = statistics.fmean(r.quantized_docs_bounded for r in results)
    exact = statistics.fmean(r.exact_docs_scored for r in results)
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
            'mean_leaves_total': statistics.fmean(
                r.leaves_total for r in results
            ),
            'mean_leaves_opened': statistics.fmean(
                r.leaves_opened for r in results
            ),
            'mean_quantized_docs_bounded': bounded,
            'mean_quantized_doc_bound_ratio': (
                bounded / docs_total if docs_total > 0.0 else 0.0
            ),
            'mean_exact_docs_scored': exact,
            'mean_exact_doc_score_ratio': (
                exact / docs_total if docs_total > 0.0 else 0.0
            ),
            'bound_certified_count': sum(
                1 for r in results
                if r.stop_reason == 'hivf_quantized_bound_certified'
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
    quantized: oracle.QuantizedVectorIndex,
    config: hivf.HivfConfig,
    iterations: int,
) -> dict[str, Any]:
    print(
        f'building hivf+quantized config={hivf.config_label(config)} '
        f'iterations={iterations}',
        flush=True,
    )
    index = hivf.build_hivf_index(docs, config, iterations)
    results: list[HivfQuantizedResult] = []
    metrics: list[dict[str, Any]] = []
    queries_payload: dict[str, Any] = {}
    for query in queries:
        result = query_hivf_quantized(index, quantized, query)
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
            'leaves_total': result.leaves_total,
            'leaves_opened': result.leaves_opened,
            'quantized_docs_bounded': result.quantized_docs_bounded,
            'exact_docs_scored': result.exact_docs_scored,
            'stop_reason': result.stop_reason,
            'recall_at_k': metric['recall_at_k'],
            'oracle_miss_count': metric['oracle_miss_count'],
        }

    summary = summarize_results(results, metrics)
    summary.update(
        {
            'config': {
                'label': hivf.config_label(config),
                'branch_factor': config.branch_factor,
                'max_depth': config.max_depth,
                'leaf_size': config.leaf_size,
                'iterations': iterations,
            },
            'metadata': {
                'hivf_build_ms': index.build_ms,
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
        'by_quantized_bound_ratio': min(
            pool,
            key=lambda item: (
                float(item['executor']['mean_quantized_doc_bound_ratio']),
                float(item['query_ms']['mean']),
            ),
        )['config'],
        'by_exact_doc_score_ratio': min(
            pool,
            key=lambda item: (
                float(item['executor']['mean_exact_doc_score_ratio']),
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
    quantized = oracle.build_scalar_quantized_vector_index(
        docs,
        levels=args.levels,
    )
    started = time.perf_counter()
    configs = [
        run_config(
            docs,
            queries,
            exact_results,
            quantized,
            config,
            args.iterations,
        )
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
            'configs': [hivf.config_label(config) for config in args.configs],
            'iterations': args.iterations,
            'levels': args.levels,
            'k': args.k,
            'contract': (
                'exact l2 top-k after certified subtree and quantized '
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
        'build': {
            'quantized_build_ms': quantized.build_ms,
            'quantized_code_bytes_per_record': quantized.code_bytes_per_record,
            'full_vector_bytes_per_record': (
                quantized.full_vector_bytes_per_record
            ),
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
