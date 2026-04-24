#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
import uuid
from dataclasses import replace
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-block-bound-matrix-gist1m-current.json'
)
DEFAULT_BOUND_MODES = (
    'exact-scan',
    'l2-centroid-radius',
    'l2-cells',
    'l2-aabb',
    'l2-pivot-ranges',
    'l2-subvector-balls',
)
DEFAULT_PARTITION_MODES = (
    'sequential',
)
DEFAULT_BLOCK_SIZES = (64, 128, 256)


def parse_csv_values(raw_value: str) -> tuple[str, ...]:
    values = tuple(
        item.strip()
        for item in raw_value.split(',')
        if item.strip()
    )
    if not values:
        raise argparse.ArgumentTypeError('value list cannot be empty')
    return values


def parse_csv_ints(raw_value: str) -> tuple[int, ...]:
    values = []
    for item in raw_value.split(','):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise argparse.ArgumentTypeError('integer list cannot be empty')
    return tuple(values)


def validate_bound_modes(modes: tuple[str, ...]) -> tuple[str, ...]:
    valid = set(oracle.VALID_BLOCK_VECTOR_BOUND_MODES)
    unknown = [mode for mode in modes if mode not in valid]
    if unknown:
        raise argparse.ArgumentTypeError(
            f'unknown block vector bound mode: {unknown[0]}'
        )
    return modes


def validate_partition_modes(modes: tuple[str, ...]) -> tuple[str, ...]:
    valid = set(oracle.VALID_BLOCK_PARTITION_MODES)
    unknown = [mode for mode in modes if mode not in valid]
    if unknown:
        raise argparse.ArgumentTypeError(
            f'unknown block partition mode: {unknown[0]}'
        )
    return modes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Compare BM25v block-bound certificates on one fixture.'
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
        '--vector-metric',
        choices=sorted(oracle.VALID_VECTOR_METRICS),
        default='l2',
        help='Vector metric used by the fixture.',
    )
    parser.add_argument(
        '--block-sizes',
        type=parse_csv_ints,
        default=DEFAULT_BLOCK_SIZES,
        help='Comma-separated block sizes to test.',
    )
    parser.add_argument(
        '--partition-modes',
        type=lambda value: validate_partition_modes(
            parse_csv_values(value)
        ),
        default=DEFAULT_PARTITION_MODES,
        help='Comma-separated partition modes to test.',
    )
    parser.add_argument(
        '--bound-modes',
        type=lambda value: validate_bound_modes(parse_csv_values(value)),
        default=DEFAULT_BOUND_MODES,
        help='Comma-separated block vector bound modes to test.',
    )
    parser.add_argument(
        '--cell-count',
        type=int,
        default=oracle.DEFAULT_BLOCK_VECTOR_CELL_COUNT,
        help='Per-block cell count for l2-cells mode.',
    )
    parser.add_argument(
        '--pivot-count',
        type=int,
        default=oracle.DEFAULT_BLOCK_VECTOR_PIVOT_COUNT,
        help='Global pivot count for l2-pivot-ranges mode.',
    )
    parser.add_argument(
        '--subvector-count',
        type=int,
        default=oracle.DEFAULT_BLOCK_VECTOR_SUBVECTOR_COUNT,
        help='Subvector count for l2-subvector-balls mode.',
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


def build_metadata_for_mode(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    args: argparse.Namespace,
    block_size: int,
    partition_mode: str,
    bound_mode: str,
    block_doc_groups: list[tuple[oracle.Document, ...]],
) -> oracle.BlockMetadataIndex:
    return oracle.build_block_metadata_index(
        docs,
        stats,
        block_size=block_size,
        vector_cell_count=(
            args.cell_count if bound_mode == 'l2-cells' else 0
        ),
        include_vector_centroid=bound_mode == 'l2-centroid-radius',
        partition_mode=partition_mode,
        include_vector_aabb=bound_mode == 'l2-aabb',
        vector_pivot_count=(
            args.pivot_count if bound_mode == 'l2-pivot-ranges' else 0
        ),
        vector_subvector_count=(
            args.subvector_count
            if bound_mode == 'l2-subvector-balls'
            else 0
        ),
        block_doc_groups=block_doc_groups,
    )


def mean_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return numerator / denominator


def summarize_config(
    metadata: oracle.BlockMetadataIndex,
    results: list[oracle.BlockBoundResult],
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    executor = oracle.aggregate_block_bound_executor(results)
    quality = oracle.aggregate_quality(metrics)
    certification = oracle.aggregate_block_bound_certification(
        results,
        metrics,
    )
    mean_total = float(executor['mean_blocks_total'])
    mean_scored = float(executor['mean_blocks_scored'])
    mean_skipped = float(executor['mean_blocks_skipped'])
    mean_scanned_docs = float(executor['mean_scanned_documents'])
    mean_scored_docs = float(executor['mean_scored_documents'])
    return {
        'metadata': {
            'build_ms': metadata.build_ms,
            'block_count': len(metadata.blocks),
            'block_size': metadata.block_size,
            'partition_mode': metadata.partition_mode,
            'vector_cell_count': metadata.vector_cell_count,
            'vector_pivot_count': metadata.vector_pivot_count,
            'vector_subvector_count': metadata.vector_subvector_count,
        },
        'executor': {
            **executor,
            'mean_block_skip_ratio': mean_ratio(mean_skipped, mean_total),
            'mean_block_score_ratio': mean_ratio(mean_scored, mean_total),
            'mean_document_score_ratio': mean_ratio(
                mean_scored_docs,
                mean_scanned_docs,
            ),
        },
        'quality': quality,
        'certification': certification,
        'query_ms': {
            'mean': statistics.fmean(
                result.elapsed_ms for result in results
            ) if results else 0.0,
            'min': min(
                (result.elapsed_ms for result in results),
                default=0.0,
            ),
            'max': max(
                (result.elapsed_ms for result in results),
                default=0.0,
            ),
        },
    }


def run_config(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    exact_results: dict[str, oracle.QueryResult],
    args: argparse.Namespace,
    block_size: int,
    partition_mode: str,
    bound_mode: str,
    block_doc_groups: list[tuple[oracle.Document, ...]],
) -> dict[str, Any]:
    metadata = build_metadata_for_mode(
        docs,
        stats,
        args,
        block_size,
        partition_mode,
        bound_mode,
        block_doc_groups,
    )
    results: list[oracle.BlockBoundResult] = []
    metrics: list[dict[str, Any]] = []
    queries_payload: dict[str, Any] = {}
    for query in queries:
        result = oracle.fixed_block_bound_executor(
            metadata,
            query,
            stats,
            args.vector_metric,
            vector_bound_mode=bound_mode,
        )
        metric = oracle.quality_metrics(
            exact_results[query.name],
            oracle.block_bound_candidate(result),
        )
        results.append(result)
        metrics.append(metric)
        queries_payload[query.name] = {
            'executor': oracle.block_bound_executor_payload(result),
            'quality': {
                'recall_at_k': metric['recall_at_k'],
                'ndcg_at_k': metric['ndcg_at_k'],
                'oracle_miss_count': metric['oracle_miss_count'],
            },
            'elapsed_ms': result.elapsed_ms,
        }

    summary = summarize_config(metadata, results, metrics)
    summary.update(
        {
            'config': {
                'block_size': block_size,
                'partition_mode': partition_mode,
                'bound_mode': bound_mode,
            },
            'queries': queries_payload,
        }
    )
    return summary


def best_configs(configs: list[dict[str, Any]]) -> dict[str, Any]:
    safe_configs = [
        item for item in configs
        if item['certification']['certification_failure_count'] == 0
    ]
    pool = safe_configs or configs
    if not pool:
        return {}

    def skip_key(item: dict[str, Any]) -> tuple[float, float]:
        executor = item['executor']
        return (
            float(executor['mean_block_skip_ratio']),
            -float(item['query_ms']['mean']),
        )

    def latency_key(item: dict[str, Any]) -> float:
        return float(item['query_ms']['mean'])

    return {
        'by_block_skip_ratio': max(pool, key=skip_key)['config'],
        'by_document_score_ratio': min(
            pool,
            key=lambda item: (
                float(item['executor']['mean_document_score_ratio']),
                float(item['query_ms']['mean']),
            ),
        )['config'],
        'by_latency': min(pool, key=latency_key)['config'],
    }


def run_matrix(args: argparse.Namespace) -> dict[str, Any]:
    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    queries = [replace(query, k=args.k) for query in queries]
    docs, queries, dataset_name, vector_metric = oracle.validate_dataset(
        docs,
        queries,
        dataset_name,
        args.vector_metric,
    )
    stats = oracle.build_bm25_stats(docs)
    exact_results = {
        query.name: oracle.fixed_oracle(
            docs,
            query,
            stats,
            vector_metric,
        )
        for query in queries
    }

    started = time.perf_counter()
    configs: list[dict[str, Any]] = []
    partition_cache: dict[
        tuple[int, str],
        list[tuple[oracle.Document, ...]],
    ] = {}
    for block_size in args.block_sizes:
        for partition_mode in args.partition_modes:
            cache_key = (block_size, partition_mode)
            print(
                'building block partition '
                f'block_size={block_size} '
                f'partition={partition_mode}',
                flush=True,
            )
            partition_cache[cache_key] = oracle.partition_block_documents(
                docs,
                block_size,
                partition_mode,
            )
            for bound_mode in args.bound_modes:
                print(
                    'running block-bound config '
                    f'block_size={block_size} '
                    f'partition={partition_mode} '
                    f'bound={bound_mode}',
                    flush=True,
                )
                configs.append(
                    run_config(
                        docs,
                        queries,
                        stats,
                        exact_results,
                        args,
                        block_size,
                        partition_mode,
                        bound_mode,
                        partition_cache[cache_key],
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
            'block_sizes': list(args.block_sizes),
            'partition_modes': list(args.partition_modes),
            'bound_modes': list(args.bound_modes),
            'cell_count': args.cell_count,
            'pivot_count': args.pivot_count,
            'subvector_count': args.subvector_count,
            'k': args.k,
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
    payload = run_matrix(args)
    write_json(args.output, payload)
    print(json.dumps({
        'output': str(args.output),
        'elapsed_ms': payload['run']['elapsed_ms'],
        'best': payload['best'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
