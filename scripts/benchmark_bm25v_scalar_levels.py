#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/bm25v-scalar-level-sweep-current.json'
)
DEFAULT_LEVELS = '32,64,128,256'
SEGMENT_HEADER_BYTES = 128


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep BM25v scalar quantization levels on a fixture.'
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
        default=20000,
        help='Document count loaded from --fixture-docs.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=5,
        help='Maximum query count loaded from --fixture-queries.',
    )
    parser.add_argument(
        '--levels',
        default=DEFAULT_LEVELS,
        help='Comma-separated scalar quantization level counts.',
    )
    parser.add_argument(
        '--generation-delta-docs',
        type=int,
        default=oracle.DEFAULT_GENERATION_DELTA_DOCS,
        help='Tail docs first modeled as delta before compaction.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=oracle.DEFAULT_TOP_K,
        help='Top-k gate target.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    return parser.parse_args()


def git_text(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ['git', *args],
            cwd=REPO_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ''
    return completed.stdout.strip()


def parse_levels(raw_value: str) -> list[int]:
    levels = [int(item.strip()) for item in raw_value.split(',') if item]
    if not levels:
        raise ValueError('at least one level count is required')
    if any(level < 2 or level > 256 for level in levels):
        raise ValueError('scalar levels must be in the range 2..256')
    return levels


def segment_bytes(
    records: int,
    dimensions: int,
    code_bytes_per_record: int,
) -> int:
    return (
        SEGMENT_HEADER_BYTES +
        dimensions * 4 +
        dimensions * 4 +
        records * 4 +
        records * 8 +
        records * code_bytes_per_record
    )


def build_compacted_generation(
    docs: list[oracle.Document],
    levels: int,
    delta_docs: int,
) -> oracle.QuantizedVectorGeneration:
    delta_count = min(max(delta_docs, 0), max(len(docs) - 1, 0))
    if delta_count > 0:
        base_docs = docs[:-delta_count]
        tail_docs = docs[-delta_count:]
    else:
        base_docs = docs
        tail_docs = []
    generation = oracle.build_quantized_vector_generation(
        base_docs,
        tail_docs,
        levels=levels,
        generation_id=1,
    )
    return oracle.compact_quantized_vector_generation(generation)


def evaluate_level(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    levels: int,
    delta_docs: int,
) -> dict[str, Any]:
    generation = build_compacted_generation(docs, levels, delta_docs)
    searchable_docs = oracle.generation_searchable_docs(generation)
    stats = oracle.build_bm25_stats(searchable_docs)
    metrics: list[dict[str, Any]] = []
    results: list[oracle.QuantizedVectorBoundResult] = []
    latencies: list[float] = []

    for query in queries:
        fixed_exact = oracle.fixed_oracle(searchable_docs, query, stats, 'l2')
        result = oracle.generation_packed_quantized_vector_upper_gate_executor(
            generation,
            query,
            stats,
            'l2',
        )
        candidate = oracle.quantized_vector_bound_candidate(result)
        metrics.append(oracle.quality_metrics(fixed_exact, candidate))
        results.append(result)
        latencies.append(result.elapsed_ms)

    index = generation.base_index
    records = len(index.records)
    bitpacked_bytes = segment_bytes(
        records,
        index.dimensions,
        index.code_bytes_per_record,
    )
    byte_segment_bytes = segment_bytes(
        records,
        index.dimensions,
        index.harness_code_bytes_per_record,
    )
    return {
        'levels': levels,
        'query': oracle.summarize_latencies(latencies),
        'quality': oracle.aggregate_quality(metrics),
        'executor': oracle.aggregate_quantized_vector_bound_executor(results),
        'certification': oracle.aggregate_quantized_vector_bound_certification(
            results,
            metrics,
        ),
        'metadata': {
            'records': records,
            'dimensions': index.dimensions,
            'build_ms': generation.build_ms,
            'generation_id': generation.generation_id,
            'code_bytes_per_record_bitpacked': index.code_bytes_per_record,
            'code_bytes_per_record_byte_segment': (
                index.harness_code_bytes_per_record
            ),
            'full_vector_bytes_per_record': index.full_vector_bytes_per_record,
            'estimated_bitpacked_segment_bytes': bitpacked_bytes,
            'estimated_byte_segment_bytes': byte_segment_bytes,
            'estimated_full_vector_bytes': (
                records * index.full_vector_bytes_per_record
            ),
        },
    }


def add_relative_metrics(results: list[dict[str, Any]]) -> None:
    by_level = {int(result['levels']): result for result in results}
    baseline = by_level.get(256) or results[-1]
    base_candidates = baseline['executor']['mean_exact_rerank_count']
    base_bitpacked = baseline['metadata']['estimated_bitpacked_segment_bytes']
    base_byte = baseline['metadata']['estimated_byte_segment_bytes']
    for result in results:
        candidates = result['executor']['mean_exact_rerank_count']
        bitpacked = result['metadata']['estimated_bitpacked_segment_bytes']
        byte_segment = result['metadata']['estimated_byte_segment_bytes']
        result['relative_to_256'] = {
            'exact_rerank_ratio': candidates / base_candidates,
            'bitpacked_segment_size_ratio': bitpacked / base_bitpacked,
            'byte_segment_size_ratio': byte_segment / base_byte,
        }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    levels = parse_levels(args.levels)
    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    if not docs:
        raise ValueError('fixture did not load any documents')
    if not queries:
        raise ValueError('fixture did not load any queries')
    if any(not query.query_vector for query in queries):
        raise ValueError('all queries must include vectors')

    results = [
        evaluate_level(docs, queries, level, args.generation_delta_docs)
        for level in levels
    ]
    add_relative_metrics(results)
    payload: dict[str, Any] = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'git_branch': git_text(['branch', '--show-current']),
        'dataset': {
            'name': dataset_name,
            'documents': len(docs),
            'queries': len(queries),
            'vector_dim': len(docs[0].vector),
            'vector_metric': 'l2',
        },
        'parameters': {
            'levels': levels,
            'k': args.k,
            'generation_delta_docs': args.generation_delta_docs,
            'segment_header_bytes': SEGMENT_HEADER_BYTES,
        },
        'results': results,
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'system': platform.system(),
            'release': platform.release(),
            'python': platform.python_version(),
        },
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
