#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import bm25v_segment_format as segment_format


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_segment_scan_bench.c'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/bm25v-segment-scan-current.json'
)
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_segment_scan')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build and scan a BM25v V1 binary generation segment.'
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'docs.jsonl',
        help='Document fixture JSONL used to build the segment.',
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'queries.jsonl',
        help='Query fixture JSONL used for the scan query vector.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=20000,
        help='Document count loaded from --fixture-docs.',
    )
    parser.add_argument(
        '--query-index',
        type=int,
        default=0,
        help='Zero-based query index loaded from --fixture-queries.',
    )
    parser.add_argument(
        '--all-queries',
        action='store_true',
        help='Scan every loaded query against one serialized segment.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=5,
        help='Maximum queries loaded from --fixture-queries.',
    )
    parser.add_argument(
        '--levels',
        type=int,
        default=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        help='Scalar quantization levels for the packed segment.',
    )
    parser.add_argument(
        '--generation-delta-docs',
        type=int,
        default=oracle.DEFAULT_GENERATION_DELTA_DOCS,
        help=(
            'Tail docs first modeled as delta records before compaction '
            'publishes the serialized base generation.'
        ),
    )
    parser.add_argument(
        '--generation-id',
        type=int,
        default=1,
        help='Initial generation id before compaction.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=oracle.DEFAULT_TOP_K,
        help='Top-k gate target.',
    )
    parser.add_argument(
        '--warmup',
        type=int,
        default=3,
        help='Native scanner warmup iterations.',
    )
    parser.add_argument(
        '--repeats',
        type=int,
        default=10,
        help='Native scanner timed iterations.',
    )
    parser.add_argument(
        '--cc',
        default='cc',
        help='C compiler command.',
    )
    parser.add_argument(
        '--cflags',
        default='-O3 -std=c11 -Wall -Wextra -pedantic',
        help='Compiler flags used for the benchmark binary.',
    )
    parser.add_argument(
        '--build-dir',
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help='Directory for the compiled benchmark binary and segment files.',
    )
    parser.add_argument(
        '--segment-output',
        type=Path,
        help='Optional path to keep a copy of the serialized segment.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    return parser.parse_args()


def run(
    args: list[str],
    cwd: Path = REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    )


def git_text(args: list[str]) -> str:
    try:
        completed = run(['git', *args])
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ''
    return completed.stdout.strip()


def compile_benchmark(args: argparse.Namespace, build_dir: Path) -> Path:
    binary = build_dir / 'bm25v_segment_scan_bench'
    build_dir.mkdir(parents=True, exist_ok=True)
    run(
        [
            args.cc,
            *args.cflags.split(),
            str(SOURCE),
            '-o',
            str(binary),
            '-lm',
        ]
    )
    return binary


def load_fixture(
    args: argparse.Namespace,
) -> tuple[list[oracle.Document], list[oracle.QuerySpec], str]:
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
    if (
        not args.all_queries and
        (args.query_index < 0 or args.query_index >= len(queries))
    ):
        raise ValueError('--query-index is outside the loaded query range')
    return docs, queries, dataset_name


def build_compacted_generation(
    docs: list[oracle.Document],
    args: argparse.Namespace,
) -> oracle.QuantizedVectorGeneration:
    delta_count = min(max(args.generation_delta_docs, 0), max(len(docs) - 1, 0))
    if delta_count > 0:
        base_docs = docs[:-delta_count]
        delta_docs = docs[-delta_count:]
    else:
        base_docs = docs
        delta_docs = []
    generation = oracle.build_quantized_vector_generation(
        base_docs,
        delta_docs,
        levels=args.levels,
        generation_id=args.generation_id,
    )
    return oracle.compact_quantized_vector_generation(generation)


def run_native_scan(
    binary: Path,
    segment_path: Path,
    query_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    completed = run(
        [
            str(binary),
            str(segment_path),
            str(query_path),
            str(args.k),
            str(args.warmup),
            str(args.repeats),
        ]
    )
    return json.loads(completed.stdout)


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def summarize_native_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scalar = [result['scalar'] for result in results]
    payload: dict[str, Any] = {
        'count': len(results),
        'scalar': {
            'mean_ms': mean([float(item['mean_ms']) for item in scalar]),
            'mean_candidates': mean([
                float(item['mean_candidates']) for item in scalar
            ]),
            'scan_gib_s': mean([float(item['scan_gib_s']) for item in scalar]),
            'scan_bytes_per_query': scalar[0]['scan_bytes_per_query'],
        },
    }
    simd_results = [
        result['simd']['result']
        for result in results
        if result.get('simd', {}).get('available') and
        'result' in result.get('simd', {})
    ]
    if simd_results:
        payload['simd'] = {
            'available': True,
            'name': results[0]['simd'].get('name', 'simd'),
            'mean_ms': mean([
                float(item['mean_ms']) for item in simd_results
            ]),
            'mean_candidates': mean([
                float(item['mean_candidates']) for item in simd_results
            ]),
            'scan_gib_s': mean([
                float(item['scan_gib_s']) for item in simd_results
            ]),
            'scan_bytes_per_query': (
                simd_results[0]['scan_bytes_per_query']
            ),
        }
    else:
        payload['simd'] = {
            'available': False,
            'name': results[0].get('simd', {}).get('name', 'none'),
        }
    return payload


def quality_payload(
    generation: oracle.QuantizedVectorGeneration,
    query: oracle.QuerySpec,
) -> dict[str, Any]:
    docs = oracle.generation_searchable_docs(generation)
    stats = oracle.build_bm25_stats(docs)
    fixed_exact = oracle.fixed_oracle(docs, query, stats, 'l2')
    result = oracle.generation_packed_quantized_vector_upper_gate_executor(
        generation,
        query,
        stats,
        'l2',
    )
    candidate = oracle.quantized_vector_bound_candidate(result)
    return {
        'quality': oracle.quality_metrics(fixed_exact, candidate),
        'executor': oracle.quantized_vector_bound_payload(result),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def output_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def main() -> int:
    args = parse_args()
    if segment_format.SEGMENT_HEADER_BYTES != 128:
        raise AssertionError('BM25v segment header must stay 128 bytes')
    if not SOURCE.exists():
        raise SystemExit(f'missing benchmark source: {SOURCE}')
    if shutil.which(args.cc) is None:
        raise SystemExit(f'missing C compiler: {args.cc}')

    docs, queries, dataset_name = load_fixture(args)
    if args.all_queries:
        selected_queries = queries
    else:
        selected_queries = [queries[args.query_index]]
    for query in selected_queries:
        if not query.query_vector:
            raise ValueError('selected query does not contain a vector')
        if len(query.query_vector) != len(docs[0].vector):
            raise ValueError(
                'query and document vector dimensions do not match'
            )

    with tempfile.TemporaryDirectory(
        prefix='bm25v-segment-scan-',
        dir=str(args.build_dir.parent),
    ) as temp_dir:
        build_dir = Path(temp_dir)
        generation = build_compacted_generation(docs, args)
        segment_path = build_dir / 'generation.bm25vseg'
        query_path = build_dir / 'query.f32'
        segment_header = segment_format.write_generation_segment(
            generation,
            segment_path,
        )
        kept_segment_path: Path | None = None
        if args.segment_output is not None:
            kept_segment_path = output_path(args.segment_output)
            kept_segment_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(segment_path, kept_segment_path)
        binary = compile_benchmark(args, build_dir)
        query_results = []
        for query_index, query in enumerate(selected_queries):
            segment_format.write_query_vector(query, query_path)
            native = run_native_scan(binary, segment_path, query_path, args)
            quality = quality_payload(generation, query)
            scalar_candidates = native['scalar']['mean_candidates']
            python_candidates = quality['executor']['exact_rerank_count']
            query_results.append({
                'query_name': query.name,
                'query_index': (
                    query_index if args.all_queries else args.query_index
                ),
                'native': native,
                'python_reference': quality,
                'candidate_count_delta': (
                    scalar_candidates - python_candidates
                ),
            })

    payload: dict[str, Any] = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'git_branch': git_text(['branch', '--show-current']),
        'dataset': {
            'name': dataset_name,
            'documents': len(docs),
            'query_name': selected_queries[0].name,
            'query_index': args.query_index,
            'query_count': len(selected_queries),
            'all_queries': args.all_queries,
            'vector_dim': len(docs[0].vector),
            'vector_metric': 'l2',
        },
        'segment': {
            'format': 'bm25v_segment_v1',
            'generation_id': generation.generation_id,
            'base_records': len(generation.base_index.records),
            'delta_records': len(generation.delta_docs),
            'levels': generation.base_index.levels,
            'dimensions': generation.base_index.dimensions,
            'code_bytes_per_record': (
                generation.base_index.harness_code_bytes_per_record
            ),
            'full_vector_bytes_per_record': (
                generation.base_index.full_vector_bytes_per_record
            ),
            **segment_header.to_dict(),
        },
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'system': platform.system(),
            'release': platform.release(),
            'python': platform.python_version(),
        },
    }
    if args.all_queries:
        payload['queries'] = query_results
        payload['native_aggregate'] = summarize_native_results([
            item['native'] for item in query_results
        ])
        payload['candidate_count_delta_max_abs'] = max(
            abs(item['candidate_count_delta'])
            for item in query_results
        )
    else:
        payload.update({
            'native': query_results[0]['native'],
            'python_reference': query_results[0]['python_reference'],
            'candidate_count_delta': (
                query_results[0]['candidate_count_delta']
            ),
        })
    if args.segment_output is not None and kept_segment_path is not None:
        payload['segment_output'] = str(kept_segment_path)
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
