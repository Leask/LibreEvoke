#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import shutil
import struct
import subprocess
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_hivf_quantized_gate as hivf_quantized
import benchmark_bm25v_oracle as oracle
import bm25v_segment_format as segment_format


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_segment_scan_bench.c'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-hivf-native-subset-gist1m-current.json'
)
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_hivf_native_subset')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark native scalar-quantized scan over hIVF subsets.',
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
        default=tuple(hivf.parse_config(item) for item in ('32x3x8',)),
        help='Comma-separated branchxdepthxleaf_size configs.',
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=1,
        help='Lloyd refinement iterations per hIVF node.',
    )
    parser.add_argument(
        '--levels',
        type=int,
        default=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        help='Scalar quantization levels.',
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
        help='Directory for temporary native benchmark artifacts.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='Output JSON path.',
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


def build_generation(
    docs: list[oracle.Document],
    levels: int,
) -> oracle.QuantizedVectorGeneration:
    return oracle.build_quantized_vector_generation(
        docs,
        delta_docs=[],
        deleted_doc_ids=set(),
        levels=levels,
        generation_id=1,
    )


def write_subset(path: Path, indexes: tuple[int, ...]) -> None:
    path.write_bytes(struct.pack(f'<{len(indexes)}I', *indexes))


def python_subset_gate_count(
    generation: oracle.QuantizedVectorGeneration,
    query: oracle.QuerySpec,
    indexes: tuple[int, ...],
) -> int:
    lowers: list[float] = []
    uppers: list[float] = []
    for index in indexes:
        record = generation.base_index.records[index]
        lower, upper = oracle.quantized_l2_bounds(record, query.query_vector)
        lowers.append(lower)
        uppers.append(upper)
    if not uppers:
        return 0
    gate_index = min(query.k, len(uppers)) - 1
    gate = sorted(uppers)[gate_index]
    return sum(1 for lower in lowers if lower <= gate)


def run_native_subset(
    binary: Path,
    segment_path: Path,
    query_path: Path,
    subset_path: Path,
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
            str(subset_path),
        ]
    )
    return json.loads(completed.stdout)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_native(results: list[dict[str, Any]]) -> dict[str, Any]:
    scalar = [result['scalar'] for result in results]
    payload: dict[str, Any] = {
        'scalar': {
            'mean_ms': mean([float(item['mean_ms']) for item in scalar]),
            'mean_candidates': mean([
                float(item['mean_candidates']) for item in scalar
            ]),
            'scan_gib_s': mean([float(item['scan_gib_s']) for item in scalar]),
            'mean_scan_bytes_per_query': mean([
                float(item['scan_bytes_per_query']) for item in scalar
            ]),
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
            'mean_scan_bytes_per_query': mean([
                float(item['scan_bytes_per_query'])
                for item in simd_results
            ]),
        }
    else:
        payload['simd'] = {
            'available': False,
            'name': results[0].get('simd', {}).get('name', 'none'),
        }
    return payload


def run_config(
    config: hivf.HivfConfig,
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    generation: oracle.QuantizedVectorGeneration,
    binary: Path,
    segment_path: Path,
    query_path: Path,
    subset_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    print(
        f'building hIVF native-subset config={hivf.config_label(config)}',
        flush=True,
    )
    index = hivf.build_hivf_index(docs, config, args.iterations)
    stats = oracle.build_bm25_stats(docs)
    query_payloads: list[dict[str, Any]] = []
    native_results: list[dict[str, Any]] = []
    deltas: list[float] = []
    for query_index, query in enumerate(queries):
        segment_format.write_query_vector(query, query_path)
        reference = hivf_quantized.query_hivf_quantized(
            index,
            generation.base_index,
            query,
        )
        fixed_exact = oracle.fixed_oracle(docs, query, stats, 'l2')
        quality = oracle.quality_metrics(
            fixed_exact,
            hivf_quantized.result_candidate(reference),
        )
        write_subset(subset_path, reference.bounded_doc_indexes)
        python_subset_candidates = python_subset_gate_count(
            generation,
            query,
            reference.bounded_doc_indexes,
        )
        native = run_native_subset(
            binary,
            segment_path,
            query_path,
            subset_path,
            args,
        )
        native_results.append(native)
        scalar_candidates = float(native['scalar']['mean_candidates'])
        delta = scalar_candidates - float(python_subset_candidates)
        deltas.append(delta)
        query_payloads.append({
            'query_index': query_index,
            'query_name': query.name,
            'subset_records': len(reference.bounded_doc_indexes),
            'python_reference': {
                'exact_docs_scored': reference.exact_docs_scored,
                'quantized_docs_bounded': reference.quantized_docs_bounded,
                'subset_gate_candidates': python_subset_candidates,
                'quality': quality,
            },
            'native': native,
            'candidate_count_delta': delta,
        })

    return {
        'config': {
            'label': hivf.config_label(config),
            'branch_factor': config.branch_factor,
            'max_depth': config.max_depth,
            'leaf_size': config.leaf_size,
            'iterations': args.iterations,
        },
        'metadata': {
            'hivf_build_ms': index.build_ms,
            'nodes_total': index.root.subtree_node_count,
            'leaves_total': index.root.leaf_count,
        },
        'native_aggregate': aggregate_native(native_results),
        'candidate_count_delta_max_abs': max(abs(delta) for delta in deltas),
        'queries': query_payloads,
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
    if shutil.which(args.cc) is None:
        raise SystemExit(f'missing C compiler: {args.cc}')

    docs, queries, dataset_name, vector_metric = load_vector_only_fixture(args)
    with tempfile.TemporaryDirectory(
        prefix='bm25v-hivf-native-subset-',
        dir=str(args.build_dir.parent),
    ) as temp_dir:
        build_dir = Path(temp_dir)
        binary = compile_benchmark(args, build_dir)
        generation = build_generation(docs, args.levels)
        segment_path = build_dir / 'generation.bm25vseg'
        query_path = build_dir / 'query.f32'
        subset_path = build_dir / 'subset.u32'
        header = segment_format.write_generation_segment(
            generation,
            segment_path,
        )
        started = time.perf_counter()
        configs = [
            run_config(
                config,
                docs,
                queries,
                generation,
                binary,
                segment_path,
                query_path,
                subset_path,
                args,
            )
            for config in args.configs
        ]

    payload: dict[str, Any] = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'elapsed_ms': (time.perf_counter() - started) * 1000.0,
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'git_branch': git_text(['branch', '--show-current']),
        'dataset': {
            'name': dataset_name,
            'documents': len(docs),
            'queries': len(queries),
            'vector_dim': len(docs[0].vector),
            'vector_metric': vector_metric,
        },
        'segment': {
            'format': 'bm25v_segment_v1',
            'generation_id': generation.generation_id,
            'base_records': len(generation.base_index.records),
            'levels': generation.base_index.levels,
            'dimensions': generation.base_index.dimensions,
            'code_bytes_per_record': (
                generation.base_index.harness_code_bytes_per_record
            ),
            'full_vector_bytes_per_record': (
                generation.base_index.full_vector_bytes_per_record
            ),
            **header.to_dict(),
        },
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'system': platform.system(),
            'release': platform.release(),
            'python': platform.python_version(),
        },
        'configs': configs,
    }
    write_json(args.output, payload)
    print(json.dumps({
        'output': str(args.output),
        'configs': [
            {
                'label': item['config']['label'],
                'native_aggregate': item['native_aggregate'],
                'candidate_count_delta_max_abs': (
                    item['candidate_count_delta_max_abs']
                ),
            }
            for item in configs
        ],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
