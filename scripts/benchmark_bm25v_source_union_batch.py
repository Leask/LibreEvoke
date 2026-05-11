#!/usr/bin/env python3
"""Run BM25v source-union queries with one in-process fixture build."""

from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_postgres_segment as segment_bench
import benchmark_bm25v_postgres_source_union_sweep as sweep
import bm25v_segment_format as segment_format
import test_bm25v_postgres_diagnostic as pgdiag


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-source-union-batch-current.json'
)


@dataclass(frozen=True)
class FixtureState:
    documents: list[oracle.Document]
    queries: list[oracle.QuerySpec]
    dataset_name: str
    generation: oracle.QuantizedVectorGeneration
    vector_hivf_cache: (
        segment_bench.VectorHivfShardForestCache | None
    )


def parse_segment_args(raw_args: list[str]) -> argparse.Namespace:
    old_argv = sys.argv
    sys.argv = [
        str(REPO_ROOT / 'scripts' / 'benchmark_bm25v_postgres_segment.py'),
        *raw_args,
    ]
    try:
        return segment_bench.parse_args()
    finally:
        sys.argv = old_argv


def parse_args() -> tuple[argparse.Namespace, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=(
            'Run source-union BM25v diagnostics across multiple query '
            'indices while reusing the loaded fixture and compacted '
            'generation in one Python process.'
        ),
    )
    parser.add_argument('--query-indices', default='0-4')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        '--keep-query-outputs',
        action='store_true',
        help='Keep per-query JSON payloads beside the aggregate output.',
    )
    parser.add_argument(
        '--keep-segment-dirs',
        action='store_true',
        help='Keep per-query serialized segment directories.',
    )
    parser.add_argument(
        '--fail-on-inexact',
        action='store_true',
        help='Exit with status 2 when any source-union exactness guard fails.',
    )
    parser.add_argument('--max-load1', type=float, default=0.0)
    parser.add_argument('--min-memory-free-percent', type=float, default=0.0)
    parser.add_argument('--resource-check-sleep-seconds', type=float, default=30.0)
    parser.add_argument('--resource-check-timeout-seconds', type=float, default=0.0)
    parser.add_argument(
        '--reuse-database',
        action='store_true',
        help=(
            'Accepted for CLI parity with the sweep runner. Batch mode always '
            'reuses one benchmark database for the whole case.'
        ),
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the benchmark database in place after the batch run.',
    )
    args, segment_raw_args = parser.parse_known_args()
    segment_args = parse_segment_args(segment_raw_args)
    segment_args.index_source_union_diagnostic = True
    segment_args.reuse_database = True
    segment_args.keep_database = True
    return args, segment_args


def validate_segment_args(args: argparse.Namespace) -> None:
    if args.dataset_mode != 'fixture-jsonl':
        raise ValueError('batch source-union harness requires fixture-jsonl')
    if args.segment_block_size <= 0:
        raise ValueError('--segment-block-size must be positive')
    if args.index_source_union_stream_prefetch_row_cap < 0:
        raise ValueError(
            '--index-source-union-stream-prefetch-row-cap must be non-negative'
        )
    if not args.shard_forest_metadata:
        raise ValueError('batch source-union harness requires shard metadata')
    if args.shard_forest_source == 'diagnostic-halves':
        raise ValueError(
            'source-union diagnostics require vector-hivf or '
            'field-term-family-hivf shard metadata'
        )
    if not args.index_source_union_full_vector_rerank:
        raise ValueError(
            'batch source-union harness expects full-vector rerank metadata'
        )


def load_fixture_state(args: argparse.Namespace) -> FixtureState:
    documents, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    if not documents:
        raise ValueError('fixture did not load any documents')
    if not queries:
        raise ValueError('fixture did not load any queries')
    generation = segment_bench.build_compacted_generation(
        segment_bench.partition_documents(documents, args),
        args,
    )
    vector_hivf_cache = (
        segment_bench.build_vector_hivf_shard_forest_cache(generation, args)
        if (
            args.shard_forest_metadata and
            args.shard_forest_source == 'vector-hivf'
        )
        else None
    )
    return FixtureState(
        documents=documents,
        queries=queries,
        dataset_name=dataset_name,
        generation=generation,
        vector_hivf_cache=vector_hivf_cache,
    )


def query_segment_args(
    base_args: argparse.Namespace,
    query_index: int,
) -> argparse.Namespace:
    args = argparse.Namespace(**copy.deepcopy(vars(base_args)))
    args.query_index = query_index
    return args


def write_query_segment(
    root: Path,
    state: FixtureState,
    query_index: int,
    args: argparse.Namespace,
) -> tuple[
    Path,
    oracle.QuerySpec,
    dict[str, Any],
    segment_bench.FusedDiagnosticPayload | None,
]:
    if query_index < 0 or query_index >= len(state.queries):
        raise ValueError(f'query-index {query_index} is outside loaded range')
    if not state.documents:
        raise ValueError('fixture did not load any documents')

    query_spec = state.queries[query_index]
    if not query_spec.query_vector:
        raise ValueError(f'query-index {query_index} has no query vector')
    if len(query_spec.query_vector) != len(state.documents[0].vector):
        raise ValueError('query and document vector dimensions do not match')

    segment_path = root / 'generation.bm25vseg'
    score_query = (
        query_spec
        if segment_bench.needs_generation_fusion_metadata(args)
        else None
    )
    if state.vector_hivf_cache is not None:
        shard_forest = (
            segment_bench.build_vector_hivf_shard_forest_from_cache(
                state.vector_hivf_cache,
                state.generation,
                args,
                score_query,
            )
        )
    else:
        shard_forest = segment_bench.optional_shard_forest_metadata(
            state.generation,
            args,
            state.queries,
            score_query,
        )
    segment_format.write_generation_segment(
        state.generation,
        segment_path,
        block_size=args.segment_block_size,
        record_order=shard_forest.record_order,
        shard_forest_metadata=shard_forest.metadata,
    )
    fused = (
        segment_bench.build_fused_diagnostic_payload(
            segment_path,
            state.generation,
            query_spec,
            shard_forest.record_order,
            state.queries,
            args,
        )
        if segment_bench.needs_generation_fusion_metadata(args)
        else None
    )
    dataset = {
        'mode': 'fixture-jsonl',
        'name': state.dataset_name,
        'documents': len(state.documents),
        'query_count': len(state.queries),
        'query_index': query_index,
        'query_name': query_spec.name,
        'vector_dim': len(state.documents[0].vector),
        'segment_partition_mode': args.segment_partition_mode,
        'shard_forest': shard_forest.summary,
        'query_labels': segment_bench.field_term_query_labels(query_spec),
    }
    return segment_path, query_spec, dataset, fused


def query_payload(
    query_index: int,
    dataset: dict[str, Any],
    sql_result: dict[str, Any],
    args: argparse.Namespace,
    started_at: float,
) -> dict[str, Any]:
    source_union = sql_result.get('index_source_union_diagnostic')
    source_union_success = (
        source_union is not None and
        int(source_union.get('candidate_count', 0)) > 0 and
        source_union.get('source_summary') is not None
    )
    return {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': started_at,
        'git_branch': segment_bench.git_text(['branch', '--show-current']),
        'git_commit': segment_bench.git_text(['rev-parse', 'HEAD']),
        'parameters': {
            'dataset_mode': args.dataset_mode,
            'docs': args.docs,
            'generation_delta_docs': args.generation_delta_docs,
            'k': args.k,
            'levels': args.levels,
            'query_index': query_index,
            'query_limit': args.query_limit,
            'repeats': args.repeats,
            'segment_block_size': args.segment_block_size,
            'segment_partition_mode': args.segment_partition_mode,
            'shard_forest_metadata': args.shard_forest_metadata,
            'shard_forest_source': args.shard_forest_source,
            'index_source_union_scheduler': (
                args.index_source_union_scheduler
            ),
            'index_source_union_stream_prefetch_row_cap': (
                args.index_source_union_stream_prefetch_row_cap
            ),
        },
        'dataset': dataset,
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python': platform.python_version(),
            'release': platform.release(),
            'system': platform.system(),
        },
        'sql': sql_result,
        'selector_quality': segment_bench.selector_quality_summary(
            sql_result
        ),
        'success': source_union_success,
    }


def run_query(
    target: str,
    state: FixtureState,
    query_index: int,
    base_args: argparse.Namespace,
    output_dir: Path,
    keep_outputs: bool,
    keep_segment_dirs: bool,
) -> dict[str, Any]:
    args = query_segment_args(base_args, query_index)
    context = None
    if keep_segment_dirs:
        segment_dir = output_dir / f'segment-query-{query_index}'
        segment_dir.mkdir(parents=True, exist_ok=True)
    else:
        context = tempfile.TemporaryDirectory()
        segment_dir = Path(context.name)

    try:
        segment_path, query_spec, dataset, fused = write_query_segment(
            segment_dir,
            state,
            query_index,
            args,
        )
        started_at = time.time()
        sql_result = segment_bench.run_sql(
            target,
            segment_path,
            query_spec.query_vector,
            dataset.get('query_labels', []),
            fused,
            args,
        )
        payload = query_payload(
            query_index,
            dataset,
            sql_result,
            args,
            started_at,
        )
        query_output = output_dir / f'source-union-query-{query_index}.json'
        if keep_outputs:
            segment_bench.write_json(query_output, payload)
        else:
            query_output.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + '\n',
                encoding='utf-8',
            )
        result = sweep.load_source_union(query_output)
        if not keep_outputs:
            query_output.unlink()
        return result
    finally:
        if context is not None:
            context.cleanup()


def main() -> int:
    args, segment_args = parse_args()
    validate_segment_args(segment_args)
    query_indices = sweep.parse_query_indices(args.query_indices)
    state = load_fixture_state(segment_args)
    if max(query_indices) >= len(state.queries):
        raise ValueError('query-indices exceed loaded --query-limit')

    target = pgdiag.target_dsn(
        segment_args.admin_dsn,
        segment_args.database,
    )
    segment_bench.ensure_database(segment_args.admin_dsn, segment_args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    query_output_dir = args.output.with_suffix('').parent / (
        args.output.stem + '-queries'
    )
    query_output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    try:
        for query_index in query_indices:
            sweep.wait_for_resource_gate(args, query_index)
            results.append(
                run_query(
                    target,
                    state,
                    query_index,
                    segment_args,
                    query_output_dir,
                    args.keep_query_outputs,
                    args.keep_segment_dirs,
                )
            )
    finally:
        if not args.keep_database:
            pgdiag.cleanup_database(segment_args.admin_dsn, segment_args.database)

    summary = sweep.summarize(results)
    payload = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'git_branch': segment_bench.git_text(['branch', '--show-current']),
        'git_commit': segment_bench.git_text(['rev-parse', 'HEAD']),
        'query_indices': query_indices,
        'query_output_dir': str(query_output_dir),
        'batch_harness': {
            'fixture_loaded_once': True,
            'generation_built_once': True,
            'vector_hivf_static_metadata_cached': (
                state.vector_hivf_cache is not None
            ),
            'query_specific_segment_metadata': True,
            'wall_seconds': time.perf_counter() - started,
        },
        'queries': results,
        'summary': summary,
    }
    segment_bench.write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.fail_on_inexact and (
        not summary.get('all_success') or
        not summary.get('all_exact') or
        not summary.get('all_full_oracle_exact')
    ):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
