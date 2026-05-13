#!/usr/bin/env python3
"""Run BM25v source-aware source-union correctness guards."""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SWEEP = REPO_ROOT / 'scripts' / 'benchmark_bm25v_postgres_source_union_sweep.py'
BATCH = REPO_ROOT / 'scripts' / 'benchmark_bm25v_source_union_batch.py'
DEFAULT_FIXTURE_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_dataset_cache')
DEFAULT_WORK_DIR = Path('/tmp/bm25v-source-aware-guard')
DEFAULT_CASE_NAMES = (
    'scifact5k',
    'fiqa5k',
    'scidocs5k',
    'quora5k',
    'scidocs10k-trunc1536',
)


@dataclass(frozen=True)
class GuardCase:
    name: str
    fixture_dir: Path
    docs: int

    @property
    def docs_path(self) -> Path:
        return self.fixture_dir / 'docs.jsonl'

    @property
    def queries_path(self) -> Path:
        return self.fixture_dir / 'queries.jsonl'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run the BM25v source-aware PostgreSQL source-union guard. '
            'The guard requires exact and full-oracle exact results.'
        ),
    )
    parser.add_argument(
        '--fixture-root',
        type=Path,
        default=DEFAULT_FIXTURE_ROOT,
    )
    parser.add_argument(
        '--work-dir',
        type=Path,
        default=DEFAULT_WORK_DIR,
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_WORK_DIR / 'summary.json',
    )
    parser.add_argument(
        '--cases',
        default='all',
        help=(
            'Comma-separated case names, or all. Available cases: '
            'scifact5k, fiqa5k, scidocs5k, quora5k, '
            'scidocs10k-trunc1536, plus fiqa500, scidocs500, '
            'quora500 for smoke runs.'
        ),
    )
    parser.add_argument(
        '--query-indices',
        default=None,
        help='Query indices to run. Defaults to 0-(query-limit - 1).',
    )
    parser.add_argument('--query-limit', type=int, default=25)
    parser.add_argument(
        '--query-repeats',
        type=int,
        default=None,
        help=(
            'Forwarded to the underlying PostgreSQL benchmark as --repeats. '
            'Use this for repeated SQL timing without rebuilding the fixture '
            'or generation for every outer pressure repeat.'
        ),
    )
    parser.add_argument(
        '--stream-row-cap',
        type=int,
        default=0,
        help=(
            'Optional BM25VC1 stream prefetch row cap override. Use 0 for '
            'the built-in dynamic cap.'
        ),
    )
    parser.add_argument(
        '--scheduler',
        choices=(
            'source_aware_verify',
            'source_aware_verify_tail_prefetch',
            'source_aware_verify_exact_eval',
            'source_aware_verify_half_vector',
            'source_aware_verify_tail_vector_upper',
        ),
        default='source_aware_verify',
        help='Source-aware scheduler variant to run.',
    )
    parser.add_argument(
        '--require-stream-prefetch',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Require BM25VC1 stream prewarm telemetry to be active.',
    )
    parser.add_argument(
        '--require-stream-decode',
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            'Require BM25VC1 stream decode telemetry. Defaults to true for '
            'stream-aware schedulers and false for tail-prefetch A/B runs.'
        ),
    )
    parser.add_argument('--max-load1', type=float, default=32.0)
    parser.add_argument('--min-memory-free-percent', type=float, default=25.0)
    parser.add_argument(
        '--resource-check-sleep-seconds',
        type=float,
        default=20.0,
    )
    parser.add_argument(
        '--resource-check-timeout-seconds',
        type=float,
        default=7200.0,
    )
    parser.add_argument(
        '--reuse-existing',
        action='store_true',
        help='Reuse per-case output JSON when present.',
    )
    parser.add_argument(
        '--keep-query-outputs',
        action='store_true',
        help='Keep per-query benchmark JSON beside each case output.',
    )
    parser.add_argument(
        '--reuse-database',
        action='store_true',
        help='Reuse one PostgreSQL benchmark database within each case sweep.',
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help=(
            'Use the in-process batch runner so fixture loading and compacted '
            'generation construction happen once per case.'
        ),
    )
    parser.add_argument(
        '--active-gather-only',
        action='store_true',
        help='Forward --index-source-union-active-gather-only to the runner.',
    )
    parser.add_argument(
        '--compact-proof-prefix-multiplier',
        type=float,
        default=0.0,
        help=(
            'Forward --index-source-union-compact-proof-prefix-multiplier '
            'to the runner. Use 0 to disable BM25VU5.'
        ),
    )
    parser.add_argument(
        '--split-publish-overlay',
        action='store_true',
        help='Forward --split-publish-overlay to the batch runner.',
    )
    parser.add_argument(
        '--skip-full-oracle',
        action='store_true',
        help=(
            'Batch-only performance mode: skip full fused-oracle '
            'materialization and exactness checks.'
        ),
    )
    parser.add_argument(
        '--skip-source-coverage',
        action='store_true',
        help='Batch-only performance mode: skip source coverage diagnostics.',
    )
    args = parser.parse_args()
    if args.query_limit <= 0:
        raise ValueError('--query-limit must be positive')
    if args.query_repeats is not None and args.query_repeats <= 0:
        raise ValueError('--query-repeats must be positive')
    if args.stream_row_cap < 0:
        raise ValueError('--stream-row-cap must be non-negative')
    if args.compact_proof_prefix_multiplier < 0.0:
        raise ValueError(
            '--compact-proof-prefix-multiplier must be non-negative'
        )
    if args.query_indices is None:
        args.query_indices = (
            '0' if args.query_limit == 1 else f'0-{args.query_limit - 1}'
        )
    if args.require_stream_decode is None:
        args.require_stream_decode = (
            not args.split_publish_overlay and
            args.scheduler in (
                'source_aware_verify',
                'source_aware_verify_exact_eval',
                'source_aware_verify_half_vector',
            )
        )
    if (args.skip_full_oracle or args.skip_source_coverage) and not args.batch:
        raise ValueError('skip oracle/coverage modes require --batch')
    return args


def default_cases(root: Path) -> dict[str, GuardCase]:
    return {
        'scifact5k': GuardCase(
            name='scifact5k',
            fixture_dir=root / 'bm25v_standard_5k' / 'beir-scifact-bge-m3',
            docs=5000,
        ),
        'fiqa5k': GuardCase(
            name='fiqa5k',
            fixture_dir=root / 'bm25v_standard_5k' / 'beir-fiqa-bge-m3',
            docs=5000,
        ),
        'scidocs5k': GuardCase(
            name='scidocs5k',
            fixture_dir=root / 'bm25v_standard_5k' / 'beir-scidocs-bge-m3',
            docs=5000,
        ),
        'quora5k': GuardCase(
            name='quora5k',
            fixture_dir=root / 'bm25v_standard_5k' / 'beir-quora-bge-m3',
            docs=5000,
        ),
        'scidocs10k-trunc1536': GuardCase(
            name='scidocs10k-trunc1536',
            fixture_dir=(
                root /
                'bm25v_standard_10k_trunc1536' /
                'beir-scidocs-bge-m3'
            ),
            docs=10000,
        ),
        'fiqa500': GuardCase(
            name='fiqa500',
            fixture_dir=root / 'bm25v_standard' / 'beir-fiqa-bge-m3',
            docs=500,
        ),
        'scidocs500': GuardCase(
            name='scidocs500',
            fixture_dir=root / 'bm25v_standard' / 'beir-scidocs-bge-m3',
            docs=500,
        ),
        'quora500': GuardCase(
            name='quora500',
            fixture_dir=root / 'bm25v_standard' / 'beir-quora-bge-m3',
            docs=500,
        ),
    }


def selected_cases(args: argparse.Namespace) -> list[GuardCase]:
    cases = default_cases(args.fixture_root)
    if args.cases == 'all':
        return [cases[name] for name in DEFAULT_CASE_NAMES]
    cases['scidocs10k_trunc1536'] = cases['scidocs10k-trunc1536']
    selected: list[GuardCase] = []
    for raw_name in args.cases.split(','):
        name = raw_name.strip()
        if not name:
            continue
        if name not in cases:
            raise ValueError(f'unknown guard case: {name}')
        selected.append(cases[name])
    if not selected:
        raise ValueError('at least one guard case is required')
    return selected


def ensure_case_available(case: GuardCase) -> None:
    missing = [
        str(path)
        for path in (case.docs_path, case.queries_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f'missing fixture files for {case.name}: {", ".join(missing)}'
        )


def case_output_path(args: argparse.Namespace, case: GuardCase) -> Path:
    label = args.query_indices.replace(',', '_')
    return args.work_dir / f'{case.name}-source-aware-q{label}.json'


def run_case(
    args: argparse.Namespace,
    case: GuardCase,
) -> dict[str, Any]:
    ensure_case_available(case)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    output_path = case_output_path(args, case)
    if not args.reuse_existing or not output_path.exists():
        runner = BATCH if args.batch else SWEEP
        command = [
            sys.executable,
            str(runner),
            '--query-indices',
            args.query_indices,
            '--output',
            str(output_path),
            '--max-load1',
            str(args.max_load1),
            '--min-memory-free-percent',
            str(args.min_memory_free_percent),
            '--resource-check-sleep-seconds',
            str(args.resource_check_sleep_seconds),
            '--resource-check-timeout-seconds',
            str(args.resource_check_timeout_seconds),
            '--dataset-mode',
            'fixture-jsonl',
            '--query-limit',
            str(args.query_limit),
            '--shard-forest-metadata',
            '--shard-forest-source',
            'vector-hivf',
            '--shard-selector-config',
            '32x3x8',
            '--shard-hivf-config',
            '32x3x512',
            '--index-source-union-full-vector-rerank',
            '--index-source-union-scheduler',
            args.scheduler,
            '--index-source-union-stream-prefetch-row-cap',
            str(args.stream_row_cap),
            '--fixture-docs',
            str(case.docs_path),
            '--fixture-queries',
            str(case.queries_path),
            '--docs',
            str(case.docs),
        ]
        if args.query_repeats is not None:
            command.extend(['--repeats', str(args.query_repeats)])
        if not args.skip_full_oracle:
            command.append('--fail-on-inexact')
        if args.keep_query_outputs:
            command.append('--keep-query-outputs')
        if args.reuse_database:
            command.append('--reuse-database')
        if args.active_gather_only:
            command.append('--index-source-union-active-gather-only')
        if args.compact_proof_prefix_multiplier > 0.0:
            command.extend([
                '--index-source-union-compact-proof-prefix-multiplier',
                str(args.compact_proof_prefix_multiplier),
            ])
        if args.split_publish_overlay:
            command.append('--split-publish-overlay')
        if args.skip_full_oracle:
            command.append('--skip-full-oracle')
        if args.skip_source_coverage:
            command.append('--skip-source-coverage')
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    with output_path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    return {
        'name': case.name,
        'docs': case.docs,
        'output': str(output_path),
        'summary': payload['summary'],
    }


def optional_all(values: list[Any]) -> bool | None:
    evaluated = [value for value in values if value is not None]
    if not evaluated:
        return None
    return all(bool(value) for value in evaluated)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    stop_reasons: collections.Counter[str] = collections.Counter()
    for result in results:
        stop_reasons.update(result['summary'].get('stop_reasons') or {})
    stream_prefetch_count = sum(
        1 for result in results
        if (
            (
                result['summary'].get(
                    'mean_field_term_block_stream_c_prefetched'
                ) or 0
            ) > 0
        )
    )
    stream_decode_count = sum(
        1 for result in results
        if (
            result['summary'].get(
                'mean_field_term_block_stream_c_decoded_refs'
            ) or 0
        ) > 0
    )
    return {
        'case_count': len(results),
        'all_success': all(
            result['summary'].get('all_success') for result in results
        ),
        'all_exact': optional_all([
            result['summary'].get('all_exact') for result in results
        ]),
        'all_full_oracle_exact': optional_all([
            result['summary'].get('all_full_oracle_exact')
            for result in results
        ]),
        'all_stream_decode_active': stream_decode_count == len(results),
        'all_stream_prefetch_active': stream_prefetch_count == len(results),
        'stream_decode_case_count': stream_decode_count,
        'stream_prefetch_case_count': stream_prefetch_count,
        'stop_reasons': dict(sorted(stop_reasons.items())),
        'cases': {
            result['name']: {
                'docs': result['docs'],
                'all_exact': result['summary'].get('all_exact'),
                'all_full_oracle_exact': (
                    result['summary'].get('all_full_oracle_exact')
                ),
                'stop_reasons': result['summary'].get('stop_reasons'),
                'mean_ms': result['summary'].get('mean_ms'),
                'mean_score_source_setup_ms': (
                    result['summary'].get('mean_score_source_setup_ms')
                ),
                'mean_score_source_lexical_decode_ms': (
                    result['summary'].get(
                        'mean_score_source_lexical_decode_ms'
                    )
                ),
                'mean_batch_sql_ms': (
                    result['summary'].get('mean_batch_sql_ms')
                ),
                'mean_batch_metadata_ms': (
                    result['summary'].get('mean_batch_metadata_ms')
                ),
                'mean_batch_segment_write_ms': (
                    result['summary'].get('mean_batch_segment_write_ms')
                ),
                'mean_batch_fused_payload_ms': (
                    result['summary'].get('mean_batch_fused_payload_ms')
                ),
                'mean_split_overlay_payload_bytes': (
                    result['summary'].get('mean_split_overlay_payload_bytes')
                ),
                'mean_split_estimated_publish_savings_ratio': (
                    result['summary'].get(
                        'mean_split_estimated_publish_savings_ratio'
                    )
                ),
                'mean_tail_vector_upper_compact_proof_metadata_bytes': (
                    result['summary'].get(
                        'mean_tail_vector_upper_compact_proof_metadata_bytes'
                    )
                ),
                'mean_tail_vector_upper_compact_proof_record_count': (
                    result['summary'].get(
                        'mean_tail_vector_upper_compact_proof_record_count'
                    )
                ),
                'mean_tail_vector_upper_compact_proof_compact_row_ratio': (
                    result['summary'].get(
                        'mean_tail_vector_upper_compact_proof_'
                        'compact_row_ratio'
                    )
                ),
                'mean_actual_source_prefix_sum': (
                    result['summary'].get('mean_actual_source_prefix_sum')
                ),
                'mean_bm25_bound_skippable_score_evaluations': (
                    result['summary'].get(
                        'mean_bm25_bound_skippable_score_evaluations'
                    )
                ),
                'mean_bm25_bound_cheap_threat_rows': (
                    result['summary'].get(
                        'mean_bm25_bound_cheap_threat_rows'
                    )
                ),
                'mean_bm25_bound_vector_safe_rows': (
                    result['summary'].get('mean_bm25_bound_vector_safe_rows')
                ),
                'mean_bm25_bound_exact_safe_rows': (
                    result['summary'].get('mean_bm25_bound_exact_safe_rows')
                ),
                'mean_bm25_bound_exact_threat_rows': (
                    result['summary'].get('mean_bm25_bound_exact_threat_rows')
                ),
                'mean_bm25_bound_vector_upper_cache_hits': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_cache_hits'
                    )
                ),
                'mean_bm25_bound_vector_upper_cache_misses': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_cache_misses'
                    )
                ),
                'mean_bm25_bound_vector_upper_contiguous_ranges': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_contiguous_ranges'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_unique_rows': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_unique_rows'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_contiguous_ranges': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_'
                        'contiguous_ranges'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_ms': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_ms'
                    )
                ),
                'mean_field_term_block_stream_c_prefetched': (
                    result['summary'].get(
                        'mean_field_term_block_stream_c_prefetched'
                    )
                ),
                'mean_field_term_block_stream_c_row_cap': (
                    result['summary'].get(
                        'mean_field_term_block_stream_c_row_cap'
                    )
                ),
                'mean_field_term_block_stream_c_rows': (
                    result['summary'].get(
                        'mean_field_term_block_stream_c_rows'
                    )
                ),
                'mean_field_term_block_stream_c_over_cap': (
                    result['summary'].get(
                        'mean_field_term_block_stream_c_over_cap'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_range_reads': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_range_reads'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_range_overread_rows': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_range_'
                        'overread_rows'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_rows': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_rows'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_unknown_rows': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'unknown_rows'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_unmatched_rows': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'unmatched_rows'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_multi_rows': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'multi_rows'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_label_hits': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'label_hits'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_distinct_labels': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'distinct_labels'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_label_fanout_ratio': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'label_fanout_ratio'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_read_ratio': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'read_ratio'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_proto_block_rows': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'proto_block_rows'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_proto_payload_blocks': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'proto_payload_blocks'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_proto_label_blocks': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'proto_label_blocks'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_proto_read_estimate': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'proto_read_estimate'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_proto_read_gain': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'proto_read_gain'
                    )
                ),
                'mean_bm25_bound_vector_upper_prefetch_field_term_proto_storage_ratio': (
                    result['summary'].get(
                        'mean_bm25_bound_vector_upper_prefetch_field_term_'
                        'proto_storage_ratio'
                    )
                ),
                'mean_field_term_block_metadata_bytes': (
                    result['summary'].get(
                        'mean_field_term_block_metadata_bytes'
                    )
                ),
                'mean_field_term_block_metadata_block_refs': (
                    result['summary'].get(
                        'mean_field_term_block_metadata_block_refs'
                    )
                ),
                'mean_field_term_block_metadata_block_ref_bytes': (
                    result['summary'].get(
                        'mean_field_term_block_metadata_block_ref_bytes'
                    )
                ),
                'mean_field_term_block_query_metadata_bytes': (
                    result['summary'].get(
                        'mean_field_term_block_query_metadata_bytes'
                    )
                ),
                'mean_field_term_block_query_metadata_block_refs': (
                    result['summary'].get(
                        'mean_field_term_block_query_metadata_block_refs'
                    )
                ),
                'mean_field_term_block_query_metadata_bytes_to_global_ratio': (
                    result['summary'].get(
                        'mean_field_term_block_query_metadata_bytes_to_global_'
                        'ratio'
                    )
                ),
                'mean_field_term_block_query_metadata_best_single_layout_bytes': (
                    result['summary'].get(
                        'mean_field_term_block_query_metadata_best_single_'
                        'layout_bytes'
                    )
                ),
                'mean_field_term_block_query_metadata_best_single_layout_ratio': (
                    result['summary'].get(
                        'mean_field_term_block_query_metadata_best_single_'
                        'layout_ratio'
                    )
                ),
                'mean_field_term_block_stream_metadata_bytes': (
                    result['summary'].get(
                        'mean_field_term_block_stream_metadata_bytes'
                    )
                ),
                'mean_field_term_block_stream_metadata_block_refs': (
                    result['summary'].get(
                        'mean_field_term_block_stream_metadata_block_refs'
                    )
                ),
                'mean_field_term_block_stream_metadata_stream_to_fixed_ref_ratio': (
                    result['summary'].get(
                        'mean_field_term_block_stream_metadata_stream_to_'
                        'fixed_ref_ratio'
                    )
                ),
                'mean_field_term_block_stream_query_metadata_bytes': (
                    result['summary'].get(
                        'mean_field_term_block_stream_query_metadata_bytes'
                    )
                ),
                'mean_field_term_block_stream_query_metadata_best_bytes': (
                    result['summary'].get(
                        'mean_field_term_block_stream_query_metadata_best_bytes'
                    )
                ),
                'mean_field_term_block_stream_query_metadata_best_global_ratio': (
                    result['summary'].get(
                        'mean_field_term_block_stream_query_metadata_best_'
                        'global_ratio'
                    )
                ),
                'mean_field_term_block_stream_c_matched_labels': (
                    result['summary'].get(
                        'mean_field_term_block_stream_c_matched_labels'
                    )
                ),
                'mean_field_term_block_stream_c_decoded_refs': (
                    result['summary'].get(
                        'mean_field_term_block_stream_c_decoded_refs'
                    )
                ),
                'mean_field_term_block_stream_c_decoded_bytes': (
                    result['summary'].get(
                        'mean_field_term_block_stream_c_decoded_bytes'
                    )
                ),
                'mean_field_term_compact_layout_coverage_ratio': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_coverage_ratio'
                    )
                ),
                'mean_field_term_compact_layout_read_estimate': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_read_estimate'
                    )
                ),
                'mean_field_term_compact_layout_read_gain': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_read_gain'
                    )
                ),
                'mean_field_term_compact_layout_storage_ratio': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_storage_ratio'
                    )
                ),
                'mean_field_term_naive_label_layout_read_estimate': (
                    result['summary'].get(
                        'mean_field_term_naive_label_layout_read_estimate'
                    )
                ),
                'mean_field_term_naive_label_layout_read_gain': (
                    result['summary'].get(
                        'mean_field_term_naive_label_layout_read_gain'
                    )
                ),
                'mean_field_term_naive_label_layout_storage_ratio': (
                    result['summary'].get(
                        'mean_field_term_naive_label_layout_storage_ratio'
                    )
                ),
                'mean_field_term_compact_layout_best_block_rows': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_best_block_rows'
                    )
                ),
                'mean_field_term_compact_layout_best_pointer_bytes': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_best_pointer_bytes'
                    )
                ),
                'mean_field_term_compact_layout_best_read_estimate': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_best_read_estimate'
                    )
                ),
                'mean_field_term_compact_layout_best_read_gain': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_best_read_gain'
                    )
                ),
                'mean_field_term_compact_layout_best_overread_ratio': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_best_overread_ratio'
                    )
                ),
                'mean_field_term_compact_layout_best_storage_ratio': (
                    result['summary'].get(
                        'mean_field_term_compact_layout_best_storage_ratio'
                    )
                ),
                'mean_exact_score_evaluations': (
                    result['summary'].get('mean_exact_score_evaluations')
                ),
                'mean_source_union_probe_bound_checked_rows': (
                    result['summary'].get(
                        'mean_source_union_probe_bound_checked_rows'
                    )
                ),
                'mean_source_union_probe_bound_skipped_rows': (
                    result['summary'].get(
                        'mean_source_union_probe_bound_skipped_rows'
                    )
                ),
                'mean_source_union_probe_bound_vector_upper_cache_hits': (
                    result['summary'].get(
                        'mean_source_union_probe_bound_'
                        'vector_upper_cache_hits'
                    )
                ),
                'mean_source_union_probe_bound_vector_upper_cache_misses': (
                    result['summary'].get(
                        'mean_source_union_probe_bound_'
                        'vector_upper_cache_misses'
                    )
                ),
                'mean_source_union_probe_bound_ms': (
                    result['summary'].get('mean_source_union_probe_bound_ms')
                ),
                'output': result['output'],
            }
            for result in results
        },
    }


def main() -> int:
    args = parse_args()
    results = [run_case(args, case) for case in selected_cases(args)]
    summary = summarize(results)
    payload = {
        'query_indices': args.query_indices,
        'query_limit': args.query_limit,
        'query_repeats': args.query_repeats,
        'scheduler': args.scheduler,
        'stream_row_cap': args.stream_row_cap,
        'require_stream_decode': args.require_stream_decode,
        'require_stream_prefetch': args.require_stream_prefetch,
        'summary': summary,
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print(json.dumps(summary, indent=2, sort_keys=True))
    exact_failed = summary['all_exact'] is False
    full_oracle_failed = summary['all_full_oracle_exact'] is False
    if not args.skip_full_oracle:
        exact_failed = exact_failed or summary['all_exact'] is None
        full_oracle_failed = (
            full_oracle_failed or
            summary['all_full_oracle_exact'] is None
        )
    if (
        not summary['all_success'] or
        exact_failed or
        full_oracle_failed or
        (
            args.require_stream_decode and
            not summary['all_stream_decode_active']
        ) or
        (
            args.require_stream_prefetch and
            not summary['all_stream_prefetch_active']
        )
    ):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
