#!/usr/bin/env python3
"""Run and summarize BM25v source-aware pressure guards."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
GUARD = REPO_ROOT / 'scripts' / 'test_bm25v_source_aware_guard.py'
DEFAULT_WORK_DIR = Path('/tmp/bm25v-source-aware-pressure')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run BM25v source-aware pressure guards case-by-case and emit '
            'machine-readable plus Markdown efficiency summaries.'
        ),
    )
    parser.add_argument('--cases', default='quora5k,scidocs10k-trunc1536')
    parser.add_argument('--query-limit', type=int, default=25)
    parser.add_argument('--query-indices', default=None)
    parser.add_argument(
        '--query-repeats',
        type=int,
        default=None,
        help=(
            'Repeat SQL query timing inside each batch case without rebuilding '
            'the fixture/generation. This is different from --repeat, which '
            'reruns the entire case in isolated directories.'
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
    )
    parser.add_argument('--stream-row-cap', type=int, default=0)
    parser.add_argument('--fixture-root', type=Path, default=None)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_WORK_DIR / 'summary.json',
    )
    parser.add_argument(
        '--report',
        type=Path,
        default=DEFAULT_WORK_DIR / 'summary.md',
    )
    parser.add_argument('--max-load1', type=float, default=28.0)
    parser.add_argument('--min-memory-free-percent', type=float, default=25.0)
    parser.add_argument('--resource-check-sleep-seconds', type=float, default=15.0)
    parser.add_argument(
        '--resource-check-timeout-seconds',
        type=float,
        default=7200.0,
    )
    parser.add_argument('--reuse-existing', action='store_true')
    parser.add_argument('--keep-query-outputs', action='store_true')
    parser.add_argument(
        '--reuse-database',
        action='store_true',
        help='Reuse one PostgreSQL benchmark database within each case sweep.',
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help=(
            'Use the in-process batch runner so each case reuses one fixture '
            'load and compacted generation build.'
        ),
    )
    parser.add_argument(
        '--active-gather-only',
        action='store_true',
        help='Forward --active-gather-only to the guard runner.',
    )
    parser.add_argument(
        '--split-publish-overlay',
        action='store_true',
        help='Forward --split-publish-overlay to the batch guard runner.',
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
    parser.add_argument(
        '--repeat',
        type=int,
        default=1,
        help=(
            'Run each case multiple times in isolated repeat directories and '
            'aggregate mean/median metrics. Use this on noisy developer hosts.'
        ),
    )
    parser.add_argument(
        '--require-stream-decode',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        '--require-stream-prefetch',
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        '--verbose-guard-output',
        action='store_true',
        help='Print child guard output even when the case succeeds.',
    )
    parser.add_argument(
        '--baseline-case-output',
        action='append',
        default=[],
        metavar='CASE=PATH',
        help=(
            'Optional baseline per-case output JSON. May be repeated. '
            'Example: scidocs10k-trunc1536=/tmp/old.json'
        ),
    )
    parser.add_argument(
        '--case-output',
        action='append',
        default=[],
        metavar='CASE=PATH',
        help=(
            'Summarize an existing per-case output JSON instead of running '
            'that case. May be repeated.'
        ),
    )
    args = parser.parse_args()
    if args.query_limit <= 0:
        raise ValueError('--query-limit must be positive')
    if args.query_repeats is not None and args.query_repeats <= 0:
        raise ValueError('--query-repeats must be positive')
    if args.stream_row_cap < 0:
        raise ValueError('--stream-row-cap must be non-negative')
    if args.repeat <= 0:
        raise ValueError('--repeat must be positive')
    if (args.skip_full_oracle or args.skip_source_coverage) and not args.batch:
        raise ValueError('skip oracle/coverage modes require --batch')
    return args


def split_cases(raw_cases: str) -> list[str]:
    cases: list[str] = []
    seen: set[str] = set()
    for raw_case in raw_cases.split(','):
        case = raw_case.strip()
        if case and case not in seen:
            seen.add(case)
            cases.append(case)
    if not cases:
        raise ValueError('at least one case is required')
    return cases


def parse_path_map(raw_items: list[str], flag: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for item in raw_items:
        if '=' not in item:
            raise ValueError(f'{flag} must use CASE=PATH syntax')
        case, raw_path = item.split('=', 1)
        case = case.strip()
        if not case:
            raise ValueError(f'{flag} case name must not be empty')
        paths[case] = Path(raw_path).expanduser()
    return paths


def load_case_output(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def compact_case_output(path: Path) -> dict[str, Any]:
    payload = load_case_output(path)
    summary = payload['summary']
    queries = payload.get('queries') or []
    decode_metric = (
        'bm25_bound_vector_upper_prefetch_field_term_stream_decode_ms'
    )
    decode_values = [
        float((query.get('source_summary') or {}).get(decode_metric))
        for query in queries
        if isinstance(
            (query.get('source_summary') or {}).get(decode_metric),
            (int, float),
        )
    ]

    def source_summary_mean(key: str) -> float | None:
        values = [
            float((query.get('source_summary') or {}).get(key))
            for query in queries
            if isinstance(
                (query.get('source_summary') or {}).get(key),
                (int, float),
            )
        ]
        return statistics.fmean(values) if values else None

    return {
        'query_count': summary.get('query_count'),
        'all_exact': summary.get('all_exact'),
        'all_full_oracle_exact': summary.get('all_full_oracle_exact'),
        'mean_ms': summary.get('mean_ms'),
        'mean_exact_score_evaluations': (
            summary.get('mean_exact_score_evaluations')
        ),
        'mean_source_union_probe_bound_checked_rows': (
            summary.get('mean_source_union_probe_bound_checked_rows') or
            source_summary_mean('source_union_probe_bound_checked_rows')
        ),
        'mean_source_union_probe_bound_skipped_rows': (
            summary.get('mean_source_union_probe_bound_skipped_rows') or
            source_summary_mean('source_union_probe_bound_skipped_rows')
        ),
        'mean_source_union_probe_bound_vector_upper_cache_hits': (
            summary.get(
                'mean_source_union_probe_bound_vector_upper_cache_hits'
            ) or source_summary_mean(
                'source_union_probe_bound_vector_upper_cache_hits'
            )
        ),
        'mean_source_union_probe_bound_vector_upper_cache_misses': (
            summary.get(
                'mean_source_union_probe_bound_vector_upper_cache_misses'
            ) or source_summary_mean(
                'source_union_probe_bound_vector_upper_cache_misses'
            )
        ),
        'mean_source_union_probe_bound_ms': (
            summary.get('mean_source_union_probe_bound_ms') or
            source_summary_mean('source_union_probe_bound_ms')
        ),
        'mean_actual_source_prefix_sum': (
            summary.get('mean_actual_source_prefix_sum')
        ),
        'mean_stream_decoded_refs': (
            summary.get('mean_field_term_block_stream_c_decoded_refs')
        ),
        'mean_stream_decoded_bytes': (
            summary.get('mean_field_term_block_stream_c_decoded_bytes')
        ),
        'mean_stream_matched_labels': (
            summary.get('mean_field_term_block_stream_c_matched_labels')
        ),
        'mean_stream_prefetched': (
            summary.get('mean_field_term_block_stream_c_prefetched')
        ),
        'mean_stream_over_cap': (
            summary.get('mean_field_term_block_stream_c_over_cap')
        ),
        'mean_stream_rows': (
            summary.get('mean_field_term_block_stream_c_rows')
        ),
        'mean_tail_vector_upper_active_gather_bytes': (
            summary.get('mean_tail_vector_upper_active_gather_metadata_bytes')
        ),
        'mean_tail_vector_upper_active_gather_records': (
            summary.get('mean_tail_vector_upper_active_gather_record_count')
        ),
        'mean_tail_vector_upper_active_gather_ratio': (
            summary.get(
                'mean_tail_vector_upper_active_gather_active_row_ratio'
            )
        ),
        'mean_batch_metadata_ms': summary.get('mean_batch_metadata_ms'),
        'mean_batch_segment_write_ms': (
            summary.get('mean_batch_segment_write_ms')
        ),
        'mean_batch_fused_payload_ms': (
            summary.get('mean_batch_fused_payload_ms')
        ),
        'mean_batch_sql_ms': summary.get('mean_batch_sql_ms'),
        'mean_split_full_segment_bytes': (
            summary.get('mean_split_full_segment_bytes')
        ),
        'mean_split_base_segment_bytes': (
            summary.get('mean_split_base_segment_bytes')
        ),
        'mean_split_query_metadata_delta_bytes': (
            summary.get('mean_split_query_metadata_delta_bytes')
        ),
        'mean_split_overlay_payload_bytes': (
            summary.get('mean_split_overlay_payload_bytes')
        ),
        'mean_split_estimated_publish_savings_ratio': (
            summary.get('mean_split_estimated_publish_savings_ratio')
        ),
        'mean_stream_decode_ms': (
            statistics.fmean(decode_values) if decode_values else None
        ),
        'min_stream_decode_ms': min(decode_values) if decode_values else None,
        'max_stream_decode_ms': max(decode_values) if decode_values else None,
        'stop_reasons': summary.get('stop_reasons'),
        'pressure_classes': summary.get('pressure_classes'),
        'output': str(path),
    }


def summarize_existing_case(case: str, path: Path) -> dict[str, Any]:
    compact = compact_case_output(path)
    compact['case'] = case
    compact['wall_seconds'] = None
    compact['guard_output'] = None
    compact['summarized_existing_output'] = True
    return compact


def percent_delta(current: float | None, baseline: float | None) -> float | None:
    if current is None or baseline is None or baseline == 0:
        return None
    return ((current - baseline) / baseline) * 100.0


def run_case_once(
    args: argparse.Namespace,
    case: str,
    case_dir: Path,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True, exist_ok=True)
    output = case_dir / 'summary.json'
    guard_log = case_dir / 'guard.log'
    command = [
        sys.executable,
        str(GUARD),
        '--cases',
        case,
        '--query-limit',
        str(args.query_limit),
        '--scheduler',
        args.scheduler,
        '--stream-row-cap',
        str(args.stream_row_cap),
        '--max-load1',
        str(args.max_load1),
        '--min-memory-free-percent',
        str(args.min_memory_free_percent),
        '--resource-check-sleep-seconds',
        str(args.resource_check_sleep_seconds),
        '--resource-check-timeout-seconds',
        str(args.resource_check_timeout_seconds),
        '--work-dir',
        str(case_dir),
        '--output',
        str(output),
    ]
    if args.query_indices is not None:
        command.extend(['--query-indices', args.query_indices])
    if args.query_repeats is not None:
        command.extend(['--query-repeats', str(args.query_repeats)])
    if args.fixture_root is not None:
        command.extend(['--fixture-root', str(args.fixture_root)])
    if args.reuse_existing:
        command.append('--reuse-existing')
    if args.keep_query_outputs:
        command.append('--keep-query-outputs')
    if args.reuse_database:
        command.append('--reuse-database')
    if args.batch:
        command.append('--batch')
    if args.active_gather_only:
        command.append('--active-gather-only')
    if args.split_publish_overlay:
        command.append('--split-publish-overlay')
    if args.skip_full_oracle:
        command.append('--skip-full-oracle')
    if args.skip_source_coverage:
        command.append('--skip-source-coverage')
    if args.require_stream_decode:
        command.append('--require-stream-decode')
    else:
        command.append('--no-require-stream-decode')
    if args.require_stream_prefetch:
        command.append('--require-stream-prefetch')

    start = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        stderr=subprocess.STDOUT,
        stdout=subprocess.PIPE,
        text=True,
    )
    elapsed = time.perf_counter() - start
    guard_log.write_text(result.stdout, encoding='utf-8')
    if args.verbose_guard_output or result.returncode != 0:
        print(result.stdout, file=sys.stderr)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, command)
    payload = load_case_output(output)
    case_summary = payload['summary']['cases'][case]
    case_output = Path(case_summary['output'])
    compact = compact_case_output(case_output)
    compact['case'] = case
    compact['wall_seconds'] = elapsed
    compact['guard_output'] = str(output)
    compact['guard_log'] = str(guard_log)
    return compact


def numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, int | float):
            values.append(float(value))
    return values


def summarize_repeat_values(
    rows: list[dict[str, Any]],
    key: str,
    prefix: str,
) -> dict[str, float | None]:
    values = numeric_values(rows, key)
    if not values:
        return {
            f'{prefix}_mean': None,
            f'{prefix}_median': None,
            f'{prefix}_min': None,
            f'{prefix}_max': None,
        }
    return {
        f'{prefix}_mean': statistics.fmean(values),
        f'{prefix}_median': statistics.median(values),
        f'{prefix}_min': min(values),
        f'{prefix}_max': max(values),
    }


def optional_all(values: list[Any]) -> bool | None:
    evaluated = [value for value in values if value is not None]
    if not evaluated:
        return None
    return all(bool(value) for value in evaluated)


def run_case(args: argparse.Namespace, case: str) -> dict[str, Any]:
    if args.repeat == 1:
        return run_case_once(args, case, args.work_dir / case)

    repeat_rows = [
        run_case_once(args, case, args.work_dir / case / f'repeat-{index}')
        for index in range(1, args.repeat + 1)
    ]
    first = repeat_rows[0].copy()
    first['repeat_count'] = args.repeat
    first['repeat_rows'] = repeat_rows
    first['wall_seconds'] = sum(
        row.get('wall_seconds') or 0.0 for row in repeat_rows
    )
    first['all_exact'] = optional_all([
        row.get('all_exact') for row in repeat_rows
    ])
    first['all_full_oracle_exact'] = optional_all([
        row.get('all_full_oracle_exact') for row in repeat_rows
    ])
    metric_map = {
        'mean_ms': 'mean_ms',
        'mean_stream_decode_ms': 'stream_decode_ms',
        'mean_exact_score_evaluations': 'exact_score_evaluations',
        'mean_source_union_probe_bound_checked_rows': (
            'source_union_probe_bound_checked_rows'
        ),
        'mean_source_union_probe_bound_skipped_rows': (
            'source_union_probe_bound_skipped_rows'
        ),
        'mean_source_union_probe_bound_vector_upper_cache_hits': (
            'source_union_probe_bound_vector_upper_cache_hits'
        ),
        'mean_source_union_probe_bound_vector_upper_cache_misses': (
            'source_union_probe_bound_vector_upper_cache_misses'
        ),
        'mean_source_union_probe_bound_ms': 'source_union_probe_bound_ms',
        'mean_actual_source_prefix_sum': 'actual_source_prefix_sum',
        'mean_batch_metadata_ms': 'batch_metadata_ms',
        'mean_batch_segment_write_ms': 'batch_segment_write_ms',
        'mean_batch_fused_payload_ms': 'batch_fused_payload_ms',
        'mean_batch_sql_ms': 'batch_sql_ms',
        'mean_split_query_metadata_delta_bytes': (
            'split_query_metadata_delta_bytes'
        ),
        'mean_split_overlay_payload_bytes': 'split_overlay_payload_bytes',
        'mean_split_estimated_publish_savings_ratio': (
            'split_estimated_publish_savings_ratio'
        ),
    }
    for key, prefix in metric_map.items():
        summary = summarize_repeat_values(repeat_rows, key, prefix)
        first.update(summary)
        if key in first and summary[f'{prefix}_mean'] is not None:
            first[key] = summary[f'{prefix}_mean']
    return first


def add_baseline_deltas(
    rows: list[dict[str, Any]],
    baselines: dict[str, Path],
) -> None:
    for row in rows:
        case = row['case']
        baseline_path = baselines.get(case)
        if baseline_path is None:
            continue
        baseline = compact_case_output(baseline_path)
        row['baseline_output'] = str(baseline_path)
        row['baseline_mean_ms'] = baseline.get('mean_ms')
        row['baseline_mean_stream_decode_ms'] = (
            baseline.get('mean_stream_decode_ms')
        )
        row['mean_ms_delta_percent'] = percent_delta(
            row.get('mean_ms'),
            baseline.get('mean_ms'),
        )
        row['stream_decode_ms_delta_percent'] = percent_delta(
            row.get('mean_stream_decode_ms'),
            baseline.get('mean_stream_decode_ms'),
        )


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def render_report(payload: dict[str, Any]) -> str:
    rows = payload['cases']
    lines = [
        '# BM25v Source-Aware Pressure Summary',
        '',
        f'- Scheduler: `{payload["scheduler"]}`',
        f'- Stream row cap: `{payload["stream_row_cap"]}`',
        f'- Query limit: `{payload["query_limit"]}`',
        f'- Query indices: `{payload["query_indices"] or "0..limit-1"}`',
        f'- Runner wall time: `{fmt(payload["total_wall_seconds"])}s`',
        f'- Repeat: `{payload["repeat"]}`',
        f'- Query repeats: `{payload["query_repeats"] or "runner default"}`',
    ]
    if any(row.get('summarized_existing_output') for row in rows):
        lines.append('- Mode: summarized existing per-case outputs')
    lines.extend([
        '',
        '| Case | Exact | Full oracle | Mean ms | Decode ms | '
        'Refs | Bytes | Labels | VU4 recs | VU4 ratio | '
        'Meta ms | Segment ms | Fused ms | SQL ms | '
        'Split delta KB | Overlay KB | Split save | Wall s |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in rows:
        lines.append(
            '| {case} | {exact} | {full} | {mean_ms} | {decode_ms} | '
            '{refs} | {bytes_} | {labels} | {vu4_records} | '
            '{vu4_ratio} | {meta_ms} | {segment_ms} | {fused_ms} | '
            '{sql_ms} | {split_delta_kb} | {overlay_kb} | '
            '{split_save} | {wall} |'.format(
                case=row['case'],
                exact=fmt(row.get('all_exact')),
                full=fmt(row.get('all_full_oracle_exact')),
                mean_ms=fmt(row.get('mean_ms')),
                decode_ms=fmt(row.get('mean_stream_decode_ms')),
                refs=fmt(row.get('mean_stream_decoded_refs'), 2),
                bytes_=fmt(row.get('mean_stream_decoded_bytes'), 2),
                labels=fmt(row.get('mean_stream_matched_labels'), 2),
                vu4_records=fmt(
                    row.get('mean_tail_vector_upper_active_gather_records'),
                    2,
                ),
                vu4_ratio=fmt(
                    row.get('mean_tail_vector_upper_active_gather_ratio'),
                    3,
                ),
                meta_ms=fmt(row.get('mean_batch_metadata_ms'), 1),
                segment_ms=fmt(
                    row.get('mean_batch_segment_write_ms'),
                    1,
                ),
                fused_ms=fmt(
                    row.get('mean_batch_fused_payload_ms'),
                    1,
                ),
                sql_ms=fmt(row.get('mean_batch_sql_ms'), 1),
                split_delta_kb=fmt(
                    (
                        row.get('mean_split_query_metadata_delta_bytes') /
                        1024.0
                    )
                    if row.get(
                        'mean_split_query_metadata_delta_bytes'
                    ) is not None
                    else None,
                    1,
                ),
                overlay_kb=fmt(
                    (
                        row.get('mean_split_overlay_payload_bytes') /
                        1024.0
                    )
                    if row.get('mean_split_overlay_payload_bytes') is not None
                    else None,
                    1,
                ),
                split_save=fmt(
                    row.get('mean_split_estimated_publish_savings_ratio'),
                    3,
                ),
                wall=fmt(row.get('wall_seconds'), 1),
            )
        )
    baseline_rows = [
        row for row in rows
        if 'mean_ms_delta_percent' in row or
        'stream_decode_ms_delta_percent' in row
    ]
    if baseline_rows:
        lines.extend([
            '',
            '## Baseline Deltas',
            '',
            '| Case | Mean ms delta | Decode ms delta | Baseline |',
            '| --- | ---: | ---: | --- |',
        ])
        for row in baseline_rows:
            lines.append(
                '| {case} | {mean_delta} | {decode_delta} | `{base}` |'.format(
                    case=row['case'],
                    mean_delta=fmt(row.get('mean_ms_delta_percent')),
                    decode_delta=fmt(
                        row.get('stream_decode_ms_delta_percent')
                    ),
                    base=row.get('baseline_output', '-'),
                )
            )
    repeated_rows = [row for row in rows if row.get('repeat_count')]
    if repeated_rows:
        lines.extend([
            '',
            '## Repeat Stability',
            '',
            '| Case | Runs | Mean ms | Median ms | Min ms | Max ms | '
            'Mean exact evals | Median exact evals | Bound skipped | '
            'Bound ms |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: | ---: |',
        ])
        for row in repeated_rows:
            lines.append(
                '| {case} | {runs} | {mean_ms} | {median_ms} | {min_ms} | '
                '{max_ms} | {mean_eval} | {median_eval} | '
                '{bound_skipped} | {bound_ms} |'.format(
                    case=row['case'],
                    runs=fmt(row.get('repeat_count')),
                    mean_ms=fmt(row.get('mean_ms_mean')),
                    median_ms=fmt(row.get('mean_ms_median')),
                    min_ms=fmt(row.get('mean_ms_min')),
                    max_ms=fmt(row.get('mean_ms_max')),
                    mean_eval=fmt(row.get('exact_score_evaluations_mean')),
                    median_eval=fmt(
                        row.get('exact_score_evaluations_median')
                    ),
                    bound_skipped=fmt(
                        row.get('source_union_probe_bound_skipped_rows_mean')
                    ),
                    bound_ms=fmt(row.get('source_union_probe_bound_ms_mean')),
                )
            )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    cases = split_cases(args.cases)
    baselines = parse_path_map(
        args.baseline_case_output,
        '--baseline-case-output',
    )
    case_outputs = parse_path_map(args.case_output, '--case-output')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    for case in cases:
        existing_output = case_outputs.get(case)
        if existing_output is not None:
            rows.append(summarize_existing_case(case, existing_output))
        else:
            rows.append(run_case(args, case))
    total_wall_seconds = time.perf_counter() - start
    add_baseline_deltas(rows, baselines)
    payload = {
        'cases': rows,
        'query_indices': args.query_indices,
        'query_limit': args.query_limit,
        'query_repeats': args.query_repeats,
        'scheduler': args.scheduler,
        'stream_row_cap': args.stream_row_cap,
        'repeat': args.repeat,
        'full_oracle_evaluated': not args.skip_full_oracle,
        'source_coverage_evaluated': (
            not args.skip_full_oracle and
            not args.skip_source_coverage
        ),
        'total_wall_seconds': total_wall_seconds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
    report = render_report(payload)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding='utf-8')
    print(report)
    exact_summary = optional_all([row.get('all_exact') for row in rows])
    full_oracle_summary = optional_all([
        row.get('all_full_oracle_exact') for row in rows
    ])
    if exact_summary is False:
        return 2
    if full_oracle_summary is False:
        return 2
    if not args.skip_full_oracle and exact_summary is None:
        return 2
    if not args.skip_full_oracle and full_oracle_summary is None:
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
