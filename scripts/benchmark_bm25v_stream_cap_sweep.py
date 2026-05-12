#!/usr/bin/env python3
"""Sweep BM25VC1 stream prefetch caps through the source-aware guard."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
GUARD = REPO_ROOT / 'scripts' / 'test_bm25v_source_aware_guard.py'
DEFAULT_WORK_DIR = Path('/tmp/bm25v-stream-cap-sweep')


def parse_caps(raw_caps: str) -> list[int]:
    caps: list[int] = []
    seen: set[int] = set()
    for raw_cap in raw_caps.split(','):
        item = raw_cap.strip()
        if not item:
            continue
        cap = int(item)
        if cap < 0:
            raise ValueError('stream caps must be non-negative')
        if cap not in seen:
            seen.add(cap)
            caps.append(cap)
    if not caps:
        raise ValueError('at least one stream cap is required')
    return caps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run repeated BM25v source-aware guards with different BM25VC1 '
            'stream prefetch row caps.'
        ),
    )
    parser.add_argument('--caps', default='0,128,256,512,1024')
    parser.add_argument('--cases', default='quora500')
    parser.add_argument('--query-limit', type=int, default=10)
    parser.add_argument('--query-indices', default=None)
    parser.add_argument(
        '--scheduler',
        choices=(
            'source_aware_verify',
            'source_aware_verify_tail_prefetch',
            'source_aware_verify_half_vector',
        ),
        default='source_aware_verify',
    )
    parser.add_argument('--fixture-root', type=Path, default=None)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_WORK_DIR / 'summary.json',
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
    parser.add_argument('--reuse-existing', action='store_true')
    parser.add_argument('--keep-query-outputs', action='store_true')
    parser.add_argument(
        '--require-stream-prefetch',
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    args = parser.parse_args()
    args.caps = parse_caps(args.caps)
    if args.query_limit <= 0:
        raise ValueError('--query-limit must be positive')
    return args


def run_cap(args: argparse.Namespace, cap: int) -> dict[str, Any]:
    cap_dir = args.work_dir / f'cap-{cap}'
    output = cap_dir / 'summary.json'
    command = [
        sys.executable,
        str(GUARD),
        '--cases',
        args.cases,
        '--query-limit',
        str(args.query_limit),
        '--scheduler',
        args.scheduler,
        '--stream-row-cap',
        str(cap),
        '--max-load1',
        str(args.max_load1),
        '--min-memory-free-percent',
        str(args.min_memory_free_percent),
        '--resource-check-sleep-seconds',
        str(args.resource_check_sleep_seconds),
        '--resource-check-timeout-seconds',
        str(args.resource_check_timeout_seconds),
        '--work-dir',
        str(cap_dir),
        '--output',
        str(output),
    ]
    if args.query_indices is not None:
        command.extend(['--query-indices', args.query_indices])
    if args.fixture_root is not None:
        command.extend(['--fixture-root', str(args.fixture_root)])
    if args.reuse_existing:
        command.append('--reuse-existing')
    if args.keep_query_outputs:
        command.append('--keep-query-outputs')
    if args.require_stream_prefetch:
        command.append('--require-stream-prefetch')

    subprocess.run(command, cwd=REPO_ROOT, check=True)
    with output.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    return {
        'cap': cap,
        'output': str(output),
        'summary': payload['summary'],
    }


def compact_case(name: str, case: dict[str, Any]) -> dict[str, Any]:
    return {
        'case': name,
        'docs': case.get('docs'),
        'all_exact': case.get('all_exact'),
        'all_full_oracle_exact': case.get('all_full_oracle_exact'),
        'mean_ms': case.get('mean_ms'),
        'mean_score_source_setup_ms': (
            case.get('mean_score_source_setup_ms')
        ),
        'mean_score_source_lexical_decode_ms': (
            case.get('mean_score_source_lexical_decode_ms')
        ),
        'mean_stream_prefetched': (
            case.get('mean_field_term_block_stream_c_prefetched')
        ),
        'mean_stream_over_cap': (
            case.get('mean_field_term_block_stream_c_over_cap')
        ),
        'mean_stream_rows': case.get('mean_field_term_block_stream_c_rows'),
        'mean_stream_row_cap': (
            case.get('mean_field_term_block_stream_c_row_cap')
        ),
        'mean_prefetch_rows': (
            case.get('mean_bm25_bound_vector_upper_prefetch_unique_rows')
        ),
        'mean_prefetch_ms': (
            case.get('mean_bm25_bound_vector_upper_prefetch_ms')
        ),
        'mean_exact_score_evaluations': (
            case.get('mean_exact_score_evaluations')
        ),
        'output': case.get('output'),
    }


def compact_cases(summary: dict[str, Any]) -> list[dict[str, Any]]:
    cases = summary.get('cases')
    if not isinstance(cases, dict) or not cases:
        return []
    rows: list[dict[str, Any]] = []
    for name in sorted(cases.keys()):
        case = cases[name]
        if isinstance(case, dict):
            rows.append(compact_case(name, case))
    return rows


def compact_row(result: dict[str, Any]) -> dict[str, Any]:
    summary = result['summary']
    cases = compact_cases(summary)
    representative = cases[0] if cases else {}
    return {
        'cap': result['cap'],
        'all_success': summary.get('all_success'),
        'all_exact': summary.get('all_exact'),
        'all_full_oracle_exact': summary.get('all_full_oracle_exact'),
        'all_stream_decode_active': summary.get('all_stream_decode_active'),
        'all_stream_prefetch_active': (
            summary.get('all_stream_prefetch_active')
        ),
        'case_count': len(cases),
        'case': representative.get('case'),
        'mean_ms': representative.get('mean_ms'),
        'mean_score_source_setup_ms': (
            representative.get('mean_score_source_setup_ms')
        ),
        'mean_score_source_lexical_decode_ms': (
            representative.get('mean_score_source_lexical_decode_ms')
        ),
        'mean_stream_prefetched': (
            representative.get('mean_stream_prefetched')
        ),
        'mean_stream_over_cap': (
            representative.get('mean_stream_over_cap')
        ),
        'mean_stream_rows': representative.get('mean_stream_rows'),
        'mean_stream_row_cap': representative.get('mean_stream_row_cap'),
        'mean_prefetch_rows': representative.get('mean_prefetch_rows'),
        'mean_prefetch_ms': representative.get('mean_prefetch_ms'),
        'mean_exact_score_evaluations': (
            representative.get('mean_exact_score_evaluations')
        ),
        'case_summaries': cases,
        'output': result['output'],
    }


def main() -> int:
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    results = [run_cap(args, cap) for cap in args.caps]
    rows = [compact_row(result) for result in results]
    payload = {
        'caps': args.caps,
        'cases': args.cases,
        'query_limit': args.query_limit,
        'query_indices': args.query_indices,
        'scheduler': args.scheduler,
        'summary_rows': rows,
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print(json.dumps({'summary_rows': rows}, indent=2, sort_keys=True))
    if not all(row.get('all_success') for row in rows):
        return 2
    if not all(row.get('all_exact') for row in rows):
        return 2
    if not all(row.get('all_full_oracle_exact') for row in rows):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
