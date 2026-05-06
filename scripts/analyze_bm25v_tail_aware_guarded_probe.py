#!/usr/bin/env python3
"""Simulate a guarded BM25VU1 projection probe from read-work evidence."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


CURRENT_ROW_UPPER_BYTES = 1028.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate whether a guarded projection probe can cover the BM25 '
            'tail rows with BM25VU1 proof rows. This does not claim that the '
            'current payload can replace query-dependent vector-upper work.'
        ),
    )
    parser.add_argument('--read-work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument(
        '--min-row-gain',
        type=float,
        default=1.0,
        help='Minimum current/proof row-read gain required to use BM25VU1.',
    )
    parser.add_argument(
        '--min-payload-byte-gain',
        type=float,
        default=1.0,
        help='Minimum current/proof payload-byte gain required.',
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'expected object JSON: {path}')
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def number(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, int | float):
        return float(value)
    return None


def integer(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def ratio(
    numerator: int | float | None,
    denominator: int | float | None,
) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def reject_reason(
    row: dict[str, Any],
    min_row_gain: float,
    min_payload_byte_gain: float,
) -> str | None:
    if not row.get('exact_match'):
        return 'fallback_inexact_source_union'
    if not row.get('full_oracle_exact_match'):
        return 'fallback_inexact_full_oracle'
    if not row.get('tail_aware_proof_available'):
        return 'fallback_missing_bm25vu1'
    if integer(row, 'projection_tail_missing') not in (0,):
        return 'fallback_missing_tail_rows'
    tail_rows = integer(row, 'tail_rows_reconstructed')
    requested = integer(row, 'projection_requested_rows')
    proof_rows = integer(row, 'projection_proof_row_count')
    if tail_rows is None or requested is None or proof_rows is None:
        return 'fallback_missing_tail_row_counts'
    if tail_rows != requested or tail_rows != proof_rows:
        return 'fallback_incomplete_tail_projection'
    row_gain = number(row, 'row_read_gain')
    byte_gain = number(row, 'payload_byte_gain_estimate')
    if row_gain is None:
        return 'fallback_missing_row_gain'
    if row_gain < min_row_gain:
        return 'fallback_row_gain_below_threshold'
    if byte_gain is None:
        return 'fallback_missing_payload_gain'
    if byte_gain < min_payload_byte_gain:
        return 'fallback_payload_gain_below_threshold'
    return None


def probe_row(
    row: dict[str, Any],
    min_row_gain: float,
    min_payload_byte_gain: float,
) -> dict[str, Any]:
    reason = reject_reason(row, min_row_gain, min_payload_byte_gain)
    current_rows = integer(row, 'current_range_read_rows') or 0
    proof_rows = integer(row, 'projection_proof_row_count') or 0
    current_bytes = current_rows * CURRENT_ROW_UPPER_BYTES
    proof_bytes = integer(row, 'projection_payload_bytes') or 0
    use_proof = reason is None
    estimated_rows = proof_rows if use_proof else current_rows
    estimated_bytes = proof_bytes if use_proof else current_bytes
    return {
        'case': row.get('case'),
        'query_index': row.get('query_index'),
        'query_name': row.get('query_name'),
        'use_tail_aware_proof': use_proof,
        'decision': (
            'tail_aware_projection_guard_pass'
            if use_proof else reason
        ),
        'tail_rows': integer(row, 'tail_rows_reconstructed'),
        'current_range_read_rows': current_rows,
        'current_payload_bytes_estimate': current_bytes,
        'proof_rows': proof_rows,
        'proof_payload_bytes': proof_bytes,
        'estimated_range_read_rows': estimated_rows,
        'estimated_payload_bytes': estimated_bytes,
        'row_read_gain_if_used': row.get('row_read_gain'),
        'payload_byte_gain_if_used': row.get('payload_byte_gain_estimate'),
        'block_read_gain_if_used': row.get('block_read_gain'),
        'source_stop_reason': row.get('stop_reason'),
        'source_pressure_class': row.get('pressure_class'),
    }


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def values(rows: list[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, int | float):
            out.append(float(value))
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    used = [row for row in rows if row.get('use_tail_aware_proof')]
    fallback = [row for row in rows if not row.get('use_tail_aware_proof')]
    current_rows = sum(values(rows, 'current_range_read_rows'))
    estimated_rows = sum(values(rows, 'estimated_range_read_rows'))
    current_bytes = sum(values(rows, 'current_payload_bytes_estimate'))
    estimated_bytes = sum(values(rows, 'estimated_payload_bytes'))
    return {
        'query_count': len(rows),
        'used_count': len(used),
        'fallback_count': len(fallback),
        'fallback_reasons': sorted({
            str(row.get('decision')) for row in fallback
        }),
        'all_used': len(used) == len(rows),
        'total_current_range_read_rows': current_rows,
        'total_estimated_range_read_rows': estimated_rows,
        'total_row_read_gain': ratio(current_rows, estimated_rows),
        'total_current_payload_bytes_estimate': current_bytes,
        'total_estimated_payload_bytes': estimated_bytes,
        'total_payload_byte_gain_estimate': ratio(
            current_bytes,
            estimated_bytes,
        ),
        'mean_used_row_read_gain': mean(
            values(used, 'row_read_gain_if_used')
        ),
        'mean_used_payload_byte_gain': mean(
            values(used, 'payload_byte_gain_if_used')
        ),
        'decision': (
            'projection_guard_ready_needs_vector_upper_payload'
            if used and not fallback else
            'projection_guard_mixed_with_fallback'
            if used else
            'projection_guard_not_ready'
        ),
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.3f}'
    if value is None:
        return 'n/a'
    return str(value)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# BM25v Tail-Aware Projection Guard',
        '',
        'This report simulates the projection guard that a future scheduler '
        'mode would need before it can use a tail-aware physical source. It '
        'checks tail-row coverage and read shape only.',
        '',
        f"- Read-work input: `{payload['read_work']}`",
        f"- Decision: `{summary['decision']}`",
        f"- Used / fallback: `{summary['used_count']}` / "
        f"`{summary['fallback_count']}`",
        '- Total projection row-read gain: '
        f"`{fmt(summary['total_row_read_gain'])}x`",
        '- Total compact payload-byte gain estimate: '
        f"`{fmt(summary['total_payload_byte_gain_estimate'])}x`",
        '- Scheduler caveat: current `BM25VU1` stores lexical upper payloads, '
        'so it does not yet replace query-dependent vector-upper code/error '
        'reads.',
        '',
        '| Case | Query | Decision | Tail rows | Current rows | Proof rows | '
        'Current bytes | Proof bytes | Row gain | Byte gain |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    for row in payload['queries']:
        lines.append(
            '| {case} | {query} | `{decision}` | {tail} | {current_rows} | '
            '{proof_rows} | {current_bytes} | {proof_bytes} | {row_gain} | '
            '{byte_gain} |'.format(
                case=row.get('case') or 'n/a',
                query=row.get('query_index'),
                decision=row.get('decision'),
                tail=fmt(row.get('tail_rows')),
                current_rows=fmt(row.get('current_range_read_rows')),
                proof_rows=fmt(row.get('proof_rows')),
                current_bytes=fmt(row.get('current_payload_bytes_estimate')),
                proof_bytes=fmt(row.get('proof_payload_bytes')),
                row_gain=fmt(row.get('row_read_gain_if_used')),
                byte_gain=fmt(row.get('payload_byte_gain_if_used')),
            )
        )
    lines.extend([
        '',
        'Guard contract:',
        '',
        '- The source-union and full-oracle checks must already be exact.',
        '- `BM25VU1` must be present in the kept segment artifact.',
        '- The reconstructed BM25 tail rows must equal the projected proof '
        'rows, with no missing row.',
        '- Projection row-read and compact payload-byte gains must pass the '
        'configured minimums.',
        '- Any failure falls back to the existing `source_aware_verify` path.',
        '',
        'Next requirement: a scheduler-ready section must store or derive the '
        'query-dependent vector-upper inputs needed by '
        '`psql_bm25s_bm25v_score_source_vector_upper_l2()`, otherwise this '
        'remains a projection/layout checkpoint rather than a hot-path '
        'replacement.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    read_work = read_json(args.read_work)
    query_rows = read_work.get('queries')
    if not isinstance(query_rows, list) or not query_rows:
        raise ValueError('--read-work must contain query rows')
    rows = [
        probe_row(row, args.min_row_gain, args.min_payload_byte_gain)
        for row in query_rows
        if isinstance(row, dict)
    ]
    payload = {
        'read_work': str(args.read_work),
        'min_row_gain': args.min_row_gain,
        'min_payload_byte_gain': args.min_payload_byte_gain,
        'queries': rows,
        'summary': summarize(rows),
    }
    write_json(args.output, payload)
    write_report(args.report, payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
