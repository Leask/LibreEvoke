#!/usr/bin/env python3
"""Analyze BM25v field/term source selectivity for source-union outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = Path('/tmp/bm25v-field-term-source-selectivity/summary.json')
DEFAULT_REPORT = Path('/tmp/bm25v-field-term-source-selectivity/summary.md')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Compare baseline and forced BM25VC1 stream-prefetch outputs to '
            'decide whether the existing field/term metadata is selective '
            'enough to become a BM25v source.'
        ),
    )
    parser.add_argument(
        '--baseline-output',
        required=True,
        type=Path,
        help='Source-union sweep JSON for the current baseline.',
    )
    parser.add_argument(
        '--forced-output',
        type=Path,
        default=None,
        help='Optional source-union sweep JSON with forced stream prefetch.',
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'{path} did not contain a JSON object')
    return payload


def number(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def source_metric(source: dict[str, Any], name: str) -> float | None:
    return number(source.get(name))


def rows_by_query(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for query in payload.get('queries') or []:
        query_index = query.get('query_index')
        if not isinstance(query_index, int):
            continue
        source = query.get('source_summary') or {}
        if not isinstance(source, dict):
            source = {}
        stream_prefix = (
            'bm25_bound_vector_upper_prefetch_field_term_stream_'
        )
        rows[query_index] = {
            'query_index': query_index,
            'mean_ms': number(query.get('mean_ms')),
            'exact': bool(query.get('exact_match')),
            'full_oracle_exact': bool(query.get('full_oracle_exact_match')),
            'stop_reason': source.get('stop_reason'),
            'pressure_class': source.get('pressure_class'),
            'exact_score_evaluations': source_metric(
                source,
                'exact_score_evaluations',
            ),
            'bm25_bound_tail_rows': source_metric(
                source,
                'bm25_bound_tail_rows',
            ),
            'bm25_bound_cheap_threat_rows': source_metric(
                source,
                'bm25_bound_cheap_threat_rows',
            ),
            'bm25_bound_vector_safe_rows': source_metric(
                source,
                'bm25_bound_vector_safe_rows',
            ),
            'bm25_bound_exact_safe_rows': source_metric(
                source,
                'bm25_bound_exact_safe_rows',
            ),
            'bm25_bound_exact_threat_rows': source_metric(
                source,
                'bm25_bound_exact_threat_rows',
            ),
            'stream_query_labels': source_metric(
                source,
                f'{stream_prefix}query_labels',
            ),
            'stream_matched_labels': source_metric(
                source,
                f'{stream_prefix}matched_labels',
            ),
            'stream_decoded_refs': source_metric(
                source,
                f'{stream_prefix}decoded_refs',
            ),
            'stream_decoded_bytes': source_metric(
                source,
                f'{stream_prefix}decoded_bytes',
            ),
            'stream_prefetched': source_metric(
                source,
                f'{stream_prefix}prefetched',
            ),
            'stream_row_cap': source_metric(
                source,
                f'{stream_prefix}row_cap',
            ),
            'stream_rows': source_metric(
                source,
                f'{stream_prefix}rows',
            ),
            'stream_over_cap': source_metric(
                source,
                f'{stream_prefix}over_cap',
            ),
            'tail_prefetch_rows': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_rows',
            ),
            'tail_prefetch_unique_rows': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_unique_rows',
            ),
            'tail_prefetch_range_reads': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_range_reads',
            ),
            'tail_prefetch_range_read_rows': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_range_read_rows',
            ),
            'tail_field_term_rows': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_rows',
            ),
            'tail_field_term_distinct_labels': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_distinct_labels',
            ),
            'tail_field_term_read_ratio': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_read_ratio',
            ),
            'tail_compact_block_rows': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_'
                'proto_block_rows',
            ),
            'tail_compact_payload_blocks': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_'
                'proto_payload_blocks',
            ),
            'tail_compact_label_blocks': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_'
                'proto_label_blocks',
            ),
            'tail_compact_read_estimate': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_'
                'proto_read_estimate',
            ),
            'tail_compact_read_gain': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_proto_read_gain',
            ),
            'tail_compact_storage_ratio': source_metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_'
                'proto_storage_ratio',
            ),
        }
    return rows


def compare_rows(
    baseline_rows: dict[int, dict[str, Any]],
    forced_rows: dict[int, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for query_index in sorted(baseline_rows):
        baseline = baseline_rows[query_index]
        forced = forced_rows.get(query_index) if forced_rows else None
        row = {'query_index': query_index, 'baseline': baseline}
        if forced is not None:
            tail_rows = baseline.get('bm25_bound_tail_rows')
            stream_rows = forced.get('stream_rows')
            row['forced'] = forced
            row['delta'] = {
                'mean_ms': (
                    forced.get('mean_ms') - baseline.get('mean_ms')
                    if forced.get('mean_ms') is not None and
                    baseline.get('mean_ms') is not None else None
                ),
                'exact_score_evaluations': (
                    forced.get('exact_score_evaluations') -
                    baseline.get('exact_score_evaluations')
                    if forced.get('exact_score_evaluations') is not None and
                    baseline.get('exact_score_evaluations') is not None
                    else None
                ),
                'stream_rows_to_baseline_tail_ratio': ratio(
                    stream_rows,
                    tail_rows,
                ),
                'stream_refs_to_baseline_tail_ratio': ratio(
                    forced.get('stream_decoded_refs'),
                    tail_rows,
                ),
            }
        output.append(row)
    return output


def recommendation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    forced_rows = [row for row in rows if row.get('forced')]
    if not forced_rows:
        return {
            'decision': 'need_forced_run',
            'reason': (
                'Only baseline output was provided. Run a forced stream '
                'prefetch diagnostic before implementing a source.'
            ),
        }
    inexact = [
        row['query_index']
        for row in forced_rows
        if not row['forced'].get('exact') or
        not row['forced'].get('full_oracle_exact')
    ]
    if inexact:
        return {
            'decision': 'reject_forced_source',
            'reason': f'Forced diagnostic is not exact for queries {inexact}.',
        }
    compact_gains = [
        row['baseline'].get('tail_compact_read_gain')
        for row in rows
        if row['baseline'].get('tail_compact_read_gain') is not None and
        row['baseline'].get('tail_compact_read_gain') > 1.0
    ]
    eval_deltas = [
        row['delta'].get('exact_score_evaluations')
        for row in forced_rows
        if row.get('delta') and
        row['delta'].get('exact_score_evaluations') is not None
    ]
    ratio_values = [
        row['delta'].get('stream_rows_to_baseline_tail_ratio')
        for row in forced_rows
        if row.get('delta') and
        row['delta'].get('stream_rows_to_baseline_tail_ratio') is not None
    ]
    ref_ratio_values = [
        row['delta'].get('stream_refs_to_baseline_tail_ratio')
        for row in forced_rows
        if row.get('delta') and
        row['delta'].get('stream_refs_to_baseline_tail_ratio') is not None
    ]
    improved_evals = any(delta < 0 for delta in eval_deltas)
    median_ratio = None
    if ratio_values:
        sorted_ratios = sorted(ratio_values)
        median_ratio = sorted_ratios[len(sorted_ratios) // 2]
    median_ref_ratio = None
    if ref_ratio_values:
        sorted_ref_ratios = sorted(ref_ratio_values)
        median_ref_ratio = sorted_ref_ratios[len(sorted_ref_ratios) // 2]
    if improved_evals and (median_ratio is None or median_ratio <= 4.0):
        return {
            'decision': 'prototype_selective_source',
            'reason': (
                'Forced stream prefetch reduced exact evaluations and the '
                'stream row fanout is within the diagnostic threshold.'
            ),
            'median_stream_rows_to_tail_ratio': median_ratio,
            'median_stream_refs_to_tail_ratio': median_ref_ratio,
        }
    if compact_gains:
        return {
            'decision': 'prototype_tail_compact_section',
            'reason': (
                'Broad BM25VC1 stream prefetch is too wide, but actual '
                'tail-row field/term compact proto telemetry shows a '
                'read-gain signal. Prototype a tail-aware compact section '
                'instead of integrating the broad stream.'
            ),
            'median_stream_rows_to_tail_ratio': median_ratio,
            'median_stream_refs_to_tail_ratio': median_ref_ratio,
            'max_tail_compact_read_gain': max(compact_gains),
        }
    return {
        'decision': 'defer_physical_source',
        'reason': (
            'Existing BM25VC1 stream metadata does not yet show a reliable '
            'source-level win. Prefer a new selective field/term source '
            'contract before scheduler integration.'
        ),
        'median_stream_rows_to_tail_ratio': median_ratio,
        'median_stream_refs_to_tail_ratio': median_ref_ratio,
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.3f}'
    return str(value)


def write_report(
    path: Path,
    rows: list[dict[str, Any]],
    decision: dict[str, Any],
) -> None:
    lines = [
        '# BM25v Field/Term Source Selectivity',
        '',
        f'- Decision: `{decision["decision"]}`',
        f'- Reason: {decision["reason"]}',
        '',
        '| Query | Base ms | Base evals | Base tail | Base stop | '
        'Tail compact read | Tail compact gain | Forced ms | Forced evals | '
        'Stream rows | Rows/tail | Refs/tail | Forced stop |',
        '| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | --- |',
    ]
    for row in rows:
        base = row['baseline']
        forced = row.get('forced') or {}
        delta = row.get('delta') or {}
        lines.append(
            '| {query} | {base_ms} | {base_evals} | {base_tail} | {base_stop} | '
            '{tail_compact_read} | {tail_compact_gain} | {forced_ms} | '
            '{forced_evals} | {stream_rows} | {ratio_value} | '
            '{ref_ratio_value} | {forced_stop} |'.format(
                query=row['query_index'],
                base_ms=fmt(base.get('mean_ms')),
                base_evals=fmt(base.get('exact_score_evaluations')),
                base_tail=fmt(base.get('bm25_bound_tail_rows')),
                base_stop=base.get('stop_reason') or 'n/a',
                tail_compact_read=fmt(
                    base.get('tail_compact_read_estimate'),
                ),
                tail_compact_gain=fmt(
                    base.get('tail_compact_read_gain'),
                ),
                forced_ms=fmt(forced.get('mean_ms')),
                forced_evals=fmt(forced.get('exact_score_evaluations')),
                stream_rows=fmt(forced.get('stream_rows')),
                ratio_value=fmt(
                    delta.get('stream_rows_to_baseline_tail_ratio'),
                ),
                ref_ratio_value=fmt(
                    delta.get('stream_refs_to_baseline_tail_ratio'),
                ),
                forced_stop=forced.get('stop_reason') or 'n/a',
            )
        )
    lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    baseline_rows = rows_by_query(load_json(args.baseline_output))
    forced_rows = (
        rows_by_query(load_json(args.forced_output))
        if args.forced_output else None
    )
    rows = compare_rows(baseline_rows, forced_rows)
    decision = recommendation(rows)
    payload = {
        'baseline_output': str(args.baseline_output),
        'forced_output': str(args.forced_output) if args.forced_output else None,
        'decision': decision,
        'rows': rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(args.report, rows, decision)
    print(args.report.read_text(encoding='utf-8'), end='')


if __name__ == '__main__':
    main()
