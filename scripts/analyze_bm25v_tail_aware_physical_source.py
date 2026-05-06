#!/usr/bin/env python3
"""Estimate a BM25VU1-style tail-aware physical source.

The analyzer is intentionally diagnostic-only. It reads existing BM25v
source-aware sweep output and asks whether a row-window proof-block source
would reduce the work needed to prove threatened BM25 tails.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = Path('/tmp/bm25v-tail-aware-source/summary.json')
DEFAULT_REPORT = Path('/tmp/bm25v-tail-aware-source/summary.md')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Estimate BM25VU1 tail-aware proof-block read work from '
            'source-aware BM25v benchmark outputs.'
        ),
    )
    parser.add_argument(
        '--source-output',
        action='append',
        required=True,
        type=Path,
        help=(
            'A source-union sweep JSON or a pressure-wrapper summary JSON. '
            'May be repeated.'
        ),
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        '--block-sizes',
        default='8,16,32,64',
        help='Comma-separated proof-block row counts to estimate.',
    )
    parser.add_argument(
        '--proof-payload-bytes',
        type=int,
        default=16,
        help=(
            'Diagnostic bytes per row for a compact proof payload. This is '
            'not a production format commitment.'
        ),
    )
    parser.add_argument(
        '--current-row-payload-bytes',
        type=int,
        default=1028,
        help=(
            'Estimated bytes per row read by the current scalar row-upper '
            'path. Default is one 1024-dimensional byte code plus f32 error.'
        ),
    )
    parser.add_argument(
        '--min-read-gain',
        type=float,
        default=1.5,
        help='Minimum read-unit gain for a positive diagnostic signal.',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'{path} did not contain a JSON object')
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def parse_block_sizes(raw: str) -> list[int]:
    sizes: list[int] = []
    seen: set[int] = set()
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError('block sizes must be positive')
        if value not in seen:
            seen.add(value)
            sizes.append(value)
    if not sizes:
        raise ValueError('at least one block size is required')
    return sizes


def number(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    return None


def source_metric(source: dict[str, Any], name: str) -> float | None:
    return number(source.get(name))


def int_metric(source: dict[str, Any], name: str) -> int | None:
    value = source_metric(source, name)
    if value is None:
        return None
    return int(value)


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def collect_sweep_paths(path: Path) -> list[tuple[str, Path]]:
    payload = load_json(path)
    if isinstance(payload.get('queries'), list):
        return [(path.stem, path)]
    if not isinstance(payload.get('cases'), list):
        raise ValueError(
            f'{path} is neither a source sweep nor a pressure summary'
        )

    paths: list[tuple[str, Path]] = []
    for case_row in payload['cases']:
        if not isinstance(case_row, dict):
            continue
        case_name = str(case_row.get('case') or path.stem)
        repeat_rows = case_row.get('repeat_rows')
        if isinstance(repeat_rows, list) and repeat_rows:
            for repeat_row in repeat_rows:
                if not isinstance(repeat_row, dict):
                    continue
                output = repeat_row.get('output')
                if isinstance(output, str):
                    paths.append((case_name, Path(output)))
            continue
        output = case_row.get('output')
        if isinstance(output, str):
            paths.append((case_name, Path(output)))
    if not paths:
        raise ValueError(f'{path} does not reference any sweep outputs')
    return paths


def query_rows_from_sweep(case_name: str, path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    rows: list[dict[str, Any]] = []
    for query in payload.get('queries') or []:
        if not isinstance(query, dict):
            continue
        source = query.get('source_summary') or {}
        if not isinstance(source, dict):
            source = {}
        rows.append({
            'case': case_name,
            'source_output': str(path),
            'query_index': query.get('query_index'),
            'exact': bool(query.get('exact_match')),
            'full_oracle_exact': bool(query.get('full_oracle_exact_match')),
            'mean_ms': number(query.get('mean_ms')),
            'source': source,
        })
    return rows


def current_read_units(source: dict[str, Any]) -> int | None:
    range_reads = int_metric(
        source,
        'bm25_bound_vector_upper_prefetch_range_reads',
    )
    if range_reads is not None and range_reads > 0:
        return range_reads
    contiguous_ranges = int_metric(
        source,
        'bm25_bound_vector_upper_prefetch_contiguous_ranges',
    )
    if contiguous_ranges is not None and contiguous_ranges > 0:
        return contiguous_ranges
    unique_rows = int_metric(
        source,
        'bm25_bound_vector_upper_prefetch_unique_rows',
    )
    if unique_rows is not None and unique_rows > 0:
        return unique_rows
    return None


def estimate_block(
    source: dict[str, Any],
    block_rows: int,
    proof_payload_bytes: int,
    current_row_payload_bytes: int,
) -> dict[str, Any]:
    unique_rows = int_metric(
        source,
        'bm25_bound_vector_upper_prefetch_unique_rows',
    )
    if unique_rows is None:
        unique_rows = int_metric(source, 'bm25_bound_tail_rows')
    unique_rows = max(unique_rows or 0, 0)
    current_reads = current_read_units(source)
    range_read_rows = int_metric(
        source,
        'bm25_bound_vector_upper_prefetch_range_read_rows',
    )
    if range_read_rows is None:
        range_read_rows = unique_rows

    if unique_rows == 0:
        proof_blocks = 0
    else:
        proof_blocks = math.ceil(unique_rows / block_rows)
    proof_rows = proof_blocks * block_rows
    overread_rows = max(proof_rows - unique_rows, 0)
    payload_bytes = proof_rows * proof_payload_bytes
    current_payload_bytes = range_read_rows * current_row_payload_bytes
    return {
        'block_rows': block_rows,
        'unique_rows': unique_rows,
        'current_read_units': current_reads,
        'proof_blocks': proof_blocks,
        'proof_rows': proof_rows,
        'overread_rows': overread_rows,
        'overread_ratio': ratio(overread_rows, unique_rows),
        'read_gain': ratio(
            float(current_reads) if current_reads is not None else None,
            float(proof_blocks) if proof_blocks > 0 else None,
        ),
        'payload_bytes': payload_bytes,
        'current_payload_bytes': current_payload_bytes,
        'payload_byte_gain': ratio(
            float(current_payload_bytes),
            float(payload_bytes) if payload_bytes > 0 else None,
        ),
    }


def best_block(blocks: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        block for block in blocks
        if isinstance(block.get('read_gain'), int | float)
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda block: (
            float(block['read_gain']),
            -float(block.get('overread_ratio') or 0.0),
            -int(block['block_rows']),
        ),
    )


def analyze_query(
    row: dict[str, Any],
    block_sizes: list[int],
    proof_payload_bytes: int,
    current_row_payload_bytes: int,
) -> dict[str, Any]:
    source = row['source']
    blocks = [
        estimate_block(
            source,
            block_rows,
            proof_payload_bytes,
            current_row_payload_bytes,
        )
        for block_rows in block_sizes
    ]
    best = best_block(blocks)
    return {
        'case': row['case'],
        'source_output': row['source_output'],
        'query_index': row['query_index'],
        'exact': row['exact'],
        'full_oracle_exact': row['full_oracle_exact'],
        'mean_ms': row['mean_ms'],
        'stop_reason': source.get('stop_reason'),
        'pressure_class': source.get('pressure_class'),
        'tail_rows': source_metric(source, 'bm25_bound_tail_rows'),
        'exact_score_evaluations': source_metric(
            source,
            'exact_score_evaluations',
        ),
        'current_range_reads': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_range_reads',
        ),
        'current_range_read_rows': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_range_read_rows',
        ),
        'current_range_overread_rows': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_range_overread_rows',
        ),
        'current_unique_rows': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_unique_rows',
        ),
        'field_term_distinct_labels': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_field_term_distinct_labels',
        ),
        'field_term_label_hits': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_field_term_label_hits',
        ),
        'field_term_proto_read_estimate': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_field_term_'
            'proto_read_estimate',
        ),
        'field_term_proto_read_gain': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_field_term_proto_read_gain',
        ),
        'stream_decoded_refs': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_field_term_'
            'stream_decoded_refs',
        ),
        'stream_decoded_bytes': source_metric(
            source,
            'bm25_bound_vector_upper_prefetch_field_term_'
            'stream_decoded_bytes',
        ),
        'block_estimates': blocks,
        'best_block': best,
    }


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.median(values)


def numeric(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, int | float):
            values.append(float(value))
    return values


def summarize_case(case: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    best_blocks = [
        row['best_block'] for row in rows
        if isinstance(row.get('best_block'), dict)
    ]
    return {
        'case': case,
        'query_count': len(rows),
        'all_exact': all(row.get('exact') for row in rows),
        'all_full_oracle_exact': all(
            row.get('full_oracle_exact') for row in rows
        ),
        'mean_ms': mean(numeric(rows, 'mean_ms')),
        'median_ms': median(numeric(rows, 'mean_ms')),
        'mean_exact_score_evaluations': mean(
            numeric(rows, 'exact_score_evaluations'),
        ),
        'median_exact_score_evaluations': median(
            numeric(rows, 'exact_score_evaluations'),
        ),
        'mean_tail_rows': mean(numeric(rows, 'tail_rows')),
        'mean_current_range_reads': mean(
            numeric(rows, 'current_range_reads'),
        ),
        'mean_current_unique_rows': mean(
            numeric(rows, 'current_unique_rows'),
        ),
        'mean_best_read_gain': mean([
            float(block['read_gain'])
            for block in best_blocks
            if isinstance(block.get('read_gain'), int | float)
        ]),
        'median_best_read_gain': median([
            float(block['read_gain'])
            for block in best_blocks
            if isinstance(block.get('read_gain'), int | float)
        ]),
        'mean_best_payload_byte_gain': mean([
            float(block['payload_byte_gain'])
            for block in best_blocks
            if isinstance(block.get('payload_byte_gain'), int | float)
        ]),
        'best_block_rows': {
            str(block_rows): sum(
                1 for block in best_blocks
                if int(block.get('block_rows') or 0) == block_rows
            )
            for block_rows in sorted({
                int(block.get('block_rows') or 0)
                for block in best_blocks
                if block.get('block_rows')
            })
        },
        'stop_reasons': count_by(rows, 'stop_reason'),
        'pressure_classes': count_by(rows, 'pressure_class'),
    }


def summarize_query_group(
    case: str,
    query_index: Any,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    best_blocks = [
        row['best_block'] for row in rows
        if isinstance(row.get('best_block'), dict)
    ]
    return {
        'case': case,
        'query_index': query_index,
        'repeat_count': len(rows),
        'all_exact': all(row.get('exact') for row in rows),
        'all_full_oracle_exact': all(
            row.get('full_oracle_exact') for row in rows
        ),
        'mean_ms': mean(numeric(rows, 'mean_ms')),
        'mean_exact_score_evaluations': mean(
            numeric(rows, 'exact_score_evaluations'),
        ),
        'mean_tail_rows': mean(numeric(rows, 'tail_rows')),
        'mean_current_range_reads': mean(
            numeric(rows, 'current_range_reads'),
        ),
        'mean_current_unique_rows': mean(
            numeric(rows, 'current_unique_rows'),
        ),
        'mean_best_read_gain': mean([
            float(block['read_gain'])
            for block in best_blocks
            if isinstance(block.get('read_gain'), int | float)
        ]),
        'mean_best_payload_byte_gain': mean([
            float(block['payload_byte_gain'])
            for block in best_blocks
            if isinstance(block.get('payload_byte_gain'), int | float)
        ]),
        'best_block_rows': {
            str(block_rows): sum(
                1 for block in best_blocks
                if int(block.get('block_rows') or 0) == block_rows
            )
            for block_rows in sorted({
                int(block.get('block_rows') or 0)
                for block in best_blocks
                if block.get('block_rows')
            })
        },
        'stop_reasons': count_by(rows, 'stop_reason'),
    }


def summarize_queries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    query_keys: dict[tuple[str, str], Any] = {}
    for row in rows:
        key = (str(row['case']), str(row.get('query_index')))
        groups.setdefault(key, []).append(row)
        query_keys.setdefault(key, row.get('query_index'))
    ordered_keys = sorted(
        groups,
        key=lambda item: (
            item[0],
            int(item[1]) if item[1].isdigit() else item[1],
        ),
    )
    return [
        summarize_query_group(case, query_keys[(case, query)], groups[key])
        for key in ordered_keys
        for case, query in [key]
    ]


def count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        text = str(value)
        counts[text] = counts.get(text, 0) + 1
    return counts


def decision(
    case_summaries: list[dict[str, Any]],
    min_read_gain: float,
) -> dict[str, Any]:
    if not all(summary.get('all_exact') for summary in case_summaries):
        return {
            'decision': 'reject',
            'reason': 'at least one input case was not exact',
        }
    if not all(summary.get('all_full_oracle_exact') for summary in case_summaries):
        return {
            'decision': 'reject',
            'reason': 'at least one input case was not full-oracle exact',
        }
    gains = [
        float(summary['mean_best_read_gain'])
        for summary in case_summaries
        if isinstance(summary.get('mean_best_read_gain'), int | float)
    ]
    if not gains:
        return {
            'decision': 'insufficient_signal',
            'reason': 'no row-upper proof work was visible in the inputs',
        }
    if min(gains) >= min_read_gain:
        return {
            'decision': 'prototype_estimator_next',
            'reason': (
                'all cases show enough estimated proof-block read gain; '
                'the next step can build a real BM25VU1 segment estimator'
            ),
        }
    if max(gains) >= min_read_gain:
        return {
            'decision': 'targeted_prototype_only',
            'reason': (
                'some pressure cases show read-gain signal, but it is not '
                'uniform enough for scheduler integration'
            ),
        }
    return {
        'decision': 'reject_current_shape',
        'reason': (
            'estimated proof-block read gain is below the acceptance '
            'threshold'
        ),
    }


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
    lines = [
        '# BM25v Tail-Aware Physical Source Estimate',
        '',
        f'- Block sizes: `{payload["block_sizes"]}`',
        f'- Proof payload bytes per row: `{payload["proof_payload_bytes"]}`',
        f'- Current row payload bytes: `{payload["current_row_payload_bytes"]}`',
        f'- Decision: `{payload["decision"]["decision"]}`',
        f'- Reason: {payload["decision"]["reason"]}',
        '',
        '## Case Summary',
        '',
        '| Case | Queries | Exact | Full oracle | Mean ms | '
        'Mean evals | Mean tail | Current reads | Best read gain | '
        'Payload byte gain | Best block rows |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | --- |',
    ]
    for summary in payload['case_summaries']:
        lines.append(
            '| {case} | {queries} | {exact} | {full} | {mean_ms} | '
            '{evals} | {tail} | {reads} | {gain} | {byte_gain} | '
            '`{blocks}` |'.format(
                case=summary['case'],
                queries=summary['query_count'],
                exact=fmt(summary.get('all_exact')),
                full=fmt(summary.get('all_full_oracle_exact')),
                mean_ms=fmt(summary.get('mean_ms')),
                evals=fmt(summary.get('mean_exact_score_evaluations')),
                tail=fmt(summary.get('mean_tail_rows')),
                reads=fmt(summary.get('mean_current_range_reads')),
                gain=fmt(summary.get('mean_best_read_gain')),
                byte_gain=fmt(summary.get('mean_best_payload_byte_gain')),
                blocks=json.dumps(summary.get('best_block_rows') or {}),
            )
        )
    lines.extend([
        '',
        '## Query Summary',
        '',
        '| Case | Query | Repeats | Tail | Reads | Unique rows | '
        'Read gain | Byte gain | Best block rows | Stop reasons |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '--- | --- |',
    ])
    for row in payload['query_summaries']:
        lines.append(
            '| {case} | {query} | {repeats} | {tail} | {reads} | '
            '{unique} | {gain} | {byte_gain} | `{blocks}` | '
            '`{stops}` |'.format(
                case=row['case'],
                query=fmt(row.get('query_index')),
                repeats=fmt(row.get('repeat_count')),
                tail=fmt(row.get('mean_tail_rows')),
                reads=fmt(row.get('mean_current_range_reads')),
                unique=fmt(row.get('mean_current_unique_rows')),
                gain=fmt(row.get('mean_best_read_gain')),
                byte_gain=fmt(row.get('mean_best_payload_byte_gain')),
                blocks=json.dumps(row.get('best_block_rows') or {}),
                stops=json.dumps(row.get('stop_reasons') or {}),
            )
        )
    lines.extend([
        '',
        '## Boundary',
        '',
        'This is an estimator. It assumes a future row-window proof-block '
        'layout can pack the threatened proof rows in proof order. It does '
        'not change scheduler behavior and does not prove a production '
        'storage format.',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    block_sizes = parse_block_sizes(args.block_sizes)
    input_paths: list[tuple[str, Path]] = []
    for source in args.source_output:
        input_paths.extend(collect_sweep_paths(source))

    raw_rows: list[dict[str, Any]] = []
    for case_name, path in input_paths:
        raw_rows.extend(query_rows_from_sweep(case_name, path))

    queries = [
        analyze_query(
            row,
            block_sizes,
            args.proof_payload_bytes,
            args.current_row_payload_bytes,
        )
        for row in raw_rows
    ]
    case_names = sorted({row['case'] for row in queries})
    case_summaries = [
        summarize_case(
            case,
            [row for row in queries if row['case'] == case],
        )
        for case in case_names
    ]
    payload = {
        'block_sizes': block_sizes,
        'proof_payload_bytes': args.proof_payload_bytes,
        'current_row_payload_bytes': args.current_row_payload_bytes,
        'source_outputs': [str(path) for _case, path in input_paths],
        'case_summaries': case_summaries,
        'query_summaries': summarize_queries(queries),
        'queries': queries,
        'decision': decision(case_summaries, args.min_read_gain),
    }
    write_json(args.output, payload)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(payload), encoding='utf-8')
    print(render_report(payload))
    if not all(summary.get('all_exact') for summary in case_summaries):
        return 2
    if not all(
        summary.get('all_full_oracle_exact') for summary in case_summaries
    ):
        return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
