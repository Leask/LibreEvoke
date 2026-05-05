#!/usr/bin/env python3
"""Analyze BM25v source-aware pressure output JSON files."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = Path('/tmp/bm25v-pressure-analysis/summary.json')
DEFAULT_REPORT = Path('/tmp/bm25v-pressure-analysis/summary.md')
CLASS_KEYS = (
    (
        'latency_heavy',
        'Latency-heavy',
        'mean_ms',
        'High end-to-end latency.',
    ),
    (
        'stream_pressure_heavy',
        'Stream-pressure-heavy',
        'stream_pressure_score',
        'High query-active stream refs, bytes, or label count.',
    ),
    (
        'exact_eval_heavy',
        'Exact-eval-heavy',
        'exact_score_evaluations',
        'High bounded-tail exact score evaluation count.',
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Summarize per-query BM25v pressure metrics and identify the '
            'queries that should drive the next scheduler/layout iteration.'
        ),
    )
    parser.add_argument(
        '--case-output',
        action='append',
        default=[],
        metavar='CASE=PATH',
        help='Per-case output JSON from a source-aware guard run.',
    )
    parser.add_argument('--top-n', type=int, default=5)
    parser.add_argument(
        '--target-scheduler',
        default='source_aware_verify',
        help='Scheduler name to use in generated target guard commands.',
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    if not args.case_output:
        raise ValueError('at least one --case-output CASE=PATH is required')
    if args.top_n <= 0:
        raise ValueError('--top-n must be positive')
    return args


def parse_case_outputs(raw_items: list[str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for item in raw_items:
        if '=' not in item:
            raise ValueError('--case-output must use CASE=PATH syntax')
        case, raw_path = item.split('=', 1)
        case = case.strip()
        if not case:
            raise ValueError('case name must not be empty')
        paths[case] = Path(raw_path).expanduser()
    return paths


def as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def metric(summary: dict[str, Any], key: str) -> float | None:
    return as_float(summary.get(key))


def load_case(case: str, path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    rows: list[dict[str, Any]] = []
    for query in payload.get('queries') or []:
        source = query.get('source_summary') or {}
        row = {
            'case': case,
            'query_index': query.get('query_index'),
            'query_name': query.get('query_name'),
            'success': query.get('success'),
            'exact': query.get('exact_match'),
            'full_oracle_exact': query.get('full_oracle_exact_match'),
            'mean_ms': metric(query, 'mean_ms'),
            'stop_reason': source.get('stop_reason'),
            'pressure_class': source.get('pressure_class'),
            'exact_score_evaluations': (
                metric(source, 'exact_score_evaluations')
            ),
            'probe_score_overhead': query.get('probe_score_overhead'),
            'actual_source_prefix_sum': (
                metric(source, 'vector_candidate_count') or 0.0
            ) + (metric(source, 'bm25_candidate_count') or 0.0),
            'bm25_tail_rows': metric(source, 'bm25_bound_tail_rows'),
            'bm25_cheap_threat_rows': (
                metric(source, 'bm25_bound_cheap_threat_rows')
            ),
            'bm25_vector_safe_rows': (
                metric(source, 'bm25_bound_vector_safe_rows')
            ),
            'bm25_exact_threat_rows': (
                metric(source, 'bm25_bound_exact_threat_rows')
            ),
            'vector_upper_cache_misses': (
                metric(source, 'bm25_bound_vector_upper_cache_misses')
            ),
            'vector_upper_prefetch_rows': (
                metric(source, 'bm25_bound_vector_upper_prefetch_rows')
            ),
            'stream_refs': metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_stream_'
                'decoded_refs',
            ),
            'stream_bytes': metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_stream_'
                'decoded_bytes',
            ),
            'stream_labels': metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_stream_'
                'matched_labels',
            ),
            'stream_decode_ms': metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_stream_'
                'decode_ms',
            ),
            'stream_prefetched': metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_stream_'
                'prefetched',
            ),
            'stream_rows': metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_stream_rows',
            ),
            'stream_over_cap': metric(
                source,
                'bm25_bound_vector_upper_prefetch_field_term_stream_over_cap',
            ),
        }
        row['stream_pressure_score'] = (
            (row['stream_refs'] or 0.0) +
            ((row['stream_bytes'] or 0.0) / 16.0) +
            ((row['stream_labels'] or 0.0) * 16.0)
        )
        rows.append(row)
    stop_reasons = collections.Counter(
        row.get('stop_reason') or 'unknown'
        for row in rows
    )
    return {
        'case': case,
        'path': str(path),
        'summary': payload.get('summary') or {},
        'queries': rows,
        'stop_reasons': dict(sorted(stop_reasons.items())),
    }


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def compact_case(case_payload: dict[str, Any]) -> dict[str, Any]:
    queries = case_payload['queries']

    def values(key: str) -> list[float]:
        return [
            float(row[key])
            for row in queries
            if isinstance(row.get(key), (int, float))
        ]

    return {
        'case': case_payload['case'],
        'path': case_payload['path'],
        'query_count': len(queries),
        'all_exact': all(row.get('exact') for row in queries),
        'all_full_oracle_exact': all(
            row.get('full_oracle_exact')
            for row in queries
        ),
        'mean_ms': mean(values('mean_ms')),
        'mean_stream_decode_ms': mean(values('stream_decode_ms')),
        'mean_stream_refs': mean(values('stream_refs')),
        'mean_stream_bytes': mean(values('stream_bytes')),
        'mean_stream_labels': mean(values('stream_labels')),
        'mean_stream_prefetched': mean(values('stream_prefetched')),
        'mean_stream_over_cap': mean(values('stream_over_cap')),
        'mean_exact_score_evaluations': mean(
            values('exact_score_evaluations')
        ),
        'stop_reasons': case_payload['stop_reasons'],
    }


def top_rows(
    rows: list[dict[str, Any]],
    key: str,
    top_n: int,
) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: row.get(key) if row.get(key) is not None else -1,
        reverse=True,
    )[:top_n]


def row_identity(row: dict[str, Any]) -> tuple[str, Any]:
    return (str(row.get('case')), row.get('query_index'))


def build_query_classes(
    rows: list[dict[str, Any]],
    top_n: int,
) -> dict[str, list[dict[str, Any]]]:
    classes: dict[str, list[dict[str, Any]]] = {}
    row_class_map: dict[tuple[str, Any], list[str]] = collections.defaultdict(
        list,
    )
    for class_name, _title, metric_key, reason in CLASS_KEYS:
        class_rows: list[dict[str, Any]] = []
        for rank, row in enumerate(top_rows(rows, metric_key, top_n), start=1):
            entry = {
                key: row.get(key)
                for key in (
                    'case',
                    'query_index',
                    'query_name',
                    'mean_ms',
                    'stream_refs',
                    'stream_bytes',
                    'stream_labels',
                    'stream_pressure_score',
                    'stream_decode_ms',
                    'stream_prefetched',
                    'stream_over_cap',
                    'exact_score_evaluations',
                    'pressure_class',
                    'stop_reason',
                )
            }
            entry.update({
                'rank': rank,
                'metric': metric_key,
                'metric_value': row.get(metric_key),
                'reason': reason,
            })
            class_rows.append(entry)
            row_class_map[row_identity(row)].append(class_name)
        classes[class_name] = class_rows

    for row in rows:
        row['query_classes'] = row_class_map.get(row_identity(row), [])

    return classes


def representative_targets(
    classes: dict[str, list[dict[str, Any]]],
) -> dict[str, list[int]]:
    targets: dict[str, set[int]] = collections.defaultdict(set)
    for class_rows in classes.values():
        if not class_rows:
            continue
        row = class_rows[0]
        query_index = row.get('query_index')
        if isinstance(query_index, int):
            targets[str(row['case'])].add(query_index)
    return {
        case: sorted(query_indices)
        for case, query_indices in sorted(targets.items())
    }


def target_commands(
    targets: dict[str, list[int]],
    scheduler: str,
) -> list[str]:
    commands: list[str] = []
    for case, query_indices in targets.items():
        indices = ','.join(str(query_index) for query_index in query_indices)
        commands.append(
            'python3 scripts/benchmark_bm25v_source_aware_pressure.py '
            f'--cases {case} '
            f'--query-indices {indices} '
            '--query-limit 25 '
            f'--scheduler {scheduler} '
            '--stream-row-cap 0 '
            '--max-load1 64 '
            '--resource-check-sleep-seconds 1'
        )
    return commands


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


def render_top_table(title: str, rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        f'## {title}',
        '',
        '| Case | Query | ms | Stream refs | Stream bytes | Labels | '
        'Decode ms | Prefetch | Over cap | Exact evals | Stop reason |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | --- |',
    ]
    for row in rows:
        lines.append(
            '| {case} | {query} | {ms} | {refs} | {bytes_} | {labels} | '
            '{decode} | {prefetch} | {over_cap} | {evals} | {stop} |'.format(
                case=row['case'],
                query=fmt(row.get('query_index')),
                ms=fmt(row.get('mean_ms')),
                refs=fmt(row.get('stream_refs'), 1),
                bytes_=fmt(row.get('stream_bytes'), 1),
                labels=fmt(row.get('stream_labels'), 1),
                decode=fmt(row.get('stream_decode_ms')),
                prefetch=fmt(row.get('stream_prefetched'), 1),
                over_cap=fmt(row.get('stream_over_cap'), 1),
                evals=fmt(row.get('exact_score_evaluations'), 1),
                stop=row.get('stop_reason') or '-',
            )
        )
    lines.append('')
    return lines


def render_class_table(
    title: str,
    rows: list[dict[str, Any]],
) -> list[str]:
    lines = [
        f'### {title}',
        '',
        '| Rank | Case | Query | Driver | ms | Stream refs | Stream bytes | '
        'Labels | Exact evals | Stop reason |',
        '| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | '
        '--- |',
    ]
    for row in rows:
        lines.append(
            '| {rank} | {case} | {query} | {driver} | {ms} | {refs} | '
            '{bytes_} | {labels} | {evals} | {stop} |'.format(
                rank=fmt(row.get('rank')),
                case=row['case'],
                query=fmt(row.get('query_index')),
                driver=row.get('metric') or '-',
                ms=fmt(row.get('mean_ms')),
                refs=fmt(row.get('stream_refs'), 1),
                bytes_=fmt(row.get('stream_bytes'), 1),
                labels=fmt(row.get('stream_labels'), 1),
                evals=fmt(row.get('exact_score_evaluations'), 1),
                stop=row.get('stop_reason') or '-',
            )
        )
    lines.append('')
    return lines


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        '# BM25v Pressure Output Analysis',
        '',
        '| Case | Queries | Exact | Full oracle | Mean ms | Decode ms | '
        'Refs | Bytes | Labels | Prefetch | Over cap | Exact evals |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for case in payload['cases']:
        lines.append(
            '| {case} | {queries} | {exact} | {full} | {ms} | {decode} | '
            '{refs} | {bytes_} | {labels} | {prefetch} | {over_cap} | '
            '{evals} |'.format(
                case=case['case'],
                queries=case['query_count'],
                exact=fmt(case['all_exact']),
                full=fmt(case['all_full_oracle_exact']),
                ms=fmt(case['mean_ms']),
                decode=fmt(case['mean_stream_decode_ms']),
                refs=fmt(case['mean_stream_refs'], 1),
                bytes_=fmt(case['mean_stream_bytes'], 1),
                labels=fmt(case['mean_stream_labels'], 1),
                prefetch=fmt(case['mean_stream_prefetched'], 1),
                over_cap=fmt(case['mean_stream_over_cap'], 1),
                evals=fmt(case['mean_exact_score_evaluations'], 1),
            )
        )
    lines.append('')
    for title, key in (
        ('Slowest Queries', 'mean_ms'),
        ('Highest Stream Pressure', 'stream_pressure_score'),
        ('Most Exact Score Evaluations', 'exact_score_evaluations'),
    ):
        lines.extend(render_top_table(title, top_rows(
            payload['queries'],
            key,
            payload['top_n'],
        )))
    lines.extend([
        '## Query-Class Baseline',
        '',
        'These classes are diagnostic targets for scheduler/layout work. They '
        'are selected from the current pressure outputs and do not change query '
        'semantics.',
        '',
    ])
    for class_name, title, _metric_key, reason in CLASS_KEYS:
        lines.append(f'- `{class_name}`: {reason}')
    lines.append('')
    for class_name, title, _metric_key, _reason in CLASS_KEYS:
        lines.extend(render_class_table(
            title,
            payload['query_classes'][class_name],
        ))
    lines.extend([
        '## Representative Target Commands',
        '',
        'Run these short guards before and after scheduler changes. They cover '
        'one top-ranked query from each pressure class.',
        '',
    ])
    for command in payload['target_commands']:
        lines.extend(['```bash', command, '```', ''])
    lines.extend([
        '## Interpretation',
        '',
        '- `stream_over_cap=1` with `stream_prefetched=0` means the broad '
        'query-active stream was decoded for telemetry but was intentionally '
        'not materialized.',
        '- Queries that are slow and stream-pressure-heavy are the best '
        'targets for the next selective source/layout experiment.',
        '- If exactness is already green, prefer reducing source pressure and '
        'setup work over widening `stream_prefetch_row_cap`.',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    case_paths = parse_case_outputs(args.case_output)
    case_payloads = [
        load_case(case, path)
        for case, path in case_paths.items()
    ]
    queries = [
        row
        for case_payload in case_payloads
        for row in case_payload['queries']
    ]
    query_classes = build_query_classes(queries, args.top_n)
    targets = representative_targets(query_classes)
    payload = {
        'top_n': args.top_n,
        'cases': [compact_case(case) for case in case_payloads],
        'queries': queries,
        'query_classes': query_classes,
        'representative_targets': targets,
        'target_commands': target_commands(targets, args.target_scheduler),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
    report = render_report(payload)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding='utf-8')
    print(report)
    if not all(case['all_exact'] for case in payload['cases']):
        return 2
    if not all(case['all_full_oracle_exact'] for case in payload['cases']):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
