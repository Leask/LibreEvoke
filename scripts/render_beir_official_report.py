#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def fmt_float(value: float | None, digits: int = 2) -> str:
    if value is None:
        return 'n/a'
    return f'{value:.{digits}f}'


def fmt_ratio(numerator: float | None, denominator: float | None) -> str:
    if numerator is None or denominator in (None, 0):
        return 'n/a'
    return f'{numerator / denominator:.2f}x'


def fmt_delta(value: float | None, baseline: float | None) -> str:
    if value is None or baseline is None:
        return 'n/a'
    delta = value - baseline
    return f'{delta:+.2f}'


def fmt_bytes(value: int | None) -> str:
    if value is None:
        return 'n/a'
    return f'{value:,}'


def build_overview(results: dict) -> dict[str, int | float | None]:
    total = len(results)
    passed = 0
    failed = 0
    errors = 0
    ratios = []

    for entry in results.values():
        if 'error' in entry:
            errors += 1
            continue

        official = entry.get('official_qps')
        ids = (
            entry.get('psql_bm25s_ids', {})
            .get('query', {})
            .get('qps')
        )
        if ids is not None and official not in (None, 0):
            ratios.append(ids / official)
        if ids is not None and official is not None and ids >= official:
            passed += 1
        else:
            failed += 1

    return {
        'total': total,
        'passed': passed,
        'failed': failed,
        'errors': errors,
        'ratio_min': min(ratios) if ratios else None,
        'ratio_median': statistics.median(ratios) if ratios else None,
        'ratio_max': max(ratios) if ratios else None,
    }


def build_summary_rows(results: dict) -> list[str]:
    rows = []
    for dataset, entry in results.items():
        if 'error' in entry:
            rows.append(
                '| {dataset} | {official} | error | error | error | error | '
                'error | error |'.format(
                    dataset=dataset,
                    official=fmt_float(entry.get('official_qps')),
                )
            )
            continue

        official = entry.get('official_qps')
        upstream = (
            entry.get('upstream_bm25s', {})
            .get('query', {})
            .get('qps')
        )
        ids = (
            entry.get('psql_bm25s_ids', {})
            .get('query', {})
            .get('qps')
        )
        rows.append(
            '| {dataset} | {official} | {upstream} | {ids} | {ids_official} | '
            '{ids_gap} | {ids_upstream} | {status} |'.format(
                dataset=dataset,
                official=fmt_float(official),
                upstream=fmt_float(upstream),
                ids=fmt_float(ids),
                ids_official=fmt_ratio(ids, official),
                ids_gap=fmt_delta(ids, official),
                ids_upstream=fmt_ratio(ids, upstream),
                status=(
                    'pass'
                    if ids is not None and official is not None and ids >= official
                    else 'fail'
                ),
            )
        )
    return rows


def build_build_rows(results: dict) -> list[str]:
    rows = []
    for dataset, entry in results.items():
        if 'error' in entry:
            continue

        upstream_build = entry.get('upstream_bm25s', {}).get('build_ms')
        ids_entry = entry.get('psql_bm25s_ids', {})
        rows.append(
            '| {dataset} | {upstream_build} | {ids_build} | {ids_bytes} | {wall} |'.format(
                dataset=dataset,
                upstream_build=fmt_float(upstream_build, 3),
                ids_build=fmt_float(ids_entry.get('build_ms'), 3),
                ids_bytes=fmt_bytes(ids_entry.get('build_bytes')),
                wall=fmt_float(entry.get('wall_time_s'), 3),
            )
        )
    return rows


def build_error_rows(results: dict) -> list[str]:
    rows = []
    for dataset, entry in results.items():
        if 'error' not in entry:
            continue

        err = entry['error'].replace('\n', ' ')
        rows.append(f'| {dataset} | `{err}` |')
    return rows


def render_report(payload: dict, source_path: Path) -> str:
    results = payload.get('results', {})
    overview = build_overview(results)

    lines = [
        '# Official BEIR Performance Comparison',
        '',
        'Source results JSON:',
        '',
        f'- `{source_path}`',
        '',
        'Official reference source:',
        '',
        f'- {payload.get("official_source", "n/a")}',
        '',
        'Top-k:',
        '',
        f'- `{payload.get("top_k", "n/a")}`',
        '',
        'Coverage summary:',
        '',
        f'- datasets covered: `{overview["total"]}`',
        f'- official target passed: `{overview["passed"]}`',
        f'- below official target: `{overview["failed"]}`',
        f'- benchmark errors: `{overview["errors"]}`',
        f'- minimum ids/official ratio: `{fmt_ratio(overview["ratio_min"], 1.0)}`',
        f'- median ids/official ratio: `{fmt_ratio(overview["ratio_median"], 1.0)}`',
        f'- maximum ids/official ratio: `{fmt_ratio(overview["ratio_max"], 1.0)}`',
        '',
        '## Query Summary',
        '',
        '| Dataset | Official BM25S QPS | Local upstream QPS | '
        'Local psql_bm25s ids QPS | ids vs official | gap vs official | '
        'ids vs local upstream | Status |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    lines.extend(build_summary_rows(results))

    lines.extend([
        '',
        '## Build Summary',
        '',
        '| Dataset | Local upstream build ms | psql_bm25s ids build ms | '
        'psql_bm25s ids bytes | Wall time s |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    lines.extend(build_build_rows(results))

    error_rows = build_error_rows(results)
    if error_rows:
        lines.extend([
            '',
            '## Errors',
            '',
            '| Dataset | Error |',
            '| --- | --- |',
        ])
        lines.extend(error_rows)

    return '\n'.join(lines) + '\n'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render a Markdown report from official BEIR benchmark JSON.'
    )
    parser.add_argument('input', type=Path, help='Benchmark JSON file.')
    parser.add_argument('output', type=Path, help='Markdown output file.')
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding='utf-8'))
    report = render_report(payload, args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
