#!/usr/bin/env python3
"""Render a BM25v Source-Union V0 parity JSON report as Markdown."""

from __future__ import annotations

import argparse
import collections
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'
DEFAULT_INPUT = DIAGNOSTICS / 'bm25v-source-union-v0-parity-current.json'
DEFAULT_OUTPUT = REPO_ROOT / 'BM25v_Source_Union_V0_Parity_Report.md'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate the BM25v Source-Union V0 parity report.',
    )
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def display_path(path: Path | str | None) -> str:
    if path is None:
        return 'n/a'
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = (REPO_ROOT / path_obj).resolve()
    else:
        path_obj = path_obj.resolve()
    try:
        return str(path_obj.relative_to(REPO_ROOT))
    except ValueError:
        return str(path_obj)


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return f'{float(value):.{digits}f}'


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines)


def average(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def group_rows_by_dataset(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        dataset = str(row.get('dataset', 'unknown'))
        grouped[dataset].append(row)
    return dict(sorted(grouped.items()))


def dataset_failure_counts(
    failures: list[dict[str, Any]],
) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    for failure in failures:
        counts[str(failure.get('dataset', 'unknown'))] += 1
    return dict(counts)


def dataset_rows(data: dict[str, Any]) -> list[list[str]]:
    grouped = group_rows_by_dataset(data.get('results') or [])
    failures = dataset_failure_counts(data.get('failures') or [])
    rows: list[list[str]] = []
    for dataset, entries in grouped.items():
        parity = [entry.get('parity') or {} for entry in entries]
        rows.append([
            dataset,
            str(len(entries)),
            str(failures.get(dataset, 0)),
            str(sum(
                1
                for item in parity
                if item.get('gate_passed')
            )),
            str(sum(
                1
                for item in parity
                if item.get('c_matches_exact_fused')
            )),
            str(sum(
                1
                for item in parity
                if item.get('c_exact_set_match')
            )),
            str(sum(
                1
                for item in parity
                if item.get('short_result')
            )),
            fmt(average([
                float(item['overlap_c_vs_python'])
                for item in parity
                if item.get('overlap_c_vs_python') is not None
            ])),
            fmt(average([
                float(item['overlap_c_vs_exact'])
                for item in parity
                if item.get('overlap_c_vs_exact') is not None
            ])),
            fmt(average([
                float(item['recall_c_vs_exact'])
                for item in parity
                if item.get('recall_c_vs_exact') is not None
            ])),
            fmt(average([
                float(item['python_candidate_count'])
                for item in parity
                if item.get('python_candidate_count') is not None
            ])),
            fmt(average([
                float(item['c_union_candidate_count'])
                for item in parity
                if item.get('c_union_candidate_count') is not None
            ])),
            fmt(average([
                float(item['c_exact_rerank_count'])
                for item in parity
                if item.get('c_exact_rerank_count') is not None
            ])),
        ])
    for dataset, count in sorted(failures.items()):
        if dataset in grouped:
            continue
        rows.append([
            dataset,
            '0',
            str(count),
            '0',
            '0',
            '0',
            '0',
            'n/a',
            'n/a',
            'n/a',
            'n/a',
            'n/a',
            'n/a',
        ])
    return rows


def stop_reason_rows(data: dict[str, Any]) -> list[list[str]]:
    summary = data.get('summary') or {}
    reasons = summary.get('stop_reasons') or {}
    return [[reason, str(count)] for reason, count in sorted(reasons.items())]


def failure_rows(data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for failure in data.get('failures') or []:
        rows.append([
            str(failure.get('dataset', 'unknown')),
            str(failure.get('query_index', 'unknown')),
            str(failure.get('error_type', 'unknown')),
            str(failure.get('error', '')),
        ])
    return rows


def next_gate_lines(data: dict[str, Any]) -> list[str]:
    summary = data.get('summary') or {}
    parameters = data.get('parameters') or {}
    query_limit = int(parameters.get('query_limit') or 0)
    gate_passed = bool(summary.get('gate_passed'))
    note = str(data.get('note') or '')
    focused = 'focused' in note.lower()

    lines = ['## Next Gate', '']
    if focused:
        lines.extend([
            '- Run q100 with the default 15-dataset, 5k-doc, top-100 profile.',
            '- Run q300 only after q100 has `C/Python overlap = 1.0` and '
            '`C/exact overlap = 1.0` for every completed query.',
            '- If q100 mismatches, stop q300 and fix the C source scheduler, '
            'score setup, or generation metadata reader before widening.',
        ])
    elif gate_passed and query_limit < 300:
        lines.extend([
            '- q100 Source-Union V0 parity is complete.',
            '- Next run q300 with the same 15-dataset, 5k-doc, top-100 '
            'profile and `--query-limit 300`.',
            '- If q300 mismatches, stop API/storage promotion and fix the C '
            'source scheduler, score setup, or generation metadata reader.',
        ])
    elif gate_passed:
        lines.extend([
            '- q300 Source-Union V0 parity is complete.',
            '- If not already done for the same branch state, run '
            'PostgreSQL-owned immutable generation storage safety gates: '
            'publish ordering, scan pinning, crash-before/after publish, and '
            'conservative cleanup.',
            '- If C/SQL/AM changed after the last regression artifact, rerun '
            'the BM25 main 10-run regression before public SQL/API design.',
            '- After parity, storage safety, and BM25 regression are all '
            'current, Source-Union V0 is ready for the experimental '
            'product/API gate.',
        ])
    else:
        lines.extend([
            '- Do not widen this gate or start API work.',
            '- Fix the C source scheduler, score setup, or generation metadata '
            'reader, then rerun the same parity gate.',
        ])

    lines.extend([
        '- Keep field/term frontier frozen as research-only until a certified '
        'bound model beats source-union materialization.',
        '',
    ])
    return lines


def parameter_rows(data: dict[str, Any]) -> list[list[str]]:
    parameters = data.get('parameters') or {}
    names = [
        'dsn',
        'schema',
        'datasets',
        'docs_limit',
        'query_limit',
        'query_indices',
        'top_k',
        'scheduler',
        'initial_multiplier',
        'max_multiplier',
        'growth',
        'pq_subvectors',
        'pq_centroids',
        'pq_iterations',
        'shard_forest_source',
        'shard_selector_config',
        'shard_hivf_config',
        'full_vector_rerank',
    ]
    rows = []
    for name in names:
        value = parameters.get(name)
        if isinstance(value, list):
            value = ', '.join(str(item) for item in value)
        rows.append([name, str(value)])
    rows.append(['artifact_dir', display_path(data.get('artifact_dir'))])
    return rows


def render_report(data: dict[str, Any], input_path: Path) -> str:
    summary = data.get('summary') or {}
    created_at = data.get('created_at_unix')
    if isinstance(created_at, (int, float)):
        generated = datetime.fromtimestamp(
            float(created_at),
            tz=timezone.utc,
        ).isoformat()
    else:
        generated = datetime.now(tz=timezone.utc).isoformat()

    summary_rows = [
        ['Gate passed', fmt(summary.get('gate_passed'))],
        ['Expected queries', str(summary.get('expected_queries', 'n/a'))],
        ['Completed queries', str(summary.get('completed_queries', 'n/a'))],
        ['Failures', str(summary.get('failure_count', 'n/a'))],
        [
            'Command failures with diagnostic payload',
            str(summary.get('command_failure_with_payload_count', 'n/a')),
        ],
        ['Gate-passed rows', str(summary.get('gate_passed_count', 'n/a'))],
        ['C/Python exact matches', str(summary.get('c_python_exact_count', 'n/a'))],
        ['C/exact fused matches', str(summary.get('c_exact_fused_count', 'n/a'))],
        [
            'C/Python set matches',
            str(summary.get('c_python_set_match_count', 'n/a')),
        ],
        [
            'C/exact set matches',
            str(summary.get('c_exact_set_match_count', 'n/a')),
        ],
        ['Short C results', str(summary.get('short_result_count', 'n/a'))],
        ['Mean C/Python overlap', fmt(summary.get('mean_overlap_c_vs_python'))],
        ['Mean C/exact overlap', fmt(summary.get('mean_overlap_c_vs_exact'))],
        ['Mean C/Python recall', fmt(summary.get('mean_recall_c_vs_python'))],
        ['Mean C/exact recall', fmt(summary.get('mean_recall_c_vs_exact'))],
        [
            'Mean Python candidates',
            fmt(summary.get('mean_python_candidate_count')),
        ],
        [
            'Mean C union candidates',
            fmt(summary.get('mean_c_union_candidate_count')),
        ],
        [
            'Mean C exact rerank rows',
            fmt(summary.get('mean_c_exact_rerank_count')),
        ],
        ['Mean elapsed ms/query', fmt(summary.get('mean_elapsed_ms'))],
    ]

    lines = [
        '# BM25v Source-Union V0 Engineering Report',
        '',
        f'Generated at: `{generated}`',
        '',
        '## Scope',
        '',
        'This report is the engineering gate for BM25v Source-Union V0. It '
        'checks C/SQL diagnostic implementation parity against the Python '
        'fixed-L2 exact fused reference. The C path is accepted when the '
        'generation-owned source-union executor covers the exact top-k set. '
        'Strict list order is retained as tie-diagnostic telemetry because '
        'float32 score ties may order equal-score rows differently. It is not '
        'a public recall matrix and does not define the final BM25v SQL API.',
        '',
        'The default diagnostic path must read generation-owned `BM25VP1` '
        'vector metadata and `BM25VR2` lexical row metadata. Missing required '
        'sections are hard failures in the C path; `BM25VS1` is diagnostic '
        'only and must not hide production metadata gaps.',
        '',
        '## Input',
        '',
        f'- JSON artifact: `{display_path(input_path)}`',
        f'- Query artifacts: `{display_path(data.get("artifact_dir"))}`',
        '',
    ]
    if data.get('note'):
        lines.extend([
            '## Artifact Note',
            '',
            str(data['note']),
            '',
        ])
    lines.extend([
        '## Gate Summary',
        '',
        markdown_table(['Metric', 'Value'], summary_rows),
        '',
        '`Command failures with diagnostic payload` means the lower-level '
        'segment benchmark returned a non-zero process exit, but still wrote '
        'a usable Source-Union diagnostic payload. The Source-Union V0 gate '
        'uses that payload and evaluates doc-set parity explicitly.',
        '',
        '## Parameters',
        '',
        markdown_table(['Parameter', 'Value'], parameter_rows(data)),
        '',
        '## Dataset Breakdown',
        '',
        markdown_table(
            [
                'Dataset',
                'Rows',
                'Failures',
                'Gate rows',
                'C/exact order',
                'C/exact set',
                'Short C',
                'C/Python overlap',
                'C/exact overlap',
                'C/exact recall',
                'Python candidates',
                'C candidates',
                'C rerank rows',
            ],
            dataset_rows(data),
        ),
        '',
        '## Stop Reasons',
        '',
        markdown_table(['Stop reason', 'Count'], stop_reason_rows(data)),
        '',
    ])
    failures = failure_rows(data)
    if failures:
        lines.extend([
            '## Failures',
            '',
            markdown_table(['Dataset', 'Query', 'Type', 'Error'], failures),
            '',
        ])
    lines.extend(next_gate_lines(data))
    return '\n'.join(lines).rstrip()


def main() -> int:
    args = parse_args()
    input_path = args.input
    if not input_path.is_absolute():
        input_path = REPO_ROOT / input_path
    data = load_json(input_path)
    output_path = args.output
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_report(data, input_path) + '\n',
        encoding='utf-8',
    )
    print(output_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
