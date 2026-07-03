#!/usr/bin/env python3
"""Merge M549U stage-2 fixed-BM25 split outputs.

This script is intentionally strict: it validates task coverage and source
equivalence before writing the combined broad10 report.  It is meant to avoid
accidentally merging stale failed splits.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence


DEFAULT_EXPECTED_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)
DEFAULT_SOURCES = (
    'exact_dense,m549_tail768,m549u_active_locked,'
    'm549_bm25_zblend_a010,m549u_active_locked_bm25_zblend'
)


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(',') if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Strictly merge M549U fixed-BM25 split JSONs.',
    )
    parser.add_argument('--split-json', action='append', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--json-name',
        default='m549u_stage2_fixed_bm25_broad10_merged.json',
    )
    parser.add_argument(
        '--report-name',
        default='m549u_stage2_fixed_bm25_broad10_merged.md',
    )
    parser.add_argument('--expected-tasks', default=DEFAULT_EXPECTED_TASKS)
    parser.add_argument('--expected-sources', default=DEFAULT_SOURCES)
    parser.add_argument('--compiler-source', default='m549u_active_locked')
    parser.add_argument(
        '--compiler-bm25-source',
        default='m549u_active_locked_bm25_zblend',
    )
    parser.add_argument('--strict-tolerance', type=float, default=0.0)
    return parser.parse_args()


def load_payload(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: payload is not an object')
    return payload


def mean_metric(rows: Sequence[dict[str, Any]], metric: str) -> float:
    values = [float(row['metrics'].get(metric, 0.0)) for row in rows]
    return round(sum(values) / max(len(values), 1), 5)


def mean_scalar(rows: Sequence[dict[str, Any]], key: str) -> float:
    values = [float(row.get(key, 0.0)) for row in rows]
    return round(sum(values) / max(len(values), 1), 5)


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        for row in unit['rows']:
            grouped.setdefault(str(row['source']), []).append(row)
    macro = {}
    for source, rows in sorted(grouped.items()):
        macro[source] = {
            'dense_overlap_at_100': mean_scalar(rows, 'dense_overlap_at_100'),
            'map_at_100': mean_metric(rows, 'map_at_100'),
            'mrr_at_20': mean_metric(rows, 'mrr_at_20'),
            'ndcg_at_10': mean_metric(rows, 'ndcg_at_10'),
            'recall_at_100': mean_metric(rows, 'recall_at_100'),
            'tasks': len(rows),
        }
    exact = macro.get('exact_dense', {})
    exact_ndcg = float(exact.get('ndcg_at_10', 0.0))
    exact_recall = float(exact.get('recall_at_100', 0.0))
    for row in macro.values():
        row['delta_ndcg_at_10_vs_exact'] = round(
            float(row['ndcg_at_10']) - exact_ndcg,
            5,
        )
        row['delta_recall_at_100_vs_exact'] = round(
            float(row['recall_at_100']) - exact_recall,
            5,
        )
    return {'source_macro': macro}


def row_by_source(unit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = {}
    for row in unit['rows']:
        source = str(row['source'])
        if source in rows:
            raise ValueError(f'{unit["task"]}: duplicate source {source}')
        rows[source] = row
    return rows


def metric_diff(left: dict[str, Any], right: dict[str, Any], metric: str) -> float:
    return round(
        float(left['metrics'].get(metric, 0.0))
        - float(right['metrics'].get(metric, 0.0)),
        10,
    )


def scalar_diff(left: dict[str, Any], right: dict[str, Any], key: str) -> float:
    return round(float(left.get(key, 0.0)) - float(right.get(key, 0.0)), 10)


def validate_units(
    units: Sequence[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    expected_tasks = parse_csv(args.expected_tasks)
    expected_sources = parse_csv(args.expected_sources)
    task_to_unit = {}
    for unit in units:
        task = str(unit['task'])
        if task in task_to_unit:
            raise ValueError(f'duplicate task: {task}')
        task_to_unit[task] = unit
    observed_tasks = sorted(task_to_unit)
    if sorted(expected_tasks) != observed_tasks:
        raise ValueError(
            'task mismatch: '
            f'expected={sorted(expected_tasks)} observed={observed_tasks}',
        )
    checks = []
    for task in expected_tasks:
        rows = row_by_source(task_to_unit[task])
        missing_sources = sorted(set(expected_sources) - set(rows))
        if missing_sources:
            raise ValueError(f'{task}: missing sources {missing_sources}')
        checks.extend(
            compare_pair(
                task,
                rows['m549_tail768'],
                rows[args.compiler_source],
                left_name='m549_tail768',
                right_name=args.compiler_source,
                tolerance=args.strict_tolerance,
            ),
        )
        checks.extend(
            compare_pair(
                task,
                rows['m549_bm25_zblend_a010'],
                rows[args.compiler_bm25_source],
                left_name='m549_bm25_zblend_a010',
                right_name=args.compiler_bm25_source,
                tolerance=args.strict_tolerance,
            ),
        )
    return checks


def compare_pair(
    task: str,
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    left_name: str,
    right_name: str,
    tolerance: float,
) -> list[dict[str, Any]]:
    checks = []
    for metric in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20'):
        diff = metric_diff(left, right, metric)
        if abs(diff) > tolerance:
            raise ValueError(
                f'{task}: {left_name} vs {right_name} {metric} diff {diff}',
            )
        checks.append({
            'diff': diff,
            'left': left_name,
            'metric': metric,
            'right': right_name,
            'task': task,
        })
    diff = scalar_diff(left, right, 'dense_overlap_at_100')
    if abs(diff) > tolerance:
        raise ValueError(
            f'{task}: {left_name} vs {right_name} overlap diff {diff}',
        )
    checks.append({
        'diff': diff,
        'left': left_name,
        'metric': 'dense_overlap_at_100',
        'right': right_name,
        'task': task,
    })
    return checks


def fmt_float(value: Any) -> str:
    return f'{float(value):.5f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['source_macro']
    lines = [
        '# M549U Stage-2 Fixed BM25 Broad10 Merge',
        '',
        'This merged matrix validates M549U active-locked substitution under',
        'the fixed M550 z-score BM25 blend.  It is a stage-2 compatibility',
        'check, not first-stage training.',
        '',
        '## Inputs',
        '',
    ]
    for split in payload['split_jsons']:
        lines.append(f'- `{split}`')
    lines.extend([
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | dNDCG | dR@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source in parse_csv(payload['config']['expected_sources']):
        row = macro[source]
        lines.append(
            f'| `{source}` | {fmt_float(row["ndcg_at_10"])} | '
            f'{fmt_float(row["map_at_100"])} | '
            f'{fmt_float(row["recall_at_100"])} | '
            f'{fmt_float(row["mrr_at_20"])} | '
            f'{fmt_float(row["dense_overlap_at_100"])} | '
            f'{fmt_float(row["delta_ndcg_at_10_vs_exact"])} | '
            f'{fmt_float(row["delta_recall_at_100_vs_exact"])} |',
        )
    lines.extend([
        '',
        '## Equivalence Gate',
        '',
        f'- Checked pairs: `{len(payload["equivalence_checks"])}`',
        f'- Strict tolerance: `{payload["config"]["strict_tolerance"]}`',
        '- Result: pass',
        '',
        '## Per Task',
        '',
        '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for row in unit['rows']:
            metrics = row['metrics']
            lines.append(
                f'| `{unit["task"]}` | `{row["source"]}` | '
                f'{fmt_float(metrics["ndcg_at_10"])} | '
                f'{fmt_float(metrics["map_at_100"])} | '
                f'{fmt_float(metrics["recall_at_100"])} | '
                f'{fmt_float(metrics["mrr_at_20"])} | '
                f'{fmt_float(row["dense_overlap_at_100"])} |',
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    units = []
    split_jsons = []
    config = None
    for path in args.split_json:
        payload = load_payload(path)
        split_jsons.append(str(path))
        if config is None:
            config = payload.get('config', {})
        units.extend(payload.get('units', []))
    checks = validate_units(units, args=args)
    output = {
        'config': {
            'compiler_bm25_source': args.compiler_bm25_source,
            'compiler_source': args.compiler_source,
            'expected_sources': args.expected_sources,
            'expected_tasks': parse_csv(args.expected_tasks),
            'source_config': config or {},
            'strict_tolerance': float(args.strict_tolerance),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'equivalence_checks': checks,
        'split_jsons': split_jsons,
        'summary': summarize(units),
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    json_path = args.output_root / args.json_name
    json_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_root / args.report_name, output)
    print(f'wrote {json_path}')
    print(f'wrote {args.output_root / args.report_name}')


if __name__ == '__main__':
    main()
