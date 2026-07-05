#!/usr/bin/env python3
"""Check M605 native matrix acceptance gates."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


DEFAULT_GUARDS = 'quora,cqadupstack,webis-touche2020'
RANKING_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Check guarded M605 reranker gates from a matrix JSON.',
    )
    parser.add_argument('--matrix-json', type=Path, required=True)
    parser.add_argument('--baseline-source', default='P1-a0125-fixed-union')
    parser.add_argument('--candidate-source', default='P1-a0125+M605')
    parser.add_argument('--guard-datasets', default=DEFAULT_GUARDS)
    parser.add_argument('--min-guard-repairs', type=int, default=2)
    parser.add_argument('--min-recall-gain', type=float, default=1.0e-12)
    parser.add_argument('--min-map-gain', type=float, default=1.0e-12)
    parser.add_argument('--max-ndcg-regression', type=float, default=0.0)
    parser.add_argument('--max-mrr-regression', type=float, default=0.0)
    parser.add_argument('--max-cub-delta', type=float, default=1.0e-9)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument(
        '--allow-guard-harm',
        action='store_true',
        help='Allow accepted status even if a present guard dataset regresses.',
    )
    parser.add_argument(
        '--fail-on-reject',
        action='store_true',
        help='Exit with status 2 when the guarded gate is not accepted.',
    )
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def metric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, int | float):
        return float(value)
    return None


def delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    key: str,
) -> float | None:
    base = metric(baseline, key)
    cand = metric(candidate, key)
    if base is None or cand is None:
        return None
    return cand - base


def source_summary(
    matrix: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    macro = matrix.get('macro')
    if not isinstance(macro, dict) or source not in macro:
        raise ValueError(f'missing source in matrix macro: {source}')
    summary = macro[source]
    if not isinstance(summary, dict):
        raise ValueError(f'matrix macro source is not an object: {source}')
    return summary


def dataset_rows(matrix: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    rows = {}
    for row in matrix.get('rows') or []:
        dataset = row.get('dataset')
        source = row.get('source')
        summary = row.get('summary')
        if isinstance(dataset, str) and isinstance(source, str) and isinstance(summary, dict):
            rows[(dataset, source)] = summary
    return rows


def delta_row(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float | None]:
    result = {
        key: delta(baseline, candidate, key)
        for key in (*RANKING_METRICS, 'candidate_upper_bound')
    }
    return result


def check_macro_gates(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    deltas = delta_row(baseline, candidate)
    same_query_count = (
        int(baseline.get('query_count', -1))
        == int(candidate.get('query_count', -2))
    )
    cub_delta = deltas['candidate_upper_bound']
    checks = {
        'candidate_upper_bound_unchanged': (
            cub_delta is not None and abs(cub_delta) <= args.max_cub_delta
        ),
        'map_improved': (
            deltas['map_at_100'] is not None
            and deltas['map_at_100'] >= args.min_map_gain
        ),
        'mrr_guarded': (
            deltas['mrr_at_20'] is not None
            and deltas['mrr_at_20'] >= -args.max_mrr_regression
        ),
        'ndcg_guarded': (
            deltas['ndcg_at_10'] is not None
            and deltas['ndcg_at_10'] >= -args.max_ndcg_regression
        ),
        'query_count_same': same_query_count,
        'recall_improved': (
            deltas['recall_at_100'] is not None
            and deltas['recall_at_100'] >= args.min_recall_gain
        ),
    }
    return {
        'checks': checks,
        'deltas': deltas,
        'passed': all(checks.values()),
    }


def check_guard_dataset(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    deltas = delta_row(baseline, candidate)
    cub_delta = deltas['candidate_upper_bound']
    checks = {
        'candidate_upper_bound_unchanged': (
            cub_delta is not None and abs(cub_delta) <= args.max_cub_delta
        ),
        'map_improved': (
            deltas['map_at_100'] is not None
            and deltas['map_at_100'] >= args.min_map_gain
        ),
        'mrr_guarded': (
            deltas['mrr_at_20'] is not None
            and deltas['mrr_at_20'] >= -args.max_mrr_regression
        ),
        'ndcg_guarded': (
            deltas['ndcg_at_10'] is not None
            and deltas['ndcg_at_10'] >= -args.max_ndcg_regression
        ),
        'recall_improved': (
            deltas['recall_at_100'] is not None
            and deltas['recall_at_100'] >= args.min_recall_gain
        ),
    }
    repaired = all(checks.values())
    harmed = any(
        deltas[key] is not None and deltas[key] < -limit
        for key, limit in (
            ('map_at_100', args.min_map_gain),
            ('recall_at_100', args.min_recall_gain),
            ('mrr_at_20', args.max_mrr_regression),
            ('ndcg_at_10', args.max_ndcg_regression),
        )
    )
    return {
        'checks': checks,
        'deltas': deltas,
        'harmed': harmed,
        'repaired': repaired,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    matrix = read_json(args.matrix_json)
    baseline = source_summary(matrix, args.baseline_source)
    candidate = source_summary(matrix, args.candidate_source)
    guards = parse_csv(args.guard_datasets)
    rows = dataset_rows(matrix)
    guard_results = {}
    missing_guards = []
    for dataset in guards:
        base = rows.get((dataset, args.baseline_source))
        cand = rows.get((dataset, args.candidate_source))
        if base is None or cand is None:
            missing_guards.append(dataset)
            guard_results[dataset] = {
                'missing': True,
                'repaired': False,
            }
            continue
        guard_results[dataset] = check_guard_dataset(
            baseline=base,
            candidate=cand,
            args=args,
        )

    repaired_count = sum(
        1
        for row in guard_results.values()
        if row.get('repaired') is True
    )
    harmed_guards = [
        dataset
        for dataset, row in guard_results.items()
        if row.get('harmed') is True
    ]
    macro = check_macro_gates(
        baseline=baseline,
        candidate=candidate,
        args=args,
    )
    guard_harm_ok = args.allow_guard_harm or not harmed_guards
    accepted = (
        macro['passed']
        and repaired_count >= args.min_guard_repairs
        and guard_harm_ok
    )
    if accepted:
        status = 'accepted'
    elif not macro['passed']:
        status = 'rejected_macro_gate'
    elif not guard_harm_ok:
        status = 'rejected_guard_harm'
    else:
        status = 'rejected_guard_gate'
    payload = {
        'accepted': accepted,
        'baseline_source': args.baseline_source,
        'candidate_source': args.candidate_source,
        'created_at_unix': time.time(),
        'guard_datasets': guards,
        'guard_results': guard_results,
        'harmed_guard_datasets': harmed_guards,
        'macro_gate': macro,
        'matrix_json': str(args.matrix_json),
        'min_guard_repairs': args.min_guard_repairs,
        'missing_guard_datasets': missing_guards,
        'repaired_guard_count': repaired_count,
        'schema': 'm605_guarded_matrix_check_v1',
        'status': status,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    return payload


def fmt(value: Any) -> str:
    if value is None:
        return '-'
    if isinstance(value, int | float):
        return f'{float(value):.6f}'
    return str(value)


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['macro_gate']
    lines = [
        '# M605 Guarded Matrix Check',
        '',
        f"- Status: `{payload['status']}`",
        f"- Accepted: `{payload['accepted']}`",
        f"- Baseline: `{payload['baseline_source']}`",
        f"- Candidate: `{payload['candidate_source']}`",
        f"- Matrix: `{payload['matrix_json']}`",
        f"- Guard repairs: `{payload['repaired_guard_count']}` / "
        f"`{payload['min_guard_repairs']}` required",
        '',
        '## Macro Gate',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ]
    for key, value in macro['deltas'].items():
        lines.append(f'| `{key}` | {fmt(value)} |')
    lines.extend([
        '',
        '| Check | Passed |',
        '| --- | ---: |',
    ])
    for key, value in macro['checks'].items():
        lines.append(f'| `{key}` | `{value}` |')
    lines.extend(['', '## Guard Datasets', ''])
    lines.append(
        '| Dataset | Repaired | Harmed | dNDCG@10 | dMAP@100 | '
        'dRecall@100 | dMRR@20 | dCUB |'
    )
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for dataset, row in payload['guard_results'].items():
        if row.get('missing'):
            lines.append(f'| `{dataset}` | `False` | `-` | - | - | - | - | - |')
            continue
        deltas = row['deltas']
        lines.append(
            f'| `{dataset}` | `{row["repaired"]}` | `{row["harmed"]}` | '
            f'{fmt(deltas["ndcg_at_10"])} | {fmt(deltas["map_at_100"])} | '
            f'{fmt(deltas["recall_at_100"])} | '
            f'{fmt(deltas["mrr_at_20"])} | '
            f'{fmt(deltas["candidate_upper_bound"])} |'
        )
    if payload['missing_guard_datasets']:
        lines.extend([
            '',
            'Missing guard datasets:',
            '',
        ])
        for dataset in payload['missing_guard_datasets']:
            lines.append(f'- `{dataset}`')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'accepted': payload['accepted'],
        'repaired_guard_count': payload['repaired_guard_count'],
        'status': payload['status'],
    }, indent=2, sort_keys=True))
    if args.fail_on_reject and not payload['accepted']:
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
