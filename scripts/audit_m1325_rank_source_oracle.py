#!/usr/bin/env python3
"""M1325 rank-source oracle over existing two-stage replays.

This is a no-DB capacity audit. It reads M1318-style anatomy JSON files and
asks whether query-level choice among existing rank sources can remove row
harm. If the oracle is weak, another rank-source selector/gate branch is not
worth training.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1318_two_stage_row_anatomy import dataset_summary
from audit_m1318_two_stage_row_anatomy import metric_delta
from audit_m1318_two_stage_row_anatomy import query_harm_summary
from replay_m1250_low_action_reserve_native import summarize_rows


DEFAULT_OUTPUT_ROOT = Path('runs/m1325_rank_source_oracle_risk7_v1')
DEFAULT_INPUTS = (
    'runs/m1321_signed_sum_candidate_two_stage_risk7_v1/m1318_anatomy.json,'
    'runs/m1324_low_reserve_candidate_two_stage_risk7_v1/m1318_anatomy.json'
)


def parse_csv(value: str) -> list[str]:
    return [
        part.strip()
        for part in value.split(',')
        if part.strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Query-level oracle over existing rank-source rows.',
    )
    parser.add_argument('--inputs', default=DEFAULT_INPUTS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def metric_utility(metrics: dict[str, float]) -> float:
    return (
        5.0 * float(metrics['recall_at_100'])
        + 3.0 * float(metrics['map_at_100'])
        + 2.0 * float(metrics['ndcg_at_10'])
        + 2.0 * float(metrics['mrr_at_20'])
        + float(metrics['candidate_upper_bound'])
    )


def delta_utility(delta: dict[str, float]) -> float:
    return (
        5.0 * float(delta['recall_at_100'])
        + 3.0 * float(delta['map_at_100'])
        + 2.0 * float(delta['ndcg_at_10'])
        + 2.0 * float(delta['mrr_at_20'])
        + float(delta['candidate_upper_bound'])
    )


def baseline_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        'baseline_metrics': row['baseline_metrics'],
        'candidate_selected_count': 0,
        'dataset': row['dataset'],
        'delta_vs_baseline': {
            key: 0.0 for key in METRIC_KEYS
        },
        'metrics': row['baseline_metrics'],
        'query_id': row['query_id'],
        'selected_count': 0,
        'variant': 'baseline',
    }


def load_rows(paths: list[str]) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    rows_by_query: dict[str, dict[str, dict[str, Any]]] = {}
    datasets: set[str] = set()
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        for variant, rows in payload['query_rows'].items():
            for row in rows:
                key = str(row['query_id'])
                datasets.add(str(row['dataset']))
                rows_by_query.setdefault(key, {})
                rows_by_query[key].setdefault('baseline', baseline_row(row))
                rows_by_query[key][variant] = row
    return {
        key: list(variant_rows.values())
        for key, variant_rows in sorted(rows_by_query.items())
    }, sorted(datasets)


def choose_best(
    rows: list[dict[str, Any]],
    *,
    mode: str,
) -> dict[str, Any]:
    baseline = next(row for row in rows if row['variant'] == 'baseline')
    candidates = [row for row in rows if row['variant'] != 'baseline']
    if mode == 'best_any':
        return max(
            [baseline, *candidates],
            key=lambda row: (metric_utility(row['metrics']), row['variant']),
        )
    if mode == 'best_nonnegative_else_baseline':
        safe = [
            row for row in candidates
            if all(float(row['delta_vs_baseline'][key]) >= 0.0 for key in METRIC_KEYS)
        ]
        if not safe:
            return baseline
        return max(
            safe,
            key=lambda row: (delta_utility(row['delta_vs_baseline']), row['variant']),
        )
    raise ValueError(f'unknown mode: {mode}')


def summarize_variant(
    *,
    baseline: dict[str, Any],
    rows: list[dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    summary = summarize_rows(rows)
    return source_row(
        baseline=baseline,
        name=variant,
        summary=summary,
    ) | {
        'datasets': dataset_summary(rows),
        'query_harm': query_harm_summary(rows),
    }


def variant_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        variant = str(row['variant'])
        counts[variant] = counts.get(variant, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['variants'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1325 Rank-Source Oracle',
        '',
        'M1325 reads existing two-stage replay rows and tests whether',
        'query-level source choice has enough capacity to remove row harm.',
        '',
        f'- Inputs: `{", ".join(payload["inputs"])}`',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["baseline"]["query_count"]}`',
        '',
        '## Oracle Summary',
        '',
        '| Variant | NegMetrics | DatasetNeg | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        dataset_neg = sum(
            item['negative_metric_count']
            for item in row['datasets'].values()
        )
        lines.append(
            f'| `{row["variant"]}` | {row["negative_metric_count"]} | '
            f'{dataset_neg} | {fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Selection Counts',
        '',
        '| Oracle | Source | Queries |',
        '| --- | --- | ---: |',
    ])
    for oracle, counts in payload['selection_counts'].items():
        for source, count in counts.items():
            lines.append(f'| `{oracle}` | `{source}` | {count} |')
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    strict = payload['variants']['oracle_best_nonnegative_else_baseline']
    any_oracle = payload['variants']['oracle_best_any']
    strict_dataset_neg = sum(
        row['negative_metric_count']
        for row in strict['datasets'].values()
    )
    if strict['negative_metric_count'] == 0 and strict_dataset_neg == 0:
        return (
            'Rank-source choice has clean capacity if a safe selector can be '
            'made observable. Do not train a selector yet; first inspect the '
            'chosen-source features and failure cases.'
        )
    if any_oracle['score'] > strict['score'] + 0.01:
        return (
            'Unconstrained source choice has capacity, but the strict safe '
            'oracle gives back too much. The next work must make safety '
            'intrinsic to the rank source, not train another post-hoc gate.'
        )
    return (
        'Rank-source choice has weak capacity. Stop selector variants over '
        'these sources and design a new ranking objective/source.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    inputs = parse_csv(args.inputs)
    rows_by_query, datasets = load_rows(inputs)
    query_rows = list(rows_by_query.values())
    baseline_rows = [
        next(row for row in rows if row['variant'] == 'baseline')
        for rows in query_rows
    ]
    baseline = summarize_rows(baseline_rows)
    oracle_rows = {
        'oracle_best_any': [
            choose_best(rows, mode='best_any')
            for rows in query_rows
        ],
        'oracle_best_nonnegative_else_baseline': [
            choose_best(rows, mode='best_nonnegative_else_baseline')
            for rows in query_rows
        ],
    }
    variants = {
        name: summarize_variant(
            baseline=baseline,
            rows=rows,
            variant=name,
        )
        for name, rows in oracle_rows.items()
    }
    output_json = args.output_json or (
        args.output_root / 'm1325_rank_source_oracle.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1325_rank_source_oracle.md'
    )
    payload = {
        'baseline': baseline,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'inputs': inputs,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_rows': oracle_rows,
        'schema': 'm1325_rank_source_oracle_v1',
        'selection_counts': {
            name: variant_counts(rows)
            for name, rows in oracle_rows.items()
        },
        'variants': variants,
    }
    payload['interpretation'] = interpret(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
