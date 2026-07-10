#!/usr/bin/env python3
"""Apply the predeclared M1518-S1 paired mechanism gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PARITY_METRICS = (
    'kl',
    'pair_accuracy',
    'top_atom_df_ratio',
    'head_1pct_posting_share',
    'touched_document_ratio_mean',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flops-metrics', type=Path, required=True)
    parser.add_argument('--df-flops-metrics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pair-accuracy-tolerance', type=float, default=0.02)
    return parser.parse_args()


def load_evaluations(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('kind') == 'evaluation':
                rows.append(row)
    if not rows:
        raise RuntimeError(f'no evaluation rows in {path}')
    rows.sort(key=lambda row: int(row['optimizer_step']))
    return rows


def apply_gate(
    flops: list[dict[str, Any]],
    df_flops: list[dict[str, Any]],
    *,
    pair_accuracy_tolerance: float,
) -> dict[str, Any]:
    if pair_accuracy_tolerance < 0.0:
        raise ValueError('pair accuracy tolerance must be non-negative')
    flops_initial = flops[0]
    df_initial = df_flops[0]
    flops_final = flops[-1]
    df_final = df_flops[-1]
    flops_by_step = {
        int(row['optimizer_step']): row
        for row in flops
    }
    df_by_step = {
        int(row['optimizer_step']): row
        for row in df_flops
    }
    common_prefix_steps = sorted(
        step
        for step in set(flops_by_step) & set(df_by_step)
        if 0 < step < int(flops_final['optimizer_step'])
    )
    if not common_prefix_steps:
        raise RuntimeError('paired gate requires a pre-final parity checkpoint')
    prefix_step = common_prefix_steps[0]
    prefix_parity_errors = {
        metric: abs(
            float(flops_by_step[prefix_step][metric])
            - float(df_by_step[prefix_step][metric])
        )
        for metric in PARITY_METRICS
    }
    final_steps_match = (
        int(flops_final['optimizer_step'])
        == int(df_final['optimizer_step'])
    )
    initial_parity_errors = {
        metric: abs(float(flops_initial[metric]) - float(df_initial[metric]))
        for metric in PARITY_METRICS
    }
    initial_parity = all(
        error <= 1e-8 for error in initial_parity_errors.values()
    )
    checks = {
        'initial_parity': initial_parity,
        'pre_df_refresh_parity': all(
            error <= 1e-8 for error in prefix_parity_errors.values()
        ),
        'final_steps_match': final_steps_match,
        'top_atom_df_reduced_vs_flops': (
            float(df_final['top_atom_df_ratio'])
            < float(flops_final['top_atom_df_ratio'])
        ),
        'touch_reduced_vs_flops': (
            float(df_final['touched_document_ratio_mean'])
            < float(flops_final['touched_document_ratio_mean'])
        ),
        'pair_accuracy_within_paired_tolerance': (
            float(df_final['pair_accuracy'])
            >= float(flops_final['pair_accuracy'])
            - pair_accuracy_tolerance
        ),
        'pair_accuracy_within_initial_tolerance': (
            float(df_final['pair_accuracy'])
            >= float(df_initial['pair_accuracy'])
            - pair_accuracy_tolerance
        ),
    }
    passed = all(checks.values())
    return {
        'schema_version': 1,
        'experiment': 'M1518-S1-paired-gate',
        'pair_accuracy_tolerance': pair_accuracy_tolerance,
        'initial_parity_errors': initial_parity_errors,
        'pre_df_refresh_parity_step': prefix_step,
        'pre_df_refresh_parity_errors': prefix_parity_errors,
        'checks': checks,
        'deltas_df_minus_flops': {
            metric: float(df_final[metric]) - float(flops_final[metric])
            for metric in PARITY_METRICS
        },
        'flops_initial': flops_initial,
        'df_flops_initial': df_initial,
        'flops_final': flops_final,
        'df_flops_final': df_final,
        'decision': 'authorize_m1518_s2' if passed else 'stop_m1518_s1',
    }


def render_markdown(payload: dict[str, Any]) -> str:
    checks = payload['checks']
    lines = [
        '# M1518-S1 Paired Mechanism Gate',
        '',
        f"Decision: `{payload['decision']}`",
        '',
        '| Check | Passed |',
        '| --- | --- |',
    ]
    lines.extend(
        f'| {name} | {str(passed).lower()} |'
        for name, passed in checks.items()
    )
    lines.extend(
        [
            '',
            '| Metric | DF-FLOPS minus FLOPS |',
            '| --- | ---: |',
        ]
    )
    lines.extend(
        f'| {name} | {value:+.8f} |'
        for name, value in payload['deltas_df_minus_flops'].items()
    )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    payload = apply_gate(
        load_evaluations(args.flops_metrics),
        load_evaluations(args.df_flops_metrics),
        pair_accuracy_tolerance=args.pair_accuracy_tolerance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output.with_suffix('.md').write_text(
        render_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
