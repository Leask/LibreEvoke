#!/usr/bin/env python3
"""Derive the M1518B DF-loss scale from the first causal paired batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PARITY_FIELDS = ('kl', 'flops_q')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flops-metrics', type=Path, required=True)
    parser.add_argument('--df-flops-metrics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    return parser.parse_args()


def load_training_rows(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('kind') != 'training':
                continue
            rows[int(row['optimizer_step'])] = row
    if not rows:
        raise RuntimeError(f'no training rows in {path}')
    return rows


def derive_budget_scale(
    flops_rows: dict[int, dict[str, Any]],
    df_rows: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    active_steps = sorted(
        step
        for step, row in df_rows.items()
        if row.get('df_weights_active') is True
    )
    if not active_steps:
        raise RuntimeError('DF-FLOPS metrics never activate DF weights')
    step = active_steps[0]
    if step not in flops_rows:
        raise RuntimeError(f'paired FLOPS row missing at step {step}')
    flops = flops_rows[step]
    df_flops = df_rows[step]
    parity_errors = {
        field: abs(float(flops[field]) - float(df_flops[field]))
        for field in PARITY_FIELDS
    }
    if any(error > 1e-8 for error in parity_errors.values()):
        raise RuntimeError(
            'first active batch is not causally paired: '
            f'{parity_errors}'
        )
    ordinary = float(flops['flops_d'])
    conditioned = float(df_flops['flops_d'])
    if ordinary <= 0.0 or conditioned <= 0.0:
        raise RuntimeError('document regularizers must be positive')
    scale = ordinary / conditioned
    return {
        'schema_version': 1,
        'experiment': 'M1518B-budget-match-derivation',
        'optimizer_step': step,
        'parity_errors': parity_errors,
        'ordinary_document_flops': ordinary,
        'conditioned_document_flops': conditioned,
        'df_loss_scale': scale,
        'selection_surface': 'first_df_active_paired_training_batch',
        'uses_qrels': False,
    }


def main() -> None:
    args = parse_args()
    payload = derive_budget_scale(
        load_training_rows(args.flops_metrics),
        load_training_rows(args.df_flops_metrics),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
