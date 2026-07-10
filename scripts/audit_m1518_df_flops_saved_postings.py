#!/usr/bin/env python3
"""Audit DF-FLOPS weights on saved sparse document representations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from m1518_df_flops import generalized_logistic_df_weight


DF_BINS = (0.0, 0.01, 0.05, 0.10, 0.15, 0.20, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=65_536)
    parser.add_argument('--alpha', type=float, default=0.10)
    parser.add_argument('--beta', type=float, default=10.0)
    return parser.parse_args()


def audit_saved_postings(
    path: Path,
    *,
    width: int,
    alpha: float,
    beta: float,
) -> dict[str, Any]:
    document_count = 0
    active_counts = np.zeros(width, dtype=np.int64)
    activation_sums = np.zeros(width, dtype=np.float64)

    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            dimensions = np.asarray(row['dimensions'], dtype=np.int64)
            weights = np.asarray(row['weights'], dtype=np.float64)
            if dimensions.shape != weights.shape:
                raise ValueError(f'invalid sparse row in {path}')
            if np.any((dimensions < 0) | (dimensions >= width)):
                raise ValueError(f'dimension outside configured width in {path}')
            if len(np.unique(dimensions)) != len(dimensions):
                raise ValueError(f'duplicate dimension within a row in {path}')
            np.add.at(active_counts, dimensions, 1)
            np.add.at(activation_sums, dimensions, np.abs(weights))
            document_count += 1

    if document_count == 0:
        raise RuntimeError(f'no document rows in {path}')

    df_ratio = active_counts / document_count
    mean_activation = activation_sums / document_count
    df_weights = generalized_logistic_df_weight(
        torch.from_numpy(df_ratio),
        alpha=alpha,
        beta=beta,
    ).numpy()
    ordinary_contribution = mean_activation**2
    conditioned_contribution = (df_weights * mean_activation) ** 2
    active = active_counts > 0

    bins = []
    for lower, upper in zip(DF_BINS[:-1], DF_BINS[1:], strict=True):
        if upper == 1.0:
            selected = active & (df_ratio >= lower) & (df_ratio <= upper)
        else:
            selected = active & (df_ratio >= lower) & (df_ratio < upper)
        bins.append(
            {
                'lower_df_ratio': lower,
                'upper_df_ratio': upper,
                'dimension_count': int(selected.sum()),
                'mean_df_weight': _safe_mean(df_weights[selected]),
                'ordinary_penalty_share': _safe_share(
                    ordinary_contribution[selected],
                    ordinary_contribution,
                ),
                'conditioned_penalty_share': _safe_share(
                    conditioned_contribution[selected],
                    conditioned_contribution,
                ),
            }
        )

    high_df = active & (df_ratio >= alpha)
    low_df = active & (df_ratio < alpha)
    top_indices = np.argsort(df_ratio)[-20:][::-1]
    return {
        'schema_version': 1,
        'documents': document_count,
        'width': width,
        'active_dimensions': int(active.sum()),
        'alpha': alpha,
        'beta': beta,
        'max_df_ratio': float(df_ratio.max()),
        'ordinary_flops': float(ordinary_contribution.sum()),
        'df_flops': float(conditioned_contribution.sum()),
        'high_df_dimension_count': int(high_df.sum()),
        'mean_high_df_weight': _safe_mean(df_weights[high_df]),
        'mean_low_df_weight': _safe_mean(df_weights[low_df]),
        'bins': bins,
        'top_df_dimensions': [
            {
                'dimension': int(index),
                'df_ratio': float(df_ratio[index]),
                'df_weight': float(df_weights[index]),
                'mean_activation': float(mean_activation[index]),
            }
            for index in top_indices
            if active[index]
        ],
        'mechanism_pass': bool(
            high_df.any()
            and low_df.any()
            and _safe_mean(df_weights[high_df])
            > _safe_mean(df_weights[low_df])
        ),
    }


def _safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(values.mean())


def _safe_share(values: np.ndarray, total_values: np.ndarray) -> float:
    total = float(total_values.sum())
    if total == 0.0:
        return 0.0
    return float(values.sum() / total)


def main() -> None:
    args = parse_args()
    payload = audit_saved_postings(
        args.documents,
        width=args.width,
        alpha=args.alpha,
        beta=args.beta,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
