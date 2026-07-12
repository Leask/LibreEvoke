#!/usr/bin/env python3
"""Bootstrap row-level M1690 teacher improvements over the frozen root."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from audit_m1690_full_candidate_teacher import (
    average_ranks,
    minmax_rows,
    softmax_rows,
)


SCHEMA = 'm1690_teacher_uncertainty_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-scale', type=float, default=30.0)
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=1690)
    return parser.parse_args()


def row_deltas(
    reference: np.ndarray,
    student: np.ndarray,
    ensemble: np.ndarray,
    *,
    score_scale: float,
) -> dict[str, np.ndarray]:
    reference_top = np.argmax(reference, axis=1)
    top1 = (
        (np.argmax(ensemble, axis=1) == reference_top).astype(np.float64)
        - (np.argmax(student, axis=1) == reference_top).astype(np.float64)
    )
    left, right = np.triu_indices(reference.shape[1], k=1)
    reference_sign = np.sign(reference[:, left] - reference[:, right])
    student_sign = np.sign(student[:, left] - student[:, right])
    ensemble_sign = np.sign(ensemble[:, left] - ensemble[:, right])
    pair = np.mean(ensemble_sign == reference_sign, axis=1) - np.mean(
        student_sign == reference_sign,
        axis=1,
    )
    spearman = []
    for reference_row, student_row, ensemble_row in zip(
        reference,
        student,
        ensemble,
        strict=True,
    ):
        reference_rank = average_ranks(reference_row)
        student_rank = average_ranks(student_row)
        ensemble_rank = average_ranks(ensemble_row)
        student_rho = np.corrcoef(reference_rank, student_rank)[0, 1]
        ensemble_rho = np.corrcoef(reference_rank, ensemble_rank)[0, 1]
        spearman.append(float(ensemble_rho - student_rho))
    normalized_reference = minmax_rows(reference, score_scale)
    student_kl = row_kl(
        normalized_reference,
        minmax_rows(student, score_scale),
    )
    ensemble_kl = row_kl(
        normalized_reference,
        minmax_rows(ensemble, score_scale),
    )
    return {
        'top1': top1,
        'pairwise': pair,
        'spearman': np.asarray(spearman, dtype=np.float64),
        'kl_reduction': student_kl - ensemble_kl,
    }


def row_kl(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    reference_probability = softmax_rows(reference).astype(
        np.float64,
        copy=True,
    )
    candidate_probability = softmax_rows(candidate).astype(
        np.float64,
        copy=True,
    )
    epsilon = 1.0e-12
    reference_log = np.log(np.clip(reference_probability, epsilon, None))
    candidate_log = np.log(np.clip(candidate_probability, epsilon, None))
    return np.sum(
        reference_probability * (reference_log - candidate_log),
        axis=1,
    )


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
    chunk_size: int = 500,
) -> dict[str, Any]:
    generator = np.random.default_rng(seed)
    means = []
    for offset in range(0, samples, chunk_size):
        count = min(chunk_size, samples - offset)
        indexes = generator.integers(
            0,
            len(values),
            size=(count, len(values)),
        )
        means.append(values[indexes].mean(axis=1))
    bootstrap = np.concatenate(means)
    low, high = np.quantile(bootstrap, (0.025, 0.975))
    return {
        'mean': float(np.mean(values)),
        'ci95_low': float(low),
        'ci95_high': float(high),
        'positive_rows': int(np.sum(values > 0.0)),
        'negative_rows': int(np.sum(values < 0.0)),
        'zero_rows': int(np.sum(values == 0.0)),
        'robust_positive': bool(low > 0.0),
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1690 Teacher Uncertainty Audit',
        '',
        '| Metric | Mean | 95% low | 95% high | + rows | - rows | Robust |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for name, result in payload['metrics'].items():
        lines.append(
            f"| {name} | {result['mean']:+.6f} | "
            f"{result['ci95_low']:+.6f} | {result['ci95_high']:+.6f} | "
            f"{result['positive_rows']} | {result['negative_rows']} | "
            f"{'yes' if result['robust_positive'] else 'no'} |"
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    scores = np.load(args.scores)
    deltas = row_deltas(
        scores['cross_scores'],
        scores['student_scores'],
        scores['ensemble_scores'],
        score_scale=args.score_scale,
    )
    metrics = {
        name: bootstrap_mean_interval(
            values,
            samples=args.bootstrap_samples,
            seed=args.seed + offset,
        )
        for offset, (name, values) in enumerate(deltas.items())
    }
    payload = {
        'schema': SCHEMA,
        'rows': int(scores['cross_scores'].shape[0]),
        'candidates_per_row': int(scores['cross_scores'].shape[1]),
        'bootstrap_samples': args.bootstrap_samples,
        'seed': args.seed,
        'metrics': metrics,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(render(payload), end='')


if __name__ == '__main__':
    main()
