#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import write_json
from audit_m1111_profile_choice_oracle import aggregate, delta
from train_m1112_profile_selector_smoke import (
    apply_selector,
    build_rows,
    parse_args as parse_base_args,
)


FEATURES = (
    'candidate_count',
    'lex_nonzero',
    'atom_nonzero',
    'lex_atom_top100_jaccard',
    'lex_std',
    'atom_std',
    'atom_minus_lex_std',
)


def parse_args() -> argparse.Namespace:
    args = parse_base_args()
    args.epochs = 400
    args.learning_rate = 0.1
    args.l2 = 0.01
    return args


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def standardize(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, float]]:
    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    for feature in FEATURES:
        values = [float(row['features'][feature]) for row in rows]
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        means[feature] = mean
        scales[feature] = math.sqrt(variance) or 1.0
    return means, scales


def vector(
    row: Mapping[str, Any],
    means: Mapping[str, float],
    scales: Mapping[str, float],
) -> list[float]:
    return [
        (float(row['features'][feature]) - means[feature]) / scales[feature]
        for feature in FEATURES
    ]


def train_logistic(
    rows: Sequence[Mapping[str, Any]],
    *,
    epochs: int,
    learning_rate: float,
    l2: float,
) -> tuple[list[float], float, dict[str, float], dict[str, float]]:
    means, scales = standardize(rows)
    weights = [0.0 for _feature in FEATURES]
    bias = 0.0
    vectors = [vector(row, means, scales) for row in rows]
    labels = [1.0 if row['alt_label'] else 0.0 for row in rows]
    for _epoch in range(epochs):
        grad_w = [0.0 for _feature in FEATURES]
        grad_b = 0.0
        for values, label in zip(vectors, labels, strict=True):
            score = bias + sum(w * x for w, x in zip(weights, values, strict=True))
            error = sigmoid(score) - label
            for index, value in enumerate(values):
                grad_w[index] += error * value
            grad_b += error
        count = max(1, len(rows))
        for index in range(len(weights)):
            grad = grad_w[index] / count + l2 * weights[index]
            weights[index] -= learning_rate * grad
        bias -= learning_rate * grad_b / count
    return weights, bias, means, scales


def probabilities(
    rows: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    bias: float,
    means: Mapping[str, float],
    scales: Mapping[str, float],
) -> list[float]:
    output: list[float] = []
    for row in rows:
        values = vector(row, means, scales)
        score = bias + sum(w * x for w, x in zip(weights, values, strict=True))
        output.append(sigmoid(score))
    return output


def aggregate_selected(
    rows: Sequence[Mapping[str, Any]],
    probs: Sequence[float],
    *,
    threshold: float,
) -> dict[str, float]:
    selected = [
        row['alt'] if prob >= threshold else row['base']
        for row, prob in zip(rows, probs, strict=True)
    ]
    return aggregate(selected)


def choose_threshold(
    rows: Sequence[Mapping[str, Any]],
    probs: Sequence[float],
) -> tuple[float, dict[str, float]]:
    candidates = sorted(set([0.5, *probs]))
    best_threshold = 0.5
    best_metrics = aggregate_selected(rows, probs, threshold=0.5)
    best_score = (
        best_metrics['map_at_100'],
        best_metrics['ndcg_at_10'],
        best_metrics['mrr_at_20'],
        best_metrics['recall_at_100'],
    )
    for threshold in candidates:
        metrics = aggregate_selected(rows, probs, threshold=threshold)
        score = (
            metrics['map_at_100'],
            metrics['ndcg_at_10'],
            metrics['mrr_at_20'],
            metrics['recall_at_100'],
        )
        if score > best_score:
            best_threshold = threshold
            best_metrics = metrics
            best_score = score
    return best_threshold, best_metrics


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1113 Logistic Profile Selector',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## Selector',
        '',
        f'- Threshold: `{payload["threshold"]:.6f}`',
        '',
        '## Heldout Metrics',
        '',
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name in ('base', 'alternate', 'selector', 'oracle'):
        metrics = payload['heldout'][name]
        lines.append(
            f'| `{name}` | '
            f'{metrics["recall_at_100"]:.6f} | '
            f'{metrics["mrr_at_20"]:.6f} | '
            f'{metrics["ndcg_at_10"]:.6f} | '
            f'{metrics["map_at_100"]:.6f} |'
        )
    lines.extend([
        '',
        '## Selector Delta Versus Base',
        '',
        '| dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| ---: | ---: | ---: | ---: |',
    ])
    metrics = payload['selector_delta_vs_base']
    lines.append(
        f'| {metrics["recall_at_100"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} |'
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    import glob
    import json
    from collections import defaultdict
    from audit_m1110_candidate_score_profile_replay import load_jsonl

    query_meta: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(args.query_glob)):
        for row in load_jsonl(Path(path)):
            query_meta[f'{row["dataset"]}::{row["query_id"]}'] = row

    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(args.candidate_glob)):
        for row in load_jsonl(Path(path)):
            candidates[f'{row["dataset"]}::{row["query_id"]}'].append(row)

    train_rows = build_rows(query_meta, candidates, split='train', top_k=args.top_k)
    heldout_rows = build_rows(
        query_meta,
        candidates,
        split='heldout',
        top_k=args.top_k,
    )
    weights, bias, means, scales = train_logistic(
        train_rows,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2=args.l2,
    )
    train_probs = probabilities(train_rows, weights, bias, means, scales)
    threshold, train_metrics = choose_threshold(train_rows, train_probs)
    heldout_probs = probabilities(heldout_rows, weights, bias, means, scales)
    heldout_selector = aggregate_selected(
        heldout_rows,
        heldout_probs,
        threshold=threshold,
    )
    heldout_base = aggregate([row['base'] for row in heldout_rows])
    heldout_alt = aggregate([row['alt'] for row in heldout_rows])
    heldout_oracle = aggregate([
        row['alt'] if row['alt_label'] else row['base']
        for row in heldout_rows
    ])
    selector_delta = delta(heldout_selector, heldout_base)
    verdict = 'pass' if (
        selector_delta['map_at_100'] > 0.002
        and selector_delta['ndcg_at_10'] >= 0.0
        and selector_delta['mrr_at_20'] >= 0.0
        and selector_delta['recall_at_100'] >= 0.0
    ) else 'fail'
    payload = {
        'schema': 'm1113_profile_selector_logistic_v1',
        'features': list(FEATURES),
        'weights': dict(zip(FEATURES, weights, strict=True)),
        'bias': bias,
        'means': means,
        'scales': scales,
        'threshold': threshold,
        'train_metrics': train_metrics,
        'heldout': {
            'base': heldout_base,
            'alternate': heldout_alt,
            'selector': heldout_selector,
            'oracle': heldout_oracle,
        },
        'selector_delta_vs_base': selector_delta,
        'oracle_delta_vs_base': delta(heldout_oracle, heldout_base),
        'verdict': verdict,
    }
    _ = json
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
