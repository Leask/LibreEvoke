#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import write_json
from audit_m1110_candidate_score_profile_replay import load_jsonl
from audit_m1111_profile_choice_oracle import aggregate, delta
from audit_m1114_boundary_trace_profile_oracle import query_boundary_trace


FEATURES = (
    'top100_churn',
    'top100_jaccard',
    'base_alt_cutoff_delta',
    'union_top_score_delta_mean',
    'union_top_score_delta_std',
    'promoted_margin_mean',
    'demoted_margin_mean',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1115 rank-geometry profile selector smoke.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--learning-rate', type=float, default=0.08)
    parser.add_argument('--l2', type=float, default=0.02)
    return parser.parse_args()


def sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def standardize(
    traces: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, float]]:
    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    for feature in FEATURES:
        values = [float(trace['trace_features'][feature]) for trace in traces]
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        means[feature] = mean
        scales[feature] = math.sqrt(variance) or 1.0
    return means, scales


def vector(
    trace: Mapping[str, Any],
    means: Mapping[str, float],
    scales: Mapping[str, float],
) -> list[float]:
    return [
        (float(trace['trace_features'][feature]) - means[feature]) / scales[feature]
        for feature in FEATURES
    ]


def train_logistic(
    traces: Sequence[Mapping[str, Any]],
    *,
    epochs: int,
    learning_rate: float,
    l2: float,
) -> tuple[list[float], float, dict[str, float], dict[str, float]]:
    means, scales = standardize(traces)
    weights = [0.0 for _feature in FEATURES]
    bias = 0.0
    vectors = [vector(trace, means, scales) for trace in traces]
    labels = [1.0 if trace['alt_label'] else 0.0 for trace in traces]
    for _epoch in range(epochs):
        grad_w = [0.0 for _feature in FEATURES]
        grad_b = 0.0
        for values, label in zip(vectors, labels, strict=True):
            score = bias + sum(w * x for w, x in zip(weights, values, strict=True))
            error = sigmoid(score) - label
            for index, value in enumerate(values):
                grad_w[index] += error * value
            grad_b += error
        count = max(1, len(traces))
        for index in range(len(weights)):
            grad = grad_w[index] / count + l2 * weights[index]
            weights[index] -= learning_rate * grad
        bias -= learning_rate * grad_b / count
    return weights, bias, means, scales


def probabilities(
    traces: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    bias: float,
    means: Mapping[str, float],
    scales: Mapping[str, float],
) -> list[float]:
    output: list[float] = []
    for trace in traces:
        values = vector(trace, means, scales)
        score = bias + sum(w * x for w, x in zip(weights, values, strict=True))
        output.append(sigmoid(score))
    return output


def aggregate_selected(
    traces: Sequence[Mapping[str, Any]],
    probs: Sequence[float],
    *,
    threshold: float,
) -> dict[str, float]:
    selected = [
        trace['alternate'] if prob >= threshold else trace['base']
        for trace, prob in zip(traces, probs, strict=True)
    ]
    return aggregate(selected)


def choose_threshold(
    traces: Sequence[Mapping[str, Any]],
    probs: Sequence[float],
) -> tuple[float, dict[str, float]]:
    candidates = sorted(set([0.5, *probs]))
    best_threshold = 0.5
    best_metrics = aggregate_selected(traces, probs, threshold=0.5)
    best_score = (
        best_metrics['map_at_100'],
        best_metrics['ndcg_at_10'],
        best_metrics['mrr_at_20'],
        best_metrics['recall_at_100'],
    )
    for threshold in candidates:
        metrics = aggregate_selected(traces, probs, threshold=threshold)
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


def selected_counts(
    traces: Sequence[Mapping[str, Any]],
    probs: Sequence[float],
    *,
    threshold: float,
) -> dict[str, float]:
    selected_alt = [
        trace for trace, prob in zip(traces, probs, strict=True)
        if prob >= threshold
    ]
    alt_wins = sum(1 for trace in selected_alt if trace['alt_label'])
    return {
        'query_count': float(len(traces)),
        'selected_alt_count': float(len(selected_alt)),
        'selected_alt_rate': len(selected_alt) / max(1, len(traces)),
        'selected_alt_precision': alt_wins / max(1, len(selected_alt)),
    }


def load_traces(args: argparse.Namespace) -> list[dict[str, Any]]:
    query_meta: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(args.query_glob)):
        for row in load_jsonl(Path(path)):
            query_meta[f'{row["dataset"]}::{row["query_id"]}'] = row

    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(args.candidate_glob)):
        for row in load_jsonl(Path(path)):
            candidates[f'{row["dataset"]}::{row["query_id"]}'].append(row)

    return [
        query_boundary_trace(
            candidates.get(query_key, []),
            meta,
            top_k=args.top_k,
        )
        for query_key, meta in query_meta.items()
    ]


def aggregate_by_dataset(
    traces: Sequence[Mapping[str, Any]],
    probs: Sequence[float],
    *,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    by_dataset: dict[str, list[tuple[Mapping[str, Any], float]]] = defaultdict(list)
    for trace, prob in zip(traces, probs, strict=True):
        by_dataset[str(trace['dataset'])].append((trace, prob))
    output: dict[str, dict[str, Any]] = {}
    for dataset, pairs in by_dataset.items():
        dataset_traces = [trace for trace, _prob in pairs]
        dataset_probs = [prob for _trace, prob in pairs]
        base = aggregate([trace['base'] for trace in dataset_traces])
        alternate = aggregate([trace['alternate'] for trace in dataset_traces])
        selector = aggregate_selected(
            dataset_traces,
            dataset_probs,
            threshold=threshold,
        )
        oracle = aggregate([
            trace['alternate'] if trace['alt_label'] else trace['base']
            for trace in dataset_traces
        ])
        output[dataset] = {
            'query_count': len(dataset_traces),
            'base': base,
            'alternate': alternate,
            'selector': selector,
            'oracle': oracle,
            'selector_delta_vs_base': delta(selector, base),
            'selected_counts': selected_counts(
                dataset_traces,
                dataset_probs,
                threshold=threshold,
            ),
        }
    return output


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1115 Rank-Geometry Profile Selector',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## Selector',
        '',
        f'- Threshold: `{payload["threshold"]:.6f}`',
        f'- Heldout selected-alt rate: '
        f'`{payload["heldout_selected_counts"]["selected_alt_rate"]:.6f}`',
        f'- Heldout selected-alt precision: '
        f'`{payload["heldout_selected_counts"]["selected_alt_precision"]:.6f}`',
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
    lines.extend([
        '',
        '## Per Dataset Heldout',
        '',
        '| Dataset | Queries | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 | '
        'Alt Rate | Alt Precision |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, summary in sorted(payload['heldout_by_dataset'].items()):
        metrics = summary['selector_delta_vs_base']
        selected = summary['selected_counts']
        lines.append(
            f'| `{dataset}` | {summary["query_count"]} | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} | '
            f'{selected["selected_alt_rate"]:.6f} | '
            f'{selected["selected_alt_precision"]:.6f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    traces = load_traces(args)
    train_traces = [trace for trace in traces if trace['split'] == 'train']
    heldout_traces = [trace for trace in traces if trace['split'] == 'heldout']
    weights, bias, means, scales = train_logistic(
        train_traces,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2=args.l2,
    )
    train_probs = probabilities(train_traces, weights, bias, means, scales)
    threshold, train_metrics = choose_threshold(train_traces, train_probs)
    heldout_probs = probabilities(heldout_traces, weights, bias, means, scales)
    heldout_selector = aggregate_selected(
        heldout_traces,
        heldout_probs,
        threshold=threshold,
    )
    heldout_base = aggregate([trace['base'] for trace in heldout_traces])
    heldout_alt = aggregate([trace['alternate'] for trace in heldout_traces])
    heldout_oracle = aggregate([
        trace['alternate'] if trace['alt_label'] else trace['base']
        for trace in heldout_traces
    ])
    selector_delta = delta(heldout_selector, heldout_base)
    verdict = 'pass' if (
        selector_delta['map_at_100'] > 0.002
        and selector_delta['ndcg_at_10'] >= 0.0
        and selector_delta['mrr_at_20'] >= 0.0
        and selector_delta['recall_at_100'] >= 0.0
    ) else 'fail'
    payload = {
        'schema': 'm1115_rank_geometry_profile_selector_v1',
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
        'heldout_selected_counts': selected_counts(
            heldout_traces,
            heldout_probs,
            threshold=threshold,
        ),
        'heldout_by_dataset': aggregate_by_dataset(
            heldout_traces,
            heldout_probs,
            threshold=threshold,
        ),
        'selector_delta_vs_base': selector_delta,
        'oracle_delta_vs_base': delta(heldout_oracle, heldout_base),
        'verdict': verdict,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
