#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from research_sae_common import write_json
from research_sae_m213_alpha_gate import (
    DEFAULT_BLEND_ROOT,
    DEFAULT_RANKINGS_ROOT,
    QueryExample,
    evaluate_choice,
    evaluate_strategy,
    load_examples,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


NUMERIC_BUCKETS = {
    'bm25_sae_overlap10': 3,
    'bm25_sae_overlap100': 5,
    'fusion_scorer_overlap10': 8,
    'fusion_scorer_overlap100': 10,
    'bm25_entropy': 16,
    'sae_entropy': 22,
    'fusion_gap20': 27,
    'fusion_entropy': 28,
    'scorer_entropy': 34,
}


@dataclass
class BucketStats:
    count: int = 0
    delta_sum: float = 0.0
    gain_sum: float = 0.0
    harm_sum: float = 0.0

    def add(self, delta: float) -> None:
        self.count += 1
        self.delta_sum += delta
        self.gain_sum += max(0.0, delta)
        self.harm_sum += max(0.0, -delta)

    def score(self, *, harm_penalty: float, shrink: float) -> float:
        if self.count <= 0:
            return 0.0
        raw = (self.gain_sum - harm_penalty * self.harm_sum) / self.count
        return raw * (self.count / (self.count + shrink))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train an M216 feature-bucket residual gate.',
    )
    parser.add_argument('--rankings-root', type=Path, default=DEFAULT_RANKINGS_ROOT)
    parser.add_argument('--blend-root', type=Path, default=DEFAULT_BLEND_ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,arguana,scidocs,fiqa,trec-covid,'
        'webis-touche2020,cqadupstack,quora,nq',
    )
    parser.add_argument('--strategies', default='base,0p20')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--harm-penalty', type=float, default=4.0)
    parser.add_argument('--shrink', type=float, default=80.0)
    parser.add_argument('--min-support', type=int, default=50)
    parser.add_argument(
        '--conjunctions',
        choices=['none', 'basic'],
        default='none',
        help='Add runtime-safe conjunction buckets without using dataset id.',
    )
    parser.add_argument(
        '--thresholds',
        default='-0.002,-0.001,-0.0005,0.0,0.0005,0.001,0.002,0.004',
    )
    parser.add_argument('--train-harm-weight', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--utility-ndcg', type=float, default=1.0)
    parser.add_argument('--utility-mrr', type=float, default=0.3)
    parser.add_argument('--utility-map', type=float, default=0.5)
    parser.add_argument('--utility-recall', type=float, default=0.1)
    return parser.parse_args()


def utility_delta(example: QueryExample) -> float:
    return example.utilities[1] - example.utilities[0]


def quantile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def quantiles(
    examples: Sequence[QueryExample],
) -> dict[str, tuple[float, float]]:
    output = {}
    for name, index in NUMERIC_BUCKETS.items():
        values = [example.features[index] for example in examples]
        output[name] = (quantile(values, 1.0 / 3.0), quantile(values, 2.0 / 3.0))
    return output


def bucket_name(value: float, low: float, high: float) -> str:
    if value <= low:
        return 'low'
    if value <= high:
        return 'mid'
    return 'high'


def base_query_tags(
    example: QueryExample,
    *,
    cuts: dict[str, tuple[float, float]],
) -> tuple[list[str], dict[str, str]]:
    tokens = example.query_text.split()
    tags = []
    if len(tokens) <= 3:
        query_len = 'short'
    elif len(tokens) <= 8:
        query_len = 'medium'
    else:
        query_len = 'long'
    query_style = 'question' if '?' in example.query_text else 'keyword'
    values = {
        'query_len': query_len,
        'query_style': query_style,
    }
    tags.append(f'query_len={query_len}')
    tags.append(f'query_style={query_style}')
    for name, index in NUMERIC_BUCKETS.items():
        low, high = cuts[name]
        tag_value = bucket_name(example.features[index], low, high)
        values[name] = tag_value
        tags.append(f'{name}={tag_value}')
    return tags, values


def query_tags(
    example: QueryExample,
    *,
    conjunctions: str,
    cuts: dict[str, tuple[float, float]],
) -> list[str]:
    tags, values = base_query_tags(example, cuts=cuts)
    if conjunctions == 'none':
        return tags
    # These are intentionally feature-type conjunctions, not dataset profiles.
    # They express query/admission geometry such as long-query disagreement.
    for name in NUMERIC_BUCKETS:
        tags.append(f'query_len={values["query_len"]}&{name}={values[name]}')
        tags.append(f'query_style={values["query_style"]}&{name}={values[name]}')
    tags.extend([
        (
            'overlap10='
            f'{values["bm25_sae_overlap10"]}&scorer100='
            f'{values["fusion_scorer_overlap100"]}'
        ),
        (
            'fusion_entropy='
            f'{values["fusion_entropy"]}&scorer_entropy='
            f'{values["scorer_entropy"]}'
        ),
        (
            'fusion_gap20='
            f'{values["fusion_gap20"]}&scorer100='
            f'{values["fusion_scorer_overlap100"]}'
        ),
    ])
    return tags


def build_bucket_stats(
    examples: Sequence[QueryExample],
    *,
    conjunctions: str,
    cuts: dict[str, tuple[float, float]],
) -> dict[str, BucketStats]:
    stats: dict[str, BucketStats] = {}
    for example in examples:
        delta = utility_delta(example)
        for tag in query_tags(example, conjunctions=conjunctions, cuts=cuts):
            stats.setdefault(tag, BucketStats()).add(delta)
    return stats


def query_score(
    example: QueryExample,
    *,
    cuts: dict[str, tuple[float, float]],
    conjunctions: str,
    stats: dict[str, BucketStats],
    harm_penalty: float,
    min_support: int,
    shrink: float,
) -> float:
    values = []
    for tag in query_tags(example, conjunctions=conjunctions, cuts=cuts):
        item = stats.get(tag)
        if item is None or item.count < min_support:
            continue
        values.append(item.score(harm_penalty=harm_penalty, shrink=shrink))
    if not values:
        return 0.0
    return sum(values) / len(values)


def choose_threshold(
    examples: Sequence[QueryExample],
    scores: Sequence[float],
    thresholds: Sequence[float],
    *,
    harm_weight: float,
) -> tuple[float, dict[str, float]]:
    best_threshold = thresholds[0]
    best_row: dict[str, float] = {}
    best_objective = -1.0e9
    deltas = [utility_delta(example) for example in examples]
    for threshold in thresholds:
        selected = [delta for score, delta in zip(scores, deltas) if score >= threshold]
        if not selected:
            mean_delta = 0.0
            harm = 0.0
            selected_count = 0
        else:
            mean_delta = sum(selected) / len(deltas)
            harm = sum(max(0.0, -delta) for delta in selected) / len(deltas)
            selected_count = len(selected)
        objective = mean_delta - harm_weight * harm
        row = {
            'mean_delta': mean_delta,
            'objective': objective,
            'selected': selected_count,
            'selected_rate': selected_count / max(1, len(examples)),
            'threshold': threshold,
            'utility_harm': harm,
        }
        if objective > best_objective:
            best_objective = objective
            best_threshold = threshold
            best_row = row
    return best_threshold, best_row


def choices_from_scores(
    scores: Sequence[float],
    *,
    threshold: float,
) -> list[int]:
    return [1 if score >= threshold else 0 for score in scores]


def average_metric(rows: Sequence[dict[str, float]], metric: str) -> float:
    return sum(row[metric] for row in rows) / max(1, len(rows))


def metric_deltas(
    current: dict[str, float],
    base: dict[str, float],
) -> dict[str, float]:
    return {
        f'delta_{metric}': current[metric] - base[metric]
        for metric in METRICS
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    thresholds = [
        float(value.strip())
        for value in args.thresholds.split(',')
        if value.strip()
    ]
    strategies = [
        value.strip()
        for value in args.strategies.split(',')
        if value.strip()
    ]
    if strategies != ['base', '0p20']:
        raise ValueError('M216 requires strategies=base,0p20')
    examples = load_examples(args)
    datasets = sorted({example.dataset for example in examples})
    by_dataset = {
        dataset: [example for example in examples if example.dataset == dataset]
        for dataset in datasets
    }
    results: list[dict[str, object]] = []
    for dataset in datasets:
        eval_examples = by_dataset[dataset]
        train_examples = [
            example
            for example in examples
            if example.dataset != dataset
        ]
        cuts = quantiles(train_examples)
        stats = build_bucket_stats(
            train_examples,
            conjunctions=args.conjunctions,
            cuts=cuts,
        )
        train_scores = [
            query_score(
                example,
                cuts=cuts,
                conjunctions=args.conjunctions,
                stats=stats,
                harm_penalty=args.harm_penalty,
                min_support=args.min_support,
                shrink=args.shrink,
            )
            for example in train_examples
        ]
        threshold, train_choice = choose_threshold(
            train_examples,
            train_scores,
            thresholds,
            harm_weight=args.train_harm_weight,
        )
        eval_scores = [
            query_score(
                example,
                cuts=cuts,
                conjunctions=args.conjunctions,
                stats=stats,
                harm_penalty=args.harm_penalty,
                min_support=args.min_support,
                shrink=args.shrink,
            )
            for example in eval_examples
        ]
        choices = choices_from_scores(eval_scores, threshold=threshold)
        gate = evaluate_choice(eval_examples, choices, strategies)
        base = evaluate_strategy(eval_examples, 'base')
        residual = evaluate_strategy(eval_examples, '0p20')
        selected_deltas = [
            utility_delta(example)
            for example, choice in zip(eval_examples, choices)
            if choice == 1
        ]
        harmful = sum(1 for delta in selected_deltas if delta < 0.0)
        results.append({
            'base': base,
            'dataset': dataset,
            'eval_queries': len(eval_examples),
            'gate': gate,
            'gate_delta': metric_deltas(gate, base),
            'residual': residual,
            'selected_queries': sum(choices),
            'selected_harmful': harmful,
            'threshold': threshold,
            'train_choice': train_choice,
        })

    macro = {
        'base': {
            metric: average_metric([row['base'] for row in results], metric)
            for metric in METRICS
        },
        'gate': {
            metric: average_metric([row['gate'] for row in results], metric)
            for metric in METRICS
        },
        'residual': {
            metric: average_metric([row['residual'] for row in results], metric)
            for metric in METRICS
        },
    }
    macro['gate_delta'] = metric_deltas(macro['gate'], macro['base'])
    macro['residual_delta'] = metric_deltas(macro['residual'], macro['base'])
    for metric in METRICS:
        key = f'delta_{metric}'
        macro[f'min_gate_{key}'] = min(
            row['gate_delta'][key] for row in results
        )
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'macro': macro,
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm216_feature_bucket_gate_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
