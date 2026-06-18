#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from research_sae_m310_policy_oracle import (
    build_policy_scores,
    objective,
)
from research_sae_m310_surface_taxonomy import (
    rank,
    ranking_metrics,
    read_jsonl,
    source_scores_for_row,
    surface_files,
    write_json,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a small runtime-safe M310 policy selector.',
    )
    parser.add_argument('--train-surface-root', type=Path, action='append')
    parser.add_argument('--validation-surface-root', type=Path, action='append')
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument('--epochs', type=int, default=800)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--l2', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def iter_rows(roots: Sequence[Path] | None) -> Iterable[tuple[Path, dict[str, Any]]]:
    if not roots:
        return
    for root in roots:
        for path in surface_files(root):
            for row in read_jsonl(path):
                yield path, row


def minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    span = high - low
    if span <= 1.0e-12:
        return [0.0 for _value in values]
    return [(float(value) - low) / span for value in values]


def entropy(values: Sequence[float]) -> float:
    positives = [max(0.0, float(value)) for value in values]
    total = sum(positives)
    if total <= 1.0e-12:
        return 0.0
    return -sum(
        (value / total) * math.log(max(1.0e-12, value / total))
        for value in positives
        if value > 0.0
    )


def top_indices(values: Sequence[float], *, k: int) -> set[int]:
    return set(
        index
        for index, _value in sorted(
            enumerate(values),
            key=lambda item: (float(item[1]), -item[0]),
            reverse=True,
        )[:k]
    )


def source_features(values: Sequence[float]) -> list[float]:
    raw = [float(value) for value in values]
    norm = minmax(raw)
    ordered = sorted(raw, reverse=True)
    norm_ordered = sorted(norm, reverse=True)
    top1 = ordered[0] if ordered else 0.0
    top2 = ordered[1] if len(ordered) > 1 else 0.0
    norm_top2 = norm_ordered[1] if len(norm_ordered) > 1 else 0.0
    return [
        top1,
        top1 - top2,
        sum(1 for value in raw if value > 0.0) / max(1, len(raw)),
        sum(norm_ordered[:10]) / max(1, min(10, len(norm_ordered))),
        norm_top2,
        entropy(norm),
    ]


def query_length(row: dict[str, Any]) -> float:
    terms = row.get('query_terms')
    if isinstance(terms, list):
        return float(len(terms))
    text = str(row.get('query') or row.get('query_text') or '')
    return float(len(text.split()))


def row_features(
    row: dict[str, Any],
    *,
    bm25_scores: Sequence[float],
    sae_scores: Sequence[float],
    latent_scores: Sequence[float],
) -> list[float]:
    candidates = row.get('candidates') or []
    bm25_top10 = top_indices(bm25_scores, k=10)
    sae_top10 = top_indices(sae_scores, k=10)
    latent_top10 = top_indices(latent_scores, k=10)
    bm25_top50 = top_indices(bm25_scores, k=50)
    sae_top50 = top_indices(sae_scores, k=50)
    latent_top50 = top_indices(latent_scores, k=50)
    source_flags = [
        (
            bool(candidate.get('bm25_tokens')),
            bool(candidate.get('sae_atoms')),
        )
        for candidate in candidates
    ]
    bm25_count = sum(int(has_bm25) for has_bm25, _has_sae in source_flags)
    sae_count = sum(int(has_sae) for _has_bm25, has_sae in source_flags)
    both_count = sum(
        int(has_bm25 and has_sae)
        for has_bm25, has_sae in source_flags
    )
    return [
        math.log1p(len(candidates)),
        math.log1p(query_length(row)),
        bm25_count / max(1, len(candidates)),
        sae_count / max(1, len(candidates)),
        both_count / max(1, len(candidates)),
        len(bm25_top10 & sae_top10) / 10.0,
        len(bm25_top10 & latent_top10) / 10.0,
        len(sae_top10 & latent_top10) / 10.0,
        len(bm25_top50 & sae_top50) / 50.0,
        len(bm25_top50 & latent_top50) / 50.0,
        len(sae_top50 & latent_top50) / 50.0,
        *source_features(bm25_scores),
        *source_features(sae_scores),
        *source_features(latent_scores),
    ]


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
        for metric in METRICS
    }


def load_examples(
    roots: Sequence[Path] | None,
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for path, row in iter_rows(roots):
        candidates = row.get('candidates') or []
        relevant = set(str(value) for value in row.get('relevant') or [])
        if not candidates or not relevant:
            continue
        dataset = str(row.get('dataset') or path.parent.name)
        row_path = f'{dataset}:{row.get("query_id")}:{len(examples)}'
        doc_ids, source_scores = source_scores_for_row(
            row,
            args=args,
            row_path=row_path,
        )
        bm25_scores = source_scores['bm25']
        sae_scores = source_scores['sae']
        latent_scores = source_scores['latent_binary_bm25']
        policies = build_policy_scores(
            bm25_scores=bm25_scores,
            sae_scores=sae_scores,
            source_scores=source_scores,
        )
        policy_metrics: dict[str, dict[str, float]] = {}
        for name, scores in policies.items():
            ranking = rank(doc_ids, scores, top_k=args.top_k)
            policy_metrics[name] = ranking_metrics(
                [doc_id for doc_id, _score in ranking],
                relevant,
            )
        label = max(policy_metrics, key=lambda name: objective(policy_metrics[name]))
        examples.append({
            'dataset': dataset,
            'features': row_features(
                row,
                bm25_scores=bm25_scores,
                sae_scores=sae_scores,
                latent_scores=latent_scores,
            ),
            'label': label,
            'policy_metrics': policy_metrics,
        })
    return examples


def fit_softmax(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    class_count: int,
    epochs: int,
    lr: float,
    l2: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.01, size=(features.shape[1], class_count))
    bias = np.zeros(class_count, dtype=np.float64)
    y = np.eye(class_count, dtype=np.float64)[labels]
    for _epoch in range(epochs):
        logits = features @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        error = (probs - y) / max(1, features.shape[0])
        grad_w = features.T @ error + l2 * weights
        grad_b = error.sum(axis=0)
        weights -= lr * grad_w
        bias -= lr * grad_b
    return weights, bias


def normalize_features(
    train: np.ndarray,
    validation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1.0e-6] = 1.0
    return (train - mean) / std, (validation - mean) / std, mean, std


def evaluate_selection(
    examples: Sequence[dict[str, Any]],
    policy_names: Sequence[str],
    selected: Sequence[str],
) -> dict[str, Any]:
    rows_by_policy: dict[str, list[dict[str, float]]] = defaultdict(list)
    for example in examples:
        for name in policy_names:
            rows_by_policy[name].append(example['policy_metrics'][name])
    selected_rows = [
        example['policy_metrics'][name]
        for example, name in zip(examples, selected)
    ]
    oracle_rows = [
        example['policy_metrics'][example['label']]
        for example in examples
    ]
    metrics = {
        name: average(rows)
        for name, rows in sorted(rows_by_policy.items())
    }
    metrics['learned_selector'] = average(selected_rows)
    metrics['oracle_best_of_policy_set'] = average(oracle_rows)
    return metrics


def main() -> int:
    args = parse_args()
    args.fusion_bm25_weights = '0.35,0.50'
    train_examples = load_examples(args.train_surface_root, args=args)
    validation_examples = load_examples(args.validation_surface_root, args=args)
    if not train_examples or not validation_examples:
        raise ValueError('empty train or validation examples')
    policy_names = sorted(train_examples[0]['policy_metrics'])
    label_to_index = {name: index for index, name in enumerate(policy_names)}
    index_to_label = {index: name for name, index in label_to_index.items()}

    train_x = np.asarray([row['features'] for row in train_examples], dtype=np.float64)
    val_x = np.asarray([row['features'] for row in validation_examples], dtype=np.float64)
    train_y = np.asarray(
        [label_to_index[row['label']] for row in train_examples],
        dtype=np.int64,
    )
    train_x, val_x, mean, std = normalize_features(train_x, val_x)
    weights, bias = fit_softmax(
        train_x,
        train_y,
        class_count=len(policy_names),
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
        seed=args.seed,
    )
    logits = val_x @ weights + bias
    selected = [
        index_to_label[int(index)]
        for index in logits.argmax(axis=1)
    ]
    metrics = evaluate_selection(validation_examples, policy_names, selected)
    best_fixed = max(
        (name for name in metrics if name not in {
            'learned_selector',
            'oracle_best_of_policy_set',
        }),
        key=lambda name: objective(metrics[name]),
    )
    payload = {
        'config': {
            'train_surface_root': [
                str(path) for path in args.train_surface_root or []
            ],
            'validation_surface_root': [
                str(path) for path in args.validation_surface_root or []
            ],
            'epochs': args.epochs,
            'lr': args.lr,
            'l2': args.l2,
            'seed': args.seed,
            'policy_names': policy_names,
            'feature_mean': mean.tolist(),
            'feature_std': std.tolist(),
        },
        'diagnostics': {
            'train_rows': len(train_examples),
            'validation_rows': len(validation_examples),
            'selected_counts': {
                name: selected.count(name)
                for name in policy_names
                if selected.count(name)
            },
        },
        'metrics': metrics,
        'best_fixed_policy': best_fixed,
        'best_fixed_metrics': metrics[best_fixed],
        'learned_selector_metrics': metrics['learned_selector'],
        'oracle_metrics': metrics['oracle_best_of_policy_set'],
    }
    write_json(args.output_json, payload)
    if args.output_md is not None:
        lines = [
            '# M310 Learned Policy Selector',
            '',
            f"Best fixed policy: `{best_fixed}`",
            '',
            '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ]
        for name, row in sorted(
            metrics.items(),
            key=lambda item: objective(item[1]),
            reverse=True,
        ):
            lines.append(
                '| '
                + ' | '.join([
                    f'`{name}`',
                    f"{row.get('recall@100', 0.0):.4f}",
                    f"{row.get('mrr@20', 0.0):.4f}",
                    f"{row.get('ndcg@10', 0.0):.4f}",
                    f"{row.get('map@100', 0.0):.4f}",
                    f'{objective(row):.4f}',
                ])
                + ' |',
            )
        args.output_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({
        'best_fixed_policy': best_fixed,
        'best_fixed_metrics': payload['best_fixed_metrics'],
        'learned_selector_metrics': payload['learned_selector_metrics'],
        'oracle_metrics': payload['oracle_metrics'],
        'selected_counts': payload['diagnostics']['selected_counts'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
