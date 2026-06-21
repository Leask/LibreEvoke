#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from research_sae_m310_policy_oracle import build_policy_scores, objective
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
        description='Train a lightweight M310 candidate-level scorer.',
    )
    parser.add_argument('--train-surface-root', type=Path, action='append')
    parser.add_argument('--validation-surface-root', type=Path, action='append')
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--lr', type=float, default=0.08)
    parser.add_argument('--l2', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-negatives-per-query', type=int, default=160)
    parser.add_argument('--checkpoint-id', default='')
    parser.add_argument('--lineage', default='Stage-A + candidate scorer audit')
    parser.add_argument('--experiment-stage', default='Q1-B0')
    parser.add_argument('--init-checkpoint', default='')
    parser.add_argument('--stage-b-steps', type=int, default=0)
    parser.add_argument('--effective-supervised-rows', type=int, default=0)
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


def ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(
        enumerate(values),
        key=lambda item: (float(item[1]), -item[0]),
        reverse=True,
    )
    output = [0.0 for _value in values]
    for rank_index, (index, _value) in enumerate(ordered, start=1):
        output[index] = 1.0 / math.log2(rank_index + 1.0)
    return output


def candidate_features(
    *,
    bm25: Sequence[float],
    sae: Sequence[float],
    latent: Sequence[float],
    posting: Sequence[float],
) -> np.ndarray:
    sources = [bm25, sae, latent, posting]
    norm = [minmax(source) for source in sources]
    rank_features = [ranks(source) for source in sources]
    rows: list[list[float]] = []
    for index in range(len(bm25)):
        bm25_value = norm[0][index]
        sae_value = norm[1][index]
        latent_value = norm[2][index]
        posting_value = norm[3][index]
        rows.append([
            1.0,
            bm25_value,
            sae_value,
            latent_value,
            posting_value,
            rank_features[0][index],
            rank_features[1][index],
            rank_features[2][index],
            rank_features[3][index],
            bm25_value * sae_value,
            bm25_value * latent_value,
            sae_value * latent_value,
            max(sae_value, latent_value),
            max(0.0, sae_value - bm25_value),
            max(0.0, bm25_value - sae_value),
            max(0.0, latent_value - bm25_value),
        ])
    return np.asarray(rows, dtype=np.float64)


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
        for metric in METRICS
    }


def load_rows(
    roots: Sequence[Path] | None,
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path, row in iter_rows(roots):
        candidates = row.get('candidates') or []
        relevant = set(str(value) for value in row.get('relevant') or [])
        if not candidates or not relevant:
            continue
        dataset = str(row.get('dataset') or path.parent.name)
        row_path = f'{dataset}:{row.get("query_id")}:{len(rows)}'
        doc_ids, source_scores = source_scores_for_row(
            row,
            args=args,
            row_path=row_path,
        )
        bm25 = source_scores['bm25']
        sae = source_scores['sae']
        latent = source_scores['latent_binary_bm25']
        posting = source_scores['posting_score']
        policies = build_policy_scores(
            bm25_scores=bm25,
            sae_scores=sae,
            source_scores=source_scores,
        )
        rows.append({
            'dataset': dataset,
            'doc_ids': doc_ids,
            'relevant': relevant,
            'features': candidate_features(
                bm25=bm25,
                sae=sae,
                latent=latent,
                posting=posting,
            ),
            'policies': policies,
        })
    return rows


def sample_training_matrix(
    rows: Sequence[dict[str, Any]],
    *,
    max_negatives_per_query: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for row in rows:
        doc_ids = row['doc_ids']
        relevant = row['relevant']
        y = np.asarray([doc_id in relevant for doc_id in doc_ids], dtype=np.float64)
        positive_indices = np.flatnonzero(y > 0.0)
        negative_indices = np.flatnonzero(y <= 0.0)
        if len(negative_indices) > max_negatives_per_query:
            # Keep the strongest current candidates as hard negatives.
            hard_order = np.argsort(-row['features'][negative_indices, 12])
            hard = negative_indices[hard_order[:max_negatives_per_query // 2]]
            rest = negative_indices[hard_order[max_negatives_per_query // 2:]]
            random_count = max_negatives_per_query - len(hard)
            random_part = rng.choice(
                rest,
                size=min(random_count, len(rest)),
                replace=False,
            ) if len(rest) else np.asarray([], dtype=np.int64)
            selected_negatives = np.concatenate([hard, random_part])
        else:
            selected_negatives = negative_indices
        selected = np.concatenate([positive_indices, selected_negatives])
        if len(selected) == 0:
            continue
        features.append(row['features'][selected])
        labels.append(y[selected])
    return np.vstack(features), np.concatenate(labels)


def normalize(
    train: np.ndarray,
    validation_rows: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1.0e-6] = 1.0
    normalized_rows = [
        (row['features'] - mean) / std
        for row in validation_rows
    ]
    return (train - mean) / std, normalized_rows, mean, std


def fit_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int,
    lr: float,
    l2: float,
) -> np.ndarray:
    weights = np.zeros(features.shape[1], dtype=np.float64)
    positive = max(1.0, float(labels.sum()))
    negative = max(1.0, float(len(labels) - labels.sum()))
    positive_weight = min(negative / positive, 100.0)
    sample_weights = np.where(labels > 0.0, positive_weight, 1.0)
    sample_weights /= sample_weights.mean()
    for _epoch in range(epochs):
        logits = features @ weights
        logits = np.clip(logits, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        error = (probs - labels) * sample_weights
        grad = (features.T @ error) / max(1, len(labels)) + l2 * weights
        weights -= lr * grad
    return weights


def evaluate_rows(
    rows: Sequence[dict[str, Any]],
    *,
    normalized_features: Sequence[np.ndarray],
    weights: np.ndarray,
    top_k: int,
) -> dict[str, Any]:
    policy_metric_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    learned_rows: list[dict[str, float]] = []
    for row, features in zip(rows, normalized_features):
        relevant = row['relevant']
        doc_ids = row['doc_ids']
        for name, scores in row['policies'].items():
            ranking = rank(doc_ids, scores, top_k=top_k)
            policy_metric_rows[name].append(
                ranking_metrics(
                    [doc_id for doc_id, _score in ranking],
                    relevant,
                ),
            )
        learned_scores = features @ weights
        learned_ranking = rank(doc_ids, learned_scores, top_k=top_k)
        learned_rows.append(
            ranking_metrics(
                [doc_id for doc_id, _score in learned_ranking],
                relevant,
            ),
        )
    metrics = {
        name: average(metric_rows)
        for name, metric_rows in sorted(policy_metric_rows.items())
    }
    metrics['learned_candidate_scorer'] = average(learned_rows)
    best_fixed = max(
        (name for name in metrics if name != 'learned_candidate_scorer'),
        key=lambda name: objective(metrics[name]),
    )
    return {
        'metrics': metrics,
        'best_fixed_policy': best_fixed,
        'best_fixed_metrics': metrics[best_fixed],
        'learned_candidate_scorer_metrics': metrics['learned_candidate_scorer'],
    }


def main() -> int:
    args = parse_args()
    args.fusion_bm25_weights = '0.35,0.50'
    train_rows = load_rows(args.train_surface_root, args=args)
    validation_rows = load_rows(args.validation_surface_root, args=args)
    train_x, train_y = sample_training_matrix(
        train_rows,
        max_negatives_per_query=args.max_negatives_per_query,
        seed=args.seed,
    )
    train_x, validation_x, mean, std = normalize(train_x, validation_rows)
    weights = fit_logistic(
        train_x,
        train_y,
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
    )
    result = evaluate_rows(
        validation_rows,
        normalized_features=validation_x,
        weights=weights,
        top_k=args.top_k,
    )
    result['config'] = {
        'checkpoint_id': str(args.checkpoint_id),
        'effective_supervised_rows': int(args.effective_supervised_rows),
        'experiment_stage': str(args.experiment_stage),
        'init_checkpoint': str(args.init_checkpoint),
        'train_surface_root': [
            str(path) for path in args.train_surface_root or []
        ],
        'validation_surface_root': [
            str(path) for path in args.validation_surface_root or []
        ],
        'lineage': str(args.lineage),
        'stage_b_steps': int(args.stage_b_steps),
        'epochs': args.epochs,
        'lr': args.lr,
        'l2': args.l2,
        'max_negatives_per_query': args.max_negatives_per_query,
        'seed': args.seed,
        'feature_mean': mean.tolist(),
        'feature_std': std.tolist(),
        'weights': weights.tolist(),
    }
    result['diagnostics'] = {
        'train_queries': len(train_rows),
        'validation_queries': len(validation_rows),
        'train_candidate_rows': int(len(train_y)),
        'train_positive_rows': int(train_y.sum()),
    }
    result['manifest'] = {
        'candidate_k': None,
        'checkpoint_id': str(args.checkpoint_id),
        'effective_stage_b_steps': int(args.stage_b_steps),
        'effective_supervised_rows': int(args.effective_supervised_rows),
        'init_checkpoint': str(args.init_checkpoint) or None,
        'lineage': str(args.lineage),
        'scorer_profile': 'learned_candidate_scorer',
        'stage': str(args.experiment_stage),
        'stage_b_steps': int(args.stage_b_steps),
        'train_candidate_rows': int(len(train_y)),
        'train_positive_rows': int(train_y.sum()),
    }
    write_json(args.output_json, result)
    if args.output_md is not None:
        lines = [
            '# M310 Candidate Scorer',
            '',
            f"Best fixed policy: `{result['best_fixed_policy']}`",
            '',
            '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ]
        for name, row in sorted(
            result['metrics'].items(),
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
        'best_fixed_policy': result['best_fixed_policy'],
        'best_fixed_metrics': result['best_fixed_metrics'],
        'learned_candidate_scorer_metrics': (
            result['learned_candidate_scorer_metrics']
        ),
        'diagnostics': result['diagnostics'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
