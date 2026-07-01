#!/usr/bin/env python3
"""M372 neural dense-score posting transcoder.

M371 used a binary dense-top100 admission target and produced strong candidate
sets but weak ordering. M372 keeps the same posting-only features but trains the
neural scorer to regress exact dense scores, using higher weights on dense top
neighbors. This directly targets candidate ordering.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_common import ensure_dir, write_json
from research_sae_m371_neural_posting_transcoder import (
    DEFAULT_ACTIVE_DIMS,
    DEFAULT_BUDGETS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_ROTATIONS,
    PostingTranscoder,
    build_contexts,
    candidate_features_for_query,
    feature_names,
    frontier_rows,
    macro_rows,
    parse_csv,
    parse_float_csv,
    parse_int_csv,
    run_evaluation,
    serializable_args,
    standardize_features,
)
from research_sae_m367_beir15_coordinate_posting_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
)


M372_OUTPUT_DIR = Path('/tmp/ii42-m372-neural-dense-score-transcoder')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train neural posting transcoder against dense scores.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=M372_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--budgets', default=DEFAULT_BUDGETS)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--negatives-per-positive', type=int, default=8)
    parser.add_argument('--min-negatives-per-query', type=int, default=64)
    parser.add_argument('--max-positives-per-query', type=int, default=128)
    parser.add_argument('--max-train-examples', type=int, default=500000)
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=372)
    parser.add_argument('--report-name', default='m372_neural_dense_score.md')
    parser.add_argument('--json-name', default='m372_neural_dense_score.json')
    return parser.parse_args()


def collect_regression_examples(
    *,
    contexts: Sequence[Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(args.seed)
    feature_batches = []
    target_batches = []
    weight_batches = []
    for context in contexts:
        query_indices = np.arange(len(context.query_ids))
        rng.shuffle(query_indices)
        train_count = max(
            1,
            int(round(len(query_indices) * args.train_query_fraction)),
        )
        for query_index in sorted(query_indices[:train_count].tolist()):
            features, targets, weights = collect_query_examples(
                context=context,
                query_index=query_index,
                prefix=args.prefix,
                rng=rng,
                negatives_per_positive=args.negatives_per_positive,
                min_negatives=args.min_negatives_per_query,
                max_positives=args.max_positives_per_query,
            )
            if len(targets) == 0:
                continue
            feature_batches.append(features)
            target_batches.append(targets)
            weight_batches.append(weights)
    if not feature_batches:
        raise ValueError('no training examples collected')
    features = np.concatenate(feature_batches, axis=0)
    targets = np.concatenate(target_batches, axis=0)
    weights = np.concatenate(weight_batches, axis=0)
    if len(targets) > args.max_train_examples:
        features, targets, weights = stratified_subsample(
            features,
            targets,
            weights,
            max_examples=args.max_train_examples,
            rng=rng,
        )
    return features, targets, weights


def collect_query_examples(
    *,
    context: Any,
    query_index: int,
    prefix: int,
    rng: np.random.Generator,
    negatives_per_positive: int,
    min_negatives: int,
    max_positives: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    doc_indices, features = candidate_features_for_query(
        context=context,
        query_index=query_index,
        prefix=prefix,
    )
    if len(doc_indices) == 0:
        return features, np.empty((0,), dtype=np.float32), np.empty((0,))
    dense_scores = context.doc_matrix[doc_indices] @ context.query_matrix[query_index]
    dense_ranks = context.dense_rank_by_query[query_index]
    labels = np.asarray(
        [1 if int(doc_index) in dense_ranks else 0 for doc_index in doc_indices],
        dtype=np.int8,
    )
    weights = np.full((len(doc_indices),), 0.25, dtype=np.float32)
    for row_index, doc_index in enumerate(doc_indices.tolist()):
        rank = dense_ranks.get(int(doc_index))
        if rank is not None:
            weights[row_index] = 1.0 + 6.0 / math.log2(float(rank) + 1.0)
    positive_indices = np.flatnonzero(labels == 1)
    negative_indices = np.flatnonzero(labels == 0)
    if len(positive_indices) > max_positives:
        positive_indices = rng.choice(
            positive_indices,
            size=max_positives,
            replace=False,
        )
    negative_limit = max(
        min_negatives,
        len(positive_indices) * max(1, negatives_per_positive),
    )
    negative_limit = min(negative_limit, len(negative_indices))
    if negative_limit > 0:
        negative_indices = rng.choice(
            negative_indices,
            size=negative_limit,
            replace=False,
        )
    selected = np.concatenate([positive_indices, negative_indices])
    if len(selected) == 0:
        return features[:0], dense_scores[:0], weights[:0]
    rng.shuffle(selected)
    return (
        features[selected],
        dense_scores[selected].astype(np.float32),
        weights[selected],
    )


def stratified_subsample(
    features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    max_examples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    high_weight = np.flatnonzero(weights > 0.25)
    low_weight = np.flatnonzero(weights <= 0.25)
    high_keep = min(len(high_weight), max(1, max_examples // 4))
    low_keep = max_examples - high_keep
    high_selected = rng.choice(high_weight, size=high_keep, replace=False)
    low_selected = rng.choice(
        low_weight,
        size=min(len(low_weight), low_keep),
        replace=False,
    )
    selected = np.concatenate([high_selected, low_selected])
    rng.shuffle(selected)
    return features[selected], targets[selected], weights[selected]


def train_regression_model(
    *,
    features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    args: argparse.Namespace,
) -> tuple[PostingTranscoder, dict[str, Any]]:
    torch.manual_seed(args.seed)
    scaled, means, stds = standardize_features(features)
    target_mean = float(targets.mean())
    target_std = float(targets.std())
    if target_std < 1.0e-6:
        target_std = 1.0
    normalized_targets = (targets - target_mean) / target_std
    model = PostingTranscoder(scaled.shape[1], args.hidden_dims)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(scaled, dtype=torch.float32),
        torch.tensor(normalized_targets, dtype=torch.float32),
        torch.tensor(weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    losses = []
    model.train()
    for _epoch in range(args.epochs):
        batch_losses = []
        for batch_features, batch_targets, batch_weights in loader:
            predictions = model(batch_features)
            loss_values = nn.functional.smooth_l1_loss(
                predictions,
                batch_targets,
                reduction='none',
            )
            loss = (loss_values * batch_weights).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(batch_losses)) if batch_losses else 0.0)
    metadata = {
        'feature_means': [float(value) for value in means.tolist()],
        'feature_stds': [float(value) for value in stds.tolist()],
        'target_mean': target_mean,
        'target_std': target_std,
        'losses': losses,
        'train_examples': int(len(targets)),
        'weighted_positive_rate': float(np.mean(weights > 0.25)),
    }
    return model, metadata


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dense = next(row for row in payload['macro'] if row['source'] == 'dense_exact')
    lines = [
        '# II-42 M372 Neural Dense-Score Transcoder Report',
        '',
        'M372 trains the posting transcoder to regress exact dense scores, '
        'instead of only predicting dense-top100 membership.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {payload['dataset_count']}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budgets: `{payload['arguments']['budgets']}`",
        f"- Train examples: {payload['train']['train_examples']}",
        f"- Weighted positive rate: "
        f"{payload['train']['weighted_positive_rate']:.4f}",
        f"- Losses: `{payload['train']['losses']}`",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Dense Baseline',
        '',
        '| R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        metric_row(dense['metrics']),
        '',
        '## Dense-Score Frontier',
        '',
        '| Touched ratio <= | Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense O@10 | Dense O@100 | Dense-rerank NDCG@10 | Actual touched |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['frontier']:
        if row.get('source') is None:
            lines.append(f"| {row['threshold']:.2f} | none | | | | | | | | |")
            continue
        metrics = row['metrics']
        dense_metrics = row['dense_rerank_metrics']
        lines.append(
            f"| {row['threshold']:.2f} | {row['source']} | "
            f"{metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
            f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['dense_overlap@100']:.4f} | "
            f"{dense_metrics['ndcg@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        '## Macro Rows',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense-rerank NDCG@10 | Dense O@10 | Mean touched ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['macro']:
        metrics = row['metrics']
        dense_metrics = row['dense_rerank_metrics']
        lines.append(
            f"| {row['source']} | {metrics['recall@100']:.4f} | "
            f"{metrics['mrr@20']:.4f} | {metrics['ndcg@10']:.4f} | "
            f"{metrics['map@100']:.4f} | {dense_metrics['ndcg@10']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- M372 directly tests whether posting-only features can recover dense '
        'ordering.',
        '- If it still trails M370 sparse score while dense-rerank remains high, '
        'the next model needs listwise/pairwise ranking, not pointwise targets.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f"| {metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
        f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} |"
    )


def main() -> None:
    args = parse_args()
    started_at = time.perf_counter()
    datasets = parse_csv(args.datasets)
    contexts = build_contexts(
        data_root=args.data_root,
        datasets=datasets,
        rotations=parse_csv(args.rotations),
        active_dims_values=parse_int_csv(args.active_dims),
        top_k=args.top_k,
    )
    print('[m372] collecting dense-score train examples', flush=True)
    features, targets, weights = collect_regression_examples(
        contexts=contexts,
        args=args,
    )
    print('[m372] training dense-score transcoder', flush=True)
    model, train_metadata = train_regression_model(
        features=features,
        targets=targets,
        weights=weights,
        args=args,
    )
    rows = run_evaluation(
        contexts=contexts,
        model=model,
        train_metadata=train_metadata,
        budgets=parse_float_csv(args.budgets),
        prefix=args.prefix,
        top_k=args.top_k,
    )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m372.neural_dense_score_transcoder.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'dataset_count': len(datasets),
        'feature_names': feature_names(),
        'train': {
            'train_examples': train_metadata['train_examples'],
            'weighted_positive_rate': train_metadata['weighted_positive_rate'],
            'target_mean': train_metadata['target_mean'],
            'target_std': train_metadata['target_std'],
            'losses': train_metadata['losses'],
        },
        'macro': macro,
        'frontier': frontier_rows(macro),
        'rows': rows,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m372] wrote {json_path}', flush=True)
    print(f'[m372] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
