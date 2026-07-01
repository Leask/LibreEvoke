#!/usr/bin/env python3
"""M373 pairwise dense-order posting transcoder.

M372 showed that dense-score regression almost recovers dense ranking from
posting-only features. M373 keeps the same neural scorer and evaluation path,
but trains on sampled dense-order pairs. A small pointwise dense-score anchor is
kept to prevent pairwise-only scores from drifting.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from research_sae_common import ensure_dir, write_json
from research_sae_m367_beir15_coordinate_posting_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
)
from research_sae_m371_neural_posting_transcoder import (
    DEFAULT_ACTIVE_DIMS,
    DEFAULT_BUDGETS,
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


M373_OUTPUT_DIR = Path('/tmp/ii42-m373-pairwise-dense-order-transcoder')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train posting transcoder with dense-order pairwise loss.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=M373_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--budgets', default=DEFAULT_BUDGETS)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-ranked-per-query', type=int, default=256)
    parser.add_argument('--max-winner-rank', type=int, default=64)
    parser.add_argument('--pairs-per-query', type=int, default=256)
    parser.add_argument('--max-train-pairs', type=int, default=600000)
    parser.add_argument('--min-score-margin', type=float, default=1.0e-5)
    parser.add_argument('--anchor-weight', type=float, default=0.08)
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=373)
    parser.add_argument('--report-name', default='m373_pairwise_dense_order.md')
    parser.add_argument('--json-name', default='m373_pairwise_dense_order.json')
    return parser.parse_args()


def collect_pairwise_examples(
    *,
    contexts: Sequence[Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(args.seed)
    winner_batches = []
    loser_batches = []
    winner_target_batches = []
    loser_target_batches = []
    weight_batches = []
    for context in contexts:
        query_indices = np.arange(len(context.query_ids))
        rng.shuffle(query_indices)
        train_count = max(
            1,
            int(round(len(query_indices) * args.train_query_fraction)),
        )
        for query_index in sorted(query_indices[:train_count].tolist()):
            batch = collect_query_pairwise_examples(
                context=context,
                query_index=query_index,
                prefix=args.prefix,
                rng=rng,
                max_ranked=args.max_ranked_per_query,
                max_winner_rank=args.max_winner_rank,
                pairs_per_query=args.pairs_per_query,
                min_score_margin=args.min_score_margin,
            )
            if len(batch[2]) == 0:
                continue
            winner_batches.append(batch[0])
            loser_batches.append(batch[1])
            winner_target_batches.append(batch[2])
            loser_target_batches.append(batch[3])
            weight_batches.append(batch[4])
    if not winner_batches:
        raise ValueError('no pairwise training examples collected')
    winners = np.concatenate(winner_batches, axis=0)
    losers = np.concatenate(loser_batches, axis=0)
    winner_targets = np.concatenate(winner_target_batches, axis=0)
    loser_targets = np.concatenate(loser_target_batches, axis=0)
    weights = np.concatenate(weight_batches, axis=0)
    if len(weights) > args.max_train_pairs:
        winners, losers, winner_targets, loser_targets, weights = subsample_pairs(
            winners,
            losers,
            winner_targets,
            loser_targets,
            weights,
            max_pairs=args.max_train_pairs,
            rng=rng,
        )
    return winners, losers, winner_targets, loser_targets, weights


def collect_query_pairwise_examples(
    *,
    context: Any,
    query_index: int,
    prefix: int,
    rng: np.random.Generator,
    max_ranked: int,
    max_winner_rank: int,
    pairs_per_query: int,
    min_score_margin: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    doc_indices, features = candidate_features_for_query(
        context=context,
        query_index=query_index,
        prefix=prefix,
    )
    if len(doc_indices) < 2:
        return empty_pair(features.shape[1])
    dense_scores = context.doc_matrix[doc_indices] @ context.query_matrix[query_index]
    order = np.argsort(-dense_scores, kind='mergesort')
    ranked_count = min(len(order), max_ranked)
    if ranked_count < 2:
        return empty_pair(features.shape[1])
    ranked = order[:ranked_count]
    score_std = float(np.std(dense_scores[ranked]))
    score_std = max(score_std, 1.0e-6)
    winner_rows = []
    loser_rows = []
    winner_targets = []
    loser_targets = []
    pair_weights = []
    winner_limit = min(max_winner_rank, ranked_count - 1)
    attempts = max(pairs_per_query * 4, pairs_per_query)
    for _attempt in range(attempts):
        if len(pair_weights) >= pairs_per_query:
            break
        winner_rank = sample_winner_rank(winner_limit, rng)
        loser_rank = int(rng.integers(winner_rank + 1, ranked_count))
        winner_local = int(ranked[winner_rank])
        loser_local = int(ranked[loser_rank])
        margin = float(dense_scores[winner_local] - dense_scores[loser_local])
        if margin <= min_score_margin:
            continue
        rank_weight = 1.0 / math.log2(float(winner_rank) + 2.0)
        margin_weight = min(3.0, margin / score_std)
        weight = rank_weight * (1.0 + margin_weight)
        winner_rows.append(features[winner_local])
        loser_rows.append(features[loser_local])
        winner_targets.append(float(dense_scores[winner_local]))
        loser_targets.append(float(dense_scores[loser_local]))
        pair_weights.append(float(weight))
    if not pair_weights:
        return empty_pair(features.shape[1])
    return (
        np.asarray(winner_rows, dtype=np.float32),
        np.asarray(loser_rows, dtype=np.float32),
        np.asarray(winner_targets, dtype=np.float32),
        np.asarray(loser_targets, dtype=np.float32),
        np.asarray(pair_weights, dtype=np.float32),
    )


def sample_winner_rank(
    winner_limit: int,
    rng: np.random.Generator,
) -> int:
    weights = 1.0 / np.log2(np.arange(winner_limit, dtype=np.float32) + 2.0)
    weights = weights / np.sum(weights)
    return int(rng.choice(np.arange(winner_limit), p=weights))


def empty_pair(
    feature_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    empty_features = np.empty((0, feature_count), dtype=np.float32)
    empty_targets = np.empty((0,), dtype=np.float32)
    return empty_features, empty_features, empty_targets, empty_targets, empty_targets


def subsample_pairs(
    winners: np.ndarray,
    losers: np.ndarray,
    winner_targets: np.ndarray,
    loser_targets: np.ndarray,
    weights: np.ndarray,
    *,
    max_pairs: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    probabilities = weights.astype(np.float64)
    probabilities = probabilities / probabilities.sum()
    selected = rng.choice(
        np.arange(len(weights)),
        size=max_pairs,
        replace=False,
        p=probabilities,
    )
    return (
        winners[selected],
        losers[selected],
        winner_targets[selected],
        loser_targets[selected],
        weights[selected],
    )


def train_pairwise_model(
    *,
    winners: np.ndarray,
    losers: np.ndarray,
    winner_targets: np.ndarray,
    loser_targets: np.ndarray,
    weights: np.ndarray,
    args: argparse.Namespace,
) -> tuple[PostingTranscoder, dict[str, Any]]:
    torch.manual_seed(args.seed)
    all_features = np.concatenate([winners, losers], axis=0)
    _scaled, means, stds = standardize_features(all_features)
    all_targets = np.concatenate([winner_targets, loser_targets], axis=0)
    target_mean = float(all_targets.mean())
    target_std = float(all_targets.std())
    if target_std < 1.0e-6:
        target_std = 1.0
    scaled_winners = (winners - means[None, :]) / stds[None, :]
    scaled_losers = (losers - means[None, :]) / stds[None, :]
    norm_winner_targets = (winner_targets - target_mean) / target_std
    norm_loser_targets = (loser_targets - target_mean) / target_std
    model = PostingTranscoder(scaled_winners.shape[1], args.hidden_dims)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(scaled_winners, dtype=torch.float32),
        torch.tensor(scaled_losers, dtype=torch.float32),
        torch.tensor(norm_winner_targets, dtype=torch.float32),
        torch.tensor(norm_loser_targets, dtype=torch.float32),
        torch.tensor(weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    losses = []
    pair_losses = []
    anchor_losses = []
    model.train()
    for _epoch in range(args.epochs):
        epoch_losses = []
        epoch_pair_losses = []
        epoch_anchor_losses = []
        for batch in loader:
            batch_winners, batch_losers, target_w, target_l, batch_weights = batch
            pred_w = model(batch_winners)
            pred_l = model(batch_losers)
            raw_pair_loss = torch.nn.functional.softplus(-(pred_w - pred_l))
            pair_loss = (raw_pair_loss * batch_weights).mean()
            anchor_loss = 0.5 * (
                torch.nn.functional.smooth_l1_loss(pred_w, target_w)
                + torch.nn.functional.smooth_l1_loss(pred_l, target_l)
            )
            loss = pair_loss + args.anchor_weight * anchor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
            epoch_pair_losses.append(float(pair_loss.detach().cpu()))
            epoch_anchor_losses.append(float(anchor_loss.detach().cpu()))
        losses.append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
        pair_losses.append(
            float(np.mean(epoch_pair_losses)) if epoch_pair_losses else 0.0,
        )
        anchor_losses.append(
            float(np.mean(epoch_anchor_losses)) if epoch_anchor_losses else 0.0,
        )
    metadata = {
        'feature_means': [float(value) for value in means.tolist()],
        'feature_stds': [float(value) for value in stds.tolist()],
        'target_mean': target_mean,
        'target_std': target_std,
        'losses': losses,
        'pair_losses': pair_losses,
        'anchor_losses': anchor_losses,
        'train_pairs': int(len(weights)),
        'mean_pair_weight': float(np.mean(weights)),
    }
    return model, metadata


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dense = next(row for row in payload['macro'] if row['source'] == 'dense_exact')
    lines = [
        '# II-42 M373 Pairwise Dense-Order Transcoder Report',
        '',
        'M373 trains the same posting-only neural scorer with sampled dense-order '
        'pairs plus a small dense-score anchor.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {payload['dataset_count']}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budgets: `{payload['arguments']['budgets']}`",
        f"- Train pairs: {payload['train']['train_pairs']}",
        f"- Mean pair weight: {payload['train']['mean_pair_weight']:.4f}",
        f"- Losses: `{payload['train']['losses']}`",
        f"- Pair losses: `{payload['train']['pair_losses']}`",
        f"- Anchor losses: `{payload['train']['anchor_losses']}`",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Dense Baseline',
        '',
        '| R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        metric_row(dense['metrics']),
        '',
        '## Pairwise Frontier',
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
        '- M373 directly pressures top-order calibration inside the admitted '
        'candidate set.',
        '- If it beats M372, the dense-only route should continue with stronger '
        'listwise losses and held-out-dataset validation.',
        '- If it does not beat M372, M372 is the current clean baseline and the '
        'next pressure point is feature enrichment, not more pairwise sampling.',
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
    print('[m373] collecting dense-order pairs', flush=True)
    winners, losers, winner_targets, loser_targets, weights = (
        collect_pairwise_examples(contexts=contexts, args=args)
    )
    print('[m373] training pairwise dense-order transcoder', flush=True)
    model, train_metadata = train_pairwise_model(
        winners=winners,
        losers=losers,
        winner_targets=winner_targets,
        loser_targets=loser_targets,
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
        'schema': 'ii42.m373.pairwise_dense_order_transcoder.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'dataset_count': len(datasets),
        'feature_names': feature_names(),
        'train': train_metadata,
        'macro': macro,
        'frontier': frontier_rows(macro),
        'rows': rows,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m373] wrote {json_path}', flush=True)
    print(f'[m373] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
