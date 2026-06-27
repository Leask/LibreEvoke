#!/usr/bin/env python3
"""M400 qrels-free neural feature ranker.

M399 showed that the learned posting encoder has enough admission power, but
ranking/fusion remains the bottleneck. M400 keeps the M398/M399 admission
surface fixed and trains a small neural ranker over per-query candidate
features. The supervision remains qrels-free: dense teacher scores determine
pairwise order and anchor targets. Qrels are used only for held-out eval.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    pca_rotation,
    rows_from_scores,
    select_budget,
    summarize,
    top_indices,
    topk_sparse,
    write_json,
    zscore,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    alpha_suffix,
    evaluate_exact_dense,
    parse_csv,
    parse_float_csv,
    split_queries,
)
from research_sae_m398_deep_posting_loss import (
    collect_training_groups,
    project_matrix,
    train_encoder,
)
from research_sae_m399_separated_admission_ranking import (
    Calibrator,
    add_ranking,
    add_source_stats,
    dense_scores_for,
    feature_matrix,
    source_scores,
    train_calibrator,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m400-neural-feature-ranker')
DEFAULT_TASKS = 'FiQA2018'


@dataclass(frozen=True)
class RankerTrainingData:
    point_features: np.ndarray
    point_targets: np.ndarray
    point_weights: np.ndarray
    winner_features: np.ndarray
    loser_features: np.ndarray
    winner_targets: np.ndarray
    loser_targets: np.ndarray
    pair_weights: np.ndarray


@dataclass(frozen=True)
class RankerBundle:
    model: nn.Module
    feature_means: np.ndarray
    feature_stds: np.ndarray
    target_mean: float
    target_std: float
    metadata: dict[str, Any]


class FeatureRanker(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        dropout: float,
    ):
        super().__init__()
        mid_dims = max(hidden_dims // 2, 16)
        self.net = nn.Sequential(
            nn.Linear(input_dims, hidden_dims),
            nn.GELU(),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, mid_dims),
            nn.GELU(),
            nn.LayerNorm(mid_dims),
            nn.Linear(mid_dims, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a qrels-free neural feature ranker.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--posting-dims', type=int, default=256)
    parser.add_argument('--hidden-dims', type=int, default=0)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--train-active-dims', type=int, default=0)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10,0.18')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--teacher-pool-k', type=int, default=128)
    parser.add_argument('--teacher-top-k', type=int, default=64)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.35)
    parser.add_argument('--listwise-weight', type=float, default=0.55)
    parser.add_argument('--pairwise-weight', type=float, default=0.15)
    parser.add_argument('--balance-weight', type=float, default=1.0e-3)
    parser.add_argument(
        '--score-loss-mode',
        choices=('standardized', 'raw'),
        default='standardized',
    )
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.10)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=10.0)
    parser.add_argument('--adapter-scale', type=float, default=0.10)
    parser.add_argument('--calibration-ridge', type=float, default=1.0e-2)
    parser.add_argument(
        '--feature-mode',
        choices=('base', 'poly'),
        default='base',
    )
    parser.add_argument('--ranker-hidden-dims', type=int, default=96)
    parser.add_argument('--ranker-dropout', type=float, default=0.05)
    parser.add_argument('--ranker-epochs', type=int, default=16)
    parser.add_argument('--ranker-batch-size', type=int, default=8192)
    parser.add_argument('--ranker-learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--ranker-weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--ranker-points-per-query', type=int, default=2048)
    parser.add_argument('--ranker-pairs-per-query', type=int, default=512)
    parser.add_argument('--ranker-winner-pool', type=int, default=64)
    parser.add_argument('--ranker-max-point-examples', type=int, default=800000)
    parser.add_argument('--ranker-max-pair-examples', type=int, default=250000)
    parser.add_argument('--ranker-pairwise-scale', type=float, default=2.0)
    parser.add_argument('--ranker-anchor-weight', type=float, default=0.35)
    parser.add_argument('--seed', type=int, default=400)
    parser.add_argument('--report-name', default='m400_neural_feature_ranker.md')
    parser.add_argument('--json-name', default='m400_neural_feature_ranker.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m400] {message}', flush=True)


def ranker_feature_matrix(
    *,
    learned_scores: np.ndarray,
    pca_scores: np.ndarray,
    bm25_scores: np.ndarray,
    candidates: np.ndarray,
    learned_set: set[int],
    bm25_set: set[int],
    mode: str,
) -> np.ndarray:
    base = feature_matrix(
        learned_scores=learned_scores,
        pca_scores=pca_scores,
        bm25_scores=bm25_scores,
        mode=mode,
    )
    learned_flag = np.asarray(
        [1.0 if int(index) in learned_set else 0.0 for index in candidates],
        dtype=np.float32,
    )
    bm25_flag = np.asarray(
        [1.0 if int(index) in bm25_set else 0.0 for index in candidates],
        dtype=np.float32,
    )
    both_flag = (learned_flag * bm25_flag).astype(np.float32)
    return np.concatenate(
        [
            base,
            learned_flag[:, None],
            bm25_flag[:, None],
            both_flag[:, None],
        ],
        axis=1,
    ).astype(np.float32)


def collect_ranker_training_data(
    *,
    doc_ids: Sequence[str],
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    query_texts: Sequence[str],
    train_queries: np.ndarray,
    learned_doc_sparse: np.ndarray,
    learned_query_sparse: np.ndarray,
    pca_doc_sparse: np.ndarray,
    pca_query_sparse: np.ndarray,
    learned_heads: Any,
    bm25: Any,
    args: argparse.Namespace,
) -> RankerTrainingData:
    rng = np.random.default_rng(args.seed + 4000)
    doc_count = len(doc_ids)
    budget_docs = max(args.selection_min_k, int(math.ceil(doc_count * args.budget)))
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    point_features = []
    point_targets = []
    point_weights = []
    winner_features = []
    loser_features = []
    winner_targets = []
    loser_targets = []
    pair_weights = []
    for query_index in train_queries.tolist():
        query_index = int(query_index)
        learned_candidates = learned_heads.candidates(
            learned_query_sparse[query_index],
        )
        learned_candidate_scores = source_scores(
            learned_doc_sparse,
            learned_query_sparse[query_index],
            learned_candidates,
        )
        admitted = select_budget(
            learned_candidates,
            learned_candidate_scores,
            budget_docs,
        )
        bm25_full = bm25.score_query(query_texts[query_index])
        bm25_selected = top_indices(bm25_full, top_k=bm25_budget_docs)
        union = np.asarray(
            sorted(set(admitted.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        if len(union) < 2:
            continue
        dense_scores = dense_scores_for(
            doc_matrix,
            query_matrix[query_index],
            union,
        )
        dense_targets = zscore(dense_scores).astype(np.float32)
        learned_set = {int(index) for index in admitted.tolist()}
        bm25_set = {int(index) for index in bm25_selected.tolist()}
        features = ranker_feature_matrix(
            learned_scores=source_scores(
                learned_doc_sparse,
                learned_query_sparse[query_index],
                union,
            ),
            pca_scores=source_scores(
                pca_doc_sparse,
                pca_query_sparse[query_index],
                union,
            ),
            bm25_scores=bm25_full[union].astype(np.float32),
            candidates=union,
            learned_set=learned_set,
            bm25_set=bm25_set,
            mode=args.feature_mode,
        )
        dense_order = np.argsort(-dense_scores, kind='mergesort')
        selected_rows = sample_point_rows(
            dense_order=dense_order,
            row_count=len(union),
            max_rows=args.ranker_points_per_query,
            rng=rng,
        )
        local_weights = np.full((len(selected_rows),), 0.25, dtype=np.float32)
        selected_rank = {int(row): rank for rank, row in enumerate(dense_order)}
        for out_index, local_index in enumerate(selected_rows.tolist()):
            rank = selected_rank[int(local_index)]
            if rank < 128:
                local_weights[out_index] = 1.0 + 4.0 / math.log2(rank + 2.0)
        point_features.append(features[selected_rows])
        point_targets.append(dense_targets[selected_rows])
        point_weights.append(local_weights)
        add_pair_examples(
            features=features,
            dense_targets=dense_targets,
            dense_order=dense_order,
            winner_features=winner_features,
            loser_features=loser_features,
            winner_targets=winner_targets,
            loser_targets=loser_targets,
            pair_weights=pair_weights,
            args=args,
            rng=rng,
        )
    if not point_features or not winner_features:
        raise ValueError('no neural ranker training examples collected')
    return capped_ranker_data(
        point_features=np.concatenate(point_features, axis=0),
        point_targets=np.concatenate(point_targets, axis=0),
        point_weights=np.concatenate(point_weights, axis=0),
        winner_features=np.concatenate(winner_features, axis=0),
        loser_features=np.concatenate(loser_features, axis=0),
        winner_targets=np.concatenate(winner_targets, axis=0),
        loser_targets=np.concatenate(loser_targets, axis=0),
        pair_weights=np.concatenate(pair_weights, axis=0),
        args=args,
        rng=rng,
    )


def sample_point_rows(
    *,
    dense_order: np.ndarray,
    row_count: int,
    max_rows: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if row_count <= max_rows:
        return np.arange(row_count, dtype=np.int64)
    head_count = min(256, row_count, max_rows)
    head = dense_order[:head_count].astype(np.int64)
    remaining = np.setdiff1d(
        np.arange(row_count, dtype=np.int64),
        head,
        assume_unique=False,
    )
    tail_count = max_rows - head_count
    tail = rng.choice(remaining, size=tail_count, replace=False)
    return np.asarray(sorted(np.concatenate([head, tail]).tolist()), dtype=np.int64)


def add_pair_examples(
    *,
    features: np.ndarray,
    dense_targets: np.ndarray,
    dense_order: np.ndarray,
    winner_features: list[np.ndarray],
    loser_features: list[np.ndarray],
    winner_targets: list[np.ndarray],
    loser_targets: list[np.ndarray],
    pair_weights: list[np.ndarray],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> None:
    if len(dense_order) < 2:
        return
    pair_count = min(args.ranker_pairs_per_query, len(dense_order) * 4)
    winner_pool = min(args.ranker_winner_pool, len(dense_order) - 1)
    winners = []
    losers = []
    weights = []
    for _ in range(pair_count):
        winner_rank = int(rng.integers(0, winner_pool))
        loser_low = winner_rank + 1
        if loser_low >= len(dense_order):
            continue
        loser_rank = int(rng.integers(loser_low, len(dense_order)))
        winner_row = int(dense_order[winner_rank])
        loser_row = int(dense_order[loser_rank])
        margin = float(dense_targets[winner_row] - dense_targets[loser_row])
        if margin <= 1.0e-5:
            continue
        winners.append(winner_row)
        losers.append(loser_row)
        weights.append(1.0 + min(4.0, margin) / math.log2(winner_rank + 2.0))
    if not winners:
        return
    winner_rows = np.asarray(winners, dtype=np.int64)
    loser_rows = np.asarray(losers, dtype=np.int64)
    winner_features.append(features[winner_rows])
    loser_features.append(features[loser_rows])
    winner_targets.append(dense_targets[winner_rows])
    loser_targets.append(dense_targets[loser_rows])
    pair_weights.append(np.asarray(weights, dtype=np.float32))


def capped_ranker_data(
    *,
    point_features: np.ndarray,
    point_targets: np.ndarray,
    point_weights: np.ndarray,
    winner_features: np.ndarray,
    loser_features: np.ndarray,
    winner_targets: np.ndarray,
    loser_targets: np.ndarray,
    pair_weights: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> RankerTrainingData:
    if len(point_targets) > args.ranker_max_point_examples:
        rows = rng.choice(
            np.arange(len(point_targets), dtype=np.int64),
            size=args.ranker_max_point_examples,
            replace=False,
        )
        point_features = point_features[rows]
        point_targets = point_targets[rows]
        point_weights = point_weights[rows]
    if len(pair_weights) > args.ranker_max_pair_examples:
        rows = rng.choice(
            np.arange(len(pair_weights), dtype=np.int64),
            size=args.ranker_max_pair_examples,
            replace=False,
        )
        winner_features = winner_features[rows]
        loser_features = loser_features[rows]
        winner_targets = winner_targets[rows]
        loser_targets = loser_targets[rows]
        pair_weights = pair_weights[rows]
    return RankerTrainingData(
        point_features=point_features.astype(np.float32),
        point_targets=point_targets.astype(np.float32),
        point_weights=point_weights.astype(np.float32),
        winner_features=winner_features.astype(np.float32),
        loser_features=loser_features.astype(np.float32),
        winner_targets=winner_targets.astype(np.float32),
        loser_targets=loser_targets.astype(np.float32),
        pair_weights=pair_weights.astype(np.float32),
    )


def train_ranker(
    data: RankerTrainingData,
    *,
    args: argparse.Namespace,
) -> RankerBundle:
    torch.manual_seed(args.seed + 9000)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    feature_means = data.point_features.mean(axis=0).astype(np.float32)
    feature_stds = data.point_features.std(axis=0).astype(np.float32)
    feature_stds = np.maximum(feature_stds, 1.0e-6)
    target_mean = float(data.point_targets.mean())
    target_std = float(max(float(data.point_targets.std()), 1.0e-6))
    point_x = standardize_features(
        data.point_features,
        feature_means=feature_means,
        feature_stds=feature_stds,
    )
    point_y = standardize_targets(
        data.point_targets,
        target_mean=target_mean,
        target_std=target_std,
    )
    point_w = data.point_weights
    winner_x = standardize_features(
        data.winner_features,
        feature_means=feature_means,
        feature_stds=feature_stds,
    )
    loser_x = standardize_features(
        data.loser_features,
        feature_means=feature_means,
        feature_stds=feature_stds,
    )
    winner_y = standardize_targets(
        data.winner_targets,
        target_mean=target_mean,
        target_std=target_std,
    )
    loser_y = standardize_targets(
        data.loser_targets,
        target_mean=target_mean,
        target_std=target_std,
    )
    pair_dataset = TensorDataset(
        torch.tensor(winner_x, dtype=torch.float32),
        torch.tensor(loser_x, dtype=torch.float32),
        torch.tensor(winner_y, dtype=torch.float32),
        torch.tensor(loser_y, dtype=torch.float32),
        torch.tensor(data.pair_weights, dtype=torch.float32),
    )
    pair_loader = DataLoader(
        pair_dataset,
        batch_size=args.ranker_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    point_features = torch.tensor(point_x, dtype=torch.float32, device=device)
    point_targets = torch.tensor(point_y, dtype=torch.float32, device=device)
    point_weights = torch.tensor(point_w, dtype=torch.float32, device=device)
    model = FeatureRanker(
        input_dims=data.point_features.shape[1],
        hidden_dims=args.ranker_hidden_dims,
        dropout=args.ranker_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.ranker_learning_rate,
        weight_decay=args.ranker_weight_decay,
    )
    losses = []
    pair_losses = []
    anchor_losses = []
    generator = torch.Generator(device=device).manual_seed(args.seed + 1900)
    model.train()
    for _epoch in range(args.ranker_epochs):
        epoch = []
        epoch_pair = []
        epoch_anchor = []
        for winner, loser, winner_target, loser_target, pair_weight in pair_loader:
            winner = winner.to(device)
            loser = loser.to(device)
            winner_target = winner_target.to(device)
            loser_target = loser_target.to(device)
            pair_weight = pair_weight.to(device)
            winner_score = model(winner)
            loser_score = model(loser)
            score_delta = winner_score - loser_score
            pair_loss = F.softplus(-args.ranker_pairwise_scale * score_delta)
            pair_loss = (pair_loss * pair_weight).sum() / torch.clamp(
                pair_weight.sum(),
                min=1.0,
            )
            pair_anchor = (
                F.smooth_l1_loss(winner_score, winner_target)
                + F.smooth_l1_loss(loser_score, loser_target)
            ) * 0.5
            point_rows = torch.randint(
                0,
                point_features.shape[0],
                (winner.shape[0],),
                generator=generator,
                device=device,
            )
            sampled_score = model(point_features[point_rows])
            sampled_target = point_targets[point_rows]
            sampled_weight = point_weights[point_rows]
            point_loss = F.smooth_l1_loss(
                sampled_score,
                sampled_target,
                reduction='none',
            )
            point_loss = (point_loss * sampled_weight).sum() / torch.clamp(
                sampled_weight.sum(),
                min=1.0,
            )
            anchor_loss = 0.50 * pair_anchor + 0.50 * point_loss
            loss = pair_loss + args.ranker_anchor_weight * anchor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch.append(float(loss.detach().cpu()))
            epoch_pair.append(float(pair_loss.detach().cpu()))
            epoch_anchor.append(float(anchor_loss.detach().cpu()))
        losses.append(round(float(np.mean(epoch)), 6))
        pair_losses.append(round(float(np.mean(epoch_pair)), 6))
        anchor_losses.append(round(float(np.mean(epoch_anchor)), 6))
    metadata = {
        'anchor_losses': anchor_losses,
        'device': str(device),
        'feature_count': int(data.point_features.shape[1]),
        'losses': losses,
        'pair_examples': int(len(data.pair_weights)),
        'pair_losses': pair_losses,
        'point_examples': int(len(data.point_targets)),
    }
    return RankerBundle(
        model=model.cpu(),
        feature_means=feature_means,
        feature_stds=feature_stds,
        target_mean=target_mean,
        target_std=target_std,
        metadata=metadata,
    )


def standardize_features(
    features: np.ndarray,
    *,
    feature_means: np.ndarray,
    feature_stds: np.ndarray,
) -> np.ndarray:
    return ((features - feature_means[None, :]) / feature_stds[None, :]).astype(
        np.float32,
    )


def standardize_targets(
    targets: np.ndarray,
    *,
    target_mean: float,
    target_std: float,
) -> np.ndarray:
    return ((targets - target_mean) / target_std).astype(np.float32)


def predict_ranker(
    bundle: RankerBundle,
    features: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    scaled = standardize_features(
        features,
        feature_means=bundle.feature_means,
        feature_stds=bundle.feature_stds,
    )
    outputs = []
    bundle.model.eval()
    with torch.no_grad():
        for start in range(0, len(scaled), batch_size):
            batch = torch.tensor(scaled[start:start + batch_size], dtype=torch.float32)
            pred = bundle.model(batch).cpu().numpy().astype(np.float32)
            outputs.append(pred * bundle.target_std + bundle.target_mean)
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0,))


def evaluate_ranker_sources(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_texts: Sequence[str],
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    learned_doc_sparse: np.ndarray,
    learned_query_sparse: np.ndarray,
    pca_doc_sparse: np.ndarray,
    pca_query_sparse: np.ndarray,
    learned_heads: Any,
    calibrator: Calibrator,
    ranker: RankerBundle,
    bm25: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_count = len(doc_ids)
    budget_docs = max(args.selection_min_k, int(math.ceil(doc_count * args.budget)))
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    sources: dict[str, dict[str, list[tuple[str, float]]]] = {}
    touched: dict[str, list[int]] = {}
    overlaps: dict[str, list[float]] = {}
    base_names = [
        'm400_learned_posting_score',
        'm400_learned_admit_dense_rerank_upper',
        'm400_learned_admit_ridge_dense_teacher',
        'm400_learned_admit_neural_ranker',
        'm400_learned_admit_bm25_union_ridge',
        'm400_learned_admit_bm25_union_neural_ranker',
    ]
    for name in base_names:
        sources[name] = {}
        touched[name] = []
        overlaps[name] = []
    for alpha in parse_float_csv(args.bm25_alphas):
        name = f'm400_learned_admit_bm25_zblend_{alpha_suffix(alpha)}'
        sources[name] = {}
        touched[name] = []
        overlaps[name] = []
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = query_ids[query_index]
        if query_id not in qrels:
            continue
        dense_full = doc_matrix @ query_matrix[query_index]
        dense_top = set(int(i) for i in top_indices(dense_full, top_k=100).tolist())
        learned_candidates = learned_heads.candidates(
            learned_query_sparse[query_index],
        )
        learned_candidate_scores = source_scores(
            learned_doc_sparse,
            learned_query_sparse[query_index],
            learned_candidates,
        )
        admitted = select_budget(
            learned_candidates,
            learned_candidate_scores,
            budget_docs,
        )
        admitted_scores = source_scores(
            learned_doc_sparse,
            learned_query_sparse[query_index],
            admitted,
        )
        bm25_full = bm25.score_query(query_texts[query_index])
        bm25_selected = top_indices(bm25_full, top_k=bm25_budget_docs)
        learned_set = {int(index) for index in admitted.tolist()}
        bm25_set = {int(index) for index in bm25_selected.tolist()}
        add_ranking(
            source='m400_learned_posting_score',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=admitted,
            scores=admitted_scores,
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        add_ranking(
            source='m400_learned_admit_dense_rerank_upper',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=admitted,
            scores=dense_full[admitted],
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        admitted_pca = source_scores(
            pca_doc_sparse,
            pca_query_sparse[query_index],
            admitted,
        )
        admitted_bm25 = bm25_full[admitted].astype(np.float32)
        admitted_base_features = feature_matrix(
            learned_scores=admitted_scores,
            pca_scores=admitted_pca,
            bm25_scores=admitted_bm25,
            mode=args.feature_mode,
        )
        admitted_ridge = calibrator.predict(admitted_base_features)
        add_ranking(
            source='m400_learned_admit_ridge_dense_teacher',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=admitted,
            scores=admitted_ridge,
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        admitted_ranker_features = ranker_feature_matrix(
            learned_scores=admitted_scores,
            pca_scores=admitted_pca,
            bm25_scores=admitted_bm25,
            candidates=admitted,
            learned_set=learned_set,
            bm25_set=bm25_set,
            mode=args.feature_mode,
        )
        admitted_ranker = predict_ranker(
            ranker,
            admitted_ranker_features,
            batch_size=args.ranker_batch_size,
        )
        add_ranking(
            source='m400_learned_admit_neural_ranker',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=admitted,
            scores=admitted_ranker,
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        union = np.asarray(
            sorted(set(admitted.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        union_learned = source_scores(
            learned_doc_sparse,
            learned_query_sparse[query_index],
            union,
        )
        union_pca = source_scores(
            pca_doc_sparse,
            pca_query_sparse[query_index],
            union,
        )
        union_bm25 = bm25_full[union].astype(np.float32)
        for alpha in parse_float_csv(args.bm25_alphas):
            source = f'm400_learned_admit_bm25_zblend_{alpha_suffix(alpha)}'
            scores = (1.0 - alpha) * zscore(union_learned) + alpha * zscore(
                union_bm25,
            )
            add_ranking(
                source=source,
                query_id=query_id,
                doc_ids=doc_ids,
                candidates=union,
                scores=scores,
                dense_top=dense_top,
                rankings=sources,
                touched=touched,
                overlaps=overlaps,
                top_k=args.top_k,
            )
        union_base_features = feature_matrix(
            learned_scores=union_learned,
            pca_scores=union_pca,
            bm25_scores=union_bm25,
            mode=args.feature_mode,
        )
        union_ridge = calibrator.predict(union_base_features)
        add_ranking(
            source='m400_learned_admit_bm25_union_ridge',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=union,
            scores=union_ridge,
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        union_ranker_features = ranker_feature_matrix(
            learned_scores=union_learned,
            pca_scores=union_pca,
            bm25_scores=union_bm25,
            candidates=union,
            learned_set=learned_set,
            bm25_set=bm25_set,
            mode=args.feature_mode,
        )
        union_ranker = predict_ranker(
            ranker,
            union_ranker_features,
            batch_size=args.ranker_batch_size,
        )
        add_ranking(
            source='m400_learned_admit_bm25_union_neural_ranker',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=union,
            scores=union_ranker,
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
    return {
        name: add_source_stats(
            source=name,
            rankings=sources[name],
            touched=touched[name],
            overlaps=overlaps[name],
            doc_count=doc_count,
            qrels=qrels,
        )
        for name in sources
    }


def rename_sources(sources: dict[str, Any], *, old: str, new: str) -> dict[str, Any]:
    output = {}
    for source, payload in sources.items():
        output[source.replace(old, new)] = payload
    return output


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'load {task}')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_qrels = {
        queries.ids[int(index)]: qrels[queries.ids[int(index)]]
        for index in eval_queries.tolist()
        if queries.ids[int(index)] in qrels
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    groups = collect_training_groups(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task),
    )
    log(f'{task}: train posting admission encoder')
    model, training = train_encoder(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        groups=groups,
        variant='shared_deep',
        args=args,
    )
    log(f'{task}: project postings')
    learned_doc_postings = project_matrix(
        model,
        documents.matrix,
        kind='doc',
        batch_size=max(args.batch_size, 512),
    )
    learned_query_postings = project_matrix(
        model,
        queries.matrix,
        kind='query',
        batch_size=max(args.batch_size, 512),
    )
    learned_doc_sparse = topk_sparse(
        learned_doc_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    learned_query_sparse = topk_sparse(
        learned_query_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    rotation = pca_rotation(documents.matrix)
    pca_doc_sparse = topk_sparse(
        documents.matrix @ rotation,
        active_dims=args.active_dims,
        normalize=True,
    )
    pca_query_sparse = topk_sparse(
        queries.matrix @ rotation,
        active_dims=args.active_dims,
        normalize=True,
    )
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    learned_heads = build_coordinate_heads(learned_doc_sparse, prefix=args.prefix)
    log(f'{task}: train ridge ranking calibrator')
    calibrator, calibration = train_calibrator(
        doc_ids=documents.ids,
        query_matrix=queries.matrix,
        doc_matrix=documents.matrix,
        query_texts=queries.texts,
        train_queries=train_queries,
        learned_doc_sparse=learned_doc_sparse,
        learned_query_sparse=learned_query_sparse,
        pca_doc_sparse=pca_doc_sparse,
        pca_query_sparse=pca_query_sparse,
        learned_heads=learned_heads,
        bm25=bm25,
        args=args,
    )
    log(f'{task}: collect neural ranker pairs')
    ranker_data = collect_ranker_training_data(
        doc_ids=documents.ids,
        query_matrix=queries.matrix,
        doc_matrix=documents.matrix,
        query_texts=queries.texts,
        train_queries=train_queries,
        learned_doc_sparse=learned_doc_sparse,
        learned_query_sparse=learned_query_sparse,
        pca_doc_sparse=pca_doc_sparse,
        pca_query_sparse=pca_query_sparse,
        learned_heads=learned_heads,
        bm25=bm25,
        args=args,
    )
    log(f'{task}: train neural feature ranker')
    ranker = train_ranker(ranker_data, args=args)
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    log(f'{task}: evaluate pca baseline')
    from research_sae_m399_separated_admission_ranking import evaluate_pca_baseline

    sources.update(
        rename_sources(
            evaluate_pca_baseline(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_matrix=documents.matrix,
                query_matrix=queries.matrix,
                query_texts=queries.texts,
                eval_queries=eval_queries,
                qrels=eval_qrels,
                pca_doc_sparse=pca_doc_sparse,
                pca_query_sparse=pca_query_sparse,
                bm25=bm25,
                args=args,
            ),
            old='m399',
            new='m400',
        ),
    )
    log(f'{task}: evaluate neural ranker surfaces')
    sources.update(
        evaluate_ranker_sources(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            learned_doc_sparse=learned_doc_sparse,
            learned_query_sparse=learned_query_sparse,
            pca_doc_sparse=pca_doc_sparse,
            pca_query_sparse=pca_query_sparse,
            learned_heads=learned_heads,
            calibrator=calibrator,
            ranker=ranker,
            bm25=bm25,
            args=args,
        ),
    )
    return {
        'calibration': calibration,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'ranker': ranker.metadata,
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': {'shared_deep': training},
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M400 Neural Feature Ranker',
        '',
        'M400 keeps the M398/M399 learned posting admission surface fixed and',
        'trains a qrels-free neural feature ranker over learned-admit and',
        'BM25-union candidates. Dense teacher scores provide pairwise order',
        'and score anchors; qrels are used only for held-out evaluation.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Posting dims: `{payload['config']['posting_dims']}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Encoder epochs: `{payload['config']['epochs']}`",
        f"- Ranker epochs: `{payload['config']['ranker_epochs']}`",
        f"- Ranker hidden dims: `{payload['config']['ranker_hidden_dims']}`",
        f"- BM25 alphas: `{', '.join(map(str, payload['config']['bm25_alphas']))}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 | Recall@100 | MRR@20 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        metrics = row.get('metrics', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
            f"{float(metrics.get('map_at_100', 0.0)):.5f} |",
        )
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        train = unit['training']['shared_deep']
        ranker = unit['ranker']
        lines.append(f"### `{unit['task']}`")
        lines.append(f"- encoder losses: `{train['losses']}`")
        lines.append(f"- ridge calibration: `{unit['calibration']}`")
        lines.append(
            f"- ranker device `{ranker['device']}`, features "
            f"`{ranker['feature_count']}`, points `{ranker['point_examples']}`, "
            f"pairs `{ranker['pair_examples']}`",
        )
        lines.append(f"- ranker losses: `{ranker['losses']}`")
        lines.append(f"- ranker pair losses: `{ranker['pair_losses']}`")
        lines.append(f"- ranker anchor losses: `{ranker['anchor_losses']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_names = parse_csv(args.tasks)
    units = [
        run_task(args.shared_root / task, args=args)
        for task in task_names
    ]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get('teacher_overlap', {})
                    break
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'bm25_alphas': parse_float_csv(args.bm25_alphas),
            'budget': args.budget,
            'epochs': args.epochs,
            'feature_mode': args.feature_mode,
            'posting_dims': args.posting_dims,
            'ranker_epochs': args.ranker_epochs,
            'ranker_hidden_dims': args.ranker_hidden_dims,
            'shared_root': str(args.shared_root),
            'tasks': task_names,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    output_json = args.output_root / args.json_name
    output_md = args.output_root / args.report_name
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
