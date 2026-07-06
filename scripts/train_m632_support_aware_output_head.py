#!/usr/bin/env python3
"""Train M632 support-aware first-stage output heads.

M632 keeps the P1 candidate pool frozen and tests whether deeper
P1/posting-only output heads can promote dense-supported tail documents into
top100.  Dense labels supervise training; BM25, qrels, dataset ids, query ids,
and doc ids are not inference features.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m628_top100_promotion_ranker import dcg
from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import numeric
from train_m628_top100_promotion_ranker import rank_value
from train_m628_top100_promotion_ranker import reciprocal_rank
from train_m628_top100_promotion_ranker import zscores


DEFAULT_INPUT = Path(
    'runs/m630_p1p4_score_geometry_audit_smoke_v1/'
    'm630_p1p4_score_geometry_dataset.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m632_p1p6_output_head_smoke_v1')

FEATURES = (
    'p1_score',
    'p1_zscore',
    'p1_score_qz',
    'p1_score_pct',
    'p1_rank_pct',
    'p1_rr',
    'p1_log_rank',
    'p1_inv_sqrt_rank',
    'rank_window_le_10',
    'rank_window_le_20',
    'rank_window_le_50',
    'rank_window_le_100',
    'rank_window_le_200',
    'rank_window_le_500',
    'rank_window_le_1000',
    'atom_signed_dot',
    'atom_weighted_overlap',
    'atom_shared_count',
    'atom_shared_doc_frac',
    'atom_shared_query_frac',
    'atom_positive_mass',
    'atom_negative_mass',
    'atom_conflict_rate',
    'signed_margin',
    'support_energy',
    'mass_balance_ratio',
    'conflict_penalty',
    'atom_signed_dot_qz',
    'atom_signed_dot_minus_top100_mean',
    'signed_margin_qz',
    'signed_margin_minus_top100_mean',
    'support_energy_qz',
    'support_energy_minus_top100_mean',
    'atom_negative_mass_qz',
    'atom_conflict_rate_qz',
    'conflict_penalty_qz',
    'lexical_coverage',
    'lexical_jaccard',
    'lexical_overlap_count',
    'lexical_idf_overlap',
    'term_coverage',
    'query_length_tokens',
    'doc_length_tokens',
    'has_query_text',
    'has_doc_text',
)


@dataclass
class M632Model:
    features: tuple[str, ...]
    head_type: str
    payload: dict[str, Any]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        scaled = ((matrix - self.scaler_mean) / scale).astype(np.float32)
        tensor = torch.from_numpy(scaled)
        with torch.no_grad():
            if self.head_type == 'linear':
                weight = torch.tensor(self.payload['weight'], dtype=torch.float32)
                bias = float(self.payload.get('bias', 0.0))
                scores = tensor @ weight + bias
            elif self.head_type == 'small_mlp':
                w1 = torch.tensor(self.payload['w1'], dtype=torch.float32)
                b1 = torch.tensor(self.payload['b1'], dtype=torch.float32)
                w2 = torch.tensor(self.payload['w2'], dtype=torch.float32)
                b2 = float(self.payload.get('b2', 0.0))
                scores = torch.relu(tensor @ w1 + b1) @ w2 + b2
            elif self.head_type == 'residual_monotonic':
                weight = torch.tensor(self.payload['weight'], dtype=torch.float32)
                bias = float(self.payload.get('bias', 0.0))
                residual_scale = float(self.payload['residual_scale'])
                baseline = tensor[:, FEATURES.index('p1_zscore')]
                scores = baseline + residual_scale * torch.tanh(tensor @ weight + bias)
            else:
                raise ValueError(f'unknown head_type: {self.head_type}')
        return scores.numpy().astype(np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M632 support-aware output heads.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--l2-weight', type=float, default=0.0001)
    parser.add_argument('--listwise-weight', type=float, default=1.0)
    parser.add_argument('--membership-weight', type=float, default=0.2)
    parser.add_argument('--pairwise-weight', type=float, default=0.6)
    parser.add_argument('--anchor-weight', type=float, default=0.03)
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--max-rows-per-query', type=int, default=384)
    parser.add_argument('--max-pairs-per-query', type=int, default=256)
    parser.add_argument('--preserve-top-k', type=int, default=20)
    parser.add_argument('--swap-budgets', default='5,10')
    parser.add_argument('--min-recall-delta', type=float, default=0.0)
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--surface', default='m632_p1p6_smoke')
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if args.epochs <= 0:
        raise ValueError('--epochs must be positive')
    if args.learning_rate <= 0.0:
        raise ValueError('--learning-rate must be positive')
    if args.l2_weight < 0.0:
        raise ValueError('--l2-weight must be non-negative')
    if args.hidden_dim <= 0:
        raise ValueError('--hidden-dim must be positive')
    if args.max_rows_per_query <= 1:
        raise ValueError('--max-rows-per-query must be greater than one')
    if args.max_pairs_per_query <= 0:
        raise ValueError('--max-pairs-per-query must be positive')
    if args.preserve_top_k < 0 or args.preserve_top_k >= 100:
        raise ValueError('--preserve-top-k must be in [0, 99]')


def parse_ints(value: str) -> tuple[int, ...]:
    result = tuple(int(item.strip()) for item in value.split(',') if item.strip())
    if not result or any(item <= 0 for item in result):
        raise ValueError('expected positive comma-separated integers')
    return result


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def row_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}\0{row['query_id']}"


def p1_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'p1_rank') or 1_000_000_000


def qz(value: float, values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((item - mean) ** 2 for item in values) / len(values)
    std = math.sqrt(variance)
    return 0.0 if std <= 0.0 else (value - mean) / std


def base_features(row: dict[str, Any]) -> dict[str, float]:
    rank = rank_value(row, 'p1_rank')
    rank_for_math = float(rank or 1_000_000_000)
    positive = numeric(row, 'atom_positive_mass')
    negative = numeric(row, 'atom_negative_mass')
    support = positive + negative
    margin = positive - negative
    conflict = numeric(row, 'atom_conflict_rate')
    return {
        'conflict_penalty': conflict * support,
        'mass_balance_ratio': margin / support if support > 0.0 else 0.0,
        'p1_inv_sqrt_rank': 0.0 if rank is None else 1.0 / math.sqrt(rank),
        'p1_log_rank': math.log1p(rank_for_math),
        'p1_rr': reciprocal_rank(rank),
        'rank_window_le_10': 1.0 if rank is not None and rank <= 10 else 0.0,
        'rank_window_le_20': 1.0 if rank is not None and rank <= 20 else 0.0,
        'rank_window_le_50': 1.0 if rank is not None and rank <= 50 else 0.0,
        'rank_window_le_100': 1.0 if rank is not None and rank <= 100 else 0.0,
        'rank_window_le_200': 1.0 if rank is not None and rank <= 200 else 0.0,
        'rank_window_le_500': 1.0 if rank is not None and rank <= 500 else 0.0,
        'rank_window_le_1000': (
            1.0 if rank is not None and rank <= 1000 else 0.0
        ),
        'signed_margin': margin,
        'support_energy': support,
    }


def enrich_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row_key(row)].append(dict(row))
    enriched = []
    qlocal_keys = (
        'atom_signed_dot',
        'signed_margin',
        'support_energy',
        'atom_negative_mass',
        'atom_conflict_rate',
        'conflict_penalty',
    )
    top_mean_keys = ('atom_signed_dot', 'signed_margin', 'support_energy')
    for query_rows in grouped.values():
        for row in query_rows:
            row.update(base_features(row))
        feature_values = {
            key: [numeric(row, key) for row in query_rows]
            for key in qlocal_keys
        }
        top100 = [row for row in query_rows if p1_rank(row) <= 100]
        top100_means = {
            key: (
                sum(numeric(row, key) for row in top100) / len(top100)
                if top100 else 0.0
            )
            for key in top_mean_keys
        }
        for row in query_rows:
            for key, values in feature_values.items():
                row[f'{key}_qz'] = qz(numeric(row, key), values)
            for key, top_mean in top100_means.items():
                row[f'{key}_minus_top100_mean'] = numeric(row, key) - top_mean
            enriched.append(row)
    return enriched


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for row in iter_jsonl(path):
        if 'split' not in row:
            raise ValueError(f'{path}: missing split in row')
        rows.append(dict(row))
    return enrich_rows(rows)


def feature_vector(row: dict[str, Any]) -> list[float]:
    return [numeric(row, key) for key in FEATURES]


def failure_decomposition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row_key(row)].append(row)
    per_dataset: dict[str, dict[str, float]] = defaultdict(lambda: {
        'candidate_miss': 0.0,
        'dense_tail_under_ranked': 0.0,
        'dense_top100_in_candidate': 0.0,
        'dense_top100_in_top100': 0.0,
        'false_head_negative': 0.0,
        'qrel_candidate_hits': 0.0,
        'qrel_total': 0.0,
        'queries': 0.0,
    })
    macro = {
        'candidate_miss': 0.0,
        'dense_tail_under_ranked': 0.0,
        'dense_top100_in_candidate': 0.0,
        'dense_top100_in_top100': 0.0,
        'false_head_negative': 0.0,
        'qrel_candidate_hits': 0.0,
        'qrel_total': 0.0,
        'queries': 0.0,
    }
    for key, query_rows in grouped.items():
        dataset, _query_id = key.split('\0', 1)
        qrel_count_total = max(
            [numeric(row, 'qrel_count_total') for row in query_rows]
            + [0.0],
        )
        qrel_hits = sum(1.0 for row in query_rows if int(row.get('label') or 0) > 0)
        dense_in_candidate = sum(
            1.0 for row in query_rows if row.get('dense_rank') is not None
        )
        dense_in_top100 = sum(
            1.0 for row in query_rows
            if row.get('dense_rank') is not None and p1_rank(row) <= 100
        )
        dense_tail = sum(
            1.0 for row in query_rows
            if row.get('dense_rank') is not None and 100 < p1_rank(row) <= 1000
        )
        false_head = sum(
            1.0 for row in query_rows
            if row.get('dense_rank') is None and p1_rank(row) <= 100
        )
        candidate_miss = max(0.0, qrel_count_total - qrel_hits)
        for target in (macro, per_dataset[dataset]):
            target['candidate_miss'] += candidate_miss
            target['dense_tail_under_ranked'] += dense_tail
            target['dense_top100_in_candidate'] += dense_in_candidate
            target['dense_top100_in_top100'] += dense_in_top100
            target['false_head_negative'] += false_head
            target['qrel_candidate_hits'] += qrel_hits
            target['qrel_total'] += qrel_count_total
            target['queries'] += 1.0
    return {
        'dataset_summary': {
            dataset: finalize_failure_summary(row)
            for dataset, row in sorted(per_dataset.items())
        },
        'macro': finalize_failure_summary(macro),
    }


def finalize_failure_summary(row: dict[str, float]) -> dict[str, float]:
    qrel_total = row['qrel_total']
    dense_candidate = row['dense_top100_in_candidate']
    return {
        **row,
        'candidate_miss_rate': (
            row['candidate_miss'] / qrel_total if qrel_total > 0.0 else 0.0
        ),
        'dense_tail_share_of_dense_candidate': (
            row['dense_tail_under_ranked'] / dense_candidate
            if dense_candidate > 0.0 else 0.0
        ),
        'dense_top100_top100_rate': (
            row['dense_top100_in_top100'] / dense_candidate
            if dense_candidate > 0.0 else 0.0
        ),
        'false_head_per_query': (
            row['false_head_negative'] / row['queries']
            if row['queries'] > 0.0 else 0.0
        ),
    }


def selected_query_indices(
    rows: list[dict[str, Any]],
    *,
    max_rows_per_query: int,
) -> list[list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if row['split'] == 'train' and row.get('candidate_present') is not False:
            grouped[row_key(row)].append(index)
    groups = []
    for indices in grouped.values():
        dense = [index for index in indices if row_dense_label(rows[index]) > 0.0]
        head_neg = [
            index for index in indices
            if row_dense_label(rows[index]) <= 0.0 and p1_rank(rows[index]) <= 100
        ]
        rest = [
            index for index in indices
            if index not in set(dense) and index not in set(head_neg)
        ]
        ordered = (
            sorted(dense, key=lambda index: p1_rank(rows[index]))
            + sorted(head_neg, key=lambda index: p1_rank(rows[index]))
            + sorted(rest, key=lambda index: p1_rank(rows[index]))
        )
        if dense:
            groups.append(ordered[:max_rows_per_query])
    return groups


def row_dense_label(row: dict[str, Any]) -> float:
    return 1.0 if row.get('dense_rank') is not None else 0.0


def build_dense_tail_pairs(
    rows: list[dict[str, Any]],
    groups: list[list[int]],
    *,
    max_pairs_per_query: int,
) -> list[tuple[int, int]]:
    pairs = []
    for indices in groups:
        positives = [
            index for index in indices
            if row_dense_label(rows[index]) > 0.0 and p1_rank(rows[index]) > 100
        ]
        negatives = [
            index for index in indices
            if row_dense_label(rows[index]) <= 0.0 and p1_rank(rows[index]) <= 100
        ]
        query_pairs = 0
        for pos in sorted(
            positives,
            key=lambda index: (
                rank_value(rows[index], 'dense_rank') or 10**9,
                p1_rank(rows[index]),
            ),
        ):
            for neg in sorted(negatives, key=lambda index: p1_rank(rows[index])):
                pairs.append((pos, neg))
                query_pairs += 1
                if query_pairs >= max_pairs_per_query:
                    break
            if query_pairs >= max_pairs_per_query:
                break
    return pairs


class LinearHead(torch.nn.Module):
    def __init__(self, feature_count: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(feature_count, 1)

    def forward(self, matrix: torch.Tensor) -> torch.Tensor:
        return self.linear(matrix).squeeze(-1)


class SmallMlpHead(torch.nn.Module):
    def __init__(self, feature_count: int, hidden_dim: int) -> None:
        super().__init__()
        self.linear1 = torch.nn.Linear(feature_count, hidden_dim)
        self.linear2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, matrix: torch.Tensor) -> torch.Tensor:
        return self.linear2(torch.relu(self.linear1(matrix))).squeeze(-1)


class ResidualMonotonicHead(torch.nn.Module):
    def __init__(self, feature_count: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(feature_count, 1)
        self.raw_scale = torch.nn.Parameter(torch.tensor(-2.0))

    def forward(self, matrix: torch.Tensor) -> torch.Tensor:
        baseline = matrix[:, FEATURES.index('p1_zscore')]
        scale = F.softplus(self.raw_scale)
        residual = torch.tanh(self.linear(matrix).squeeze(-1))
        return baseline + scale * residual


def create_head(head_type: str, *, feature_count: int, hidden_dim: int) -> torch.nn.Module:
    if head_type == 'linear':
        return LinearHead(feature_count)
    if head_type == 'small_mlp':
        return SmallMlpHead(feature_count, hidden_dim)
    if head_type == 'residual_monotonic':
        return ResidualMonotonicHead(feature_count)
    raise ValueError(f'unknown head_type: {head_type}')


def model_payload(head_type: str, module: torch.nn.Module) -> dict[str, Any]:
    with torch.no_grad():
        if head_type == 'linear':
            head = module  # type: ignore[assignment]
            return {
                'bias': float(head.linear.bias.item()),
                'weight': head.linear.weight.squeeze(0).numpy().tolist(),
            }
        if head_type == 'small_mlp':
            head = module  # type: ignore[assignment]
            return {
                'b1': head.linear1.bias.numpy().tolist(),
                'b2': float(head.linear2.bias.item()),
                'w1': head.linear1.weight.t().numpy().tolist(),
                'w2': head.linear2.weight.squeeze(0).numpy().tolist(),
            }
        if head_type == 'residual_monotonic':
            head = module  # type: ignore[assignment]
            return {
                'bias': float(head.linear.bias.item()),
                'residual_scale': float(F.softplus(head.raw_scale).item()),
                'weight': head.linear.weight.squeeze(0).numpy().tolist(),
            }
    raise ValueError(f'unknown head_type: {head_type}')


def train_head(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    head_type: str,
) -> tuple[M632Model, dict[str, Any]]:
    train_rows = [
        row for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    ]
    if not train_rows:
        raise ValueError('no train rows')
    train_matrix = np.asarray(
        [feature_vector(row) for row in train_rows],
        dtype=np.float64,
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_matrix).astype(np.float32)
    docs = torch.from_numpy(scaled)
    dense_targets = torch.tensor(
        [numeric(row, 'dense_target_raw') for row in train_rows],
        dtype=torch.float32,
    )
    memberships = torch.tensor(
        [row_dense_label(row) for row in train_rows],
        dtype=torch.float32,
    )
    baseline = torch.tensor(
        [numeric(row, 'p1_zscore') for row in train_rows],
        dtype=torch.float32,
    )
    groups = selected_query_indices(
        train_rows,
        max_rows_per_query=args.max_rows_per_query,
    )
    pairs = build_dense_tail_pairs(
        train_rows,
        groups,
        max_pairs_per_query=args.max_pairs_per_query,
    )
    if not groups:
        raise ValueError('no dense train groups')
    module = create_head(
        head_type,
        feature_count=len(FEATURES),
        hidden_dim=args.hidden_dim,
    )
    optimizer = torch.optim.Adam(module.parameters(), lr=args.learning_rate)
    group_tensors = [torch.tensor(group, dtype=torch.long) for group in groups]
    pair_tensor = (
        torch.tensor(pairs, dtype=torch.long)
        if pairs else torch.zeros((0, 2), dtype=torch.long)
    )
    loss_history = []
    for _epoch in range(args.epochs):
        scores = module(docs)
        total_loss = torch.tensor(0.0)
        listwise_count = 0
        if args.listwise_weight > 0.0:
            listwise_loss = torch.tensor(0.0)
            for idx in group_tensors:
                targets = dense_targets[idx]
                target_mass = torch.sum(targets)
                if float(target_mass) <= 0.0:
                    continue
                target_dist = targets / target_mass
                listwise_loss = listwise_loss + -torch.sum(
                    target_dist * torch.log_softmax(scores[idx], dim=0),
                )
                listwise_count += 1
            if listwise_count:
                total_loss = total_loss + args.listwise_weight * (
                    listwise_loss / listwise_count
                )
        if args.membership_weight > 0.0:
            total_loss = total_loss + args.membership_weight * F.binary_cross_entropy_with_logits(
                scores,
                memberships,
            )
        if args.pairwise_weight > 0.0 and pair_tensor.numel() > 0:
            pos_scores = scores[pair_tensor[:, 0]]
            neg_scores = scores[pair_tensor[:, 1]]
            total_loss = total_loss + args.pairwise_weight * -torch.mean(
                F.logsigmoid(pos_scores - neg_scores),
            )
        if args.anchor_weight > 0.0:
            total_loss = total_loss + args.anchor_weight * F.mse_loss(
                scores,
                baseline,
            )
        if args.l2_weight > 0.0:
            l2_loss = torch.tensor(0.0)
            for param in module.parameters():
                l2_loss = l2_loss + torch.sum(param * param)
            total_loss = total_loss + args.l2_weight * l2_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        loss_history.append(float(total_loss.detach()))
    model = M632Model(
        features=FEATURES,
        head_type=head_type,
        payload=model_payload(head_type, module),
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    )
    stats = {
        'dense_positive_train_rows': int(np.count_nonzero(
            [row_dense_label(row) for row in train_rows],
        )),
        'dense_tail_pair_count': len(pairs),
        'epoch_count': args.epochs,
        'feature_count': len(FEATURES),
        'final_loss': loss_history[-1],
        'head_type': head_type,
        'listwise_group_count': len(groups),
        'loss_history': loss_history,
        'max_pairs_per_query': args.max_pairs_per_query,
        'max_rows_per_query': args.max_rows_per_query,
        'train_rows': len(train_rows),
    }
    return model, stats


def model_scores(rows: list[dict[str, Any]], model: M632Model) -> np.ndarray:
    if not rows:
        return np.asarray([], dtype=np.float64)
    matrix = np.asarray([feature_vector(row) for row in rows], dtype=np.float64)
    return model.decision_function(matrix)


def dense_kl(query_rows: list[dict[str, Any]], scores: np.ndarray) -> float | None:
    targets = np.asarray(
        [numeric(row, 'dense_target_raw') for row in query_rows],
        dtype=np.float64,
    )
    target_mass = float(np.sum(targets))
    if target_mass <= 0.0 or scores.size != targets.size:
        return None
    target_dist = targets / target_mass
    shifted = scores.astype(np.float64) - float(np.max(scores))
    exp_values = np.exp(shifted)
    candidate = exp_values / float(np.sum(exp_values))
    candidate = np.maximum(candidate, 1e-12)
    candidate = candidate / float(np.sum(candidate))
    used = target_dist > 0.0
    return float(
        np.sum(target_dist[used] * np.log(target_dist[used] / candidate[used])),
    )


def ranked_with_conservative_swaps(
    query_rows: list[dict[str, Any]],
    scores: np.ndarray,
    *,
    preserve_top_k: int,
    swap_budget: int,
) -> list[dict[str, Any]]:
    score_by_id = {
        str(row['doc_id']): float(score)
        for row, score in zip(query_rows, scores, strict=True)
    }
    baseline = sorted(query_rows, key=lambda row: (p1_rank(row), str(row['doc_id'])))
    preserved = baseline[:preserve_top_k]
    swappable_head = baseline[preserve_top_k:100]
    tail = baseline[100:]
    removed = set()
    added = []
    head_by_weak = sorted(
        swappable_head,
        key=lambda row: (score_by_id[str(row['doc_id'])], -p1_rank(row)),
    )
    tail_by_strong = sorted(
        tail,
        key=lambda row: (-score_by_id[str(row['doc_id'])], p1_rank(row)),
    )
    for head_row, tail_row in zip(head_by_weak, tail_by_strong, strict=False):
        if len(added) >= swap_budget:
            break
        if score_by_id[str(tail_row['doc_id'])] <= score_by_id[str(head_row['doc_id'])]:
            continue
        removed.add(str(head_row['doc_id']))
        added.append(tail_row)
    top100 = [
        row for row in baseline[:100]
        if str(row['doc_id']) not in removed
    ] + added
    top100 = sorted(
        top100,
        key=lambda row: (-score_by_id[str(row['doc_id'])], p1_rank(row)),
    )
    used = {str(row['doc_id']) for row in top100}
    rest = [row for row in baseline if str(row['doc_id']) not in used]
    return top100 + rest


def metrics_for_query(
    ranked_doc_ids: list[str],
    *,
    candidate_doc_ids: set[str],
    dense_top100: set[str],
    ideal_dcg_10: float,
    qrel_count_total: int,
    qrels: dict[str, float],
) -> dict[str, float]:
    if qrel_count_total <= 0:
        return {
            'candidate_upper_bound': 0.0,
            'dense_overlap_at_100': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        }
    top10_rels = [qrels.get(doc_id, 0.0) for doc_id in ranked_doc_ids[:10]]
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in qrels:
            hits += 1
            precision_sum += hits / rank
    reciprocal = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:20], start=1):
        if doc_id in qrels:
            reciprocal = 1.0 / rank
            break
    candidate_hits = sum(1 for doc_id in candidate_doc_ids if doc_id in qrels)
    top100 = ranked_doc_ids[:100]
    return {
        'candidate_upper_bound': candidate_hits / qrel_count_total,
        'dense_overlap_at_100': len(set(top100) & dense_top100) / 100.0,
        'map_at_100': precision_sum / qrel_count_total,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': (
            dcg(top10_rels) / ideal_dcg_10 if ideal_dcg_10 > 0.0 else 0.0
        ),
        'recall_at_100': hits / qrel_count_total,
    }


def evaluate_rows(
    rows: list[dict[str, Any]],
    *,
    model: M632Model | None,
    split: str,
    preserve_top_k: int,
    swap_budget: int,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split and row.get('candidate_present') is not False:
            grouped[row_key(row)].append(row)
    per_query = []
    dense_kls = []
    for key, query_rows in grouped.items():
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 1.0)
            for row in query_rows
            if int(row.get('label') or 0) > 0
        }
        qrel_count_total = int(
            max(
                [numeric(row, 'qrel_count_total') for row in query_rows]
                + [float(len(qrels))],
            ),
        )
        ideal_dcg_10 = max(
            [numeric(row, 'qrel_ideal_dcg_10') for row in query_rows]
            + [dcg(sorted(qrels.values(), reverse=True)[:10])],
        )
        if model is None:
            ranked = sorted(query_rows, key=lambda row: (p1_rank(row), str(row['doc_id'])))
            scores = zscores(np.asarray(
                [numeric(row, 'p1_zscore') for row in query_rows],
                dtype=np.float64,
            ))
        else:
            scores = model_scores(query_rows, model)
            ranked = ranked_with_conservative_swaps(
                query_rows,
                scores,
                preserve_top_k=preserve_top_k,
                swap_budget=swap_budget,
            )
        ranked_ids = [str(row['doc_id']) for row in ranked]
        dense_top100 = {
            str(row['doc_id'])
            for row in query_rows
            if row.get('dense_rank') is not None
        }
        kl = dense_kl(query_rows, scores)
        if kl is not None:
            dense_kls.append(kl)
        metrics = metrics_for_query(
            ranked_ids,
            candidate_doc_ids={str(row['doc_id']) for row in query_rows},
            dense_top100=dense_top100,
            ideal_dcg_10=ideal_dcg_10,
            qrel_count_total=qrel_count_total,
            qrels=qrels,
        )
        dataset, query_id = key.split('\0', 1)
        per_query.append({
            'dataset': dataset,
            'metrics': metrics,
            'query_id': query_id,
        })
    metric_keys = (
        'candidate_upper_bound',
        'dense_overlap_at_100',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in metric_keys
    }
    macro['dense_kl'] = sum(dense_kls) / len(dense_kls) if dense_kls else 0.0
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    return {
        'dataset_macro': {
            dataset: {
                key: mean_metric(metrics, key)
                for key in metric_keys
            }
            for dataset, metrics in sorted(by_dataset.items())
        },
        'macro': macro,
        'query_count': len(per_query),
    }


def metric_deltas(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    keys = (
        'ndcg_at_10',
        'map_at_100',
        'recall_at_100',
        'mrr_at_20',
        'dense_overlap_at_100',
        'dense_kl',
    )
    return {
        key: candidate['macro'].get(key, 0.0) - baseline['macro'].get(key, 0.0)
        for key in keys
    }


def gate_status(deltas: dict[str, float], args: argparse.Namespace) -> str:
    if deltas['recall_at_100'] <= args.min_recall_delta:
        return 'no_recall_signal'
    if deltas['ndcg_at_10'] < -args.ndcg_regression_tolerance:
        return 'ndcg_guard_failed'
    if deltas['mrr_at_20'] < -args.mrr_regression_tolerance:
        return 'mrr_guard_failed'
    if deltas['map_at_100'] < 0.0:
        return 'map_guard_failed'
    return 'smoke_gate_passed'


def save_model(path: Path, *, args: argparse.Namespace, model: M632Model) -> None:
    payload = {
        'features': list(model.features),
        'head_type': model.head_type,
        'hidden_dim': args.hidden_dim,
        'model_payload': model.payload,
        'model_type': 'm632_support_aware_output_head',
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
        'training_config': {
            'anchor_weight': args.anchor_weight,
            'epochs': args.epochs,
            'l2_weight': args.l2_weight,
            'learning_rate': args.learning_rate,
            'listwise_weight': args.listwise_weight,
            'membership_weight': args.membership_weight,
            'pairwise_weight': args.pairwise_weight,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_eval_style(
    *,
    eval_root: Path,
    payload: dict[str, Any],
    source: str,
    source_key: str,
    surface: str,
) -> list[str]:
    written = []
    for dataset, summary in payload[source_key]['dataset_macro'].items():
        output = eval_root / surface / dataset / source / 'eval.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({
                'dataset': dataset,
                'schema': 'm632_eval_style_summary_v1',
                'source': source,
                'summary': summary,
                'surface': surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output))
    return written


def render_failure_md(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M632-A / Failure Decomposition',
        '',
        f"- Input: `{payload['input_jsonl']}`",
        f"- Query count: `{int(payload['macro']['queries'])}`",
        f"- Candidate miss rate: `{payload['macro']['candidate_miss_rate']:.6f}`",
        f"- Dense tail share: `{payload['macro']['dense_tail_share_of_dense_candidate']:.6f}`",
        f"- Dense top100 top100 rate: `{payload['macro']['dense_top100_top100_rate']:.6f}`",
        '',
        '| Dataset | Queries | Candidate miss rate | Dense tail share | '
        'Dense top100 kept | False head/query |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['dataset_summary'].items():
        lines.append(
            f"| `{dataset}` | {int(row['queries'])} | "
            f"{row['candidate_miss_rate']:.6f} | "
            f"{row['dense_tail_share_of_dense_candidate']:.6f} | "
            f"{row['dense_top100_top100_rate']:.6f} | "
            f"{row['false_head_per_query']:.2f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def render_training_md(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M632-B/C / Output-Head Training Report',
        '',
        f"- Decision: `{payload['decision']['status']}`",
        f"- Reason: {payload['decision']['reason']}",
        '',
        '| Head | Swap | Gate | Final train loss | dNDCG@10 | dMAP@100 | '
        'dRecall@100 | dMRR@20 | dDense overlap | dKL |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['head_results']:
        for candidate in row['candidates']:
            delta = candidate['deltas']
            lines.append(
                f"| `{row['head_type']}` | {candidate['swap_budget']} | "
                f"`{candidate['gate_status']}` | "
                f"{row['training_stats']['final_loss']:.6f} | "
                f"{delta['ndcg_at_10']:+.6f} | "
                f"{delta['map_at_100']:+.6f} | "
                f"{delta['recall_at_100']:+.6f} | "
                f"{delta['mrr_at_20']:+.6f} | "
                f"{delta['dense_overlap_at_100']:+.6f} | "
                f"{delta['dense_kl']:+.6f} |"
            )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def render_smoke_md(path: Path, payload: dict[str, Any]) -> None:
    best = payload['best_candidate']
    lines = [
        '# M632-D / Smoke Gate Report',
        '',
        f"- Status: `{payload['decision']['status']}`",
        f"- Reason: {payload['decision']['reason']}",
        f"- Best head: `{best['head_type']}`",
        f"- Best swap budget: `{best['swap_budget']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
        'Dense overlap@100 | Dense KL |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, block in (
        ('P1.3-a010', best['baseline']),
        (f"M632-{best['head_type']}-swap{best['swap_budget']}", best['candidate']),
    ):
        row = block['macro']
        lines.append(
            f"| `{source}` | {row['ndcg_at_10']:.6f} | "
            f"{row['map_at_100']:.6f} | "
            f"{row['recall_at_100']:.6f} | "
            f"{row['mrr_at_20']:.6f} | "
            f"{row['dense_overlap_at_100']:.6f} | "
            f"{row['dense_kl']:.6f} |"
        )
    delta = best['deltas']
    lines.extend([
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ])
    for key in (
        'ndcg_at_10',
        'map_at_100',
        'recall_at_100',
        'mrr_at_20',
        'dense_overlap_at_100',
        'dense_kl',
    ):
        lines.append(f"| `{key}` | {delta[key]:+.6f} |")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    swap_budgets = parse_ints(args.swap_budgets)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.input_jsonl)
    failure = failure_decomposition(rows)
    failure_payload = {
        'created_at_unix': time.time(),
        'input_jsonl': str(args.input_jsonl),
        'schema': 'm632_failure_decomposition_v1',
        **failure,
    }
    failure_json = output_root / 'm632_failure_decomposition.json'
    failure_md = output_root / 'm632_failure_decomposition.md'
    failure_json.write_text(
        json.dumps(failure_payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_failure_md(failure_md, failure_payload)
    head_results = []
    eval_outputs: list[str] = []
    for head_type in ('linear', 'small_mlp', 'residual_monotonic'):
        model, training_stats = train_head(rows, args=args, head_type=head_type)
        model_json = output_root / f'm632_{head_type}_model.json'
        save_model(model_json, args=args, model=model)
        baseline = evaluate_rows(
            rows,
            model=None,
            split='eval',
            preserve_top_k=args.preserve_top_k,
            swap_budget=1,
        )
        candidates = []
        for swap_budget in swap_budgets:
            candidate = evaluate_rows(
                rows,
                model=model,
                split='eval',
                preserve_top_k=args.preserve_top_k,
                swap_budget=swap_budget,
            )
            deltas = metric_deltas(candidate, baseline)
            candidates.append({
                'candidate': candidate,
                'deltas': deltas,
                'gate_status': gate_status(deltas, args),
                'swap_budget': swap_budget,
            })
        head_results.append({
            'head_type': head_type,
            'model_json': str(model_json),
            'training_stats': training_stats,
            'baseline': baseline,
            'candidates': candidates,
        })
    best_head = max(
        (
            {
                'baseline': row['baseline'],
                'candidate': candidate['candidate'],
                'deltas': candidate['deltas'],
                'gate_status': candidate['gate_status'],
                'head_type': row['head_type'],
                'model_json': row['model_json'],
                'swap_budget': candidate['swap_budget'],
            }
            for row in head_results
            for candidate in row['candidates']
        ),
        key=lambda item: (
            1 if item['gate_status'] == 'smoke_gate_passed' else 0,
            item['deltas']['recall_at_100'],
            item['deltas']['map_at_100'],
            item['deltas']['ndcg_at_10'],
        ),
    )
    decision = {
        'reason': (
            'At least one output head produced a guarded positive Recall@100 '
            'signal on smoke.'
            if best_head['gate_status'] == 'smoke_gate_passed'
            else 'No output head produced a positive Recall@100 signal within '
            'the smoke guard.'
        ),
        'status': (
            'smoke_gate_passed'
            if best_head['gate_status'] == 'smoke_gate_passed'
            else 'stop_no_recall_signal'
        ),
    }
    eval_root = output_root / 'eval_style'
    source = f"M632-{best_head['head_type']}-swap{best_head['swap_budget']}"
    eval_payload = {
        'baseline': best_head['baseline'],
        'candidate': best_head['candidate'],
    }
    eval_outputs.extend(write_eval_style(
        eval_root=eval_root,
        payload=eval_payload,
        source='P1.3-a010',
        source_key='baseline',
        surface=args.surface,
    ))
    eval_outputs.extend(write_eval_style(
        eval_root=eval_root,
        payload=eval_payload,
        source=source,
        source_key='candidate',
        surface=args.surface,
    ))
    payload = {
        'best_candidate': best_head,
        'created_at_unix': time.time(),
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'eval_root': str(eval_root),
        'eval_style_outputs': eval_outputs,
        'failure_decomposition': failure_payload,
        'head_results': head_results,
        'input_jsonl': str(args.input_jsonl),
        'schema': 'm632_support_aware_output_head_smoke_v1',
    }
    output_json = output_root / 'm632_output_head_smoke.json'
    training_md = output_root / 'm632_output_head_training.md'
    smoke_md = output_root / 'm632_smoke_gate.md'
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_training_md(training_md, payload)
    render_smoke_md(smoke_md, payload)
    return {
        'decision': decision,
        'failure_json': str(failure_json),
        'output_json': str(output_json),
        'smoke_md': str(smoke_md),
    }


def main() -> int:
    payload = run(parse_args())
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
