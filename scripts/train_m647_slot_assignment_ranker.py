#!/usr/bin/env python3
"""Train M647 slot-specific boundary assignment scorer.

M647 keeps M646's useful 96-100 boundary interface but changes replay semantics.
Instead of converting pairwise margins into one generic row score, it predicts
whether a candidate should replace a specific top100 slot and then performs a
deterministic assignment with a global margin threshold.

The model remains global and auditable:

- no dataset/query/doc identifiers as features
- no dataset-specific thresholds
- frozen P1.3 native candidate pool
- replay on the same M629 native-boundary rows
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m642_m641_dominance import analyze_run
from train_m628_top100_promotion_ranker import dataset_recall_deltas
from train_m628_top100_promotion_ranker import gate_status
from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import metrics_for_query
from train_m628_top100_promotion_ranker import metric_delta
from train_m628_top100_promotion_ranker import parse_float_grid
from train_m628_top100_promotion_ranker import parse_int_grid
from train_m628_top100_promotion_ranker import positive_gain_dominance
from train_m629_native_boundary_ranker import DEFAULT_INPUT
from train_m629_native_boundary_ranker import feature_vector
from train_m629_native_boundary_ranker import features_for_set
from train_m629_native_boundary_ranker import fused_rank
from train_m629_native_boundary_ranker import load_rows
from train_m629_native_boundary_ranker import row_key


DEFAULT_OUTPUT_ROOT = Path('runs/m647_p1p3_slot_assignment_ranker_v1')


@dataclass
class M647SlotRanker:
    classifier: HistGradientBoostingClassifier
    features: tuple[str, ...]
    pair_feature_mode: str
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def scale_matrix(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        return (matrix - self.scaler_mean) / scale

    def decision_function(
        self,
        candidate_scaled: np.ndarray,
        slot_scaled: np.ndarray,
        slot_ranks: np.ndarray,
    ) -> np.ndarray:
        pair_matrix = slot_pair_feature_matrix(
            candidate_scaled,
            slot_scaled,
            slot_ranks=slot_ranks,
            mode=self.pair_feature_mode,
        )
        return np.asarray(
            self.classifier.decision_function(pair_matrix),
            dtype=np.float64,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M647 slot assignment ranker.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    parser.add_argument('--pair-feature-mode',
                        choices=('diff_slot', 'diff_abs_slot'),
                        default='diff_abs_slot')
    parser.add_argument('--random-seed', type=int, default=6471)
    parser.add_argument('--max-pair-rows', type=int, default=240_000)
    parser.add_argument('--max-iter', type=int, default=120)
    parser.add_argument('--learning-rate', type=float, default=0.04)
    parser.add_argument('--max-leaf-nodes', type=int, default=31)
    parser.add_argument('--l2-regularization', type=float, default=0.05)
    parser.add_argument('--min-samples-leaf', type=int, default=20)
    parser.add_argument('--positive-max-rank', type=int, default=1000)
    parser.add_argument('--slot-min-rank', type=int, default=96)
    parser.add_argument('--slot-max-rank', type=int, default=100)
    parser.add_argument('--max-under-positives-per-query', type=int, default=16)
    parser.add_argument('--negatives-per-slot', type=int, default=16)
    parser.add_argument('--promotion-pair-weight', type=float, default=8.0)
    parser.add_argument('--slot-positive-protection-weight', type=float,
                        default=8.0)
    parser.add_argument('--slot-negative-rejection-weight', type=float,
                        default=2.0)
    parser.add_argument('--protected-regularization-weight', type=float,
                        default=1.0)
    parser.add_argument('--dataset-balance-exponent', type=float, default=0.25)
    parser.add_argument('--dataset-weight-min', type=float, default=0.5)
    parser.add_argument('--dataset-weight-max', type=float, default=2.0)
    parser.add_argument('--candidate-min-rank', type=int, default=101)
    parser.add_argument('--candidate-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('250,300,350'))
    parser.add_argument('--max-swaps-per-query-grid', type=parse_int_grid,
                        default=parse_int_grid('1,2,3,5'))
    parser.add_argument('--assignment-threshold-grid', type=parse_float_grid,
                        default=parse_float_grid('-1.0,-0.5,0.0,0.5,1.0,1.5'))
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--promotion-recall-threshold', type=float, default=0.005)
    parser.add_argument('--dataset-regression-threshold', type=float,
                        default=0.001)
    parser.add_argument('--max-positive-dataset-share', type=float,
                        default=0.75)
    parser.add_argument('--m629-reference-recall-delta', type=float,
                        default=0.001923)
    parser.add_argument('--m629-reference-map-delta', type=float,
                        default=0.000078)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    for name in (
        'max_pair_rows',
        'max_iter',
        'max_leaf_nodes',
        'min_samples_leaf',
        'positive_max_rank',
        'slot_min_rank',
        'slot_max_rank',
        'max_under_positives_per_query',
        'negatives_per_slot',
        'candidate_min_rank',
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    for name in (
        'learning_rate',
        'promotion_pair_weight',
        'slot_positive_protection_weight',
        'slot_negative_rejection_weight',
        'protected_regularization_weight',
        'dataset_weight_min',
        'dataset_weight_max',
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    if args.l2_regularization < 0.0:
        raise ValueError('--l2-regularization must be non-negative')
    if args.slot_max_rank < args.slot_min_rank:
        raise ValueError('--slot-max-rank must be >= min')
    if args.dataset_weight_max < args.dataset_weight_min:
        raise ValueError('--dataset-weight-max must be >= min')
    if not 0.0 <= args.dataset_balance_exponent <= 2.0:
        raise ValueError('--dataset-balance-exponent must be in [0, 2]')


def is_positive(row: dict[str, Any]) -> bool:
    return int(row.get('label') or 0) > 0


def slot_feature_matrix(slot_ranks: np.ndarray) -> np.ndarray:
    ranks = slot_ranks.astype(np.float64)
    normalized = ranks / 100.0
    gap = (100.0 - ranks) / 4.0
    one_hot = np.zeros((len(ranks), 5), dtype=np.float64)
    for index, rank in enumerate(ranks.astype(np.int64)):
        if 96 <= rank <= 100:
            one_hot[index, rank - 96] = 1.0
    return np.concatenate([
        normalized[:, None],
        gap[:, None],
        one_hot,
    ], axis=1)


def slot_pair_feature_matrix(
    candidate_scaled: np.ndarray,
    slot_scaled: np.ndarray,
    *,
    slot_ranks: np.ndarray,
    mode: str,
) -> np.ndarray:
    diff = candidate_scaled - slot_scaled
    slot_features = slot_feature_matrix(slot_ranks)
    if mode == 'diff_slot':
        return np.concatenate([diff, slot_features], axis=1)
    if mode == 'diff_abs_slot':
        return np.concatenate([diff, np.abs(diff), slot_features], axis=1)
    raise ValueError(f'unknown pair feature mode: {mode}')


def train_rows_by_query(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] != 'train':
            continue
        if row.get('candidate_present') is False:
            continue
        grouped[row_key(row)].append(row)
    return grouped


def dataset_pair_weights(
    counts: Counter[str],
    *,
    exponent: float,
    weight_min: float,
    weight_max: float,
) -> dict[str, float]:
    if not counts:
        return {}
    mean_count = sum(counts.values()) / len(counts)
    return {
        dataset: min(
            weight_max,
            max(weight_min, (mean_count / max(count, 1)) ** exponent),
        )
        for dataset, count in counts.items()
    }


def add_pair(
    raw_pairs: list[tuple[int, int, int, float, str, str]],
    *,
    better: int,
    worse: int,
    slot_rank: int,
    weight: float,
    dataset: str,
    pair_type: str,
) -> None:
    raw_pairs.append((better, worse, slot_rank, weight, dataset, pair_type))


def build_slot_pairs(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    grouped = train_rows_by_query(rows)
    train_rows = [row for query_rows in grouped.values() for row in query_rows]
    if not train_rows:
        raise ValueError('no train rows')

    doc_matrix = np.asarray(
        [feature_vector(row, features=features) for row in train_rows],
        dtype=np.float64,
    )
    scaler = StandardScaler()
    scaled_docs = scaler.fit_transform(doc_matrix)
    row_to_index = {id(row): index for index, row in enumerate(train_rows)}

    raw_pairs: list[tuple[int, int, int, float, str, str]] = []
    query_count_with_slot = 0
    for key, query_rows in grouped.items():
        dataset = key.split('\0', 1)[0]
        positives = [row for row in query_rows if is_positive(row)]
        negatives = [row for row in query_rows if not is_positive(row)]
        slots = sorted(
            [
                row for row in query_rows
                if args.slot_min_rank <= fused_rank(row) <= args.slot_max_rank
            ],
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )
        if not slots:
            continue
        query_count_with_slot += 1
        under_positives = sorted(
            [
                row for row in positives
                if 100 < fused_rank(row) <= args.positive_max_rank
            ],
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )[:args.max_under_positives_per_query]
        under_negatives = sorted(
            [
                row for row in negatives
                if 100 < fused_rank(row) <= args.positive_max_rank
            ],
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )[:args.negatives_per_slot * max(len(slots), 1)]
        protected_positives = sorted(
            [row for row in positives if fused_rank(row) <= 100],
            key=lambda row: (-fused_rank(row), str(row['doc_id'])),
        )
        for slot in slots:
            slot_index = row_to_index[id(slot)]
            slot_rank = fused_rank(slot)
            slot_is_positive = is_positive(slot)
            for positive in under_positives:
                positive_index = row_to_index[id(positive)]
                if slot_is_positive:
                    add_pair(
                        raw_pairs,
                        better=slot_index,
                        worse=positive_index,
                        slot_rank=slot_rank,
                        weight=args.slot_positive_protection_weight,
                        dataset=dataset,
                        pair_type='slot_positive_protection',
                    )
                else:
                    add_pair(
                        raw_pairs,
                        better=positive_index,
                        worse=slot_index,
                        slot_rank=slot_rank,
                        weight=args.promotion_pair_weight,
                        dataset=dataset,
                        pair_type='promotion_slot',
                    )
            for negative in under_negatives[:args.negatives_per_slot]:
                add_pair(
                    raw_pairs,
                    better=slot_index,
                    worse=row_to_index[id(negative)],
                    slot_rank=slot_rank,
                    weight=args.slot_negative_rejection_weight,
                    dataset=dataset,
                    pair_type='slot_over_under_negative',
                )
            for protected in protected_positives[:args.negatives_per_slot]:
                if id(protected) == id(slot):
                    continue
                add_pair(
                    raw_pairs,
                    better=row_to_index[id(protected)],
                    worse=slot_index,
                    slot_rank=slot_rank,
                    weight=args.protected_regularization_weight,
                    dataset=dataset,
                    pair_type='protected_over_slot',
                )

    if not raw_pairs:
        raise ValueError('no slot pairs generated')

    if len(raw_pairs) * 2 > args.max_pair_rows:
        rng = np.random.default_rng(args.random_seed)
        keep = max(args.max_pair_rows // 2, 1)
        indices = rng.choice(len(raw_pairs), size=keep, replace=False)
        raw_pairs = [raw_pairs[int(index)] for index in indices]

    dataset_counts = Counter(dataset for *_prefix, dataset, _t in raw_pairs)
    weights = dataset_pair_weights(
        dataset_counts,
        exponent=args.dataset_balance_exponent,
        weight_min=args.dataset_weight_min,
        weight_max=args.dataset_weight_max,
    )
    pair_rows: list[np.ndarray] = []
    pair_labels: list[int] = []
    pair_weights: list[float] = []
    pair_types: Counter[str] = Counter()
    for better, worse, slot_rank, weight, dataset, pair_type in raw_pairs:
        pair_types[pair_type] += 1
        pair_weight = weight * weights[dataset]
        better_scaled = scaled_docs[better:better + 1]
        worse_scaled = scaled_docs[worse:worse + 1]
        ranks = np.asarray([slot_rank], dtype=np.float64)
        pair_rows.append(slot_pair_feature_matrix(
            better_scaled,
            worse_scaled,
            slot_ranks=ranks,
            mode=args.pair_feature_mode,
        )[0])
        pair_labels.append(1)
        pair_weights.append(pair_weight)
        pair_rows.append(slot_pair_feature_matrix(
            worse_scaled,
            better_scaled,
            slot_ranks=ranks,
            mode=args.pair_feature_mode,
        )[0])
        pair_labels.append(0)
        pair_weights.append(pair_weight)

    stats = {
        'dataset_pair_counts': dict(sorted(dataset_counts.items())),
        'dataset_pair_weights': dict(sorted(weights.items())),
        'feature_count': len(features),
        'pair_count': len(raw_pairs),
        'pair_feature_mode': args.pair_feature_mode,
        'pair_rows': len(pair_rows),
        'pair_type_counts': dict(sorted(pair_types.items())),
        'query_count_with_slot': query_count_with_slot,
        'slot_max_rank': args.slot_max_rank,
        'slot_min_rank': args.slot_min_rank,
        'train_query_count': len(grouped),
        'train_rows': len(train_rows),
    }
    return (
        np.asarray(pair_rows, dtype=np.float64),
        np.asarray(pair_labels, dtype=np.int64),
        np.asarray(pair_weights, dtype=np.float64),
        {
            'scaler_mean': scaler.mean_,
            'scaler_scale': scaler.scale_,
            'stats': stats,
        },
    )


def train_m647_ranker(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M647SlotRanker, dict[str, Any]]:
    pair_rows, pair_labels, pair_weights, metadata = build_slot_pairs(
        rows,
        args=args,
        features=features,
    )
    if len(set(pair_labels.tolist())) < 2:
        raise ValueError('slot pairs must include both labels')
    classifier = HistGradientBoostingClassifier(
        early_stopping=False,
        l2_regularization=args.l2_regularization,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_seed,
    )
    classifier.fit(pair_rows, pair_labels, sample_weight=pair_weights)
    stats = dict(metadata['stats'])
    stats.update({
        'label_negative_rows': int((pair_labels == 0).sum()),
        'label_positive_rows': int((pair_labels == 1).sum()),
        'max_iter': args.max_iter,
        'model_n_iter': int(getattr(classifier, 'n_iter_', args.max_iter)),
        'sample_weight_sum': float(pair_weights.sum()),
    })
    return M647SlotRanker(
        classifier=classifier,
        features=features,
        pair_feature_mode=args.pair_feature_mode,
        scaler_mean=np.asarray(metadata['scaler_mean'], dtype=np.float64),
        scaler_scale=np.asarray(metadata['scaler_scale'], dtype=np.float64),
    ), stats


def score_candidate_slot_pairs(
    candidates: list[dict[str, Any]],
    slots: list[dict[str, Any]],
    *,
    features: tuple[str, ...],
    model: M647SlotRanker,
) -> np.ndarray:
    if not candidates or not slots:
        return np.zeros((len(candidates), len(slots)), dtype=np.float64)
    candidate_matrix = np.asarray(
        [feature_vector(row, features=features) for row in candidates],
        dtype=np.float64,
    )
    slot_matrix = np.asarray(
        [feature_vector(row, features=features) for row in slots],
        dtype=np.float64,
    )
    candidate_scaled = model.scale_matrix(candidate_matrix)
    slot_scaled = model.scale_matrix(slot_matrix)
    candidate_count = len(candidates)
    slot_count = len(slots)
    better = np.repeat(candidate_scaled, slot_count, axis=0)
    worse = np.tile(slot_scaled, (candidate_count, 1))
    slot_ranks = np.asarray(
        [fused_rank(row) for row in slots] * candidate_count,
        dtype=np.float64,
    )
    scores = model.decision_function(
        better,
        worse,
        slot_ranks=slot_ranks,
    )
    return scores.reshape(candidate_count, slot_count)


def choose_assignments(
    candidates: list[dict[str, Any]],
    slots: list[dict[str, Any]],
    scores: np.ndarray,
    *,
    threshold: float,
    max_swaps: int,
) -> dict[str, dict[str, Any]]:
    scored_pairs = []
    for candidate_index, candidate in enumerate(candidates):
        for slot_index, slot in enumerate(slots):
            score = float(scores[candidate_index, slot_index])
            if score >= threshold:
                scored_pairs.append((score, candidate_index, slot_index))
    scored_pairs.sort(reverse=True)

    used_candidates: set[int] = set()
    used_slots: set[int] = set()
    assignments: dict[str, dict[str, Any]] = {}
    for score, candidate_index, slot_index in scored_pairs:
        if len(assignments) >= max_swaps:
            break
        if candidate_index in used_candidates or slot_index in used_slots:
            continue
        used_candidates.add(candidate_index)
        used_slots.add(slot_index)
        slot = slots[slot_index]
        candidate = candidates[candidate_index]
        assignments[str(slot['doc_id'])] = {
            'candidate': candidate,
            'score': score,
            'slot': slot,
        }
    return assignments


def ranked_rows_with_assignment(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    candidate_max_rank: int,
    features: tuple[str, ...],
    max_swaps: int,
    model: M647SlotRanker | None,
    threshold: float,
) -> list[dict[str, Any]]:
    baseline = sorted(rows, key=lambda row: (fused_rank(row), str(row['doc_id'])))
    if model is None:
        return baseline
    slots = [
        row for row in baseline
        if args.slot_min_rank <= fused_rank(row) <= args.slot_max_rank
    ]
    candidates = [
        row for row in baseline
        if args.candidate_min_rank <= fused_rank(row) <= candidate_max_rank
    ]
    if not slots or not candidates:
        return baseline
    scores = score_candidate_slot_pairs(
        candidates,
        slots,
        features=features,
        model=model,
    )
    assignments = choose_assignments(
        candidates,
        slots,
        scores,
        threshold=threshold,
        max_swaps=max_swaps,
    )
    if not assignments:
        return baseline

    slot_to_candidate = {
        slot_doc: entry['candidate']
        for slot_doc, entry in assignments.items()
    }
    candidate_to_slot = {
        str(entry['candidate']['doc_id']): entry['slot']
        for entry in assignments.values()
    }
    ranked = []
    for row in baseline:
        doc_id = str(row['doc_id'])
        if doc_id in slot_to_candidate:
            ranked.append(slot_to_candidate[doc_id])
        elif doc_id in candidate_to_slot:
            ranked.append(candidate_to_slot[doc_id])
        else:
            ranked.append(row)
    return ranked


def evaluate_rows_assignment(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    candidate_max_rank: int,
    features: tuple[str, ...],
    max_swaps: int,
    model: M647SlotRanker | None,
    split: str,
    threshold: float,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split:
            grouped[row_key(row)].append(row)

    per_query = []
    promotions = {
        'baseline_positive_top100': 0,
        'candidate_positive_top100': 0,
        'top100_positive_displaced': 0,
        'under_ranked_positive_promoted': 0,
        'under_ranked_positive_total': 0,
    }
    dataset_promotions: dict[str, dict[str, int]] = defaultdict(lambda: {
        'baseline_positive_top100': 0,
        'candidate_positive_top100': 0,
        'top100_positive_displaced': 0,
        'under_ranked_positive_promoted': 0,
        'under_ranked_positive_total': 0,
    })
    for key, query_rows in grouped.items():
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 1.0)
            for row in query_rows
            if is_positive(row)
        }
        candidate_rows = [
            row for row in query_rows
            if row.get('candidate_present') is not False
        ]
        candidate_doc_ids = {str(row['doc_id']) for row in candidate_rows}
        baseline_ranked = ranked_rows_with_assignment(
            candidate_rows,
            args=args,
            candidate_max_rank=0,
            features=features,
            max_swaps=0,
            model=None,
            threshold=0.0,
        )
        ranked = ranked_rows_with_assignment(
            candidate_rows,
            args=args,
            candidate_max_rank=candidate_max_rank,
            features=features,
            max_swaps=max_swaps,
            model=model,
            threshold=threshold,
        )
        ranked_ids = [str(row['doc_id']) for row in ranked]
        baseline_top100 = {str(row['doc_id']) for row in baseline_ranked[:100]}
        candidate_top100 = set(ranked_ids[:100])
        metrics = metrics_for_query(ranked_ids, qrels, candidate_doc_ids)
        dataset, query_id = key.split('\0', 1)
        dataset_counts = dataset_promotions[dataset]
        for row in query_rows:
            doc_id = str(row['doc_id'])
            if not is_positive(row):
                continue
            was_top100 = doc_id in baseline_top100
            is_top100 = doc_id in candidate_top100
            if was_top100:
                promotions['baseline_positive_top100'] += 1
                dataset_counts['baseline_positive_top100'] += 1
                if not is_top100:
                    promotions['top100_positive_displaced'] += 1
                    dataset_counts['top100_positive_displaced'] += 1
            if is_top100:
                promotions['candidate_positive_top100'] += 1
                dataset_counts['candidate_positive_top100'] += 1
            if not was_top100:
                promotions['under_ranked_positive_total'] += 1
                dataset_counts['under_ranked_positive_total'] += 1
                if is_top100:
                    promotions['under_ranked_positive_promoted'] += 1
                    dataset_counts['under_ranked_positive_promoted'] += 1
        per_query.append({
            'dataset': dataset,
            'metrics': metrics,
            'query_id': query_id,
        })

    metric_keys = (
        'candidate_upper_bound',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in metric_keys
    }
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
        'dataset_promotion_counts': dict(sorted(dataset_promotions.items())),
        'macro': macro,
        'promotion_counts': promotions,
        'query_count': len(per_query),
    }


def build_eval_cache(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
    model: M647SlotRanker,
    split: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split:
            grouped[row_key(row)].append(row)

    max_candidate_rank = max(args.candidate_max_rank_grid)
    cache = []
    for key, query_rows in grouped.items():
        candidate_rows = [
            row for row in query_rows
            if row.get('candidate_present') is not False
        ]
        baseline = sorted(
            candidate_rows,
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )
        slots = [
            row for row in baseline
            if args.slot_min_rank <= fused_rank(row) <= args.slot_max_rank
        ]
        candidates = [
            row for row in baseline
            if (
                args.candidate_min_rank
                <= fused_rank(row)
                <= max_candidate_rank
            )
        ]
        if slots and candidates:
            scores = score_candidate_slot_pairs(
                candidates,
                slots,
                features=features,
                model=model,
            )
        else:
            scores = np.zeros((len(candidates), len(slots)), dtype=np.float64)
        dataset, query_id = key.split('\0', 1)
        cache.append({
            'baseline': baseline,
            'candidate_doc_ids': {str(row['doc_id']) for row in candidate_rows},
            'candidates': candidates,
            'dataset': dataset,
            'qrels': {
                str(row['doc_id']): float(row.get('rel_score') or 1.0)
                for row in query_rows
                if is_positive(row)
            },
            'query_id': query_id,
            'query_rows': query_rows,
            'scores': scores,
            'slots': slots,
        })
    return cache


def ranked_rows_from_cache(
    entry: dict[str, Any],
    *,
    candidate_max_rank: int,
    max_swaps: int,
    threshold: float,
) -> list[dict[str, Any]]:
    baseline = entry['baseline']
    slots = entry['slots']
    candidates = entry['candidates']
    scores = entry['scores']
    if not slots or not candidates:
        return baseline
    keep_indices = [
        index for index, row in enumerate(candidates)
        if fused_rank(row) <= candidate_max_rank
    ]
    if not keep_indices:
        return baseline
    filtered_candidates = [candidates[index] for index in keep_indices]
    filtered_scores = scores[keep_indices, :]
    assignments = choose_assignments(
        filtered_candidates,
        slots,
        filtered_scores,
        threshold=threshold,
        max_swaps=max_swaps,
    )
    if not assignments:
        return baseline
    slot_to_candidate = {
        slot_doc: item['candidate']
        for slot_doc, item in assignments.items()
    }
    candidate_to_slot = {
        str(item['candidate']['doc_id']): item['slot']
        for item in assignments.values()
    }
    ranked = []
    for row in baseline:
        doc_id = str(row['doc_id'])
        if doc_id in slot_to_candidate:
            ranked.append(slot_to_candidate[doc_id])
        elif doc_id in candidate_to_slot:
            ranked.append(candidate_to_slot[doc_id])
        else:
            ranked.append(row)
    return ranked


def evaluate_cache_assignment(
    cache: list[dict[str, Any]],
    *,
    candidate_max_rank: int,
    max_swaps: int,
    threshold: float,
) -> dict[str, Any]:
    per_query = []
    promotions = {
        'baseline_positive_top100': 0,
        'candidate_positive_top100': 0,
        'top100_positive_displaced': 0,
        'under_ranked_positive_promoted': 0,
        'under_ranked_positive_total': 0,
    }
    dataset_promotions: dict[str, dict[str, int]] = defaultdict(lambda: {
        'baseline_positive_top100': 0,
        'candidate_positive_top100': 0,
        'top100_positive_displaced': 0,
        'under_ranked_positive_promoted': 0,
        'under_ranked_positive_total': 0,
    })
    for entry in cache:
        baseline = entry['baseline']
        ranked = ranked_rows_from_cache(
            entry,
            candidate_max_rank=candidate_max_rank,
            max_swaps=max_swaps,
            threshold=threshold,
        )
        ranked_ids = [str(row['doc_id']) for row in ranked]
        baseline_top100 = {str(row['doc_id']) for row in baseline[:100]}
        candidate_top100 = set(ranked_ids[:100])
        metrics = metrics_for_query(
            ranked_ids,
            entry['qrels'],
            entry['candidate_doc_ids'],
        )
        dataset = entry['dataset']
        dataset_counts = dataset_promotions[dataset]
        for row in entry['query_rows']:
            doc_id = str(row['doc_id'])
            if not is_positive(row):
                continue
            was_top100 = doc_id in baseline_top100
            is_top100 = doc_id in candidate_top100
            if was_top100:
                promotions['baseline_positive_top100'] += 1
                dataset_counts['baseline_positive_top100'] += 1
                if not is_top100:
                    promotions['top100_positive_displaced'] += 1
                    dataset_counts['top100_positive_displaced'] += 1
            if is_top100:
                promotions['candidate_positive_top100'] += 1
                dataset_counts['candidate_positive_top100'] += 1
            if not was_top100:
                promotions['under_ranked_positive_total'] += 1
                dataset_counts['under_ranked_positive_total'] += 1
                if is_top100:
                    promotions['under_ranked_positive_promoted'] += 1
                    dataset_counts['under_ranked_positive_promoted'] += 1
        per_query.append({
            'dataset': dataset,
            'metrics': metrics,
            'query_id': entry['query_id'],
        })

    metric_keys = (
        'candidate_upper_bound',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in metric_keys
    }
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
        'dataset_promotion_counts': dict(sorted(dataset_promotions.items())),
        'macro': macro,
        'promotion_counts': promotions,
        'query_count': len(per_query),
    }


def evaluate_grid_assignment(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    baseline: dict[str, Any],
    features: tuple[str, ...],
    model: M647SlotRanker,
) -> list[dict[str, Any]]:
    cache = build_eval_cache(
        rows,
        args=args,
        features=features,
        model=model,
        split='eval',
    )
    results = []
    for candidate_max_rank in args.candidate_max_rank_grid:
        for max_swaps in args.max_swaps_per_query_grid:
            for threshold in args.assignment_threshold_grid:
                candidate = evaluate_cache_assignment(
                    cache,
                    candidate_max_rank=candidate_max_rank,
                    max_swaps=max_swaps,
                    threshold=threshold,
                )
                deltas = {
                    key: metric_delta(candidate, baseline, key)
                    for key in (
                        'ndcg_at_10',
                        'map_at_100',
                        'recall_at_100',
                        'mrr_at_20',
                    )
                }
                recall_deltas = dataset_recall_deltas(
                    baseline=baseline,
                    candidate=candidate,
                )
                results.append({
                    'assignment_threshold': threshold,
                    'candidate': candidate,
                    'candidate_max_rank': candidate_max_rank,
                    'dataset_recall_deltas': recall_deltas,
                    'deltas': deltas,
                    'dominance': positive_gain_dominance(recall_deltas),
                    'gate_status': gate_status(
                        baseline=baseline,
                        candidate=candidate,
                        ndcg_tolerance=args.ndcg_regression_tolerance,
                        mrr_tolerance=args.mrr_regression_tolerance,
                    ),
                    # Kept for M642-compatible audit schema.
                    'model_blend_alpha': threshold,
                    'preserve_top_k': args.slot_min_rank - 1,
                    'rerank_max_rank': candidate_max_rank,
                    'max_swaps_per_query': max_swaps,
                })
    return results


def result_sort_key(result: dict[str, Any]) -> tuple[float, float, float, float]:
    passed = 1.0 if result['gate_status'] == 'offline_gate_passed' else 0.0
    deltas = result['deltas']
    return (
        passed,
        float(deltas['recall_at_100']),
        float(deltas['map_at_100']),
        float(deltas['ndcg_at_10']),
    )


def classify_m647(audit: dict[str, Any]) -> str:
    if audit['promotion_ready']:
        return 'promotion_ready'
    if audit['beats_m629_reference']:
        if audit['dominance_passed']:
            return 'capacity_breakthrough_dominance_passed'
        return 'capacity_breakthrough_dominance_limited'
    return 'not_promoted'


def json_safe_grid_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe = []
    for result in results:
        safe.append({
            'assignment_threshold': result['assignment_threshold'],
            'candidate': result['candidate'],
            'candidate_max_rank': result['candidate_max_rank'],
            'dataset_recall_deltas': result['dataset_recall_deltas'],
            'deltas': result['deltas'],
            'dominance': result['dominance'],
            'gate_status': result['gate_status'],
            'max_swaps_per_query': result['max_swaps_per_query'],
            'model_blend_alpha': result['model_blend_alpha'],
            'preserve_top_k': result['preserve_top_k'],
            'rerank_max_rank': result['rerank_max_rank'],
        })
    return safe


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    model: M647SlotRanker,
    training_stats: dict[str, Any],
) -> None:
    payload = {
        'assignment_threshold': best['assignment_threshold'],
        'candidate_max_rank': best['candidate_max_rank'],
        'feature_set': args.feature_set,
        'features': list(model.features),
        'max_swaps_per_query': best['max_swaps_per_query'],
        'model_type': 'm647_slot_assignment_pair_tree',
        'pair_feature_mode': model.pair_feature_mode,
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
        'sklearn_params': model.classifier.get_params(),
        'slot_max_rank': args.slot_max_rank,
        'slot_min_rank': args.slot_min_rank,
        'training_stats': training_stats,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    best = payload['best_result']
    candidate = best['candidate']['macro']
    audit = payload['dominance_audit']
    counts = best['candidate']['promotion_counts']
    deltas = best['deltas']
    lines = [
        '# M647 / P1.3 Slot Assignment Ranker',
        '',
        f"Status: `{payload['promotion_status']}`",
        '',
        '## Goal',
        '',
        (
            'M647 predicts candidate-to-slot swaps and performs deterministic '
            'assignment over a fixed top100 boundary slot range.'
        ),
        '',
        '## Pair Surface',
        '',
        '| Pair type | Count |',
        '| --- | ---: |',
    ]
    for key, value in payload['training_stats']['pair_type_counts'].items():
        lines.append(f'| `{key}` | {value} |')
    lines.extend([
        '',
        '## Assignment Surface',
        '',
        f"- slot range: `{payload['slot_min_rank']}-{payload['slot_max_rank']}`",
        f"- candidate max rank: `{best['candidate_max_rank']}`",
        f"- threshold: `{best['assignment_threshold']}`",
        f"- max swaps per query: `{best['max_swaps_per_query']}`",
        '',
        '## Best Replay',
        '',
        f"- Gate: `{best['gate_status']}`",
        f"- dominance passed: `{audit['dominance_passed']}`",
        f"- promotion ready: `{audit['promotion_ready']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| `P1.3-a010 proxy` | {baseline['ndcg_at_10']:.6f} | "
            f"{baseline['map_at_100']:.6f} | "
            f"{baseline['recall_at_100']:.6f} | "
            f"{baseline['mrr_at_20']:.6f} | "
            f"{baseline['candidate_upper_bound']:.6f} |"
        ),
        (
            f"| `P1.3-a010+M647` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} |"
        ),
        '',
        '## Deltas And Audit',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| dNDCG@10 | {deltas['ndcg_at_10']:+.6f} |",
        f"| dMAP@100 | {deltas['map_at_100']:+.6f} |",
        f"| dRecall@100 | {deltas['recall_at_100']:+.6f} |",
        f"| dMRR@20 | {deltas['mrr_at_20']:+.6f} |",
        f"| net top100 positives | {audit['net_top100_positives']} |",
        f"| positive gain efficiency | {audit['positive_gain_efficiency']:.3f} |",
        (
            f"| max positive dataset share | "
            f"{audit['positive_share']['max_positive_share']:.3f} |"
        ),
        '',
        '## Promotion Counts',
        '',
        '| Counter | Value |',
        '| --- | ---: |',
    ])
    for key, value in sorted(counts.items()):
        lines.append(f'| `{key}` | {value} |')
    lines.extend([
        '',
        '## Dataset Recall Deltas',
        '',
        '| Dataset | dRecall@100 |',
        '| --- | ---: |',
    ])
    for dataset, delta in sorted(best['dataset_recall_deltas'].items()):
        lines.append(f'| `{dataset}` | {delta:+.6f} |')
    regressions = ', '.join(sorted(audit['major_regressions'])) or 'none'
    lines.extend([
        '',
        '## Interpretation',
        '',
        f'- Major regressions: `{regressions}`',
    ])
    if payload['promotion_status'] == 'promotion_ready':
        lines.append('- M647 passes the current offline promotion gates.')
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_passed':
        lines.append('- M647 beats M629 and passes dominance but misses Recall.')
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_limited':
        lines.append(
            '- M647 keeps a capacity breakthrough but fails dominance or '
            'promotion readiness.'
        )
    else:
        lines.append('- M647 is not strong enough in this form.')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm647_slot_assignment_replay.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm647_slot_assignment_replay.md'
    )
    model_json = (
        args.model_json
        or args.output_root / 'm647_slot_assignment_model.json'
    )
    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    model, training_stats = train_m647_ranker(
        rows,
        args=args,
        features=features,
    )
    baseline = evaluate_rows_assignment(
        rows,
        args=args,
        candidate_max_rank=0,
        features=features,
        max_swaps=0,
        model=None,
        split='eval',
        threshold=0.0,
    )
    grid_results = evaluate_grid_assignment(
        rows,
        args=args,
        baseline=baseline,
        features=features,
        model=model,
    )
    best = max(grid_results, key=result_sort_key)
    audit = analyze_run('m647', output_json, {'best_result': best}, args)
    promotion_status = classify_m647(audit)
    payload = {
        'baseline': baseline,
        'best_result': best,
        'created_at_unix': time.time(),
        'dominance_audit': audit,
        'elapsed_seconds': time.monotonic() - started,
        'feature_set': args.feature_set,
        'features': list(features),
        'grid_results': json_safe_grid_results(grid_results),
        'input_jsonl': str(args.input_jsonl),
        'model_json': str(model_json),
        'pair_feature_mode': args.pair_feature_mode,
        'promotion_status': promotion_status,
        'schema': 'm647_slot_assignment_ranker_v1',
        'slot_max_rank': args.slot_max_rank,
        'slot_min_rank': args.slot_min_rank,
        'training_stats': training_stats,
    }
    write_model_json(
        model_json,
        args=args,
        best=best,
        model=model,
        training_stats=training_stats,
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    best = payload['best_result']
    print(json.dumps({
        'best_status': best['gate_status'],
        'deltas': best['deltas'],
        'model_json': payload['model_json'],
        'promotion_status': payload['promotion_status'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
