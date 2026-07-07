#!/usr/bin/env python3
"""Train M650 constrained candidate-slot swap scorer.

M650 is the direct follow-up to M649.  It trains a global model over
candidate-slot replacement pairs and replays the model as constrained swaps at
the top100 boundary.  It is gated against the existing M646 promote run, not
only against the P1.3 baseline.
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m649_counterfactual_displacement import pair_feature_vector
from train_m628_top100_promotion_ranker import dataset_recall_deltas
from train_m628_top100_promotion_ranker import gate_status
from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import metrics_for_query
from train_m628_top100_promotion_ranker import metric_delta
from train_m628_top100_promotion_ranker import parse_float_grid
from train_m628_top100_promotion_ranker import parse_int_grid
from train_m629_native_boundary_ranker import DEFAULT_INPUT
from train_m629_native_boundary_ranker import features_for_set
from train_m629_native_boundary_ranker import fused_rank
from train_m629_native_boundary_ranker import load_rows
from train_m629_native_boundary_ranker import row_key
from train_m641_nonlinear_native_boundary_ranker import ranked_rows_cached
from train_m646_query_local_swap_ranker import attach_eval_swap_scores
from train_m646_query_local_swap_ranker import score_query_rows as score_m646_rows
from train_m646_query_local_swap_ranker import train_m646_ranker


DEFAULT_OUTPUT_ROOT = Path('runs/m650_candidate_slot_swap_scorer_v1')
DEFAULT_M646_REFERENCE = Path(
    'runs/m646_p1p3_query_local_swap_ranker_slot96_promote_v1/'
    'm646_query_local_swap_replay.json',
)


@dataclass
class M650SwapModel:
    classifier: LogisticRegression
    features: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def score_pairs(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        scaled = (matrix - self.scaler_mean) / scale
        return np.asarray(self.classifier.decision_function(scaled),
                          dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M650 candidate-slot swap scorer.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--m646-reference-json', type=Path,
                        default=DEFAULT_M646_REFERENCE)
    parser.add_argument('--score-m646-feature', action='store_true')
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    parser.add_argument('--random-seed', type=int, default=6501)
    parser.add_argument('--slot-min-rank', type=int, default=96)
    parser.add_argument('--slot-max-rank', type=int, default=100)
    parser.add_argument('--candidate-min-rank', type=int, default=101)
    parser.add_argument('--train-candidate-max-rank', type=int, default=350)
    parser.add_argument('--eval-candidate-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('250,350,500'))
    parser.add_argument('--max-swaps-per-query-grid', type=parse_int_grid,
                        default=parse_int_grid('1,2,3,5'))
    parser.add_argument('--assignment-threshold-grid', type=parse_float_grid,
                        default=parse_float_grid('-1.0,-0.5,0.0,0.5,1.0,1.5'))
    parser.add_argument('--max-pair-rows', type=int, default=240_000)
    parser.add_argument('--max-neutral-pairs-per-query', type=int, default=128)
    parser.add_argument('--safe-positive-weight', type=float, default=8.0)
    parser.add_argument('--destructive-weight', type=float, default=8.0)
    parser.add_argument('--neutral-negative-weight', type=float, default=1.0)
    parser.add_argument('--regularization-c', type=float, default=0.5)
    parser.add_argument('--max-iter', type=int, default=1000)
    parser.add_argument('--dataset-balance-exponent', type=float, default=0.25)
    parser.add_argument('--dataset-weight-min', type=float, default=0.5)
    parser.add_argument('--dataset-weight-max', type=float, default=2.0)
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--dataset-regression-threshold', type=float,
                        default=0.001)
    parser.add_argument('--max-positive-dataset-share', type=float,
                        default=0.75)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if not args.score_m646_feature and not args.m646_reference_json.exists():
        raise FileNotFoundError(args.m646_reference_json)
    for name in (
        'slot_min_rank',
        'slot_max_rank',
        'candidate_min_rank',
        'train_candidate_max_rank',
        'max_pair_rows',
        'max_neutral_pairs_per_query',
        'max_iter',
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    for name in (
        'safe_positive_weight',
        'destructive_weight',
        'neutral_negative_weight',
        'regularization_c',
        'dataset_weight_min',
        'dataset_weight_max',
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    if args.slot_max_rank < args.slot_min_rank:
        raise ValueError('--slot-max-rank must be >= min')
    if args.train_candidate_max_rank < args.candidate_min_rank:
        raise ValueError('--train-candidate-max-rank must be >= min')
    if args.dataset_weight_max < args.dataset_weight_min:
        raise ValueError('--dataset-weight-max must be >= min')


def is_positive(row: dict[str, Any]) -> bool:
    return int(row.get('label') or 0) > 0


def m646_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        dataset_balance_exponent=0.25,
        dataset_regression_threshold=0.001,
        dataset_weight_max=2.0,
        dataset_weight_min=0.5,
        feature_set=args.feature_set,
        input_jsonl=args.input_jsonl,
        l2_regularization=0.05,
        learning_rate=0.04,
        m629_reference_map_delta=0.000078,
        m629_reference_recall_delta=0.001923,
        max_iter=120,
        max_leaf_nodes=31,
        max_pair_rows=240_000,
        max_pairs_per_query=512,
        max_positive_dataset_share=0.75,
        max_under_positives_per_query=16,
        min_samples_leaf=20,
        model_blend_alpha_grid=[0.12],
        model_json=None,
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        output_json=None,
        output_md=None,
        output_root=args.output_root,
        pair_feature_mode='diff_abs',
        positive_max_rank=1000,
        preserve_top_k_grid=[95],
        promotion_pair_weight=8.0,
        promotion_recall_threshold=0.005,
        protected_positives_per_positive=16,
        protection_pair_weight=4.0,
        random_seed=6461,
        rerank_max_rank_grid=[250],
        score_aggregation='mean',
        score_batch_size=256,
        score_opponent_max_rank=100,
        score_opponent_min_rank=96,
        score_top_k=16,
        swap_negative_max_rank=100,
        swap_negative_min_rank=96,
        swap_negatives_per_positive=32,
        top_positive_negative_pairs_per_query=64,
        top_positive_negative_weight=1.0,
    )


def group_rows(
    rows: list[dict[str, Any]],
    split: str,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split and row.get('candidate_present') is not False:
            grouped[row_key(row)].append(row)
    return grouped


def dataset_pair_weights(
    counts: Counter[str],
    *,
    args: argparse.Namespace,
) -> dict[str, float]:
    if not counts:
        return {}
    mean_count = sum(counts.values()) / len(counts)
    return {
        dataset: min(
            args.dataset_weight_max,
            max(
                args.dataset_weight_min,
                (mean_count / max(count, 1)) ** args.dataset_balance_exponent,
            ),
        )
        for dataset, count in counts.items()
    }


def score_all_rows_with_m646(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> dict[str, Any]:
    local_args = m646_args(args)
    model, stats = train_m646_ranker(rows, args=local_args, features=features)
    max_needed_rank = max(
        args.train_candidate_max_rank,
        max(args.eval_candidate_max_rank_grid),
        args.slot_max_rank,
    )
    for split in ('train', 'eval'):
        for query_rows in group_rows(rows, split).values():
            selected_rows = [
                row for row in query_rows
                if (
                    args.slot_min_rank <= fused_rank(row) <= args.slot_max_rank
                    or args.candidate_min_rank <= fused_rank(row) <= max_needed_rank
                )
            ]
            if not selected_rows:
                continue
            score_m646_rows(
                selected_rows,
                args=local_args,
                features=features,
                model=model,
            )
    return stats


def load_m646_reference(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return payload['best_result']['candidate']


def add_pair(
    pairs: list[tuple[np.ndarray, int, float, str, str]],
    *,
    args: argparse.Namespace,
    candidate: dict[str, Any],
    dataset: str,
    features: tuple[str, ...],
    label: int,
    pair_type: str,
    slot: dict[str, Any],
    weight: float,
) -> None:
    vector = pair_feature_vector(candidate, slot, features=features)
    pairs.append((vector, label, weight, dataset, pair_type))


def build_replacement_pairs(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    grouped = group_rows(rows, 'train')
    raw_pairs: list[tuple[np.ndarray, int, float, str, str]] = []
    rng = np.random.default_rng(args.random_seed)
    query_count_with_slots = 0
    for key, query_rows in grouped.items():
        dataset = key.split('\0', 1)[0]
        baseline = sorted(
            query_rows,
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
                <= args.train_candidate_max_rank
            )
        ]
        if not slots or not candidates:
            continue
        query_count_with_slots += 1
        neutral_pairs = []
        for candidate in candidates:
            for slot in slots:
                candidate_positive = is_positive(candidate)
                slot_positive = is_positive(slot)
                if candidate_positive and not slot_positive:
                    add_pair(
                        raw_pairs,
                        args=args,
                        candidate=candidate,
                        dataset=dataset,
                        features=features,
                        label=1,
                        pair_type='safe_positive_replacement',
                        slot=slot,
                        weight=args.safe_positive_weight,
                    )
                elif not candidate_positive and slot_positive:
                    add_pair(
                        raw_pairs,
                        args=args,
                        candidate=candidate,
                        dataset=dataset,
                        features=features,
                        label=0,
                        pair_type='destructive_positive_displacement',
                        slot=slot,
                        weight=args.destructive_weight,
                    )
                elif not candidate_positive and not slot_positive:
                    neutral_pairs.append((candidate, slot))
        if len(neutral_pairs) > args.max_neutral_pairs_per_query:
            indices = rng.choice(
                len(neutral_pairs),
                size=args.max_neutral_pairs_per_query,
                replace=False,
            )
            neutral_pairs = [neutral_pairs[int(index)] for index in indices]
        for candidate, slot in neutral_pairs:
            add_pair(
                raw_pairs,
                args=args,
                candidate=candidate,
                dataset=dataset,
                features=features,
                label=0,
                pair_type='neutral_nonpositive_replacement',
                slot=slot,
                weight=args.neutral_negative_weight,
            )
    if not raw_pairs:
        raise ValueError('no M650 replacement pairs generated')
    if len(raw_pairs) > args.max_pair_rows:
        indices = rng.choice(len(raw_pairs), size=args.max_pair_rows,
                             replace=False)
        raw_pairs = [raw_pairs[int(index)] for index in indices]
    dataset_counts = Counter(dataset for *_prefix, dataset, _t in raw_pairs)
    dataset_weights = dataset_pair_weights(dataset_counts, args=args)
    pair_types = Counter(pair_type for *_prefix, pair_type in raw_pairs)
    vectors = []
    labels = []
    weights = []
    for vector, label, weight, dataset, _pair_type in raw_pairs:
        vectors.append(vector)
        labels.append(label)
        weights.append(weight * dataset_weights[dataset])
    stats = {
        'dataset_pair_counts': dict(sorted(dataset_counts.items())),
        'dataset_pair_weights': dict(sorted(dataset_weights.items())),
        'label_negative_rows': int(sum(1 for label in labels if label == 0)),
        'label_positive_rows': int(sum(1 for label in labels if label == 1)),
        'pair_count': len(raw_pairs),
        'pair_feature_count': int(len(vectors[0])),
        'pair_type_counts': dict(sorted(pair_types.items())),
        'query_count_with_slots': query_count_with_slots,
        'train_query_count': len(grouped),
    }
    return (
        np.asarray(vectors, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
        stats,
    )


def train_m650_model(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M650SwapModel, dict[str, Any]]:
    matrix, labels, weights, stats = build_replacement_pairs(
        rows,
        args=args,
        features=features,
    )
    if len(set(labels.tolist())) < 2:
        raise ValueError('M650 pairs must include positive and negative labels')
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    classifier = LogisticRegression(
        C=args.regularization_c,
        class_weight='balanced',
        max_iter=args.max_iter,
        random_state=args.random_seed,
        solver='lbfgs',
    )
    classifier.fit(scaled, labels, sample_weight=weights)
    stats.update({
        'sample_weight_sum': float(weights.sum()),
        'train_accuracy': float(classifier.score(scaled, labels)),
    })
    return M650SwapModel(
        classifier=classifier,
        features=features,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), stats


def score_candidate_slot_pairs(
    candidates: list[dict[str, Any]],
    slots: list[dict[str, Any]],
    *,
    features: tuple[str, ...],
    model: M650SwapModel,
) -> np.ndarray:
    if not candidates or not slots:
        return np.zeros((len(candidates), len(slots)), dtype=np.float64)
    vectors = [
        pair_feature_vector(candidate, slot, features=features)
        for candidate in candidates
        for slot in slots
    ]
    scores = model.score_pairs(np.asarray(vectors, dtype=np.float64))
    return scores.reshape(len(candidates), len(slots))


def choose_assignments(
    candidates: list[dict[str, Any]],
    slots: list[dict[str, Any]],
    scores: np.ndarray,
    *,
    max_swaps: int,
    threshold: float,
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
    assignments = {}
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


def build_eval_cache(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
    model: M650SwapModel,
) -> list[dict[str, Any]]:
    grouped = group_rows(rows, 'eval')
    max_candidate_rank = max(args.eval_candidate_max_rank_grid)
    cache = []
    for key, query_rows in grouped.items():
        baseline = sorted(
            query_rows,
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
            'candidate_doc_ids': {str(row['doc_id']) for row in query_rows},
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
    filtered_candidates = [candidates[index] for index in keep_indices]
    filtered_scores = scores[keep_indices, :]
    assignments = choose_assignments(
        filtered_candidates,
        slots,
        filtered_scores,
        max_swaps=max_swaps,
        threshold=threshold,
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


def evaluate_rankings(
    cache: list[dict[str, Any]],
    *,
    rankings: dict[str, list[dict[str, Any]]] | None = None,
    candidate_max_rank: int = 0,
    max_swaps: int = 0,
    threshold: float = 0.0,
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
        key = f"{entry['dataset']}\0{entry['query_id']}"
        if rankings is not None:
            ranked = rankings[key]
        else:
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
        dataset_counts = dataset_promotions[entry['dataset']]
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
            'dataset': entry['dataset'],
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
        'macro': {
            key: mean_metric([row['metrics'] for row in per_query], key)
            for key in metric_keys
        },
        'promotion_counts': promotions,
        'query_count': len(per_query),
    }


def build_m646_rankings(
    cache: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    rankings = {}
    for entry in cache:
        key = f"{entry['dataset']}\0{entry['query_id']}"
        rankings[key] = ranked_rows_cached(
            entry['baseline'],
            model_blend_alpha=0.12,
            preserve_top_k=95,
            rerank_max_rank=250,
        )
    return rankings


def result_deltas(
    candidate: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, float]:
    return {
        key: metric_delta(candidate, reference, key)
        for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20')
    }


def recall_dominance(
    deltas: dict[str, float],
    *,
    regression_threshold: float,
) -> dict[str, Any]:
    positives = {key: value for key, value in deltas.items() if value > 0.0}
    total_positive = sum(positives.values())
    if total_positive > 0.0:
        max_dataset, max_delta = max(positives.items(), key=lambda item: item[1])
        max_share = max_delta / total_positive
    else:
        max_dataset = None
        max_delta = 0.0
        max_share = 0.0
    return {
        'major_regressions': {
            key: value
            for key, value in deltas.items()
            if value < -regression_threshold
        },
        'positive_share': {
            'max_positive_dataset': max_dataset,
            'max_positive_delta': max_delta,
            'max_positive_share': max_share,
            'positive_dataset_count': len(positives),
            'positive_delta_sum': total_positive,
        },
    }


def m650_gate(
    *,
    args: argparse.Namespace,
    candidate: dict[str, Any],
    m646_reference: dict[str, Any],
    recall_deltas_vs_m646: dict[str, float],
) -> str:
    deltas = result_deltas(candidate, m646_reference)
    dominance = recall_dominance(
        recall_deltas_vs_m646,
        regression_threshold=args.dataset_regression_threshold,
    )
    if deltas['recall_at_100'] <= 0.0:
        return 'below_m646_recall'
    if deltas['map_at_100'] < -1.0e-12:
        return 'below_m646_map'
    if deltas['ndcg_at_10'] < -args.ndcg_regression_tolerance:
        return 'm646_ndcg_regressed'
    if deltas['mrr_at_20'] < -args.mrr_regression_tolerance:
        return 'm646_mrr_regressed'
    if dominance['major_regressions']:
        return 'dataset_regression'
    if dominance['positive_share']['max_positive_share'] > (
        args.max_positive_dataset_share
    ):
        return 'positive_share_too_concentrated'
    return 'm646_floor_passed'


def evaluate_grid(
    cache: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    baseline: dict[str, Any],
    m646_reference: dict[str, Any],
) -> list[dict[str, Any]]:
    results = []
    for candidate_max_rank in args.eval_candidate_max_rank_grid:
        for max_swaps in args.max_swaps_per_query_grid:
            for threshold in args.assignment_threshold_grid:
                candidate = evaluate_rankings(
                    cache,
                    candidate_max_rank=candidate_max_rank,
                    max_swaps=max_swaps,
                    threshold=threshold,
                )
                recall_deltas = dataset_recall_deltas(
                    baseline=baseline,
                    candidate=candidate,
                )
                recall_deltas_vs_m646 = dataset_recall_deltas(
                    baseline=m646_reference,
                    candidate=candidate,
                )
                results.append({
                    'candidate': candidate,
                    'candidate_max_rank': candidate_max_rank,
                    'dataset_recall_deltas': recall_deltas,
                    'dataset_recall_deltas_vs_m646': recall_deltas_vs_m646,
                    'deltas': result_deltas(candidate, baseline),
                    'deltas_vs_m646': result_deltas(candidate, m646_reference),
                    'gate_status': gate_status(
                        baseline=baseline,
                        candidate=candidate,
                        ndcg_tolerance=args.ndcg_regression_tolerance,
                        mrr_tolerance=args.mrr_regression_tolerance,
                    ),
                    'max_swaps_per_query': max_swaps,
                    'm646_gate_status': m650_gate(
                        args=args,
                        candidate=candidate,
                        m646_reference=m646_reference,
                        recall_deltas_vs_m646=recall_deltas_vs_m646,
                    ),
                    'positive_gain_vs_m646': recall_dominance(
                        recall_deltas_vs_m646,
                        regression_threshold=args.dataset_regression_threshold,
                    ),
                    'threshold': threshold,
                })
    return results


def result_sort_key(result: dict[str, Any]) -> tuple[float, float, float, float]:
    floor_passed = (
        1.0 if result['m646_gate_status'] == 'm646_floor_passed' else 0.0
    )
    baseline_passed = (
        1.0 if result['gate_status'] == 'offline_gate_passed' else 0.0
    )
    return (
        floor_passed,
        baseline_passed,
        float(result['deltas_vs_m646']['recall_at_100']),
        float(result['deltas_vs_m646']['map_at_100']),
    )


def json_safe_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe = []
    for result in results:
        safe.append({
            'candidate': result['candidate'],
            'candidate_max_rank': result['candidate_max_rank'],
            'dataset_recall_deltas': result['dataset_recall_deltas'],
            'dataset_recall_deltas_vs_m646': (
                result['dataset_recall_deltas_vs_m646']
            ),
            'deltas': result['deltas'],
            'deltas_vs_m646': result['deltas_vs_m646'],
            'gate_status': result['gate_status'],
            'max_swaps_per_query': result['max_swaps_per_query'],
            'm646_gate_status': result['m646_gate_status'],
            'positive_gain_vs_m646': result['positive_gain_vs_m646'],
            'threshold': result['threshold'],
        })
    return safe


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    m646_stats: dict[str, Any],
    model: M650SwapModel,
    training_stats: dict[str, Any],
) -> None:
    payload = {
        'candidate_max_rank': best['candidate_max_rank'],
        'feature_set': args.feature_set,
        'features': list(model.features),
        'max_swaps_per_query': best['max_swaps_per_query'],
        'm646_training_stats': m646_stats,
        'model_type': 'm650_candidate_slot_logistic_swap',
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
        'sklearn_params': model.classifier.get_params(),
        'threshold': best['threshold'],
        'training_stats': training_stats,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    m646 = payload['m646_reference']['macro']
    best = payload['best_result']
    candidate = best['candidate']['macro']
    counts = best['candidate']['promotion_counts']
    lines = [
        '# M650 / Candidate-Slot Swap Scorer Report',
        '',
        f"Status: `{payload['m650_status']}`",
        '',
        '## Goal',
        '',
        (
            'M650 trains a global candidate-slot replacement classifier and '
            'replays constrained swaps at the top100 boundary.  It is gated '
            'against M646 promote, not just the P1.3 baseline.'
        ),
        '',
        '## Training Surface',
        '',
        f"- pair count: `{payload['training_stats']['pair_count']}`",
        f"- positive pairs: `{payload['training_stats']['label_positive_rows']}`",
        f"- negative pairs: `{payload['training_stats']['label_negative_rows']}`",
        f"- pair types: `{payload['training_stats']['pair_type_counts']}`",
        '',
        '## Best Replay',
        '',
        f"- threshold: `{best['threshold']}`",
        f"- candidate max rank: `{best['candidate_max_rank']}`",
        f"- max swaps/query: `{best['max_swaps_per_query']}`",
        f"- baseline gate: `{best['gate_status']}`",
        f"- M646 floor gate: `{best['m646_gate_status']}`",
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
            f"| `M646 promote` | {m646['ndcg_at_10']:.6f} | "
            f"{m646['map_at_100']:.6f} | "
            f"{m646['recall_at_100']:.6f} | "
            f"{m646['mrr_at_20']:.6f} | "
            f"{m646['candidate_upper_bound']:.6f} |"
        ),
        (
            f"| `M650` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} |"
        ),
        '',
        '## Deltas',
        '',
        '| Metric | vs P1.3 | vs M646 |',
        '| --- | ---: | ---: |',
    ]
    for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20'):
        lines.append(
            f"| `{key}` | {best['deltas'][key]:+.6f} | "
            f"{best['deltas_vs_m646'][key]:+.6f} |"
        )
    lines.extend([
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
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Next Step',
        '',
        payload['next_step'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def classify_m650(best: dict[str, Any]) -> str:
    if best['m646_gate_status'] == 'm646_floor_passed':
        return 'promotion_candidate'
    if best['deltas_vs_m646']['recall_at_100'] > 0.0:
        return 'recall_positive_but_not_safe'
    return 'not_promoted'


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.output_root / 'm650_replay.json'
    output_md = args.output_md or args.output_root / 'm650_replay.md'
    model_json = args.model_json or args.output_root / 'm650_model.json'
    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    if args.score_m646_feature:
        m646_stats = score_all_rows_with_m646(
            rows,
            args=args,
            features=features,
        )
        m646_reference_source = 'rescored'
    else:
        m646_stats = {'enabled': False}
        m646_reference_source = str(args.m646_reference_json)
    model, training_stats = train_m650_model(
        rows,
        args=args,
        features=features,
    )
    cache = build_eval_cache(rows, args=args, features=features, model=model)
    baseline = evaluate_rankings(
        cache,
        rankings={
            f"{entry['dataset']}\0{entry['query_id']}": entry['baseline']
            for entry in cache
        },
    )
    if args.score_m646_feature:
        m646_reference = evaluate_rankings(
            cache,
            rankings=build_m646_rankings(cache),
        )
    else:
        m646_reference = load_m646_reference(args.m646_reference_json)
    grid_results = evaluate_grid(
        cache,
        args=args,
        baseline=baseline,
        m646_reference=m646_reference,
    )
    best = max(grid_results, key=result_sort_key)
    status = classify_m650(best)
    if status == 'promotion_candidate':
        interpretation = (
            'M650 converts M649 pair separability into a replay improvement '
            'over M646.  This should be validated on a broader/native matrix.'
        )
        next_step = (
            'Promote M650 to broader validation and compare against M646, '
            'BM25, dense, and P1 fixed-alpha surfaces.'
        )
    else:
        interpretation = (
            'M650 does not safely beat M646.  Pair separability exists, but '
            'the current train-time labels or assignment replay are not enough '
            'to improve the top100 metrics.'
        )
        next_step = (
            'Stop this exact candidate-slot replay family unless richer labels '
            'are introduced; otherwise return to retrieval-constrained '
            'generated-posting objectives.'
        )
    payload = {
        'baseline': baseline,
        'best_result': best,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_set': args.feature_set,
        'grid_results': json_safe_results(grid_results),
        'input_jsonl': str(args.input_jsonl),
        'interpretation': interpretation,
        'm646_reference': m646_reference,
        'm646_reference_source': m646_reference_source,
        'm646_training_stats': m646_stats,
        'm650_status': status,
        'model_json': str(model_json),
        'next_step': next_step,
        'schema': 'm650_candidate_slot_swap_scorer_v1',
        'training_stats': training_stats,
    }
    write_model_json(
        model_json,
        args=args,
        best=best,
        m646_stats=m646_stats,
        model=model,
        training_stats=training_stats,
    )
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
        'best': {
            'candidate_max_rank': best['candidate_max_rank'],
            'deltas': best['deltas'],
            'deltas_vs_m646': best['deltas_vs_m646'],
            'm646_gate_status': best['m646_gate_status'],
            'max_swaps_per_query': best['max_swaps_per_query'],
            'threshold': best['threshold'],
        },
        'elapsed_seconds': payload['elapsed_seconds'],
        'm650_status': payload['m650_status'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
