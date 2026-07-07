#!/usr/bin/env python3
"""Train M646 query-local boundary-swap ranker.

M646 keeps the M629 native-boundary row contract, but stops training an
independent row label.  It learns pairwise boundary-swap decisions and converts
them into query-local row scores by comparing each candidate against that
query's top100 boundary occupants.

This is the direct follow-up to M645:

- M641 found nonlinear capacity but displaced too many protected positives.
- M644 found query-local replacement supervision but was too linear.
- M645 showed nonlinear row-regression targets do not combine both.

M646 therefore trains a nonlinear pair classifier over candidate-vs-boundary
differences and replays it through the same native evaluator.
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
from train_m628_top100_promotion_ranker import parse_float_grid
from train_m628_top100_promotion_ranker import parse_int_grid
from train_m629_native_boundary_ranker import DEFAULT_INPUT
from train_m629_native_boundary_ranker import feature_vector
from train_m629_native_boundary_ranker import features_for_set
from train_m629_native_boundary_ranker import fused_rank
from train_m629_native_boundary_ranker import load_rows
from train_m629_native_boundary_ranker import result_sort_key
from train_m629_native_boundary_ranker import row_key
from train_m641_nonlinear_native_boundary_ranker import evaluate_grid_cached
from train_m641_nonlinear_native_boundary_ranker import evaluate_rows_cached
from train_m641_nonlinear_native_boundary_ranker import json_safe_grid_results


DEFAULT_OUTPUT_ROOT = Path('runs/m646_p1p3_query_local_swap_ranker_v1')


@dataclass
class M646SwapRanker:
    classifier: HistGradientBoostingClassifier
    features: tuple[str, ...]
    pair_feature_mode: str
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def scale_matrix(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        return (matrix - self.scaler_mean) / scale

    def pair_decision_function(
        self,
        better_scaled: np.ndarray,
        worse_scaled: np.ndarray,
    ) -> np.ndarray:
        pair_matrix = pair_feature_matrix(
            better_scaled,
            worse_scaled,
            mode=self.pair_feature_mode,
        )
        return np.asarray(
            self.classifier.decision_function(pair_matrix),
            dtype=np.float64,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M646 query-local boundary-swap ranker.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    parser.add_argument('--pair-feature-mode',
                        choices=('diff', 'diff_abs', 'diff_abs_concat'),
                        default='diff_abs')
    parser.add_argument('--random-seed', type=int, default=6461)
    parser.add_argument('--max-pair-rows', type=int, default=240_000)
    parser.add_argument('--max-iter', type=int, default=120)
    parser.add_argument('--learning-rate', type=float, default=0.04)
    parser.add_argument('--max-leaf-nodes', type=int, default=31)
    parser.add_argument('--l2-regularization', type=float, default=0.05)
    parser.add_argument('--min-samples-leaf', type=int, default=20)
    parser.add_argument('--positive-max-rank', type=int, default=1000)
    parser.add_argument('--max-under-positives-per-query', type=int, default=16)
    parser.add_argument('--swap-negative-min-rank', type=int, default=80)
    parser.add_argument('--swap-negative-max-rank', type=int, default=140)
    parser.add_argument('--swap-negatives-per-positive', type=int, default=32)
    parser.add_argument('--protected-positives-per-positive', type=int,
                        default=16)
    parser.add_argument('--top-positive-negative-pairs-per-query', type=int,
                        default=64)
    parser.add_argument('--max-pairs-per-query', type=int, default=512)
    parser.add_argument('--promotion-pair-weight', type=float, default=5.0)
    parser.add_argument('--protection-pair-weight', type=float, default=5.0)
    parser.add_argument('--top-positive-negative-weight', type=float,
                        default=1.5)
    parser.add_argument('--dataset-balance-exponent', type=float, default=0.25)
    parser.add_argument('--dataset-weight-min', type=float, default=0.5)
    parser.add_argument('--dataset-weight-max', type=float, default=2.0)
    parser.add_argument('--score-opponent-min-rank', type=int, default=80)
    parser.add_argument('--score-opponent-max-rank', type=int, default=140)
    parser.add_argument('--score-batch-size', type=int, default=256)
    parser.add_argument('--score-aggregation',
                        choices=('mean', 'topk_mean'),
                        default='topk_mean')
    parser.add_argument('--score-top-k', type=int, default=16)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.05,0.08,0.10,0.12,0.15'))
    parser.add_argument('--preserve-top-k-grid', type=parse_int_grid,
                        default=parse_int_grid('95,98,99'))
    parser.add_argument('--rerank-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('250,300,350'))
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
        'max_under_positives_per_query',
        'swap_negative_min_rank',
        'swap_negative_max_rank',
        'swap_negatives_per_positive',
        'protected_positives_per_positive',
        'top_positive_negative_pairs_per_query',
        'max_pairs_per_query',
        'score_opponent_min_rank',
        'score_opponent_max_rank',
        'score_batch_size',
        'score_top_k',
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    for name in (
        'learning_rate',
        'promotion_pair_weight',
        'protection_pair_weight',
        'top_positive_negative_weight',
        'dataset_weight_min',
        'dataset_weight_max',
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    if args.l2_regularization < 0.0:
        raise ValueError('--l2-regularization must be non-negative')
    if args.swap_negative_max_rank < args.swap_negative_min_rank:
        raise ValueError('--swap-negative-max-rank must be >= min')
    if args.score_opponent_max_rank < args.score_opponent_min_rank:
        raise ValueError('--score-opponent-max-rank must be >= min')
    if not 0.0 <= args.dataset_balance_exponent <= 2.0:
        raise ValueError('--dataset-balance-exponent must be in [0, 2]')
    if args.dataset_weight_max < args.dataset_weight_min:
        raise ValueError('--dataset-weight-max must be >= min')


def is_positive(row: dict[str, Any]) -> bool:
    return int(row.get('label') or 0) > 0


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


def pair_feature_matrix(
    better_scaled: np.ndarray,
    worse_scaled: np.ndarray,
    *,
    mode: str,
) -> np.ndarray:
    diff = better_scaled - worse_scaled
    if mode == 'diff':
        return diff
    abs_diff = np.abs(diff)
    if mode == 'diff_abs':
        return np.concatenate([diff, abs_diff], axis=1)
    if mode == 'diff_abs_concat':
        return np.concatenate([diff, abs_diff, better_scaled, worse_scaled],
                              axis=1)
    raise ValueError(f'unknown pair feature mode: {mode}')


def dataset_pair_weights(
    dataset_counts: Counter[str],
    *,
    exponent: float,
    weight_min: float,
    weight_max: float,
) -> dict[str, float]:
    if not dataset_counts:
        return {}
    mean_count = sum(dataset_counts.values()) / len(dataset_counts)
    return {
        dataset: min(
            weight_max,
            max(weight_min, (mean_count / max(count, 1)) ** exponent),
        )
        for dataset, count in dataset_counts.items()
    }


def add_raw_pair(
    raw_pairs: list[tuple[int, int, float, str, str]],
    *,
    better: int,
    worse: int,
    weight: float,
    dataset: str,
    pair_type: str,
) -> None:
    raw_pairs.append((better, worse, weight, dataset, pair_type))


def build_swap_pairs(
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

    raw_pairs: list[tuple[int, int, float, str, str]] = []
    query_count_with_swap = 0
    for key, query_rows in grouped.items():
        dataset = key.split('\0', 1)[0]
        positives = [row for row in query_rows if is_positive(row)]
        negatives = [row for row in query_rows if not is_positive(row)]
        under_positives = sorted(
            [
                row for row in positives
                if 100 < fused_rank(row) <= args.positive_max_rank
            ],
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )[:args.max_under_positives_per_query]
        protected_positives = sorted(
            [row for row in positives if fused_rank(row) <= 100],
            key=lambda row: (-fused_rank(row), str(row['doc_id'])),
        )
        swap_negatives = sorted(
            [
                row for row in negatives
                if (
                    args.swap_negative_min_rank
                    <= fused_rank(row)
                    <= args.swap_negative_max_rank
                )
            ],
            key=lambda row: (abs(fused_rank(row) - 100), str(row['doc_id'])),
        )
        if not swap_negatives:
            swap_negatives = sorted(
                [row for row in negatives if fused_rank(row) <= 100],
                key=lambda row: (-fused_rank(row), str(row['doc_id'])),
            )

        query_pair_count = 0
        if under_positives and swap_negatives:
            query_count_with_swap += 1
        for positive in under_positives:
            if query_pair_count >= args.max_pairs_per_query:
                break
            positive_index = row_to_index[id(positive)]
            for negative in swap_negatives[:args.swap_negatives_per_positive]:
                if query_pair_count >= args.max_pairs_per_query:
                    break
                add_raw_pair(
                    raw_pairs,
                    better=positive_index,
                    worse=row_to_index[id(negative)],
                    weight=args.promotion_pair_weight,
                    dataset=dataset,
                    pair_type='promotion_swap',
                )
                query_pair_count += 1
            for protected in protected_positives[
                :args.protected_positives_per_positive
            ]:
                if query_pair_count >= args.max_pairs_per_query:
                    break
                add_raw_pair(
                    raw_pairs,
                    better=row_to_index[id(protected)],
                    worse=positive_index,
                    weight=args.protection_pair_weight,
                    dataset=dataset,
                    pair_type='protected_over_under',
                )
                query_pair_count += 1

        top_pairs = 0
        for protected in protected_positives:
            if top_pairs >= args.top_positive_negative_pairs_per_query:
                break
            protected_index = row_to_index[id(protected)]
            for negative in swap_negatives:
                if top_pairs >= args.top_positive_negative_pairs_per_query:
                    break
                add_raw_pair(
                    raw_pairs,
                    better=protected_index,
                    worse=row_to_index[id(negative)],
                    weight=args.top_positive_negative_weight,
                    dataset=dataset,
                    pair_type='protected_over_boundary',
                )
                query_pair_count += 1
                top_pairs += 1

    if not raw_pairs:
        raise ValueError('no swap pairs generated')

    if len(raw_pairs) * 2 > args.max_pair_rows:
        rng = np.random.default_rng(args.random_seed)
        keep = max(args.max_pair_rows // 2, 1)
        indices = rng.choice(len(raw_pairs), size=keep, replace=False)
        raw_pairs = [raw_pairs[int(index)] for index in indices]

    dataset_counts = Counter(dataset for _b, _w, _wt, dataset, _t in raw_pairs)
    dataset_weights = dataset_pair_weights(
        dataset_counts,
        exponent=args.dataset_balance_exponent,
        weight_min=args.dataset_weight_min,
        weight_max=args.dataset_weight_max,
    )
    pair_rows: list[np.ndarray] = []
    pair_labels: list[int] = []
    pair_weights: list[float] = []
    pair_type_counts: Counter[str] = Counter()
    for better, worse, weight, dataset, pair_type in raw_pairs:
        pair_type_counts[pair_type] += 1
        pair_weight = weight * dataset_weights[dataset]
        better_scaled = scaled_docs[better:better + 1]
        worse_scaled = scaled_docs[worse:worse + 1]
        pair_rows.append(pair_feature_matrix(
            better_scaled,
            worse_scaled,
            mode=args.pair_feature_mode,
        )[0])
        pair_labels.append(1)
        pair_weights.append(pair_weight)
        pair_rows.append(pair_feature_matrix(
            worse_scaled,
            better_scaled,
            mode=args.pair_feature_mode,
        )[0])
        pair_labels.append(0)
        pair_weights.append(pair_weight)

    stats = {
        'dataset_pair_counts': dict(sorted(dataset_counts.items())),
        'dataset_pair_weights': dict(sorted(dataset_weights.items())),
        'feature_count': len(features),
        'pair_count': len(raw_pairs),
        'pair_feature_mode': args.pair_feature_mode,
        'pair_rows': len(pair_rows),
        'pair_type_counts': dict(sorted(pair_type_counts.items())),
        'query_count_with_swap': query_count_with_swap,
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


def train_m646_ranker(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M646SwapRanker, dict[str, Any]]:
    pair_rows, pair_labels, pair_weights, metadata = build_swap_pairs(
        rows,
        args=args,
        features=features,
    )
    if len(set(pair_labels.tolist())) < 2:
        raise ValueError('swap pairs must include both labels')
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
    return M646SwapRanker(
        classifier=classifier,
        features=features,
        pair_feature_mode=args.pair_feature_mode,
        scaler_mean=np.asarray(metadata['scaler_mean'], dtype=np.float64),
        scaler_scale=np.asarray(metadata['scaler_scale'], dtype=np.float64),
    ), stats


def aggregate_scores(scores: np.ndarray, *, args: argparse.Namespace) -> np.ndarray:
    if scores.size == 0:
        return np.asarray([], dtype=np.float64)
    if args.score_aggregation == 'mean':
        return scores.mean(axis=1)
    if args.score_aggregation == 'topk_mean':
        top_k = min(args.score_top_k, scores.shape[1])
        if top_k <= 0:
            return scores.mean(axis=1)
        partitioned = np.partition(scores, scores.shape[1] - top_k, axis=1)
        return partitioned[:, -top_k:].mean(axis=1)
    raise ValueError(f'unknown score aggregation: {args.score_aggregation}')


def score_query_rows(
    query_rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
    model: M646SwapRanker,
) -> int:
    candidate_rows = [
        row for row in query_rows
        if row.get('candidate_present') is not False
    ]
    if not candidate_rows:
        return 0
    opponents = [
        row for row in candidate_rows
        if (
            args.score_opponent_min_rank
            <= fused_rank(row)
            <= args.score_opponent_max_rank
        )
    ]
    if not opponents:
        baseline = sorted(
            candidate_rows,
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )
        opponents = baseline[:min(100, len(baseline))]
    if not opponents:
        return 0

    candidate_matrix = np.asarray(
        [feature_vector(row, features=features) for row in candidate_rows],
        dtype=np.float64,
    )
    opponent_matrix = np.asarray(
        [feature_vector(row, features=features) for row in opponents],
        dtype=np.float64,
    )
    candidate_scaled = model.scale_matrix(candidate_matrix)
    opponent_scaled = model.scale_matrix(opponent_matrix)
    opponent_count = len(opponents)
    for start in range(0, len(candidate_rows), args.score_batch_size):
        end = min(start + args.score_batch_size, len(candidate_rows))
        batch = candidate_scaled[start:end]
        better = np.repeat(batch, opponent_count, axis=0)
        worse = np.tile(opponent_scaled, (len(batch), 1))
        raw_scores = model.pair_decision_function(better, worse)
        raw_scores = raw_scores.reshape(len(batch), opponent_count)
        aggregate = aggregate_scores(raw_scores, args=args)
        for row, score in zip(candidate_rows[start:end], aggregate, strict=True):
            row['_m641_model_score'] = float(score)
    return len(candidate_rows)


def attach_eval_swap_scores(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
    model: M646SwapRanker,
) -> int:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] != 'eval':
            continue
        grouped[row_key(row)].append(row)
    scored = 0
    for query_rows in grouped.values():
        scored += score_query_rows(
            query_rows,
            args=args,
            features=features,
            model=model,
        )
    return scored


def classify_m646(audit: dict[str, Any]) -> str:
    if audit['promotion_ready']:
        return 'promotion_ready'
    if audit['beats_m629_reference']:
        if audit['dominance_passed']:
            return 'capacity_breakthrough_dominance_passed'
        return 'capacity_breakthrough_dominance_limited'
    return 'not_promoted'


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    model: M646SwapRanker,
    training_stats: dict[str, Any],
) -> None:
    payload = {
        'feature_set': args.feature_set,
        'features': list(model.features),
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm646_query_local_boundary_swap_pair_tree',
        'pair_feature_mode': model.pair_feature_mode,
        'preserve_top_k': best['preserve_top_k'],
        'rerank_max_rank': best['rerank_max_rank'],
        'score_aggregation': args.score_aggregation,
        'score_opponent_max_rank': args.score_opponent_max_rank,
        'score_opponent_min_rank': args.score_opponent_min_rank,
        'score_top_k': args.score_top_k,
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
        'sklearn_params': model.classifier.get_params(),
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
        '# M646 / P1.3 Query-Local Boundary-Swap Ranker',
        '',
        f"Status: `{payload['promotion_status']}`",
        '',
        '## Goal',
        '',
        (
            'M646 trains a nonlinear pair classifier over query-local '
            'boundary swaps, then scores each eval row by comparing it against '
            "that query's top100 boundary occupants."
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
        '## Scoring Surface',
        '',
        f"- pair feature mode: `{payload['pair_feature_mode']}`",
        f"- score aggregation: `{payload['score_aggregation']}`",
        (
            f"- opponent window: "
            f"{payload['score_opponent_min_rank']}-"
            f"{payload['score_opponent_max_rank']}"
        ),
        '',
        '## Best Replay',
        '',
        f"- Gate: `{best['gate_status']}`",
        f"- alpha: `{best['model_blend_alpha']}`",
        f"- preserve top-k: `{best['preserve_top_k']}`",
        f"- window: `{best['rerank_max_rank']}`",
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
            f"| `P1.3-a010+M646` | {candidate['ndcg_at_10']:.6f} | "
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
        lines.append(
            '- M646 passes offline promotion and dominance gates; next step is '
            'native DB/plugin replay.'
        )
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_passed':
        lines.append(
            '- M646 beats M629 and passes dominance but misses the Recall gate.'
        )
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_limited':
        lines.append(
            '- M646 keeps a capacity breakthrough but still fails dominance or '
            'per-dataset regression checks.'
        )
    else:
        lines.append(
            '- M646 does not beat the M629 reference; this swap policy is not '
            'enough in its current form.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm646_query_local_swap_replay.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm646_query_local_swap_replay.md'
    )
    model_json = (
        args.model_json
        or args.output_root / 'm646_query_local_swap_model.json'
    )

    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    model, training_stats = train_m646_ranker(
        rows,
        args=args,
        features=features,
    )
    scored_eval_rows = attach_eval_swap_scores(
        rows,
        args=args,
        features=features,
        model=model,
    )
    training_stats['scored_eval_rows'] = scored_eval_rows
    baseline = evaluate_rows_cached(
        rows,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    grid_results = evaluate_grid_cached(
        rows,
        args=args,
        baseline=baseline,
    )
    best = max(grid_results, key=result_sort_key)
    audit = analyze_run('m646', output_json, {'best_result': best}, args)
    promotion_status = classify_m646(audit)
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
        'schema': 'm646_query_local_swap_ranker_v1',
        'score_aggregation': args.score_aggregation,
        'score_opponent_max_rank': args.score_opponent_max_rank,
        'score_opponent_min_rank': args.score_opponent_min_rank,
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
