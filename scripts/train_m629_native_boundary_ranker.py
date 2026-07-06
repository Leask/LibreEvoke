#!/usr/bin/env python3
"""Train M629 P1.3 native-boundary second-stage scorers.

M629 keeps the P1.3-a010 first-stage encoder/posting generator frozen.  This
script trains only a global second-stage scorer over native-boundary rows from
``build_m629_native_boundary_dataset.py``.  Dataset/query/doc identifiers are
kept for grouping and reporting only; they are not model features.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m628_top100_promotion_ranker import dcg
from train_m628_top100_promotion_ranker import dataset_recall_deltas
from train_m628_top100_promotion_ranker import gate_status
from train_m628_top100_promotion_ranker import iter_jsonl
from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import metric_delta
from train_m628_top100_promotion_ranker import metrics_for_query
from train_m628_top100_promotion_ranker import numeric
from train_m628_top100_promotion_ranker import parse_float_grid
from train_m628_top100_promotion_ranker import parse_int_grid
from train_m628_top100_promotion_ranker import positive_gain_dominance
from train_m628_top100_promotion_ranker import rank_value
from train_m628_top100_promotion_ranker import reciprocal_rank
from train_m628_top100_promotion_ranker import zscores


DEFAULT_INPUT = Path(
    'runs/m629_p1p3_native_boundary_dataset_v1/'
    'm629_p1p3_native_boundary_dataset.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m629_p1p3_native_boundary_ranker_v1')

BASE_FEATURES = (
    'fused_score',
    'fused_zscore',
    'p1_score',
    'p1_zscore',
    'bm25_score',
    'bm25_zscore',
    'p1_rr',
    'bm25_rr',
    'fused_rr',
    'source_count',
    'p1_minus_bm25_zscore',
    'fused_minus_p1_zscore',
    'fused_minus_bm25_zscore',
    'p1_minus_bm25_score',
    'bm25_minus_p1_score',
    'p1_score_qz',
    'bm25_score_qz',
    'fused_score_qz',
    'p1_score_pct',
    'bm25_score_pct',
    'fused_score_pct',
    'p1_rank_pct',
    'bm25_rank_pct',
    'fused_rank_pct',
    'rank_window_le_100',
    'rank_window_le_200',
    'rank_window_le_500',
    'rank_window_le_1000',
    'lexical_coverage',
    'lexical_jaccard',
    'lexical_overlap_count',
    'lexical_idf_overlap',
    'term_coverage',
    'query_length_tokens',
    'doc_length_tokens',
    'atom_shared_count',
    'atom_shared_doc_frac',
    'atom_shared_query_frac',
    'atom_positive_mass',
    'atom_negative_mass',
    'atom_conflict_rate',
    'atom_signed_dot',
    'atom_weighted_overlap',
    'boundary_distance_to_100',
    'boundary_distance_abs_100',
    'bm25_minus_p1_rank',
    'p1_minus_bm25_rank',
    'is_top20',
    'is_top50',
    'is_top80',
    'is_top100',
    'is_boundary_101_150',
    'is_boundary_151_200',
    'is_boundary_201_300',
    'is_rank_301_1000',
    'has_p1',
    'has_bm25',
    'has_query_text',
    'has_doc_text',
)


CROSS_FEATURES = (
    'atom_x_p1_qz',
    'atom_x_boundary_distance',
    'bm25_qz_x_lexical_idf',
    'fused_pct_x_term_coverage',
    'p1_pct_x_bm25_pct',
    'boundary_101_300_x_atom_shared',
    'rank_301_1000_x_atom_shared',
    'p1_bm25_rank_gap_x_term_coverage',
)

FEATURES = BASE_FEATURES


def features_for_set(feature_set: str) -> tuple[str, ...]:
    if feature_set == 'base':
        return BASE_FEATURES
    if feature_set == 'cross':
        return BASE_FEATURES + CROSS_FEATURES
    raise ValueError(f'unknown feature set: {feature_set}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M629 native-boundary global ranker.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--regularization-c', type=float, default=0.1)
    parser.add_argument(
        '--feature-set',
        choices=('base', 'cross'),
        default='base',
    )
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--hard-negatives', type=int, default=128)
    parser.add_argument('--max-pairs-per-query', type=int, default=1024)
    parser.add_argument('--boundary-hard-rank', type=int, default=300)
    parser.add_argument('--under-ranked-positive-weight', type=float, default=4.0)
    parser.add_argument('--tail-positive-weight', type=float, default=6.0)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.05,0.10,0.20,0.35,0.50'))
    parser.add_argument('--preserve-top-k-grid', type=parse_int_grid,
                        default=parse_int_grid('95,98,99'))
    parser.add_argument('--rerank-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('150,200,300'))
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if args.regularization_c <= 0.0:
        raise ValueError('--regularization-c must be positive')
    if args.max_iter <= 0:
        raise ValueError('--max-iter must be positive')
    if args.hard_negatives <= 0:
        raise ValueError('--hard-negatives must be positive')
    if args.max_pairs_per_query <= 0:
        raise ValueError('--max-pairs-per-query must be positive')
    if args.boundary_hard_rank <= 0:
        raise ValueError('--boundary-hard-rank must be positive')
    if args.under_ranked_positive_weight <= 0.0:
        raise ValueError('--under-ranked-positive-weight must be positive')
    if args.tail_positive_weight <= 0.0:
        raise ValueError('--tail-positive-weight must be positive')
    for alpha in args.model_blend_alpha_grid:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError('--model-blend-alpha-grid values must be in [0, 1]')
    for top_k in args.preserve_top_k_grid:
        if top_k < 0:
            raise ValueError('--preserve-top-k-grid values must be non-negative')
    for rank in args.rerank_max_rank_grid:
        if rank < 0:
            raise ValueError('--rerank-max-rank-grid values must be non-negative')


def fused_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'fused_rank') or 1_000_000_000


def row_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}\0{row['query_id']}"


def computed_feature_values(row: dict[str, Any]) -> dict[str, float]:
    p1_rank = rank_value(row, 'p1_rank')
    bm25_rank = rank_value(row, 'bm25_rank')
    fused = rank_value(row, 'fused_rank')
    atom_signed_dot = numeric(row, 'atom_signed_dot')
    atom_shared = numeric(row, 'atom_shared_count')
    boundary_distance = numeric(row, 'boundary_distance_to_100')
    term_coverage = numeric(row, 'term_coverage')
    return {
        'atom_x_boundary_distance': atom_signed_dot * boundary_distance,
        'atom_x_p1_qz': atom_signed_dot * numeric(row, 'p1_score_qz'),
        'bm25_qz_x_lexical_idf': (
            numeric(row, 'bm25_score_qz') * numeric(row, 'lexical_idf_overlap')
        ),
        'boundary_101_300_x_atom_shared': (
            numeric(row, 'is_boundary_101_150')
            + numeric(row, 'is_boundary_151_200')
            + numeric(row, 'is_boundary_201_300')
        ) * atom_shared,
        'fused_pct_x_term_coverage': (
            numeric(row, 'fused_score_pct') * term_coverage
        ),
        'p1_bm25_rank_gap_x_term_coverage': (
            numeric(row, 'p1_minus_bm25_rank') * term_coverage
        ),
        'p1_pct_x_bm25_pct': (
            numeric(row, 'p1_score_pct') * numeric(row, 'bm25_score_pct')
        ),
        'p1_rr': reciprocal_rank(p1_rank),
        'bm25_rr': reciprocal_rank(bm25_rank),
        'fused_rr': reciprocal_rank(fused),
        'has_p1': 1.0 if p1_rank is not None else 0.0,
        'has_bm25': 1.0 if bm25_rank is not None else 0.0,
        'rank_301_1000_x_atom_shared': (
            numeric(row, 'is_rank_301_1000') * atom_shared
        ),
    }


def feature_vector(
    row: dict[str, Any],
    *,
    features: tuple[str, ...] = FEATURES,
) -> list[float]:
    values = computed_feature_values(row)
    return [values.get(key, numeric(row, key)) for key in features]


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for row in iter_jsonl(path):
        if 'split' not in row:
            raise ValueError(f'{path}: missing split in row')
        rows.append(dict(row))
    return rows


@dataclass
class M629LinearRanker:
    coef: np.ndarray
    features: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        transformed = (matrix - self.scaler_mean) / scale
        return transformed @ self.coef


def positive_pair_weight(
    row: dict[str, Any],
    *,
    tail_positive_weight: float,
    under_ranked_positive_weight: float,
) -> float:
    rank = fused_rank(row)
    if rank > 300:
        return tail_positive_weight
    if rank > 100:
        return under_ranked_positive_weight
    return 1.0


def train_pairwise_ranker(
    rows: list[dict[str, Any]],
    *,
    boundary_hard_rank: int,
    features: tuple[str, ...],
    hard_negatives: int,
    max_iter: int,
    max_pairs_per_query: int,
    regularization_c: float,
    tail_positive_weight: float,
    under_ranked_positive_weight: float,
) -> tuple[M629LinearRanker, dict[str, Any]]:
    train_rows = [
        row for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    ]
    if not train_rows:
        raise ValueError('no train rows')

    doc_matrix = np.asarray(
        [feature_vector(row, features=features) for row in train_rows],
        dtype=np.float64,
    )
    scaler = StandardScaler()
    scaled_docs = scaler.fit_transform(doc_matrix)

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(train_rows):
        grouped[row_key(row)].append(index)

    pair_rows = []
    pair_labels = []
    pair_weights = []
    positive_count = 0
    under_ranked_positive_count = 0
    query_pair_count = 0
    for indices in grouped.values():
        positives = [
            index for index in indices
            if int(train_rows[index].get('label') or 0) > 0
        ]
        negatives = [
            index for index in indices
            if int(train_rows[index].get('label') or 0) <= 0
        ]
        negatives = sorted(
            negatives,
            key=lambda index: (
                fused_rank(train_rows[index]),
                str(train_rows[index]['doc_id']),
            ),
        )
        query_pairs = 0
        for positive_index in positives:
            positive_count += 1
            positive_row = train_rows[positive_index]
            positive_rank = fused_rank(positive_row)
            if positive_rank > 100:
                under_ranked_positive_count += 1
            hard_rank = max(positive_rank, boundary_hard_rank)
            hard_pool = [
                index for index in negatives
                if fused_rank(train_rows[index]) <= hard_rank
            ]
            if not hard_pool:
                hard_pool = negatives
            weight = positive_pair_weight(
                positive_row,
                tail_positive_weight=tail_positive_weight,
                under_ranked_positive_weight=under_ranked_positive_weight,
            )
            for negative_index in hard_pool[:hard_negatives]:
                if query_pairs >= max_pairs_per_query:
                    break
                diff = scaled_docs[positive_index] - scaled_docs[negative_index]
                pair_rows.append(diff)
                pair_labels.append(1)
                pair_weights.append(weight)
                pair_rows.append(-diff)
                pair_labels.append(0)
                pair_weights.append(1.0)
                query_pairs += 1
                query_pair_count += 1
            if query_pairs >= max_pairs_per_query:
                break

    if not pair_rows:
        raise ValueError('no pairwise rows generated')

    classifier = LogisticRegression(
        C=regularization_c,
        fit_intercept=False,
        max_iter=max_iter,
        solver='lbfgs',
    )
    classifier.fit(
        np.asarray(pair_rows, dtype=np.float64),
        np.asarray(pair_labels, dtype=np.int64),
        sample_weight=np.asarray(pair_weights, dtype=np.float64),
    )
    stats = {
        'feature_count': len(features),
        'pair_count': query_pair_count,
        'pair_rows': len(pair_rows),
        'positive_count': positive_count,
        'train_query_count': len(grouped),
        'train_rows': len(train_rows),
        'under_ranked_positive_count': under_ranked_positive_count,
    }
    return M629LinearRanker(
        coef=np.asarray(classifier.coef_[0], dtype=np.float64),
        features=features,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), stats


def baseline_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([-float(fused_rank(row)) for row in rows], dtype=np.float64)


def model_scores(
    rows: list[dict[str, Any]],
    *,
    model: M629LinearRanker,
    model_blend_alpha: float,
) -> np.ndarray:
    if not rows:
        return np.asarray([], dtype=np.float64)
    if model_blend_alpha <= 0.0:
        return baseline_scores(rows)
    features = getattr(model, 'features', FEATURES)
    matrix = np.asarray(
        [feature_vector(row, features=features) for row in rows],
        dtype=np.float64,
    )
    raw_model = model.decision_function(matrix)
    if model_blend_alpha >= 1.0:
        return raw_model
    return (
        model_blend_alpha * zscores(raw_model)
        + (1.0 - model_blend_alpha) * zscores(baseline_scores(rows))
    )


def ranked_rows(
    rows: list[dict[str, Any]],
    *,
    model: M629LinearRanker | None,
    model_blend_alpha: float,
    preserve_top_k: int,
    rerank_max_rank: int,
) -> list[dict[str, Any]]:
    baseline = sorted(rows, key=lambda row: (fused_rank(row), str(row['doc_id'])))
    if model is None or preserve_top_k >= len(baseline):
        return baseline
    preserved = baseline[:preserve_top_k]
    preserved_ids = {str(row['doc_id']) for row in preserved}
    if rerank_max_rank > 0:
        eligible_ids = {
            str(row['doc_id'])
            for row in baseline
            if fused_rank(row) <= rerank_max_rank
        }
    else:
        eligible_ids = {str(row['doc_id']) for row in baseline}
    rerankable = [
        row for row in rows
        if (
            str(row['doc_id']) not in preserved_ids
            and str(row['doc_id']) in eligible_ids
        )
    ]
    tail = [
        row for row in baseline
        if (
            str(row['doc_id']) not in preserved_ids
            and str(row['doc_id']) not in eligible_ids
        )
    ]
    scores = model_scores(
        rerankable,
        model=model,
        model_blend_alpha=model_blend_alpha,
    )
    reranked = [
        row for _score, row in sorted(
            zip(scores, rerankable, strict=True),
            key=lambda item: (
                -float(item[0]),
                fused_rank(item[1]),
                str(item[1]['doc_id']),
            ),
        )
    ]
    return preserved + reranked + tail


def evaluate_rows(
    rows: list[dict[str, Any]],
    *,
    model: M629LinearRanker | None,
    model_blend_alpha: float,
    preserve_top_k: int,
    rerank_max_rank: int,
    split: str,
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
            if int(row.get('label') or 0) > 0
        }
        candidate_rows = [
            row for row in query_rows
            if row.get('candidate_present') is not False
        ]
        candidate_doc_ids = {str(row['doc_id']) for row in candidate_rows}
        baseline_ranked = ranked_rows(
            candidate_rows,
            model=None,
            model_blend_alpha=0.0,
            preserve_top_k=0,
            rerank_max_rank=0,
        )
        ranked = ranked_rows(
            candidate_rows,
            model=model,
            model_blend_alpha=model_blend_alpha,
            preserve_top_k=preserve_top_k,
            rerank_max_rank=rerank_max_rank,
        )
        ranked_ids = [str(row['doc_id']) for row in ranked]
        baseline_top100 = {str(row['doc_id']) for row in baseline_ranked[:100]}
        candidate_top100 = set(ranked_ids[:100])
        metrics = metrics_for_query(ranked_ids, qrels, candidate_doc_ids)
        dataset, query_id = key.split('\0', 1)
        for row in query_rows:
            doc_id = str(row['doc_id'])
            if int(row.get('label') or 0) <= 0:
                continue
            was_top100 = doc_id in baseline_top100
            is_top100 = doc_id in candidate_top100
            if was_top100:
                promotions['baseline_positive_top100'] += 1
                dataset_promotions[dataset]['baseline_positive_top100'] += 1
                if not is_top100:
                    promotions['top100_positive_displaced'] += 1
                    dataset_promotions[dataset]['top100_positive_displaced'] += 1
            if is_top100:
                promotions['candidate_positive_top100'] += 1
                dataset_promotions[dataset]['candidate_positive_top100'] += 1
            if not was_top100:
                promotions['under_ranked_positive_total'] += 1
                dataset_promotions[dataset]['under_ranked_positive_total'] += 1
                if is_top100:
                    promotions['under_ranked_positive_promoted'] += 1
                    dataset_promotions[dataset][
                        'under_ranked_positive_promoted'
                    ] += 1
        per_query.append({
            'dataset': dataset,
            'metrics': metrics,
            'query_id': query_id,
        })

    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in (
            'candidate_upper_bound',
            'map_at_100',
            'mrr_at_20',
            'ndcg_at_10',
            'recall_at_100',
        )
    }
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    return {
        'dataset_macro': {
            dataset: {
                key: mean_metric(metrics, key)
                for key in macro
            }
            for dataset, metrics in sorted(by_dataset.items())
        },
        'dataset_promotion_counts': dict(sorted(dataset_promotions.items())),
        'macro': macro,
        'promotion_counts': promotions,
        'query_count': len(per_query),
    }


def evaluate_grid(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    baseline: dict[str, Any],
    model: M629LinearRanker,
) -> list[dict[str, Any]]:
    results = []
    for preserve_top_k in args.preserve_top_k_grid:
        for rerank_max_rank in args.rerank_max_rank_grid:
            for alpha in args.model_blend_alpha_grid:
                candidate = evaluate_rows(
                    rows,
                    model=model,
                    model_blend_alpha=alpha,
                    preserve_top_k=preserve_top_k,
                    rerank_max_rank=rerank_max_rank,
                    split='eval',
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
                    'candidate': candidate,
                    'dataset_recall_deltas': recall_deltas,
                    'deltas': deltas,
                    'dominance': positive_gain_dominance(recall_deltas),
                    'gate_status': gate_status(
                        baseline=baseline,
                        candidate=candidate,
                        ndcg_tolerance=args.ndcg_regression_tolerance,
                        mrr_tolerance=args.mrr_regression_tolerance,
                    ),
                    'model_blend_alpha': alpha,
                    'preserve_top_k': preserve_top_k,
                    'rerank_max_rank': rerank_max_rank,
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


def select_best_result(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError('no grid results')
    return max(results, key=result_sort_key)


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    model: M629LinearRanker,
) -> None:
    payload = {
        'boundary_hard_rank': args.boundary_hard_rank,
        'coef': [model.coef.tolist()],
        'feature_set': args.feature_set,
        'features': list(model.features),
        'intercept': [0.0],
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm629_pairwise_native_boundary_linear',
        'preserve_top_k': best['preserve_top_k'],
        'regularization_c': args.regularization_c,
        'rerank_max_rank': best['rerank_max_rank'],
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
        'tail_positive_weight': args.tail_positive_weight,
        'under_ranked_positive_weight': args.under_ranked_positive_weight,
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
    counts = best['candidate']['promotion_counts']
    lines = [
        '# M629 / P1.3 Native-Boundary Ranker',
        '',
        f"- Status: `{best['gate_status']}`",
        f"- Model blend alpha: `{best['model_blend_alpha']}`",
        f"- Preserve top-k: `{best['preserve_top_k']}`",
        f"- Rerank max rank: `{best['rerank_max_rank']}`",
        f"- Pair count: `{payload['training_stats']['pair_count']}`",
        f"- Train rows: `{payload['training_stats']['train_rows']}`",
        f"- Eval queries: `{payload['baseline']['query_count']}`",
        '',
        '## Eval Macro',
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
            f"| `P1.3-a010+M629` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} |"
        ),
        '',
        '## Deltas',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ]
    for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20'):
        lines.append(f"| `{key}` | {best['deltas'][key]:+.6f} |")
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
        '## Per-Dataset Recall Deltas',
        '',
        '| Dataset | dRecall@100 |',
        '| --- | ---: |',
    ])
    for dataset, delta in sorted(best['dataset_recall_deltas'].items()):
        lines.append(f"| `{dataset}` | {delta:+.6f} |")
    lines.extend([
        '',
        '## Grid Top Results',
        '',
        '| Status | alpha | preserve | window | dNDCG | dMAP | dRecall | dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for result in sorted(
        payload['grid_results'],
        key=result_sort_key,
        reverse=True,
    )[:10]:
        deltas = result['deltas']
        lines.append(
            f"| `{result['gate_status']}` | "
            f"{result['model_blend_alpha']:.3f} | "
            f"{result['preserve_top_k']} | "
            f"{result['rerank_max_rank']} | "
            f"{deltas['ndcg_at_10']:+.6f} | "
            f"{deltas['map_at_100']:+.6f} | "
            f"{deltas['recall_at_100']:+.6f} | "
            f"{deltas['mrr_at_20']:+.6f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def json_safe_grid_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe = []
    for result in results:
        safe.append({
            'candidate': result['candidate'],
            'dataset_recall_deltas': result['dataset_recall_deltas'],
            'deltas': result['deltas'],
            'dominance': result['dominance'],
            'gate_status': result['gate_status'],
            'model_blend_alpha': result['model_blend_alpha'],
            'preserve_top_k': result['preserve_top_k'],
            'rerank_max_rank': result['rerank_max_rank'],
        })
    return safe


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not hasattr(args, 'feature_set'):
        args.feature_set = 'base'
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm629_p1p3_native_boundary_ranker_replay.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm629_p1p3_native_boundary_ranker_replay.md'
    )
    model_json = (
        args.model_json
        or output_root / 'm629_p1p3_native_boundary_ranker_model.json'
    )
    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    model, training_stats = train_pairwise_ranker(
        rows,
        boundary_hard_rank=args.boundary_hard_rank,
        features=features,
        hard_negatives=args.hard_negatives,
        max_iter=args.max_iter,
        max_pairs_per_query=args.max_pairs_per_query,
        regularization_c=args.regularization_c,
        tail_positive_weight=args.tail_positive_weight,
        under_ranked_positive_weight=args.under_ranked_positive_weight,
    )
    baseline = evaluate_rows(
        rows,
        model=None,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    grid_results = evaluate_grid(
        rows,
        args=args,
        baseline=baseline,
        model=model,
    )
    best = select_best_result(grid_results)
    payload = {
        'baseline': baseline,
        'best_result': best,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_set': args.feature_set,
        'features': list(features),
        'grid_results': json_safe_grid_results(grid_results),
        'input_jsonl': str(args.input_jsonl),
        'model_json': str(model_json),
        'schema': 'm629_native_boundary_ranker_train_v1',
        'training_stats': training_stats,
    }
    write_model_json(model_json, args=args, best=best, model=model)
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
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
