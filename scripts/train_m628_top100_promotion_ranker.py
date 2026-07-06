#!/usr/bin/env python3
"""Train and guard-replay the M628 P1.3 top100 promotion scorer.

M628 freezes the P1.3-a010 candidate pool.  This script only trains a global
second-stage scorer over candidate-present rows from the M628 dataset.  Dataset
identity and dense-reference fields are kept for audit but are never model
features.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


DEFAULT_INPUT = Path(
    'runs/m628_p1p3_top100_promotion_dataset_v1/'
    'm628_p1p3_top100_promotion_dataset.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m628_p1p3_top100_promotion_ranker_v1')

FEATURES = (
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
    'has_p1',
    'has_bm25',
    'has_query_text',
    'has_doc_text',
)


def parse_float_grid(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError('grid must contain at least one value')
    return result


def parse_int_grid(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError('grid must contain at least one value')
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M628 global top100 promotion ranker.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--regularization-c', type=float, default=0.1)
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--max-pairs-per-query', type=int, default=512)
    parser.add_argument('--recovery-weight', type=float, default=4.0)
    parser.add_argument('--dense-miss-recovery-weight', type=float, default=8.0)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.05,0.10,0.20,0.35,0.50'))
    parser.add_argument('--preserve-top-k-grid', type=parse_int_grid,
                        default=parse_int_grid('20,50,80,95'))
    parser.add_argument('--rerank-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('200,500,1000'))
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
    if args.recovery_weight <= 0.0:
        raise ValueError('--recovery-weight must be positive')
    if args.dense_miss_recovery_weight <= 0.0:
        raise ValueError('--dense-miss-recovery-weight must be positive')
    for alpha in args.model_blend_alpha_grid:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError('--model-blend-alpha-grid values must be in [0, 1]')
    for top_k in args.preserve_top_k_grid:
        if top_k < 0:
            raise ValueError('--preserve-top-k-grid values must be non-negative')
    for rank in args.rerank_max_rank_grid:
        if rank < 0:
            raise ValueError('--rerank-max-rank-grid values must be non-negative')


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


def numeric(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    return float(value) if isinstance(value, int | float) else 0.0


def rank_value(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return None
    return rank if rank > 0 else None


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / float(rank)


def fused_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'fused_rank') or 1_000_000_000


def row_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}\0{row['query_id']}"


def feature_vector(row: dict[str, Any]) -> list[float]:
    p1_rank = rank_value(row, 'p1_rank')
    bm25_rank = rank_value(row, 'bm25_rank')
    fused = rank_value(row, 'fused_rank')
    values = {
        'p1_rr': reciprocal_rank(p1_rank),
        'bm25_rr': reciprocal_rank(bm25_rank),
        'fused_rr': reciprocal_rank(fused),
        'has_p1': 1.0 if p1_rank is not None else 0.0,
        'has_bm25': 1.0 if bm25_rank is not None else 0.0,
    }
    vector = []
    for key in FEATURES:
        vector.append(values.get(key, numeric(row, key)))
    return vector


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for row in iter_jsonl(path):
        if 'split' not in row:
            raise ValueError(f'{path}: missing split in row')
        rows.append(dict(row))
    return rows


@dataclass
class M628LinearRanker:
    coef: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        transformed = (matrix - self.scaler_mean) / scale
        return transformed @ self.coef


def positive_pair_weight(
    row: dict[str, Any],
    *,
    recovery_weight: float,
    dense_miss_recovery_weight: float,
) -> float:
    if row.get('dense_miss_recovery_target') is True:
        return dense_miss_recovery_weight
    if row.get('recovery_target') is True:
        return recovery_weight
    return 1.0


def train_pairwise_ranker(
    rows: list[dict[str, Any]],
    *,
    dense_miss_recovery_weight: float,
    hard_negatives: int,
    max_iter: int,
    max_pairs_per_query: int,
    recovery_weight: float,
    regularization_c: float,
) -> tuple[M628LinearRanker, dict[str, Any]]:
    train_rows = [row for row in rows if row['split'] == 'train']
    if not train_rows:
        raise ValueError('no train rows')

    doc_matrix = np.asarray(
        [feature_vector(row) for row in train_rows],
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
    recovery_positive_count = 0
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
            if positive_row.get('recovery_target') is True:
                recovery_positive_count += 1
            positive_rank = fused_rank(positive_row)
            hard_pool = [
                index for index in negatives
                if fused_rank(train_rows[index]) <= max(positive_rank, 100)
            ]
            if not hard_pool:
                hard_pool = negatives
            weight = positive_pair_weight(
                positive_row,
                recovery_weight=recovery_weight,
                dense_miss_recovery_weight=dense_miss_recovery_weight,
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
        'feature_count': len(FEATURES),
        'pair_count': query_pair_count,
        'pair_rows': len(pair_rows),
        'positive_count': positive_count,
        'recovery_positive_count': recovery_positive_count,
        'train_query_count': len(grouped),
        'train_rows': len(train_rows),
    }
    return M628LinearRanker(
        coef=np.asarray(classifier.coef_[0], dtype=np.float64),
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), stats


def dcg(rels: list[float]) -> float:
    return sum(
        (2.0 ** rel - 1.0) / np.log2(rank + 1.0)
        for rank, rel in enumerate(rels, start=1)
    )


def metrics_for_query(
    ranked_doc_ids: list[str],
    qrels: dict[str, float],
    candidate_doc_ids: set[str],
) -> dict[str, float]:
    if not qrels:
        return {
            'candidate_upper_bound': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        }
    rel_count = len(qrels)
    top10_rels = [qrels.get(doc_id, 0.0) for doc_id in ranked_doc_ids[:10]]
    ideal_rels = sorted(qrels.values(), reverse=True)[:10]
    ideal = dcg(ideal_rels)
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
    return {
        'candidate_upper_bound': candidate_hits / rel_count,
        'map_at_100': precision_sum / rel_count,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': dcg(top10_rels) / ideal if ideal > 0.0 else 0.0,
        'recall_at_100': hits / rel_count,
    }


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def zscores(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    std = float(np.std(values))
    if std <= 0.0:
        return np.zeros_like(values, dtype=np.float64)
    return (values - float(np.mean(values))) / std


def baseline_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([-float(fused_rank(row)) for row in rows], dtype=np.float64)


def model_scores(
    rows: list[dict[str, Any]],
    *,
    model: M628LinearRanker,
    model_blend_alpha: float,
) -> np.ndarray:
    if not rows:
        return np.asarray([], dtype=np.float64)
    if model_blend_alpha <= 0.0:
        return baseline_scores(rows)
    matrix = np.asarray([feature_vector(row) for row in rows], dtype=np.float64)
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
    model: M628LinearRanker | None,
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
    model: M628LinearRanker | None,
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
        'under_ranked_positive_promoted': 0,
        'under_ranked_positive_total': 0,
    }
    dataset_promotions: dict[str, dict[str, int]] = defaultdict(lambda: {
        'baseline_positive_top100': 0,
        'candidate_positive_top100': 0,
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
        ranked = ranked_rows(
            candidate_rows,
            model=model,
            model_blend_alpha=model_blend_alpha,
            preserve_top_k=preserve_top_k,
            rerank_max_rank=rerank_max_rank,
        )
        ranked_ids = [str(row['doc_id']) for row in ranked]
        metrics = metrics_for_query(ranked_ids, qrels, candidate_doc_ids)
        dataset, query_id = key.split('\0', 1)
        top100 = set(ranked_ids[:100])
        for row in query_rows:
            doc_id = str(row['doc_id'])
            if int(row.get('label') or 0) <= 0:
                continue
            if fused_rank(row) <= 100:
                promotions['baseline_positive_top100'] += 1
                dataset_promotions[dataset]['baseline_positive_top100'] += 1
            if doc_id in top100:
                promotions['candidate_positive_top100'] += 1
                dataset_promotions[dataset]['candidate_positive_top100'] += 1
            if fused_rank(row) > 100:
                promotions['under_ranked_positive_total'] += 1
                dataset_promotions[dataset]['under_ranked_positive_total'] += 1
                if doc_id in top100:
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


def metric_delta(candidate: dict[str, Any], baseline: dict[str, Any], key: str) -> float:
    return float(candidate['macro'][key]) - float(baseline['macro'][key])


def gate_status(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    ndcg_tolerance: float,
    mrr_tolerance: float,
) -> str:
    recall_delta = metric_delta(candidate, baseline, 'recall_at_100')
    map_delta = metric_delta(candidate, baseline, 'map_at_100')
    ndcg_delta = metric_delta(candidate, baseline, 'ndcg_at_10')
    mrr_delta = metric_delta(candidate, baseline, 'mrr_at_20')
    if recall_delta <= 0.0 or map_delta < 0.0:
        return 'rejected_no_recall_map_gain'
    if ndcg_delta < -ndcg_tolerance:
        return 'rejected_ndcg_regression'
    if mrr_delta < -mrr_tolerance:
        return 'rejected_mrr_regression'
    return 'offline_gate_passed'


def dataset_recall_deltas(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    deltas = {}
    for dataset, base_row in baseline['dataset_macro'].items():
        cand_row = candidate['dataset_macro'].get(dataset)
        if not cand_row:
            continue
        deltas[dataset] = (
            float(cand_row['recall_at_100'])
            - float(base_row['recall_at_100'])
        )
    return deltas


def positive_gain_dominance(deltas: dict[str, float]) -> dict[str, Any]:
    positive = {key: value for key, value in deltas.items() if value > 0.0}
    total = sum(positive.values())
    if total <= 0.0:
        return {'dominant_dataset': None, 'dominant_share': 0.0}
    dominant_dataset, dominant_delta = max(
        positive.items(),
        key=lambda item: item[1],
    )
    return {
        'dominant_dataset': dominant_dataset,
        'dominant_share': dominant_delta / total,
    }


def evaluate_grid(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    baseline: dict[str, Any],
    model: M628LinearRanker,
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
    model: M628LinearRanker,
) -> None:
    payload = {
        'coef': [model.coef.tolist()],
        'dense_miss_recovery_weight': args.dense_miss_recovery_weight,
        'features': list(FEATURES),
        'intercept': [0.0],
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm628_pairwise_top100_promotion_linear',
        'preserve_top_k': best['preserve_top_k'],
        'recovery_weight': args.recovery_weight,
        'regularization_c': args.regularization_c,
        'rerank_max_rank': best['rerank_max_rank'],
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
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
    lines = [
        '# M628 / P1.3 Global Top100 Promotion Ranker',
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
            f"| `P1.3-a010+M628` | {candidate['ndcg_at_10']:.6f} | "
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
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm628_p1p3_top100_promotion_ranker_replay.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm628_p1p3_top100_promotion_ranker_replay.md'
    )
    model_json = (
        args.model_json
        or output_root / 'm628_p1p3_top100_promotion_ranker_model.json'
    )
    rows = load_rows(args.input_jsonl)
    model, training_stats = train_pairwise_ranker(
        rows,
        dense_miss_recovery_weight=args.dense_miss_recovery_weight,
        hard_negatives=args.hard_negatives,
        max_iter=args.max_iter,
        max_pairs_per_query=args.max_pairs_per_query,
        recovery_weight=args.recovery_weight,
        regularization_c=args.regularization_c,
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
        'features': list(FEATURES),
        'grid_results': json_safe_grid_results(grid_results),
        'input_jsonl': str(args.input_jsonl),
        'model_json': str(model_json),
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
