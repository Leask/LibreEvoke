#!/usr/bin/env python3
"""Train an auditable global reranker over M604 native candidate features."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = (
    'fused_score',
    'fused_zscore',
    'p1_score',
    'p1_zscore',
    'p1_rr',
    'bm25_score',
    'bm25_zscore',
    'bm25_rr',
    'source_count',
    'fused_present',
    'p1_present',
    'bm25_present',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train an M605-A global reranker from M604 JSONL.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument(
        '--model-kind',
        choices=('logistic', 'gbdt', 'pairwise_linear'),
        default='logistic',
    )
    parser.add_argument('--train-fraction', type=float, default=0.8)
    parser.add_argument('--split-salt', default='m605-v1')
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--regularization-c', type=float, default=1.0)
    parser.add_argument('--positive-weight-multiplier', type=float, default=1.0)
    parser.add_argument('--gbdt-estimators', type=int, default=24)
    parser.add_argument('--gbdt-learning-rate', type=float, default=0.05)
    parser.add_argument('--gbdt-max-depth', type=int, default=2)
    parser.add_argument(
        '--model-blend-alpha',
        type=float,
        default=1.0,
        help='Blend model score with baseline rank score during eval.',
    )
    parser.add_argument(
        '--preserve-top-k',
        type=int,
        default=0,
        help='Keep the baseline top-k order fixed before reranking the tail.',
    )
    parser.add_argument('--pairwise-hard-negatives', type=int, default=32)
    parser.add_argument('--pairwise-max-pairs-per-query', type=int, default=256)
    parser.add_argument('--pairwise-positive-rank-min', type=int, default=0)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--model-json', type=Path, required=True)
    return parser.parse_args()


def read_jsonl(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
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


def stable_query_split(
    query_id: str,
    *,
    train_fraction: float,
    split_salt: str,
) -> str:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError('--train-fraction must be between 0 and 1')
    digest = hashlib.sha256(
        f'{split_salt}\0{query_id}'.encode('utf-8'),
    ).digest()
    bucket = int.from_bytes(digest[:8], 'big') / float(1 << 64)
    return 'train' if bucket < train_fraction else 'eval'


def numeric(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    return float(value) if isinstance(value, int | float) else 0.0


def feature_vector(row: dict[str, Any]) -> list[float]:
    return [
        numeric(row, 'fused_score'),
        numeric(row, 'fused_zscore'),
        numeric(row, 'p1_score'),
        numeric(row, 'p1_zscore'),
        numeric(row, 'p1_rr'),
        numeric(row, 'bm25_score'),
        numeric(row, 'bm25_zscore'),
        numeric(row, 'bm25_rr'),
        numeric(row, 'source_count'),
        1.0 if row.get('fused_rank') is not None else 0.0,
        1.0 if row.get('p1_rank') is not None else 0.0,
        1.0 if row.get('bm25_rank') is not None else 0.0,
    ]


def load_training_rows(
    paths: Iterable[Path],
    *,
    split_salt: str,
    train_fraction: float,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows = []
    splits: dict[str, str] = {}
    for row in read_jsonl(paths):
        query_id = str(row['query_id'])
        split = splits.get(query_id)
        if split is None:
            split = stable_query_split(
                query_id,
                train_fraction=train_fraction,
                split_salt=split_salt,
            )
            splits[query_id] = split
        row = dict(row)
        row['split'] = split
        rows.append(row)
    return rows, splits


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


def baseline_rank_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            -float(row.get('fused_rank') or 1_000_000_000)
            for row in rows
        ],
        dtype=np.float64,
    )


def reranker_scores(
    rows: list[dict[str, Any]],
    *,
    model: Any,
    model_blend_alpha: float,
) -> np.ndarray:
    if not 0.0 <= model_blend_alpha <= 1.0:
        raise ValueError('model_blend_alpha must be in [0, 1]')
    matrix = np.asarray(
        [feature_vector(row) for row in rows],
        dtype=np.float64,
    )
    if hasattr(model, 'decision_function'):
        model_scores = model.decision_function(matrix)
    else:
        model_scores = model.predict(matrix)
    if model_blend_alpha >= 1.0:
        return model_scores
    baseline_scores = baseline_rank_scores(rows)
    if model_blend_alpha <= 0.0:
        return baseline_scores
    return (
        model_blend_alpha * zscores(model_scores)
        + (1.0 - model_blend_alpha) * zscores(baseline_scores)
    )


def evaluate_rows(
    rows: list[dict[str, Any]],
    *,
    model: Any | None,
    model_blend_alpha: float = 1.0,
    preserve_top_k: int = 0,
    split: str,
) -> dict[str, Any]:
    if preserve_top_k < 0:
        raise ValueError('preserve_top_k must be non-negative')
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split:
            grouped[str(row['query_id'])].append(row)

    per_query = []
    for query_id, query_rows in grouped.items():
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 0.0)
            for row in query_rows
            if row.get('label') == 1
        }
        candidate_rows = [
            row
            for row in query_rows
            if row.get('candidate_present') is not False
        ]
        candidate_doc_ids = {str(row['doc_id']) for row in candidate_rows}
        if not candidate_rows:
            ranked = []
        elif model is None or preserve_top_k >= len(candidate_rows):
            ranked = sorted(
                candidate_rows,
                key=lambda row: (
                    row.get('fused_rank') is None,
                    int(row.get('fused_rank') or 1_000_000_000),
                        str(row['doc_id']),
                    ),
            )
        else:
            baseline_ranked = sorted(
                candidate_rows,
                key=lambda row: (
                    row.get('fused_rank') is None,
                    int(row.get('fused_rank') or 1_000_000_000),
                    str(row['doc_id']),
                ),
            )
            preserved = baseline_ranked[:preserve_top_k]
            preserved_doc_ids = {str(row['doc_id']) for row in preserved}
            rerankable = [
                row
                for row in candidate_rows
                if str(row['doc_id']) not in preserved_doc_ids
            ]
            scores = reranker_scores(
                rerankable,
                model=model,
                model_blend_alpha=model_blend_alpha,
            )
            ranked = preserved + [
                row
                for _score, row in sorted(
                    zip(scores, rerankable, strict=True),
                    key=lambda item: (
                        -float(item[0]),
                        int(item[1].get('fused_rank') or 1_000_000_000),
                        str(item[1]['doc_id']),
                    ),
                )
            ]
        metrics = metrics_for_query(
            [str(row['doc_id']) for row in ranked],
            qrels,
            candidate_doc_ids,
        )
        per_query.append({
            'dataset': query_rows[0]['dataset'],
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
    dataset_macro = {
        dataset: {
            key: mean_metric(metrics, key)
            for key in macro
        }
        for dataset, metrics in sorted(by_dataset.items())
    }
    return {
        'dataset_macro': dataset_macro,
        'macro': macro,
        'query_count': len(per_query),
    }


@dataclass
class PairwiseLinearModel:
    """Sklearn-like wrapper for pairwise-trained linear document scoring."""

    coef: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        transformed = (matrix - self.scaler_mean) / scale
        return transformed @ self.coef


def row_rank(row: dict[str, Any]) -> int:
    return int(row.get('fused_rank') or 1_000_000_000)


def train_pairwise_linear_model(
    rows: list[dict[str, Any]],
    *,
    hard_negatives: int,
    max_iter: int,
    max_pairs_per_query: int,
    positive_rank_min: int,
    positive_weight_multiplier: float,
    regularization_c: float,
) -> PairwiseLinearModel:
    if hard_negatives <= 0:
        raise ValueError('--pairwise-hard-negatives must be positive')
    if max_pairs_per_query <= 0:
        raise ValueError('--pairwise-max-pairs-per-query must be positive')
    if positive_rank_min < 0:
        raise ValueError('--pairwise-positive-rank-min must be non-negative')

    train_rows = [
        row
        for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    ]
    if not train_rows:
        raise ValueError('no train candidate rows')

    scaler = StandardScaler()
    doc_matrix = np.asarray(
        [feature_vector(row) for row in train_rows],
        dtype=np.float64,
    )
    scaled_docs = scaler.fit_transform(doc_matrix)

    grouped: dict[str, list[int]] = defaultdict(list)
    for row_index, row in enumerate(train_rows):
        grouped[str(row['query_id'])].append(row_index)

    pair_rows = []
    pair_labels = []
    pair_weights = []
    for query_indices in grouped.values():
        positives = [
            row_index
            for row_index in query_indices
            if (
                train_rows[row_index].get('label') == 1
                and row_rank(train_rows[row_index]) >= positive_rank_min
            )
        ]
        negatives = [
            row_index
            for row_index in query_indices
            if train_rows[row_index].get('label') != 1
        ]
        negatives = sorted(
            negatives,
            key=lambda row_index: (
                row_rank(train_rows[row_index]),
                str(train_rows[row_index]['doc_id']),
            ),
        )
        query_pair_count = 0
        for positive_index in positives:
            positive_rank = row_rank(train_rows[positive_index])
            hard_pool = [
                row_index
                for row_index in negatives
                if row_rank(train_rows[row_index]) <= positive_rank
            ]
            if not hard_pool:
                hard_pool = negatives
            for negative_index in hard_pool[:hard_negatives]:
                if query_pair_count >= max_pairs_per_query:
                    break
                diff = scaled_docs[positive_index] - scaled_docs[negative_index]
                pair_rows.append(diff)
                pair_labels.append(1)
                pair_weights.append(positive_weight_multiplier)
                pair_rows.append(-diff)
                pair_labels.append(0)
                pair_weights.append(1.0)
                query_pair_count += 1
            if query_pair_count >= max_pairs_per_query:
                break

    if not pair_rows:
        raise ValueError('no pairwise training pairs')

    pair_matrix = np.asarray(pair_rows, dtype=np.float64)
    pair_y = np.asarray(pair_labels, dtype=np.int64)
    pair_weight = np.asarray(pair_weights, dtype=np.float64)
    model = LogisticRegression(
        C=regularization_c,
        fit_intercept=False,
        max_iter=max_iter,
        solver='lbfgs',
    )
    model.fit(pair_matrix, pair_y, sample_weight=pair_weight)
    return PairwiseLinearModel(
        coef=np.asarray(model.coef_[0], dtype=np.float64),
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    )


def train_model(
    rows: list[dict[str, Any]],
    *,
    gbdt_estimators: int,
    gbdt_learning_rate: float,
    gbdt_max_depth: int,
    max_iter: int,
    model_kind: str,
    positive_weight_multiplier: float,
    regularization_c: float,
    pairwise_hard_negatives: int = 32,
    pairwise_max_pairs_per_query: int = 256,
    pairwise_positive_rank_min: int = 0,
) -> Any:
    if regularization_c <= 0.0:
        raise ValueError('--regularization-c must be positive')
    if positive_weight_multiplier <= 0.0:
        raise ValueError('--positive-weight-multiplier must be positive')
    if gbdt_estimators <= 0:
        raise ValueError('--gbdt-estimators must be positive')
    if gbdt_learning_rate <= 0.0:
        raise ValueError('--gbdt-learning-rate must be positive')
    if gbdt_max_depth <= 0:
        raise ValueError('--gbdt-max-depth must be positive')
    if model_kind == 'pairwise_linear':
        return train_pairwise_linear_model(
            rows,
            hard_negatives=pairwise_hard_negatives,
            max_iter=max_iter,
            max_pairs_per_query=pairwise_max_pairs_per_query,
            positive_rank_min=pairwise_positive_rank_min,
            positive_weight_multiplier=positive_weight_multiplier,
            regularization_c=regularization_c,
        )
    train_rows = [
        row
        for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    ]
    if not train_rows:
        raise ValueError('no train candidate rows')
    y = np.asarray([int(row.get('label') == 1) for row in train_rows])
    if len(set(y.tolist())) < 2:
        raise ValueError('training rows must contain both classes')
    logistic_sample_weight = np.asarray([
        positive_weight_multiplier if label == 1 else 1.0
        for label in y
    ], dtype=np.float64)
    positive_count = float(np.sum(y == 1))
    negative_count = float(np.sum(y == 0))
    total_count = float(len(y))
    gbdt_sample_weight = np.asarray([
        (
            total_count / (2.0 * positive_count)
            * positive_weight_multiplier
        ) if label == 1 else total_count / (2.0 * negative_count)
        for label in y
    ], dtype=np.float64)
    x = np.asarray(
        [feature_vector(row) for row in train_rows],
        dtype=np.float64,
    )
    if model_kind == 'gbdt':
        model = GradientBoostingRegressor(
            learning_rate=gbdt_learning_rate,
            max_depth=gbdt_max_depth,
            n_estimators=gbdt_estimators,
            random_state=0,
        )
        model.fit(x, y.astype(np.float64), sample_weight=gbdt_sample_weight)
        return model
    if model_kind != 'logistic':
        raise ValueError(f'unknown model kind: {model_kind}')
    model = Pipeline([
        ('scale', StandardScaler()),
        ('logistic', LogisticRegression(
            C=regularization_c,
            class_weight='balanced',
            max_iter=max_iter,
            solver='lbfgs',
        )),
    ])
    model.fit(x, y, logistic__sample_weight=logistic_sample_weight)
    return model


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    candidate_key = 'm605_reranker'
    lines = [
        '# M605-A Global Reranker',
        '',
        f"- Model kind: `{payload['model_kind']}`",
        f"- Model blend alpha: `{payload['model_blend_alpha']}`",
        f"- Preserve top-k: `{payload['preserve_top_k']}`",
        f"- Train queries: `{payload['train_query_count']}`",
        f"- Eval queries: `{payload['eval_query_count']}`",
        f"- Train candidate rows: `{payload['train_candidate_rows']}`",
        f"- Pairwise hard negatives: `{payload['pairwise_hard_negatives']}`",
        f"- Pairwise max pairs/query: "
        f"`{payload['pairwise_max_pairs_per_query']}`",
        f"- Pairwise positive rank min: "
        f"`{payload['pairwise_positive_rank_min']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in ('baseline', candidate_key):
        row = payload[source]['macro']
        lines.append(
            f"| `{source}` | {row['ndcg_at_10']:.6f} | "
            f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
            f"{row['mrr_at_20']:.6f} | "
            f"{row['candidate_upper_bound']:.6f} |"
        )
    lines.extend(['', 'Per-dataset eval split:', ''])
    lines.append('| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    datasets = sorted(payload['baseline']['dataset_macro'])
    for dataset in datasets:
        for source in ('baseline', candidate_key):
            row = payload[source]['dataset_macro'][dataset]
            lines.append(
                f"| `{dataset}` | `{source}` | {row['ndcg_at_10']:.6f} | "
                f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
                f"{row['mrr_at_20']:.6f} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def export_regression_tree(tree: Any) -> dict[str, Any]:
    raw = tree.tree_
    return {
        'children_left': raw.children_left.tolist(),
        'children_right': raw.children_right.tolist(),
        'feature': raw.feature.tolist(),
        'threshold': raw.threshold.tolist(),
        'value': raw.value.reshape(raw.node_count, -1)[:, 0].tolist(),
    }


def write_logistic_model_json(
    *,
    model: Pipeline,
    positive_weight_multiplier: float,
    regularization_c: float,
) -> dict[str, Any]:
    scaler = model.named_steps['scale']
    logistic = model.named_steps['logistic']
    return {
        'features': list(FEATURES),
        'intercept': logistic.intercept_.tolist(),
        'coef': logistic.coef_.tolist(),
        'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist(),
        'model_type': 'logistic_regression_balanced',
        'positive_weight_multiplier': positive_weight_multiplier,
        'regularization_c': regularization_c,
    }


def write_gbdt_model_json(
    *,
    model: GradientBoostingRegressor,
    positive_weight_multiplier: float,
) -> dict[str, Any]:
    init_matrix = np.zeros((1, len(FEATURES)), dtype=np.float64)
    init_raw = model._raw_predict_init(init_matrix)
    return {
        'features': list(FEATURES),
        'gbdt_estimators': int(model.n_estimators),
        'gbdt_learning_rate': float(model.learning_rate),
        'gbdt_max_depth': int(model.max_depth),
        'init_raw_prediction': float(init_raw[0, 0]),
        'model_type': 'gradient_boosting_regressor',
        'positive_weight_multiplier': positive_weight_multiplier,
        'trees': [
            export_regression_tree(estimator[0])
            for estimator in model.estimators_
        ],
    }


def write_pairwise_linear_model_json(
    *,
    model: PairwiseLinearModel,
    pairwise_hard_negatives: int,
    pairwise_max_pairs_per_query: int,
    pairwise_positive_rank_min: int,
    positive_weight_multiplier: float,
    regularization_c: float,
) -> dict[str, Any]:
    return {
        'coef': [model.coef.tolist()],
        'features': list(FEATURES),
        'intercept': [0.0],
        'model_type': 'pairwise_linear_logistic',
        'pairwise_hard_negatives': pairwise_hard_negatives,
        'pairwise_max_pairs_per_query': pairwise_max_pairs_per_query,
        'pairwise_positive_rank_min': pairwise_positive_rank_min,
        'positive_weight_multiplier': positive_weight_multiplier,
        'regularization_c': regularization_c,
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
    }


def write_model_json(
    path: Path,
    model: Any,
    *,
    model_kind: str,
    pairwise_hard_negatives: int,
    pairwise_max_pairs_per_query: int,
    pairwise_positive_rank_min: int,
    positive_weight_multiplier: float,
    regularization_c: float,
) -> None:
    if model_kind == 'gbdt':
        payload = write_gbdt_model_json(
            model=model,
            positive_weight_multiplier=positive_weight_multiplier,
        )
    elif model_kind == 'pairwise_linear':
        payload = write_pairwise_linear_model_json(
            model=model,
            pairwise_hard_negatives=pairwise_hard_negatives,
            pairwise_max_pairs_per_query=pairwise_max_pairs_per_query,
            pairwise_positive_rank_min=pairwise_positive_rank_min,
            positive_weight_multiplier=positive_weight_multiplier,
            regularization_c=regularization_c,
        )
    else:
        payload = write_logistic_model_json(
            model=model,
            positive_weight_multiplier=positive_weight_multiplier,
            regularization_c=regularization_c,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows, query_splits = load_training_rows(
        args.input_jsonl,
        split_salt=args.split_salt,
        train_fraction=args.train_fraction,
    )
    model = train_model(
        rows,
        gbdt_estimators=args.gbdt_estimators,
        gbdt_learning_rate=args.gbdt_learning_rate,
        gbdt_max_depth=args.gbdt_max_depth,
        max_iter=args.max_iter,
        model_kind=args.model_kind,
        pairwise_hard_negatives=args.pairwise_hard_negatives,
        pairwise_max_pairs_per_query=args.pairwise_max_pairs_per_query,
        pairwise_positive_rank_min=args.pairwise_positive_rank_min,
        positive_weight_multiplier=args.positive_weight_multiplier,
        regularization_c=args.regularization_c,
    )
    baseline = evaluate_rows(rows, model=None, split='eval')
    reranked = evaluate_rows(
        rows,
        model=model,
        model_blend_alpha=args.model_blend_alpha,
        preserve_top_k=args.preserve_top_k,
        split='eval',
    )
    train_candidate_rows = sum(
        1
        for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    )
    payload = {
        'baseline': baseline,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'eval_query_count': sum(1 for split in query_splits.values() if split == 'eval'),
        'features': list(FEATURES),
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'model_blend_alpha': args.model_blend_alpha,
        'model_kind': args.model_kind,
        'm605_logistic': reranked,
        'm605_reranker': reranked,
        'preserve_top_k': args.preserve_top_k,
        'gbdt_estimators': args.gbdt_estimators,
        'gbdt_learning_rate': args.gbdt_learning_rate,
        'gbdt_max_depth': args.gbdt_max_depth,
        'pairwise_hard_negatives': args.pairwise_hard_negatives,
        'pairwise_max_pairs_per_query': args.pairwise_max_pairs_per_query,
        'pairwise_positive_rank_min': args.pairwise_positive_rank_min,
        'positive_weight_multiplier': args.positive_weight_multiplier,
        'regularization_c': args.regularization_c,
        'split_salt': args.split_salt,
        'train_candidate_rows': train_candidate_rows,
        'train_fraction': args.train_fraction,
        'train_query_count': sum(1 for split in query_splits.values() if split == 'train'),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    write_model_json(
        args.model_json,
        model,
        model_kind=args.model_kind,
        pairwise_hard_negatives=args.pairwise_hard_negatives,
        pairwise_max_pairs_per_query=args.pairwise_max_pairs_per_query,
        pairwise_positive_rank_min=args.pairwise_positive_rank_min,
        positive_weight_multiplier=args.positive_weight_multiplier,
        regularization_c=args.regularization_c,
    )
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'baseline': payload['baseline']['macro'],
        'm605_reranker': payload['m605_reranker']['macro'],
        'output_json': str(args.output_json),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
