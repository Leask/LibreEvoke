#!/usr/bin/env python3
"""Train an auditable global reranker over M604 native candidate features."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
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
        description='Train M605-A global logistic reranker from M604 JSONL.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--train-fraction', type=float, default=0.8)
    parser.add_argument('--split-salt', default='m605-v1')
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--regularization-c', type=float, default=1.0)
    parser.add_argument('--positive-weight-multiplier', type=float, default=1.0)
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
    model: Pipeline,
    model_blend_alpha: float,
) -> np.ndarray:
    if not 0.0 <= model_blend_alpha <= 1.0:
        raise ValueError('model_blend_alpha must be in [0, 1]')
    matrix = np.asarray(
        [feature_vector(row) for row in rows],
        dtype=np.float64,
    )
    model_scores = model.decision_function(matrix)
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
    model: Pipeline | None,
    model_blend_alpha: float = 1.0,
    split: str,
) -> dict[str, Any]:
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
        elif model is None:
            ranked = sorted(
                candidate_rows,
                key=lambda row: (
                    row.get('fused_rank') is None,
                    int(row.get('fused_rank') or 1_000_000_000),
                    str(row['doc_id']),
                ),
            )
        else:
            scores = reranker_scores(
                candidate_rows,
                model=model,
                model_blend_alpha=model_blend_alpha,
            )
            ranked = [
                row
                for _score, row in sorted(
                    zip(scores, candidate_rows, strict=True),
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


def train_model(
    rows: list[dict[str, Any]],
    *,
    max_iter: int,
    positive_weight_multiplier: float,
    regularization_c: float,
) -> Pipeline:
    if regularization_c <= 0.0:
        raise ValueError('--regularization-c must be positive')
    if positive_weight_multiplier <= 0.0:
        raise ValueError('--positive-weight-multiplier must be positive')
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
    sample_weight = np.asarray([
        positive_weight_multiplier if label == 1 else 1.0
        for label in y
    ], dtype=np.float64)
    x = np.asarray(
        [feature_vector(row) for row in train_rows],
        dtype=np.float64,
    )
    model = Pipeline([
        ('scale', StandardScaler()),
        ('logistic', LogisticRegression(
            C=regularization_c,
            class_weight='balanced',
            max_iter=max_iter,
            solver='lbfgs',
        )),
    ])
    model.fit(x, y, logistic__sample_weight=sample_weight)
    return model


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M605-A Global Logistic Reranker',
        '',
        f"- Train queries: `{payload['train_query_count']}`",
        f"- Eval queries: `{payload['eval_query_count']}`",
        f"- Train candidate rows: `{payload['train_candidate_rows']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in ('baseline', 'm605_logistic'):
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
        for source in ('baseline', 'm605_logistic'):
            row = payload[source]['dataset_macro'][dataset]
            lines.append(
                f"| `{dataset}` | `{source}` | {row['ndcg_at_10']:.6f} | "
                f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
                f"{row['mrr_at_20']:.6f} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_model_json(
    path: Path,
    model: Pipeline,
    *,
    positive_weight_multiplier: float,
    regularization_c: float,
) -> None:
    scaler = model.named_steps['scale']
    logistic = model.named_steps['logistic']
    payload = {
        'features': list(FEATURES),
        'intercept': logistic.intercept_.tolist(),
        'coef': logistic.coef_.tolist(),
        'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist(),
        'model_type': 'logistic_regression_balanced',
        'positive_weight_multiplier': positive_weight_multiplier,
        'regularization_c': regularization_c,
    }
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
        max_iter=args.max_iter,
        positive_weight_multiplier=args.positive_weight_multiplier,
        regularization_c=args.regularization_c,
    )
    baseline = evaluate_rows(rows, model=None, split='eval')
    reranked = evaluate_rows(rows, model=model, split='eval')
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
        'm605_logistic': reranked,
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
        positive_weight_multiplier=args.positive_weight_multiplier,
        regularization_c=args.regularization_c,
    )
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'baseline': payload['baseline']['macro'],
        'm605_logistic': payload['m605_logistic']['macro'],
        'output_json': str(args.output_json),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
