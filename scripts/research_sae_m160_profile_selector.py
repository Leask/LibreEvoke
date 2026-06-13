#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Sequence

import numpy as np


METRIC_KEYS = (
    'recall@20',
    'recall@100',
    'mrr@20',
    'ndcg@10',
    'map@100',
)


@dataclass(frozen=True)
class QueryCase:
    dataset: str
    query_id: str
    query_text: str
    relevant: set[str]
    checkpoint: list[tuple[str, float]]
    residual: list[tuple[str, float]]
    bm25: list[tuple[str, float]]
    sae: list[tuple[str, float]]
    features: np.ndarray
    checkpoint_metrics: dict[str, float]
    residual_metrics: dict[str, float]


@dataclass(frozen=True)
class LinearSelector:
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray
    bias: float
    threshold: float

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        x = (features - self.mean) / self.std
        logits = x @ self.weights + self.bias
        return sigmoid(logits)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Train a small runtime-safe profile selector between the B12 '
            'checkpoint fusion profile and the residual NDCG/MAP profile.'
        ),
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--bm25-weight', type=float, default=0.5)
    parser.add_argument('--bm25-candidate-limit', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--lr', type=float, default=0.08)
    parser.add_argument('--l2', type=float, default=1.0e-3)
    parser.add_argument('--seed', type=int, default=160120)
    parser.add_argument(
        '--objective',
        choices=['ndcg', 'map', 'mrr', 'composite'],
        default='composite',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m160_profile_selector] {message}', file=sys.stderr, flush=True)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def dataset_from_query_id(query_id: str) -> str:
    parts = query_id.split(':')
    if len(parts) >= 4 and parts[0] == 'beir15':
        return parts[1]
    if len(parts) >= 4 and parts[0] in {'m39', 'm60'}:
        if parts[1] == 'm39-trec-covid-broad-neighborhood':
            return 'trec-covid'
        return parts[1]
    if len(parts) >= 2:
        return parts[1]
    return 'unknown'


def normalize_scores(
    ranking: Sequence[tuple[str, float]],
) -> dict[str, float]:
    if not ranking:
        return {}
    low = min(score for _doc_id, score in ranking)
    high = max(score for _doc_id, score in ranking)
    if abs(high - low) < 1.0e-8:
        return {doc_id: 1.0 for doc_id, _score in ranking}
    return {
        doc_id: (score - low) / (high - low)
        for doc_id, score in ranking
    }


def parse_ranking(value: Sequence[Sequence[Any]]) -> list[tuple[str, float]]:
    return [
        (str(doc_id), float(score))
        for doc_id, score in value
    ]


def residual_fusion(
    *,
    bm25: Sequence[tuple[str, float]],
    sae: Sequence[tuple[str, float]],
    bm25_weight: float,
    bm25_candidate_limit: int,
    top_k: int,
) -> list[tuple[str, float]]:
    sae_scores = normalize_scores(sae)
    bm25_scores = normalize_scores(bm25[:bm25_candidate_limit])
    candidates = set(sae_scores)
    if bm25_candidate_limit > 0:
        candidates.update(bm25_scores)
    scores = {}
    for doc_id in candidates:
        sae_score = sae_scores.get(doc_id, 0.0)
        bm25_score = bm25_scores.get(doc_id, 0.0)
        bm25_part = bm25_score * max(0.0, 1.0 - sae_score)
        scores[doc_id] = sae_score + bm25_weight * bm25_part
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]


def ranking_doc_ids(
    ranking: Sequence[tuple[str, float]],
    *,
    top_k: int,
) -> list[str]:
    return [doc_id for doc_id, _score in ranking[:top_k]]


def ranking_metrics(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
) -> dict[str, float]:
    doc_ids = ranking_doc_ids(ranking, top_k=100)
    rel_count = max(1, len(relevant))
    metrics: dict[str, float] = {}
    for k in (20, 100):
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in doc_ids[:k]]
        metrics[f'recall@{k}'] = sum(hits) / rel_count
        if k == 20:
            rr = 0.0
            for index, hit in enumerate(hits, start=1):
                if hit:
                    rr = 1.0 / index
                    break
            metrics['mrr@20'] = rr
    dcg = 0.0
    for index, doc_id in enumerate(doc_ids[:10], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1.0)
    ideal = sum(
        1.0 / math.log2(index + 1.0)
        for index in range(1, min(len(relevant), 10) + 1)
    )
    metrics['ndcg@10'] = dcg / ideal if ideal > 0.0 else 0.0

    hits_so_far = 0.0
    precision_sum = 0.0
    for index, doc_id in enumerate(doc_ids[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index
    metrics['map@100'] = precision_sum / rel_count
    return metrics


def score_stats(scores: Sequence[float]) -> list[float]:
    if not scores:
        return [0.0, 0.0, 0.0, 0.0]
    ordered = sorted(scores, reverse=True)
    top1 = ordered[0]
    top5 = float(np.mean(ordered[:5]))
    top20 = float(np.mean(ordered[:20]))
    top100 = float(np.mean(ordered[:100]))
    return [top1, top5, top20, top100]


def overlap_ratio(
    left: Sequence[tuple[str, float]],
    right: Sequence[tuple[str, float]],
    *,
    k: int,
) -> float:
    left_ids = {doc_id for doc_id, _score in left[:k]}
    right_ids = {doc_id for doc_id, _score in right[:k]}
    union = left_ids | right_ids
    if not union:
        return 0.0
    return len(left_ids & right_ids) / len(union)


def query_features(
    *,
    query_text: str,
    bm25: Sequence[tuple[str, float]],
    sae: Sequence[tuple[str, float]],
    checkpoint: Sequence[tuple[str, float]],
    residual: Sequence[tuple[str, float]],
) -> np.ndarray:
    bm25_norm = normalize_scores(bm25)
    sae_norm = normalize_scores(sae)
    bm25_values = list(bm25_norm.values())
    sae_values = list(sae_norm.values())
    bm25_top1, bm25_top5, bm25_top20, bm25_top100 = score_stats(bm25_values)
    sae_top1, sae_top5, sae_top20, sae_top100 = score_stats(sae_values)
    text_tokens = query_text.split()
    bm25_top20_ids = {doc_id for doc_id, _score in bm25[:20]}
    sae_top20_ids = {doc_id for doc_id, _score in sae[:20]}
    return np.array(
        [
            float(len(query_text)),
            float(len(text_tokens)),
            bm25_top1,
            bm25_top5,
            bm25_top20,
            bm25_top100,
            sae_top1,
            sae_top5,
            sae_top20,
            sae_top100,
            bm25_top1 - sae_top1,
            bm25_top5 - sae_top5,
            bm25_top20 - sae_top20,
            overlap_ratio(bm25, sae, k=10),
            overlap_ratio(bm25, sae, k=20),
            overlap_ratio(bm25, sae, k=100),
            overlap_ratio(checkpoint, residual, k=10),
            overlap_ratio(checkpoint, residual, k=20),
            overlap_ratio(checkpoint, residual, k=100),
            float(len(bm25_top20_ids - sae_top20_ids)),
            float(len(sae_top20_ids - bm25_top20_ids)),
        ],
        dtype=np.float64,
    )


def objective_value(
    metrics: dict[str, float],
    *,
    objective: str,
) -> float:
    if objective == 'ndcg':
        return metrics['ndcg@10']
    if objective == 'map':
        return metrics['map@100']
    if objective == 'mrr':
        return metrics['mrr@20']
    return (
        0.45 * metrics['ndcg@10']
        + 0.35 * metrics['map@100']
        + 0.20 * metrics['mrr@20']
    )


def load_cases(args: argparse.Namespace) -> list[QueryCase]:
    cases: list[QueryCase] = []
    for row in read_jsonl(args.rankings):
        query_id = str(row['query_id'])
        query_text = str(row.get('query_text', ''))
        relevant = {str(doc_id) for doc_id in row.get('relevant', [])}
        bm25 = parse_ranking(row.get('bm25', []))
        sae = parse_ranking(row.get('sae', []))
        checkpoint = parse_ranking(row.get('bm25_sae_score_fusion', []))
        residual = residual_fusion(
            bm25=bm25,
            sae=sae,
            bm25_weight=args.bm25_weight,
            bm25_candidate_limit=args.bm25_candidate_limit,
            top_k=100,
        )
        cases.append(
            QueryCase(
                dataset=dataset_from_query_id(query_id),
                query_id=query_id,
                query_text=query_text,
                relevant=relevant,
                checkpoint=checkpoint,
                residual=residual,
                bm25=bm25,
                sae=sae,
                features=query_features(
                    query_text=query_text,
                    bm25=bm25,
                    sae=sae,
                    checkpoint=checkpoint,
                    residual=residual,
                ),
                checkpoint_metrics=ranking_metrics(checkpoint, relevant),
                residual_metrics=ranking_metrics(residual, relevant),
            ),
        )
    return cases


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def train_selector(
    cases: Sequence[QueryCase],
    *,
    args: argparse.Namespace,
) -> LinearSelector:
    if not cases:
        raise ValueError('no cases to train')
    x = np.stack([case.features for case in cases]).astype(np.float64)
    y = np.array([
        1.0
        if objective_value(case.residual_metrics, objective=args.objective)
        > objective_value(case.checkpoint_metrics, objective=args.objective)
        else 0.0
        for case in cases
    ])
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1.0e-8, 1.0, std)
    x = (x - mean) / std

    positive = max(1.0, float(y.sum()))
    negative = max(1.0, float(y.size - y.sum()))
    sample_weight = np.where(y > 0.5, negative / positive, 1.0)
    sample_weight /= max(1.0e-8, float(sample_weight.mean()))

    rng = np.random.default_rng(args.seed)
    weights = rng.normal(0.0, 0.01, size=x.shape[1])
    bias = 0.0
    denom = float(sample_weight.sum())
    for _epoch in range(args.epochs):
        pred = sigmoid(x @ weights + bias)
        residual = (pred - y) * sample_weight
        grad_w = (x.T @ residual) / denom + args.l2 * weights
        grad_b = float(residual.sum() / denom)
        weights -= args.lr * grad_w
        bias -= args.lr * grad_b

    thresholds = np.linspace(0.15, 0.85, 29)
    probs = sigmoid(x @ weights + bias)
    best_threshold = 0.5
    best_value = -1.0
    for threshold in thresholds:
        value = average_objective(
            cases,
            choose_residual=(probs >= threshold),
            objective=args.objective,
        )
        if value > best_value:
            best_value = value
            best_threshold = float(threshold)
    return LinearSelector(
        mean=mean,
        std=std,
        weights=weights,
        bias=bias,
        threshold=best_threshold,
    )


def average_metrics(
    rows: Sequence[dict[str, float]],
) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRIC_KEYS}
    return {
        key: sum(row.get(key, 0.0) for row in rows) / len(rows)
        for key in METRIC_KEYS
    }


def selected_metrics(
    cases: Sequence[QueryCase],
    *,
    choose_residual: Sequence[bool],
) -> dict[str, float]:
    return average_metrics([
        case.residual_metrics if choose else case.checkpoint_metrics
        for case, choose in zip(cases, choose_residual)
    ])


def average_objective(
    cases: Sequence[QueryCase],
    *,
    choose_residual: Sequence[bool],
    objective: str,
) -> float:
    rows = [
        case.residual_metrics if choose else case.checkpoint_metrics
        for case, choose in zip(cases, choose_residual)
    ]
    return objective_value(average_metrics(rows), objective=objective)


def evaluate_lodo(
    cases: Sequence[QueryCase],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    rng = random.Random(args.seed)
    datasets = sorted({case.dataset for case in cases})
    folds = {}
    all_selected_metrics = []
    for dataset in datasets:
        train = [case for case in cases if case.dataset != dataset]
        eval_cases = [case for case in cases if case.dataset == dataset]
        rng.shuffle(train)
        model = train_selector(train, args=args)
        features = np.stack([case.features for case in eval_cases])
        probs = model.probabilities(features)
        choose_residual = probs >= model.threshold
        fold_metrics = selected_metrics(
            eval_cases,
            choose_residual=choose_residual,
        )
        all_selected_metrics.extend([
            case.residual_metrics if choose else case.checkpoint_metrics
            for case, choose in zip(eval_cases, choose_residual)
        ])
        folds[dataset] = {
            'checkpoint': average_metrics([
                case.checkpoint_metrics for case in eval_cases
            ]),
            'residual': average_metrics([
                case.residual_metrics for case in eval_cases
            ]),
            'selector': fold_metrics,
            'query_count': len(eval_cases),
            'residual_rate': float(np.mean(choose_residual)),
            'threshold': model.threshold,
        }
    return {
        'folds': folds,
        'macro_selector_lodo': average_metrics(all_selected_metrics),
    }


def oracle_metrics(
    cases: Sequence[QueryCase],
    *,
    objective: str,
) -> dict[str, float]:
    rows = []
    for case in cases:
        if objective_value(
            case.residual_metrics,
            objective=objective,
        ) > objective_value(case.checkpoint_metrics, objective=objective):
            rows.append(case.residual_metrics)
        else:
            rows.append(case.checkpoint_metrics)
    return average_metrics(rows)


def format_metric(metrics: dict[str, float], key: str) -> str:
    return f'{metrics.get(key, 0.0):.4f}'


def write_report(payload: dict[str, Any], output_dir: Path) -> None:
    lines = [
        '# ii42 M160 B12 Profile Selector Diagnostic',
        '',
        'This diagnostic tests whether a constrained runtime-safe selector can',
        'choose between the B12 checkpoint MRR profile and the residual',
        'NDCG/MAP profile. It does not use dense scores at runtime.',
        '',
        f'- Rankings: `{payload["config"]["rankings"]}`',
        f'- Objective: `{payload["config"]["objective"]}`',
        f'- Queries: `{payload["config"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in (
        'checkpoint',
        'residual',
        'oracle_objective',
        'selector_lodo',
    ):
        metrics = payload['macro'][source]
        lines.append(
            f'| `{source}` | {format_metric(metrics, "recall@20")} | '
            f'{format_metric(metrics, "recall@100")} | '
            f'{format_metric(metrics, "mrr@20")} | '
            f'{format_metric(metrics, "ndcg@10")} | '
            f'{format_metric(metrics, "map@100")} |',
        )
    lines.extend([
        '',
        '## LODO Folds',
        '',
        '| Dataset | Queries | Residual rate | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, fold in sorted(payload['folds'].items()):
        metrics = fold['selector']
        lines.append(
            f'| `{dataset}` | {fold["query_count"]} | '
            f'{fold["residual_rate"]:.3f} | '
            f'{format_metric(metrics, "recall@100")} | '
            f'{format_metric(metrics, "mrr@20")} | '
            f'{format_metric(metrics, "ndcg@10")} | '
            f'{format_metric(metrics, "map@100")} |',
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        'If `selector_lodo` is close to the better fixed profile only, the',
        'runtime-safe features are not enough and this path should stop. If it',
        'approaches `oracle_objective`, a constrained selector is worth',
        'turning into a real ii42 scoring component.',
    ])
    (output_dir / 'ii42_m160_b12_profile_selector_diagnostic.md').write_text(
        '\n'.join(lines) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    cases = load_cases(args)
    if len(cases) < 2:
        raise SystemExit('not enough cases')
    datasets = sorted({case.dataset for case in cases})
    log(f'loaded queries={len(cases)} datasets={datasets}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lodo = evaluate_lodo(cases, args=args)
    payload = {
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'datasets': datasets,
            'query_count': len(cases),
        },
        'folds': lodo['folds'],
        'macro': {
            'checkpoint': average_metrics([
                case.checkpoint_metrics for case in cases
            ]),
            'residual': average_metrics([
                case.residual_metrics for case in cases
            ]),
            'oracle_objective': oracle_metrics(
                cases,
                objective=args.objective,
            ),
            'selector_lodo': lodo['macro_selector_lodo'],
        },
    }
    write_json(args.output_dir / 'ii42_m160_b12_profile_selector.json', payload)
    write_report(payload, args.output_dir)
    print(json.dumps({'macro': payload['macro']}, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
