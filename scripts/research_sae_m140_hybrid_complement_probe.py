#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m110_full_corpus_index_eval import (
    average_metrics,
    evaluate_rankings as evaluate_m110_rankings,
    ranking_metrics,
)


DEFAULT_ROOT = Path(
    'results/sae/official-beir-mainline-recall-current/remote-runs',
)
DEFAULT_OUTPUT_DIR = Path('results/sae/m140-hybrid-complement-probe')
RUNTIME_BASELINES = ('bm25', 'sae', 'bm25_sae_score_fusion')
CONTROL_BASELINES = ('dense', 'bm25_dense_score_fusion')


@dataclass(frozen=True)
class QueryCase:
    dataset: str
    query_id: str
    relevant: set[str]
    rankings: dict[str, list[tuple[str, float]]]


@dataclass(frozen=True)
class FeatureRow:
    dataset: str
    query_id: str
    doc_id: str
    relevant: int
    features: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Small M140 probe: learn a runtime-safe BM25/SAE complement '
            'scorer over existing full-corpus rankings, then evaluate '
            'leave-one-dataset-out transfer.'
        ),
    )
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--split',
        default='strict-heldout',
        choices=('all-test', 'strict-heldout'),
    )
    parser.add_argument('--datasets', nargs='*', default=None)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=900)
    parser.add_argument('--lr', type=float, default=0.18)
    parser.add_argument('--l2', type=float, default=1.0e-3)
    parser.add_argument('--seed', type=int, default=140)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ranking_from_row(row: dict[str, Any], key: str) -> list[tuple[str, float]]:
    return [
        (str(doc_id), float(score))
        for doc_id, score in row.get(key, [])
    ]


def available_datasets(root: Path, split: str) -> list[str]:
    split_root = root / split
    if not split_root.exists():
        return []
    datasets = []
    for path in sorted(split_root.iterdir()):
        rankings = path / 'eval' / 'm110_full_corpus_rankings.jsonl'
        if rankings.exists():
            datasets.append(path.name)
    return datasets


def load_cases(root: Path, split: str, datasets: Sequence[str]) -> list[QueryCase]:
    cases: list[QueryCase] = []
    for dataset in datasets:
        path = root / split / dataset / 'eval' / 'm110_full_corpus_rankings.jsonl'
        if not path.exists():
            continue
        for row in read_jsonl(path):
            relevant = {str(doc_id) for doc_id in row.get('relevant', [])}
            if not relevant:
                continue
            rankings = {
                key: ranking_from_row(row, key)
                for key in (*RUNTIME_BASELINES, *CONTROL_BASELINES)
            }
            cases.append(
                QueryCase(
                    dataset=dataset,
                    query_id=str(row['query_id']),
                    relevant=relevant,
                    rankings=rankings,
                ),
            )
    return cases


def minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if abs(hi - lo) < 1.0e-8:
        return {key: 1.0 for key in values}
    return {
        key: (value - lo) / (hi - lo)
        for key, value in values.items()
    }


def rank_maps(
    ranking: Sequence[tuple[str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    scores = {doc_id: float(score) for doc_id, score in ranking}
    inv_rank = {
        doc_id: 1.0 / rank
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }
    return minmax(scores), inv_rank


def feature_rows_for_case(case: QueryCase) -> list[FeatureRow]:
    bm25_score, bm25_rank = rank_maps(case.rankings['bm25'])
    sae_score, sae_rank = rank_maps(case.rankings['sae'])
    bm25_sae_score, bm25_sae_rank = rank_maps(
        case.rankings['bm25_sae_score_fusion'],
    )
    candidate_ids = sorted(set(bm25_score) | set(sae_score) | set(bm25_sae_score))
    rows: list[FeatureRow] = []
    for doc_id in candidate_ids:
        b = bm25_score.get(doc_id, 0.0)
        s = sae_score.get(doc_id, 0.0)
        f = bm25_sae_score.get(doc_id, 0.0)
        br = bm25_rank.get(doc_id, 0.0)
        sr = sae_rank.get(doc_id, 0.0)
        fr = bm25_sae_rank.get(doc_id, 0.0)
        only_bm25 = 1.0 if doc_id in bm25_score and doc_id not in sae_score else 0.0
        only_sae = 1.0 if doc_id in sae_score and doc_id not in bm25_score else 0.0
        both = 1.0 if doc_id in bm25_score and doc_id in sae_score else 0.0
        features = np.array(
            [
                b,
                s,
                f,
                br,
                sr,
                fr,
                b * s,
                max(b, s),
                abs(b - s),
                only_bm25,
                only_sae,
                both,
            ],
            dtype=np.float64,
        )
        rows.append(
            FeatureRow(
                dataset=case.dataset,
                query_id=case.query_id,
                doc_id=doc_id,
                relevant=1 if doc_id in case.relevant else 0,
                features=features,
            ),
        )
    return rows


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class LinearModel:
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray
    bias: float

    def score(self, features: np.ndarray) -> np.ndarray:
        x = (features - self.mean) / self.std
        return x @ self.weights + self.bias


def train_linear_model(
    rows: Sequence[FeatureRow],
    *,
    epochs: int,
    lr: float,
    l2: float,
    seed: int,
) -> LinearModel:
    if not rows:
        raise ValueError('no rows to train')
    x = np.stack([row.features for row in rows]).astype(np.float64)
    y = np.array([row.relevant for row in rows], dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1.0e-8, 1.0, std)
    x = (x - mean) / std
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.01, size=x.shape[1])
    bias = 0.0
    pos = max(1.0, float(y.sum()))
    neg = max(1.0, float(y.size - y.sum()))
    sample_weight = np.where(y > 0.5, neg / pos, 1.0)
    denom = float(sample_weight.sum())
    for _epoch in range(epochs):
        prediction = sigmoid(x @ weights + bias)
        residual = (prediction - y) * sample_weight
        grad_w = (x.T @ residual) / denom + l2 * weights
        grad_b = float(residual.sum() / denom)
        weights -= lr * grad_w
        bias -= lr * grad_b
    return LinearModel(mean=mean, std=std, weights=weights, bias=bias)


def learned_rankings(
    cases: Sequence[QueryCase],
    model: LinearModel,
    *,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    rankings: list[list[tuple[str, float]]] = []
    for case in cases:
        rows = feature_rows_for_case(case)
        if not rows:
            rankings.append([])
            continue
        features = np.stack([row.features for row in rows])
        scores = model.score(features)
        order = np.argsort(-scores)[:top_k]
        rankings.append(
            [
                (rows[int(index)].doc_id, float(scores[int(index)]))
                for index in order
            ],
        )
    return rankings


def oracle_pool_rankings(
    cases: Sequence[QueryCase],
    *,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    rankings: list[list[tuple[str, float]]] = []
    for case in cases:
        candidates = sorted(
            set(doc_id for doc_id, _score in case.rankings['bm25'])
            | set(doc_id for doc_id, _score in case.rankings['sae'])
            | set(
                doc_id
                for doc_id, _score in case.rankings['bm25_sae_score_fusion']
            ),
        )
        ordered = sorted(
            candidates,
            key=lambda doc_id: (0 if doc_id in case.relevant else 1, doc_id),
        )
        rankings.append(
            [
                (doc_id, 1.0 if doc_id in case.relevant else 0.0)
                for doc_id in ordered[:top_k]
            ],
        )
    return rankings


def evaluate_source(
    cases: Sequence[QueryCase],
    source: str,
) -> dict[str, float]:
    return evaluate_m110_rankings(
        [case.rankings[source] for case in cases],
        [case.relevant for case in cases],
    )


def evaluate_ranked(
    cases: Sequence[QueryCase],
    rankings: Sequence[Sequence[tuple[str, float]]],
) -> dict[str, float]:
    return evaluate_m110_rankings(rankings, [case.relevant for case in cases])


def candidate_stats(cases: Sequence[QueryCase]) -> dict[str, float]:
    pool_metrics = [
        ranking_metrics(
            [
                doc_id
                for doc_id, _score in oracle
            ],
            case.relevant,
        )
        for case, oracle in zip(
            cases,
            oracle_pool_rankings(cases, top_k=100),
        )
    ]
    candidate_counts = [
        len(
            set(doc_id for doc_id, _score in case.rankings['bm25'])
            | set(doc_id for doc_id, _score in case.rankings['sae'])
            | set(
                doc_id
                for doc_id, _score in case.rankings['bm25_sae_score_fusion']
            )
        )
        for case in cases
    ]
    means = average_metrics(pool_metrics)
    means['candidate_docs_mean'] = (
        float(np.mean(candidate_counts)) if candidate_counts else 0.0
    )
    means['candidate_docs_p95'] = (
        float(np.percentile(candidate_counts, 95)) if candidate_counts else 0.0
    )
    return means


def metric_subset(metrics: dict[str, float]) -> dict[str, float]:
    return {
        key: float(metrics.get(key, 0.0))
        for key in ('recall@20', 'recall@100', 'mrr@20', 'ndcg@10', 'map@100')
    }


def run_lodo(
    cases: Sequence[QueryCase],
    *,
    epochs: int,
    lr: float,
    l2: float,
    seed: int,
    top_k: int,
) -> dict[str, Any]:
    datasets = sorted({case.dataset for case in cases})
    by_dataset = {
        dataset: [case for case in cases if case.dataset == dataset]
        for dataset in datasets
    }
    folds: dict[str, Any] = {}
    for dataset, eval_cases in by_dataset.items():
        train_cases = [
            case for case in cases
            if case.dataset != dataset
        ]
        train_rows: list[FeatureRow] = []
        for case in train_cases:
            train_rows.extend(feature_rows_for_case(case))
        model = train_linear_model(
            train_rows,
            epochs=epochs,
            lr=lr,
            l2=l2,
            seed=seed,
        )
        learned = learned_rankings(eval_cases, model, top_k=top_k)
        fold = {
            'query_count': len(eval_cases),
            'rows_train': len(train_rows),
            'model_weights': model.weights.tolist(),
            'model_bias': model.bias,
            'sources': {
                source: metric_subset(evaluate_source(eval_cases, source))
                for source in (*RUNTIME_BASELINES, *CONTROL_BASELINES)
            },
            'm140_learned': metric_subset(evaluate_ranked(eval_cases, learned)),
            'oracle_pool': metric_subset(
                evaluate_ranked(
                    eval_cases,
                    oracle_pool_rankings(eval_cases, top_k=top_k),
                ),
            ),
            'candidate_stats': candidate_stats(eval_cases),
        }
        folds[dataset] = fold
    return folds


def macro_from_folds(
    folds: dict[str, Any],
    source: str,
) -> dict[str, float]:
    rows = []
    for fold in folds.values():
        if source in fold['sources']:
            rows.append(fold['sources'][source])
        else:
            rows.append(fold[source])
    return average_metrics(rows)


def write_report(payload: dict[str, Any], output_dir: Path) -> None:
    split = payload['config']['split']
    folds = payload['folds']
    lines = [
        '# SAE M140 Hybrid Complement Probe Report',
        '',
        'This is a small proof-of-concept, not a promoted training result.',
        'It uses existing official full-corpus rankings and trains only a',
        'runtime-safe linear scorer over BM25/SAE features.',
        '',
        f'- Split: `{split}`',
        f'- Datasets: `{", ".join(sorted(folds))}`',
        f'- Training: leave-one-dataset-out',
        '',
        '## Macro Metrics',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in (
        'bm25',
        'sae',
        'bm25_sae_score_fusion',
        'm140_learned',
        'dense',
        'bm25_dense_score_fusion',
        'oracle_pool',
    ):
        metrics = payload['macro'][source]
        lines.append(
            f'| `{source}` | {metrics["recall@20"]:.4f} | '
            f'{metrics["recall@100"]:.4f} | {metrics["mrr@20"]:.4f} | '
            f'{metrics["ndcg@10"]:.4f} | {metrics["map@100"]:.4f} |',
        )
    lines.extend(
        [
            '',
            '## Dataset Deltas',
            '',
            '| Dataset | M140 R@100 - fixed | M140 NDCG - fixed | '
            'M140 R@100 - dense fusion | Oracle pool R@100 | Candidate mean |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for dataset, fold in sorted(folds.items()):
        fixed = fold['sources']['bm25_sae_score_fusion']
        dense = fold['sources']['bm25_dense_score_fusion']
        learned = fold['m140_learned']
        oracle = fold['oracle_pool']
        stats = fold['candidate_stats']
        lines.append(
            f'| `{dataset}` | '
            f'{learned["recall@100"] - fixed["recall@100"]:+.4f} | '
            f'{learned["ndcg@10"] - fixed["ndcg@10"]:+.4f} | '
            f'{learned["recall@100"] - dense["recall@100"]:+.4f} | '
            f'{oracle["recall@100"]:.4f} | '
            f'{stats["candidate_docs_mean"]:.1f} |',
        )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            '- If `oracle_pool` is close to BM25+dense but `m140_learned` is not,',
            '  ranking/calibration is the immediate blocker.',
            '- If `oracle_pool` is also below BM25+dense, the BM25+SAE candidate',
            '  surface lacks semantic coverage and needs differentiable atom',
            '  training rather than another scorer.',
        ],
    )
    (output_dir / 'sae-m140-hybrid-complement-probe-report.md').write_text(
        '\n'.join(lines) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    datasets = args.datasets or available_datasets(args.root, args.split)
    if not datasets:
        raise SystemExit(f'no ranking files found under {args.root / args.split}')
    cases = load_cases(args.root, args.split, datasets)
    if len({case.dataset for case in cases}) < 2:
        raise SystemExit('at least two datasets are required for LODO')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds = run_lodo(
        cases,
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
        seed=args.seed,
        top_k=args.top_k,
    )
    macro = {
        source: metric_subset(macro_from_folds(folds, source))
        for source in (
            'bm25',
            'sae',
            'bm25_sae_score_fusion',
            'm140_learned',
            'dense',
            'bm25_dense_score_fusion',
            'oracle_pool',
        )
    }
    payload = {
        'config': {
            'datasets': sorted({case.dataset for case in cases}),
            'epochs': args.epochs,
            'l2': args.l2,
            'lr': args.lr,
            'root': str(args.root),
            'seed': args.seed,
            'split': args.split,
            'top_k': args.top_k,
        },
        'folds': folds,
        'macro': macro,
    }
    (args.output_dir / 'm140_hybrid_complement_probe.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, args.output_dir)
    print(json.dumps({'macro': macro}, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
