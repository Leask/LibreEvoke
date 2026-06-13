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


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m150_posthoc_fusion_diagnostic import (  # noqa: E402
    METRIC_KEYS,
    dataset_from_query_id,
    ranking_metrics,
    score_fusion,
)


RANKING_SOURCES = (
    'bm25',
    'sae',
    'bm25_sae_score_fusion',
    'residual_profile',
)


@dataclass(frozen=True)
class QueryCase:
    dataset: str
    query_id: str
    relevant: set[str]
    rankings: dict[str, list[tuple[str, float]]]


@dataclass(frozen=True)
class FeatureRow:
    case_index: int
    doc_id: str
    features: np.ndarray
    relevant: int
    checkpoint_score: float
    residual_score: float


@dataclass(frozen=True)
class LinearModel:
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray
    bias: float

    def logits(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.mean) / self.std) @ self.weights + self.bias


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Low-cost doc-level adaptive scorer diagnostic for B12. This uses '
            'only runtime-visible BM25/SAE ranks and scores, with LODO '
            'validation, to decide whether adaptive scoring is worth further '
            'work.'
        ),
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--bm25-weight', type=float, default=0.4)
    parser.add_argument('--bm25-candidate-limit', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=700)
    parser.add_argument('--lr', type=float, default=0.08)
    parser.add_argument('--l2', type=float, default=1.0e-3)
    parser.add_argument('--seed', type=int, default=160150)
    parser.add_argument('--max-train-rows-per-fold', type=int, default=0)
    return parser.parse_args()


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


def parse_ranking(value: Sequence[Sequence[Any]]) -> list[tuple[str, float]]:
    return [
        (str(doc_id), float(score))
        for doc_id, score in value
    ]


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


def reciprocal_ranks(
    ranking: Sequence[tuple[str, float]],
) -> dict[str, float]:
    return {
        doc_id: 1.0 / math.log2(rank + 1.0)
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }


def rank_positions(
    ranking: Sequence[tuple[str, float]],
) -> dict[str, int]:
    return {
        doc_id: rank
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }


def score_stats(values: Sequence[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    ordered = sorted(values, reverse=True)
    return (
        ordered[0],
        float(np.mean(ordered[:5])),
        float(np.mean(ordered[:20])),
    )


def load_cases(args: argparse.Namespace) -> list[QueryCase]:
    cases: list[QueryCase] = []
    for row in read_jsonl(args.rankings):
        bm25 = parse_ranking(row.get('bm25') or [])
        sae = parse_ranking(row.get('sae') or [])
        checkpoint = parse_ranking(row.get('bm25_sae_score_fusion') or [])
        residual = score_fusion(
            row.get('sae') or [],
            row.get('bm25') or [],
            bm25_weight=args.bm25_weight,
            bm25_candidate_limit=args.bm25_candidate_limit,
            mode='residual',
            top_k=100,
        )
        query_id = str(row['query_id'])
        cases.append(
            QueryCase(
                dataset=dataset_from_query_id(query_id),
                query_id=query_id,
                relevant={str(doc_id) for doc_id in row.get('relevant') or []},
                rankings={
                    'bm25': bm25,
                    'sae': sae,
                    'bm25_sae_score_fusion': checkpoint,
                    'residual_profile': residual,
                },
            ),
        )
    return cases


def case_features(
    case: QueryCase,
    *,
    case_index: int,
) -> list[FeatureRow]:
    score_maps = {
        source: normalize_scores(case.rankings[source])
        for source in RANKING_SOURCES
    }
    rr_maps = {
        source: reciprocal_ranks(case.rankings[source])
        for source in RANKING_SOURCES
    }
    pos_maps = {
        source: rank_positions(case.rankings[source])
        for source in RANKING_SOURCES
    }
    candidates = set()
    for source in RANKING_SOURCES:
        candidates.update(score_maps[source])

    bm25_top1, bm25_top5, bm25_top20 = score_stats(
        list(score_maps['bm25'].values()),
    )
    sae_top1, sae_top5, sae_top20 = score_stats(
        list(score_maps['sae'].values()),
    )
    bm25_ids = set(score_maps['bm25'])
    sae_ids = set(score_maps['sae'])
    overlap = len(bm25_ids & sae_ids) / max(1, len(bm25_ids | sae_ids))

    rows = []
    for doc_id in sorted(candidates):
        b = score_maps['bm25'].get(doc_id, 0.0)
        s = score_maps['sae'].get(doc_id, 0.0)
        c = score_maps['bm25_sae_score_fusion'].get(doc_id, 0.0)
        r = score_maps['residual_profile'].get(doc_id, 0.0)
        br = rr_maps['bm25'].get(doc_id, 0.0)
        sr = rr_maps['sae'].get(doc_id, 0.0)
        cr = rr_maps['bm25_sae_score_fusion'].get(doc_id, 0.0)
        rr = rr_maps['residual_profile'].get(doc_id, 0.0)
        bpos = pos_maps['bm25'].get(doc_id, 10**6)
        spos = pos_maps['sae'].get(doc_id, 10**6)
        cpos = pos_maps['bm25_sae_score_fusion'].get(doc_id, 10**6)
        rpos = pos_maps['residual_profile'].get(doc_id, 10**6)
        only_bm25 = doc_id in bm25_ids and doc_id not in sae_ids
        only_sae = doc_id in sae_ids and doc_id not in bm25_ids
        both = doc_id in bm25_ids and doc_id in sae_ids
        features = np.array(
            [
                b,
                s,
                c,
                r,
                br,
                sr,
                cr,
                rr,
                b * s,
                b * r,
                s * r,
                max(b, s),
                abs(b - s),
                b - s,
                r - c,
                float(only_bm25),
                float(only_sae),
                float(both),
                float(bpos <= 10),
                float(bpos <= 20),
                float(spos <= 10),
                float(spos <= 20),
                float(cpos <= 10),
                float(rpos <= 10),
                bm25_top1,
                bm25_top5,
                bm25_top20,
                sae_top1,
                sae_top5,
                sae_top20,
                overlap,
            ],
            dtype=np.float64,
        )
        rows.append(
            FeatureRow(
                case_index=case_index,
                doc_id=doc_id,
                features=features,
                relevant=1 if doc_id in case.relevant else 0,
                checkpoint_score=c,
                residual_score=r,
            ),
        )
    return rows


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def train_model(
    rows: Sequence[FeatureRow],
    *,
    args: argparse.Namespace,
    seed_offset: int,
) -> LinearModel:
    if not rows:
        raise ValueError('no rows to train')
    x = np.stack([row.features for row in rows]).astype(np.float64)
    y = np.array([row.relevant for row in rows], dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1.0e-8, 1.0, std)
    x = (x - mean) / std
    positive = max(1.0, float(y.sum()))
    negative = max(1.0, float(y.size - y.sum()))
    sample_weight = np.where(y > 0.5, negative / positive, 1.0)
    sample_weight /= max(1.0e-8, float(sample_weight.mean()))
    rng = np.random.default_rng(args.seed + seed_offset)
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
    return LinearModel(mean=mean, std=std, weights=weights, bias=bias)


def rank_with_model(
    rows: Sequence[FeatureRow],
    model: LinearModel,
) -> dict[str, list[tuple[str, float]]]:
    if not rows:
        return {
            'adaptive_direct': [],
            'adaptive_checkpoint_residual': [],
            'adaptive_two_band': [],
        }
    features = np.stack([row.features for row in rows]).astype(np.float64)
    logits = model.logits(features)
    probs = sigmoid(logits)
    direct_scores = logits
    checkpoint_scores = np.array([
        row.checkpoint_score for row in rows
    ])
    residual_scores = np.array([
        row.residual_score for row in rows
    ])
    checkpoint_residual = checkpoint_scores + 0.18 * np.tanh(logits)
    two_band = np.maximum(checkpoint_scores, residual_scores) + 0.12 * probs
    output = {}
    for name, scores in (
        ('adaptive_direct', direct_scores),
        ('adaptive_checkpoint_residual', checkpoint_residual),
        ('adaptive_two_band', two_band),
    ):
        output[name] = sorted(
            [
                (row.doc_id, float(score))
                for row, score in zip(rows, scores)
            ],
            key=lambda item: (-item[1], item[0]),
        )[:100]
    return output


def average_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRIC_KEYS}
    return {
        key: sum(row.get(key, 0.0) for row in rows) / len(rows)
        for key in METRIC_KEYS
    }


def evaluate_source(
    cases: Sequence[QueryCase],
    rankings_by_case: dict[int, dict[str, list[tuple[str, float]]]],
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    for local_index, case in enumerate(cases):
        sources = dict(case.rankings)
        sources.update(rankings_by_case.get(local_index, {}))
        for source, ranking in sources.items():
            groups[source].append(ranking_metrics(
                [doc_id for doc_id, _score in ranking[:100]],
                case.relevant,
            ))
    return {
        source: average_metrics(rows)
        for source, rows in groups.items()
    }


def run_lodo(
    cases: Sequence[QueryCase],
    rows_by_case: dict[int, list[FeatureRow]],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    datasets = sorted({case.dataset for case in cases})
    folds = {}
    rng = random.Random(args.seed)
    for dataset in datasets:
        train_rows = []
        eval_cases = []
        eval_indices = []
        for index, case in enumerate(cases):
            if case.dataset == dataset:
                eval_indices.append(index)
                eval_cases.append(case)
            else:
                train_rows.extend(rows_by_case[index])
        rng.shuffle(train_rows)
        if args.max_train_rows_per_fold > 0:
            train_rows = train_rows[: args.max_train_rows_per_fold]
        model = train_model(
            train_rows,
            args=args,
            seed_offset=sum(ord(char) for char in dataset),
        )
        learned_by_local_index = {}
        for local_index, global_index in enumerate(eval_indices):
            learned_by_local_index[local_index] = rank_with_model(
                rows_by_case[global_index],
                model,
            )
        folds[dataset] = {
            'query_count': len(eval_cases),
            'rows_eval': sum(len(rows_by_case[index]) for index in eval_indices),
            'rows_train': len(train_rows),
            'sources': evaluate_source(eval_cases, learned_by_local_index),
        }
    return folds


def macro_from_folds(
    folds: dict[str, Any],
    source: str,
) -> dict[str, float]:
    return average_metrics([
        fold['sources'][source]
        for fold in folds.values()
        if source in fold['sources']
    ])


def format_metric(metrics: dict[str, float], key: str) -> str:
    return f'{metrics.get(key, 0.0):.4f}'


def write_report(payload: dict[str, Any], output_dir: Path) -> None:
    macro = payload['macro']
    lines = [
        '# ii42 M160 Doc-Level Adaptive Scorer Diagnostic',
        '',
        'This is a low-cost LODO diagnostic. It tests whether doc-level',
        'runtime-safe BM25/SAE features can beat the fixed B12 profiles.',
        'Dense is not used as a runtime feature.',
        '',
        f'- Rankings: `{payload["config"]["rankings"]}`',
        f'- Datasets: `{", ".join(payload["config"]["datasets"])}`',
        '',
        '## Macro',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    source_order = [
        'bm25',
        'sae',
        'bm25_sae_score_fusion',
        'residual_profile',
        'adaptive_direct',
        'adaptive_checkpoint_residual',
        'adaptive_two_band',
    ]
    for source in source_order:
        if source not in macro:
            continue
        metrics = macro[source]
        lines.append(
            f'| `{source}` | {format_metric(metrics, "recall@20")} | '
            f'{format_metric(metrics, "recall@100")} | '
            f'{format_metric(metrics, "mrr@20")} | '
            f'{format_metric(metrics, "ndcg@10")} | '
            f'{format_metric(metrics, "map@100")} |',
        )
    lines.extend([
        '',
        '## Fold Deltas Vs Checkpoint',
        '',
        '| Dataset | Best adaptive | dR@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    adaptive_sources = [
        'adaptive_direct',
        'adaptive_checkpoint_residual',
        'adaptive_two_band',
    ]
    for dataset, fold in sorted(payload['folds'].items()):
        sources = fold['sources']
        checkpoint = sources['bm25_sae_score_fusion']
        best_source = max(
            adaptive_sources,
            key=lambda source: (
                sources[source]['ndcg@10'],
                sources[source]['map@100'],
                sources[source]['mrr@20'],
            ),
        )
        best = sources[best_source]
        lines.append(
            f'| `{dataset}` | `{best_source}` | '
            f'{best["recall@100"] - checkpoint["recall@100"]:+.4f} | '
            f'{best["mrr@20"] - checkpoint["mrr@20"]:+.4f} | '
            f'{best["ndcg@10"] - checkpoint["ndcg@10"]:+.4f} | '
            f'{best["map@100"] - checkpoint["map@100"]:+.4f} |',
        )
    lines.append('')
    (output_dir / 'ii42_m160_doclevel_adaptive_scorer.md').write_text(
        '\n'.join(lines),
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    cases = load_cases(args)
    rows_by_case = {
        index: case_features(case, case_index=index)
        for index, case in enumerate(cases)
    }
    folds = run_lodo(cases, rows_by_case, args=args)
    sources = sorted({
        source
        for fold in folds.values()
        for source in fold['sources']
    })
    macro = {
        source: macro_from_folds(folds, source)
        for source in sources
    }
    payload = {
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'datasets': sorted({case.dataset for case in cases}),
            'query_count': len(cases),
            'row_count': sum(len(rows) for rows in rows_by_case.values()),
        },
        'folds': folds,
        'macro': macro,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / 'ii42_m160_doclevel_adaptive_scorer.json',
        payload,
    )
    write_report(payload, args.output_dir)
    print(json.dumps({'macro': macro}, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
