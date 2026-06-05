#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

import numpy as np


METRIC_KEYS = (
    'recall@20',
    'recall@100',
    'mrr@20',
    'ndcg@10',
    'map@100',
)

RUNTIME_SOURCES = (
    'bm25',
    'sae',
    'bm25_sae_score_fusion',
    'bm25_sae_calibrated_score_fusion',
)

CONTROL_SOURCES = (
    'dense',
    'bm25_dense_score_fusion',
)

LEARNED_SOURCES = (
    'counterfactual_direct',
    'counterfactual_residual',
    'counterfactual_two_band',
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
    dataset: str
    query_id: str
    doc_id: str
    relevant: int
    weight: float
    features: np.ndarray
    anchor: float
    anchor_member: bool
    bm25_member: bool
    sae_member: bool


@dataclass(frozen=True)
class MlpModel:
    mean: np.ndarray
    std: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float

    def logits(self, features: np.ndarray) -> np.ndarray:
        x = (features - self.mean) / self.std
        hidden = np.tanh(x @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Probe whether runtime-safe BM25/SAE/fusion features can fix '
            'full-corpus BM25+SAE admission and top-rank errors.'
        ),
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=360)
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--hidden', type=int, default=48)
    parser.add_argument('--lr', type=float, default=2.5e-3)
    parser.add_argument('--l2', type=float, default=1.0e-4)
    parser.add_argument('--seed', type=int, default=160141)
    parser.add_argument('--anchor-source', default='bm25_sae_score_fusion')
    parser.add_argument('--residual-scale', type=float, default=0.18)
    parser.add_argument('--admission-base', type=float, default=-0.12)
    parser.add_argument('--admission-scale', type=float, default=0.36)
    parser.add_argument('--positive-weight-cap', type=float, default=40.0)
    parser.add_argument('--bm25-only-positive-weight', type=float, default=3.0)
    parser.add_argument('--sae-lost-positive-weight', type=float, default=2.5)
    parser.add_argument('--score-low-positive-weight', type=float, default=2.0)
    parser.add_argument('--high-bm25-negative-weight', type=float, default=2.4)
    parser.add_argument('--anchor-top-negative-weight', type=float, default=1.8)
    parser.add_argument('--datasets', nargs='*')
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


def dataset_from_query_id(query_id: str) -> str:
    parts = query_id.split(':')
    if len(parts) >= 4 and parts[0] == 'beir15':
        return parts[1]
    if len(parts) >= 4 and parts[0] in {'m39', 'm60'}:
        if parts[1] == 'm39-trec-covid-broad-neighborhood':
            return 'trec-covid'
        return parts[1]
    return 'unknown'


def ranking_from_row(row: dict[str, Any], key: str) -> list[tuple[str, float]]:
    values = row.get(key) or []
    return [
        (str(doc_id), float(score))
        for doc_id, score in values
    ]


def load_cases(path: Path, datasets: set[str] | None) -> list[QueryCase]:
    cases: list[QueryCase] = []
    for row in read_jsonl(path):
        query_id = str(row['query_id'])
        dataset = str(row.get('dataset') or dataset_from_query_id(query_id))
        if datasets is not None and dataset not in datasets:
            continue
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        if not relevant:
            continue
        rankings = {
            source: ranking_from_row(row, source)
            for source in (*RUNTIME_SOURCES, *CONTROL_SOURCES)
            if row.get(source)
        }
        required = {'bm25', 'sae', 'bm25_sae_score_fusion'}
        if not required.issubset(rankings):
            continue
        cases.append(
            QueryCase(
                dataset=dataset,
                query_id=query_id,
                relevant=relevant,
                rankings=rankings,
            ),
        )
    return cases


def minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    low = min(values.values())
    high = max(values.values())
    if abs(high - low) < 1.0e-12:
        return {key: 1.0 for key in values}
    return {
        key: (value - low) / (high - low)
        for key, value in values.items()
    }


def rank_maps(
    ranking: Sequence[tuple[str, float]],
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    raw_scores = {doc_id: float(score) for doc_id, score in ranking}
    scores = minmax(raw_scores)
    rank_scores = {
        doc_id: 1.0 / math.log2(rank + 1.0)
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }
    positions = {
        doc_id: rank
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }
    return scores, rank_scores, positions


def score_stats(scores: dict[str, float]) -> tuple[float, float, float, float]:
    if not scores:
        return 0.0, 0.0, 0.0, 0.0
    ordered = np.array(sorted(scores.values(), reverse=True), dtype=np.float64)
    total = float(ordered.sum())
    probs = ordered / max(total, 1.0e-12)
    entropy = float(-(probs * np.log(probs + 1.0e-12)).sum())
    entropy /= max(1.0, math.log(len(probs) + 1.0e-12))
    return (
        float(ordered[0]),
        float(ordered[:5].mean()),
        float(ordered[:20].mean()),
        entropy,
    )


def feature_rows_for_case(
    case: QueryCase,
    *,
    case_index: int,
    args: argparse.Namespace,
) -> list[FeatureRow]:
    bm25_score, bm25_rank, bm25_pos = rank_maps(case.rankings['bm25'])
    sae_score, sae_rank, sae_pos = rank_maps(case.rankings['sae'])
    anchor_score, anchor_rank, anchor_pos = rank_maps(
        case.rankings[args.anchor_source],
    )
    calibrated_score, calibrated_rank, calibrated_pos = ({}, {}, {})
    if 'bm25_sae_calibrated_score_fusion' in case.rankings:
        calibrated_score, calibrated_rank, calibrated_pos = rank_maps(
            case.rankings['bm25_sae_calibrated_score_fusion'],
        )

    candidate_ids = set(bm25_score) | set(sae_score) | set(anchor_score)
    candidate_ids.update(calibrated_score)

    bm25_top1, bm25_top5, bm25_top20, bm25_entropy = score_stats(bm25_score)
    sae_top1, sae_top5, sae_top20, sae_entropy = score_stats(sae_score)
    overlap = len(set(bm25_score) & set(sae_score)) / max(
        1,
        len(set(bm25_score) | set(sae_score)),
    )

    rows: list[FeatureRow] = []
    for doc_id in sorted(candidate_ids):
        b = bm25_score.get(doc_id, 0.0)
        s = sae_score.get(doc_id, 0.0)
        a = anchor_score.get(doc_id, 0.0)
        c = calibrated_score.get(doc_id, 0.0)
        br = bm25_rank.get(doc_id, 0.0)
        sr = sae_rank.get(doc_id, 0.0)
        ar = anchor_rank.get(doc_id, 0.0)
        cr = calibrated_rank.get(doc_id, 0.0)
        bpos = bm25_pos.get(doc_id, 10**9)
        spos = sae_pos.get(doc_id, 10**9)
        apos = anchor_pos.get(doc_id, 10**9)
        cpos = calibrated_pos.get(doc_id, 10**9)
        bm25_member = doc_id in bm25_score
        sae_member = doc_id in sae_score
        anchor_member = doc_id in anchor_score
        only_bm25 = bm25_member and not sae_member
        only_sae = sae_member and not bm25_member
        both = bm25_member and sae_member
        relevant = 1 if doc_id in case.relevant else 0

        weight = 1.0
        if relevant and only_bm25:
            weight *= args.bm25_only_positive_weight
        if relevant and sae_member and not anchor_member:
            weight *= args.sae_lost_positive_weight
        if relevant and anchor_pos.get(doc_id, 10**9) > 20:
            weight *= args.score_low_positive_weight
        if not relevant and only_bm25 and bpos <= 20:
            weight *= args.high_bm25_negative_weight
        if not relevant and apos <= 20:
            weight *= args.anchor_top_negative_weight

        features = np.array(
            [
                b,
                s,
                a,
                c,
                br,
                sr,
                ar,
                cr,
                1.0 / bpos if bpos < 10**9 else 0.0,
                1.0 / spos if spos < 10**9 else 0.0,
                1.0 / apos if apos < 10**9 else 0.0,
                1.0 / cpos if cpos < 10**9 else 0.0,
                b * s,
                max(b, s),
                abs(b - s),
                b - s,
                s - b,
                1.0 if only_bm25 else 0.0,
                1.0 if only_sae else 0.0,
                1.0 if both else 0.0,
                1.0 if bpos <= 5 else 0.0,
                1.0 if bpos <= 20 else 0.0,
                1.0 if spos <= 5 else 0.0,
                1.0 if spos <= 20 else 0.0,
                1.0 if apos <= 20 else 0.0,
                bm25_top1,
                bm25_top5,
                bm25_top20,
                bm25_entropy,
                sae_top1,
                sae_top5,
                sae_top20,
                sae_entropy,
                overlap,
            ],
            dtype=np.float64,
        )
        rows.append(
            FeatureRow(
                case_index=case_index,
                dataset=case.dataset,
                query_id=case.query_id,
                doc_id=doc_id,
                relevant=relevant,
                weight=weight,
                features=features,
                anchor=a if anchor_member else -1.0,
                anchor_member=anchor_member,
                bm25_member=bm25_member,
                sae_member=sae_member,
            ),
        )
    return rows


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def train_mlp(
    rows: Sequence[FeatureRow],
    *,
    args: argparse.Namespace,
    seed: int,
) -> MlpModel:
    if not rows:
        raise ValueError('no rows to train')
    x = np.stack([row.features for row in rows]).astype(np.float64)
    y = np.array([row.relevant for row in rows], dtype=np.float64)
    row_weights = np.array([row.weight for row in rows], dtype=np.float64)

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1.0e-8, 1.0, std)
    x = (x - mean) / std

    positive = max(1.0, float(y.sum()))
    negative = max(1.0, float(y.size - y.sum()))
    pos_weight = min(args.positive_weight_cap, negative / positive)
    weights = np.where(y > 0.5, pos_weight, 1.0) * row_weights
    weights /= max(1.0e-8, float(weights.mean()))

    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, 0.05, size=(x.shape[1], args.hidden))
    b1 = np.zeros(args.hidden, dtype=np.float64)
    w2 = rng.normal(0.0, 0.05, size=args.hidden)
    b2 = 0.0

    # Adam keeps the probe stable across folds without a hyperparameter sweep.
    mw1 = np.zeros_like(w1)
    vw1 = np.zeros_like(w1)
    mb1 = np.zeros_like(b1)
    vb1 = np.zeros_like(b1)
    mw2 = np.zeros_like(w2)
    vw2 = np.zeros_like(w2)
    mb2 = 0.0
    vb2 = 0.0
    step = 0
    indices = np.arange(x.shape[0])
    batch_size = max(1, min(args.batch_size, x.shape[0]))
    for _epoch in range(args.epochs):
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            step += 1
            batch = indices[start:start + batch_size]
            xb = x[batch]
            yb = y[batch]
            wb = weights[batch]
            z1 = xb @ w1 + b1
            h = np.tanh(z1)
            logits = h @ w2 + b2
            pred = sigmoid(logits)
            denom = max(1.0e-8, float(wb.sum()))
            grad_logits = (pred - yb) * wb / denom

            grad_w2 = h.T @ grad_logits + args.l2 * w2
            grad_b2 = float(grad_logits.sum())
            grad_h = np.outer(grad_logits, w2)
            grad_z1 = grad_h * (1.0 - h * h)
            grad_w1 = xb.T @ grad_z1 + args.l2 * w1
            grad_b1 = grad_z1.sum(axis=0)

            w1, mw1, vw1 = adam_update(w1, grad_w1, mw1, vw1, step, args.lr)
            b1, mb1, vb1 = adam_update(b1, grad_b1, mb1, vb1, step, args.lr)
            w2, mw2, vw2 = adam_update(w2, grad_w2, mw2, vw2, step, args.lr)
            b2_arr, mb2_arr, vb2_arr = adam_update(
                np.array([b2]),
                np.array([grad_b2]),
                np.array([mb2]),
                np.array([vb2]),
                step,
                args.lr,
            )
            b2 = float(b2_arr[0])
            mb2 = float(mb2_arr[0])
            vb2 = float(vb2_arr[0])
    return MlpModel(mean=mean, std=std, w1=w1, b1=b1, w2=w2, b2=b2)


def adam_update(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step: int,
    lr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beta1 = 0.9
    beta2 = 0.999
    eps = 1.0e-8
    m = beta1 * m + (1.0 - beta1) * grad
    v = beta2 * v + (1.0 - beta2) * (grad * grad)
    mh = m / (1.0 - beta1**step)
    vh = v / (1.0 - beta2**step)
    param = param - lr * mh / (np.sqrt(vh) + eps)
    return param, m, v


def learned_rankings(
    rows: Sequence[FeatureRow],
    model: MlpModel,
    *,
    args: argparse.Namespace,
) -> dict[str, list[tuple[str, float]]]:
    if not rows:
        return {source: [] for source in LEARNED_SOURCES}
    x = np.stack([row.features for row in rows]).astype(np.float64)
    logits = model.logits(x)
    probs = sigmoid(logits)
    anchors = np.array([row.anchor for row in rows], dtype=np.float64)
    anchor_member = np.array([row.anchor_member for row in rows], dtype=bool)
    bm25 = np.array([row.features[0] for row in rows], dtype=np.float64)
    sae = np.array([row.features[1] for row in rows], dtype=np.float64)
    outside_base = np.maximum(bm25, sae)

    residual = anchors + args.residual_scale * np.tanh(logits)
    two_band = np.where(
        anchor_member,
        residual,
        args.admission_base
        + args.admission_scale * probs
        + 0.10 * outside_base,
    )
    values = {
        'counterfactual_direct': logits,
        'counterfactual_residual': residual,
        'counterfactual_two_band': two_band,
    }
    rankings: dict[str, list[tuple[str, float]]] = {}
    for source, scores in values.items():
        rankings[source] = sorted(
            [
                (row.doc_id, float(score))
                for row, score in zip(rows, scores)
            ],
            key=lambda item: (-item[1], item[0]),
        )[:args.top_k]
    return rankings


def ranking_metrics(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
) -> dict[str, float]:
    doc_ids = [doc_id for doc_id, _score in ranking[:100]]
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


def average_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRIC_KEYS}
    return {
        key: sum(row.get(key, 0.0) for row in rows) / len(rows)
        for key in METRIC_KEYS
    }


def metric_subset(metrics: dict[str, float]) -> dict[str, float]:
    return {
        key: float(metrics.get(key, 0.0))
        for key in METRIC_KEYS
    }


def evaluate_cases(
    cases: Sequence[QueryCase],
    rankings_by_case: dict[int, dict[str, list[tuple[str, float]]]],
) -> dict[str, dict[str, float]]:
    by_source: dict[str, list[dict[str, float]]] = defaultdict(list)
    for case_index, case in enumerate(cases):
        sources = {
            source: case.rankings[source]
            for source in (*RUNTIME_SOURCES, *CONTROL_SOURCES)
            if source in case.rankings
        }
        sources.update(rankings_by_case.get(case_index, {}))
        for source, ranking in sources.items():
            by_source[source].append(ranking_metrics(ranking, case.relevant))
    return {
        source: metric_subset(average_metrics(rows))
        for source, rows in by_source.items()
    }


def oracle_pool_metric(
    cases: Sequence[QueryCase],
    rows_by_case: dict[int, list[FeatureRow]],
    *,
    top_k: int,
) -> dict[str, float]:
    metrics = []
    for case_index, case in enumerate(cases):
        ranking = sorted(
            [
                (row.doc_id, 1.0 if row.doc_id in case.relevant else 0.0)
                for row in rows_by_case[case_index]
            ],
            key=lambda item: (-item[1], item[0]),
        )[:top_k]
        metrics.append(ranking_metrics(ranking, case.relevant))
    return metric_subset(average_metrics(metrics))


def run_lodo(
    cases: Sequence[QueryCase],
    rows_by_case: dict[int, list[FeatureRow]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    datasets = sorted({case.dataset for case in cases})
    rng = random.Random(args.seed)
    for dataset in datasets:
        train_rows = []
        eval_cases = []
        eval_global_indices = []
        for case_index, case in enumerate(cases):
            if case.dataset == dataset:
                eval_global_indices.append(case_index)
                eval_cases.append(case)
            else:
                train_rows.extend(rows_by_case[case_index])
        rng.shuffle(train_rows)
        print(
            '[counterfactual_ranker] '
            f'fold={dataset} train_rows={len(train_rows)} '
            f'eval_queries={len(eval_cases)}',
            flush=True,
        )
        model = train_mlp(
            train_rows,
            args=args,
            seed=args.seed + sum(ord(ch) for ch in dataset),
        )
        learned_global: dict[int, dict[str, list[tuple[str, float]]]] = {}
        for global_index in eval_global_indices:
            learned_global[global_index] = learned_rankings(
                rows_by_case[global_index],
                model,
                args=args,
            )
        remapped = {
            local_index: learned_global[global_index]
            for local_index, global_index in enumerate(eval_global_indices)
        }
        local_rows = {
            local_index: rows_by_case[global_index]
            for local_index, global_index in enumerate(eval_global_indices)
        }
        metrics = evaluate_cases(eval_cases, remapped)
        metrics['oracle_pool'] = oracle_pool_metric(
            eval_cases,
            local_rows,
            top_k=args.top_k,
        )
        folds[dataset] = {
            'query_count': len(eval_cases),
            'rows_eval': sum(len(rows_by_case[i]) for i in eval_global_indices),
            'rows_train': len(train_rows),
            'sources': metrics,
        }
    return folds


def macro_from_folds(
    folds: dict[str, Any],
    source: str,
) -> dict[str, float]:
    rows = [
        fold['sources'][source]
        for fold in folds.values()
        if source in fold['sources']
    ]
    return metric_subset(average_metrics(rows))


def category_summary(
    cases: Sequence[QueryCase],
    rows_by_case: dict[int, list[FeatureRow]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    counters: dict[str, int] = defaultdict(int)
    query_counters: dict[str, int] = defaultdict(int)
    for case_index, case in enumerate(cases):
        rows = rows_by_case[case_index]
        anchor_docs = {doc_id for doc_id, _score in case.rankings[args.anchor_source]}
        bm25_docs = {doc_id for doc_id, _score in case.rankings['bm25']}
        sae_docs = {doc_id for doc_id, _score in case.rankings['sae']}
        query_flags: set[str] = set()
        for row in rows:
            if row.relevant:
                counters['relevant_in_runtime_pool'] += 1
                if row.doc_id in bm25_docs and row.doc_id not in sae_docs:
                    counters['bm25_only_positive'] += 1
                    query_flags.add('bm25_only_positive')
                if row.doc_id in sae_docs and row.doc_id not in anchor_docs:
                    counters['sae_positive_lost_by_fusion'] += 1
                    query_flags.add('sae_positive_lost_by_fusion')
                if row.doc_id in anchor_docs:
                    rank = [
                        doc_id
                        for doc_id, _score in case.rankings[args.anchor_source]
                    ].index(row.doc_id) + 1
                    if rank > 20:
                        counters['candidate_hit_score_low'] += 1
                        query_flags.add('candidate_hit_score_low')
            elif row.bm25_member and not row.sae_member:
                counters['bm25_only_negative'] += 1
        for flag in query_flags:
            query_counters[f'query_with_{flag}'] += 1
    return {
        'doc_counters': dict(sorted(counters.items())),
        'query_counters': dict(sorted(query_counters.items())),
    }


def format_metric(metrics: dict[str, float], key: str) -> str:
    return f'{metrics.get(key, 0.0):.4f}'


def write_report(payload: dict[str, Any], output_dir: Path) -> None:
    macro = payload['macro']
    lines = [
        '# ii42 M160 Counterfactual Ranker Probe',
        '',
        'This is a diagnostic-only LODO probe over flat full-corpus ranking',
        'artifacts. It uses only runtime-safe BM25/SAE/fusion features and',
        'qrels labels; dense and BM25+dense are controls, not runtime inputs.',
        '',
        f'- Rankings: `{payload["config"]["rankings"]}`',
        f'- Query count: `{payload["config"]["query_count"]}`',
        f'- Row count: `{payload["config"]["row_count"]}`',
        f'- Datasets: `{", ".join(payload["config"]["datasets"])}`',
        '',
        '## Macro Metrics',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    source_order = [
        'bm25',
        'sae',
        'bm25_sae_score_fusion',
        'counterfactual_direct',
        'counterfactual_residual',
        'counterfactual_two_band',
        'dense',
        'bm25_dense_score_fusion',
        'oracle_pool',
    ]
    for source in source_order:
        if source not in macro:
            continue
        row = macro[source]
        lines.append(
            f'| `{source}` | {format_metric(row, "recall@20")} | '
            f'{format_metric(row, "recall@100")} | '
            f'{format_metric(row, "mrr@20")} | '
            f'{format_metric(row, "ndcg@10")} | '
            f'{format_metric(row, "map@100")} |',
        )

    learned = [
        source for source in LEARNED_SOURCES
        if source in macro
    ]
    best = max(
        learned,
        key=lambda source: (
            macro[source]['ndcg@10'],
            macro[source]['map@100'],
            macro[source]['recall@100'],
        ),
    )
    current = macro['bm25_sae_score_fusion']
    dense = macro.get('bm25_dense_score_fusion') or macro.get('dense', {})
    lines.extend([
        '',
        '## Decision Signals',
        '',
        f'- Best learned source: `{best}`.',
        f'- Best learned vs current NDCG delta: '
        f'`{macro[best]["ndcg@10"] - current["ndcg@10"]:+.4f}`.',
        f'- Best learned vs current MAP delta: '
        f'`{macro[best]["map@100"] - current["map@100"]:+.4f}`.',
        f'- Best learned vs current R@100 delta: '
        f'`{macro[best]["recall@100"] - current["recall@100"]:+.4f}`.',
        f'- Best learned vs BM25+dense NDCG delta: '
        f'`{macro[best]["ndcg@10"] - dense.get("ndcg@10", 0.0):+.4f}`.',
        '',
        '## Counterfactual Surface',
        '',
        '```json',
        json.dumps(payload['category_summary'], indent=2, sort_keys=True),
        '```',
        '',
        '## Dataset Deltas',
        '',
        '| Dataset | Best learned | R@100-current | NDCG-current | '
        'MAP-current | NDCG-BM25+dense | Oracle R@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, fold in sorted(payload['folds'].items()):
        sources = fold['sources']
        dataset_best = max(
            [source for source in LEARNED_SOURCES if source in sources],
            key=lambda source: (
                sources[source]['ndcg@10'],
                sources[source]['map@100'],
                sources[source]['recall@100'],
            ),
        )
        learned_row = sources[dataset_best]
        current_row = sources['bm25_sae_score_fusion']
        dense_row = sources.get('bm25_dense_score_fusion', {})
        oracle = sources['oracle_pool']
        lines.append(
            f'| `{dataset}` | `{dataset_best}` | '
            f'{learned_row["recall@100"] - current_row["recall@100"]:+.4f} | '
            f'{learned_row["ndcg@10"] - current_row["ndcg@10"]:+.4f} | '
            f'{learned_row["map@100"] - current_row["map@100"]:+.4f} | '
            f'{learned_row["ndcg@10"] - dense_row.get("ndcg@10", 0.0):+.4f} | '
            f'{oracle["recall@100"]:.4f} |',
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If this probe beats current BM25+SAE on held-out datasets, the',
        '  counterfactual surface is informative and should be distilled into',
        '  the main model or a production-safe scoring head.',
        '- If it fails while oracle_pool has headroom, the current runtime-safe',
        '  features are insufficient; rebuild richer rows before further',
        '  training.',
        '- If oracle_pool is close to current BM25+SAE, the remaining gap is',
        '  representation/candidate coverage, not admission scoring.',
    ])
    (output_dir / 'ii42-m160-counterfactual-ranker-report.md').write_text(
        '\n'.join(lines) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    selected = set(args.datasets) if args.datasets else None
    cases = load_cases(args.rankings, selected)
    datasets = sorted({case.dataset for case in cases})
    if len(datasets) < 2:
        raise SystemExit('at least two datasets are required for LODO')
    rows_by_case = {
        index: feature_rows_for_case(
            case,
            case_index=index,
            args=args,
        )
        for index, case in enumerate(cases)
    }
    print(
        '[counterfactual_ranker] '
        f'cases={len(cases)} datasets={len(datasets)} '
        f'rows={sum(len(rows) for rows in rows_by_case.values())}',
        flush=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds = run_lodo(cases, rows_by_case, args)
    source_names = sorted({
        source
        for fold in folds.values()
        for source in fold['sources']
    })
    macro = {
        source: macro_from_folds(folds, source)
        for source in source_names
    }
    payload = {
        'category_summary': category_summary(cases, rows_by_case, args),
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'datasets': datasets,
            'query_count': len(cases),
            'row_count': sum(len(rows) for rows in rows_by_case.values()),
        },
        'folds': folds,
        'macro': macro,
    }
    write_json(args.output_dir / 'm160_counterfactual_ranker.json', payload)
    write_report(payload, args.output_dir)
    print(json.dumps({'macro': macro}, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
