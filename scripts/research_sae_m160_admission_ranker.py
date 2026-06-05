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

RUNTIME_SOURCES = (
    'bm25',
    'sae',
    'bm25_sae_score_fusion',
    'bm25_sae_policy_fixed_balanced_residual_w0.5_bm25top100',
    'bm25_sae_policy_fixed_recall_excess_w0.3_bm25top100',
    'bm25_sae_policy_fixed_r20_residual_w0.75_bm25top50',
)

CONTROL_SOURCES = (
    'dense',
    'bm25_dense_score_fusion',
)

LEARNED_POLICIES = (
    'm160_admission_direct',
    'm160_admission_residual',
    'm160_admission_two_band',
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
    fixed_member: bool
    bm25_member: bool
    sae_member: bool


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
            'Train a runtime-safe M160 admission/ranking probe from existing '
            'official BM25/SAE ranking artifacts. Dense is evaluation-only.'
        ),
    )
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', default='all-test')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', nargs='*')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=700)
    parser.add_argument('--lr', type=float, default=0.14)
    parser.add_argument('--l2', type=float, default=7.5e-4)
    parser.add_argument('--seed', type=int, default=16091)
    parser.add_argument('--anchor-source', default='bm25_sae_score_fusion')
    parser.add_argument('--residual-scale', type=float, default=0.18)
    parser.add_argument('--admission-base', type=float, default=-0.06)
    parser.add_argument('--admission-scale', type=float, default=0.24)
    parser.add_argument('--outside-base-scale', type=float, default=0.70)
    parser.add_argument('--bm25-only-positive-weight', type=float, default=2.4)
    parser.add_argument('--sae-lost-positive-weight', type=float, default=1.8)
    parser.add_argument('--bm25-top-negative-weight', type=float, default=1.7)
    parser.add_argument('--fixed-top-negative-weight', type=float, default=1.4)
    parser.add_argument(
        '--max-train-rows-per-fold',
        type=int,
        default=0,
        help='Optional canary row cap. Zero keeps all training rows.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m160_admission_ranker] {message}', file=sys.stderr, flush=True)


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


def ranking_from_row(row: dict[str, Any], key: str) -> list[tuple[str, float]]:
    return [
        (str(doc_id), float(score))
        for doc_id, score in row.get(key, [])
    ]


def discover_datasets(root: Path, split: str) -> list[str]:
    split_root = root / split
    if not split_root.exists():
        return []
    datasets = []
    for path in sorted(split_root.iterdir()):
        rankings = path / 'eval' / 'm110_full_corpus_rankings.jsonl'
        if rankings.exists():
            datasets.append(path.name)
    return datasets


def load_cases(
    root: Path,
    split: str,
    datasets: Sequence[str],
) -> list[QueryCase]:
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
                source: ranking_from_row(row, source)
                for source in (*RUNTIME_SOURCES, *CONTROL_SOURCES)
                if source in row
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
    low = min(values.values())
    high = max(values.values())
    if abs(high - low) < 1.0e-12:
        return {key: 1.0 for key in values}
    return {
        key: (value - low) / (high - low)
        for key, value in values.items()
    }


def rank_score_maps(
    ranking: Sequence[tuple[str, float]],
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    raw_scores = {doc_id: float(score) for doc_id, score in ranking}
    scores = minmax(raw_scores)
    ranks = {
        doc_id: 1.0 / math.log2(rank + 1.0)
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }
    rank_positions = {
        doc_id: rank
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }
    return scores, ranks, rank_positions


def score_stats(scores: dict[str, float]) -> tuple[float, float, float]:
    if not scores:
        return 0.0, 0.0, 0.0
    ordered = sorted(scores.values(), reverse=True)
    top1 = ordered[0]
    top5 = float(np.mean(ordered[:5])) if len(ordered) >= 5 else top1
    top20 = float(np.mean(ordered[:20])) if len(ordered) >= 20 else top5
    return top1, top5, top20


def feature_rows_for_case(
    case: QueryCase,
    *,
    case_index: int,
    anchor_source: str,
    args: argparse.Namespace,
) -> list[FeatureRow]:
    bm25_score, bm25_rank, bm25_pos = rank_score_maps(case.rankings['bm25'])
    sae_score, sae_rank, sae_pos = rank_score_maps(case.rankings['sae'])
    anchor_score, anchor_rank, anchor_pos = rank_score_maps(
        case.rankings[anchor_source],
    )
    fixed_policy_scores = []
    fixed_policy_ranks = []
    for source in RUNTIME_SOURCES:
        if source in ('bm25', 'sae', anchor_source):
            continue
        if source not in case.rankings:
            continue
        source_score, source_rank, _source_pos = rank_score_maps(
            case.rankings[source],
        )
        fixed_policy_scores.append(source_score)
        fixed_policy_ranks.append(source_rank)

    candidate_ids = set(bm25_score) | set(sae_score) | set(anchor_score)
    for score_map in fixed_policy_scores:
        candidate_ids.update(score_map)

    bm25_top1, bm25_top5, bm25_top20 = score_stats(bm25_score)
    sae_top1, sae_top5, sae_top20 = score_stats(sae_score)
    query_both = len(set(bm25_score) & set(sae_score)) / max(
        1,
        len(set(bm25_score) | set(sae_score)),
    )

    rows: list[FeatureRow] = []
    for doc_id in sorted(candidate_ids):
        b = bm25_score.get(doc_id, 0.0)
        s = sae_score.get(doc_id, 0.0)
        a = anchor_score.get(doc_id, 0.0)
        br = bm25_rank.get(doc_id, 0.0)
        sr = sae_rank.get(doc_id, 0.0)
        ar = anchor_rank.get(doc_id, 0.0)
        bm25_member = doc_id in bm25_score
        sae_member = doc_id in sae_score
        fixed_member = doc_id in anchor_score
        only_bm25 = bm25_member and not sae_member
        only_sae = sae_member and not bm25_member
        both = bm25_member and sae_member
        best_fixed_score = max(
            [a] + [score_map.get(doc_id, 0.0) for score_map in fixed_policy_scores],
        )
        best_fixed_rank = max(
            [ar] + [rank_map.get(doc_id, 0.0) for rank_map in fixed_policy_ranks],
        )
        bm25_top20 = bm25_pos.get(doc_id, 10**9) <= 20
        fixed_top20 = anchor_pos.get(doc_id, 10**9) <= 20
        relevant = 1 if doc_id in case.relevant else 0
        weight = 1.0
        if relevant and only_bm25:
            weight *= args.bm25_only_positive_weight
        if relevant and sae_member and not fixed_member:
            weight *= args.sae_lost_positive_weight
        if not relevant and only_bm25 and bm25_top20:
            weight *= args.bm25_top_negative_weight
        if not relevant and fixed_top20:
            weight *= args.fixed_top_negative_weight

        features = np.array(
            [
                b,
                s,
                a,
                br,
                sr,
                ar,
                b * s,
                max(b, s),
                abs(b - s),
                1.0 if only_bm25 else 0.0,
                1.0 if only_sae else 0.0,
                1.0 if both else 0.0,
                best_fixed_score,
                best_fixed_rank,
                b - s,
                s - b,
                bm25_top1,
                bm25_top5,
                bm25_top20,
                sae_top1,
                sae_top5,
                sae_top20,
                query_both,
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
                anchor=a if fixed_member else -1.0,
                fixed_member=fixed_member,
                bm25_member=bm25_member,
                sae_member=sae_member,
            ),
        )
    return rows


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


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
    weights_in = np.array([row.weight for row in rows], dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1.0e-8, 1.0, std)
    x = (x - mean) / std

    positive = max(1.0, float(y.sum()))
    negative = max(1.0, float(y.size - y.sum()))
    sample_weight = np.where(y > 0.5, negative / positive, 1.0)
    sample_weight *= weights_in
    sample_weight /= max(1.0e-8, float(sample_weight.mean()))

    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.01, size=x.shape[1])
    bias = 0.0
    denom = float(sample_weight.sum())
    for _epoch in range(epochs):
        pred = sigmoid(x @ weights + bias)
        residual = (pred - y) * sample_weight
        grad_w = (x.T @ residual) / denom + l2 * weights
        grad_b = float(residual.sum() / denom)
        weights -= lr * grad_w
        bias -= lr * grad_b
    return LinearModel(mean=mean, std=std, weights=weights, bias=bias)


def learned_scores(
    rows: Sequence[FeatureRow],
    model: LinearModel,
    *,
    args: argparse.Namespace,
) -> dict[str, list[tuple[str, float]]]:
    if not rows:
        return {policy: [] for policy in LEARNED_POLICIES}
    features = np.stack([row.features for row in rows]).astype(np.float64)
    logits = model.logits(features)
    probs = sigmoid(logits)
    direct = logits
    anchors = np.array([row.anchor for row in rows], dtype=np.float64)
    fixed_mask = np.array([row.fixed_member for row in rows], dtype=bool)
    bm25 = np.array([row.features[0] for row in rows], dtype=np.float64)
    sae = np.array([row.features[1] for row in rows], dtype=np.float64)
    outside_base = args.outside_base_scale * np.maximum(bm25, sae)

    residual = anchors + args.residual_scale * np.tanh(logits)
    two_band = np.where(
        fixed_mask,
        residual,
        args.admission_base
        + args.admission_scale * probs
        + 0.15 * outside_base,
    )

    values = {
        'm160_admission_direct': direct,
        'm160_admission_residual': residual,
        'm160_admission_two_band': two_band,
    }
    return {
        policy: sorted(
            [
                (row.doc_id, float(score))
                for row, score in zip(rows, scores)
            ],
            key=lambda item: item[1],
            reverse=True,
        )[: args.top_k]
        for policy, scores in values.items()
    }


def rank_doc_ids(
    ranking: Sequence[tuple[str, float]],
    *,
    top_k: int,
) -> list[str]:
    return [doc_id for doc_id, _score in ranking[:top_k]]


def ranking_metrics(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
) -> dict[str, float]:
    doc_ids = rank_doc_ids(ranking, top_k=100)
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
        rows = rows_by_case[case_index]
        ranking = sorted(
            [
                (row.doc_id, 1.0 if row.doc_id in case.relevant else 0.0)
                for row in rows
            ],
            key=lambda item: (-item[1], item[0]),
        )[:top_k]
        metrics.append(ranking_metrics(ranking, case.relevant))
    return metric_subset(average_metrics(metrics))


def run_lodo(
    cases: Sequence[QueryCase],
    *,
    rows_by_case: dict[int, list[FeatureRow]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    datasets = sorted({case.dataset for case in cases})
    folds: dict[str, Any] = {}
    rng = random.Random(args.seed)
    for dataset in datasets:
        train_rows: list[FeatureRow] = []
        eval_cases = []
        eval_indices = []
        for case_index, case in enumerate(cases):
            if case.dataset == dataset:
                eval_cases.append(case)
                eval_indices.append(case_index)
            else:
                train_rows.extend(rows_by_case[case_index])
        rng.shuffle(train_rows)
        if args.max_train_rows_per_fold > 0:
            train_rows = train_rows[: args.max_train_rows_per_fold]
        log(
            f'fold={dataset} train_rows={len(train_rows)} '
            f'eval_queries={len(eval_cases)} epochs={args.epochs}',
        )
        model = train_linear_model(
            train_rows,
            epochs=args.epochs,
            lr=args.lr,
            l2=args.l2,
            seed=args.seed + sum(ord(ch) for ch in dataset),
        )
        learned_by_case: dict[int, dict[str, list[tuple[str, float]]]] = {}
        for case_index in eval_indices:
            learned_by_case[case_index] = learned_scores(
                rows_by_case[case_index],
                model,
                args=args,
            )
        eval_case_by_local_index = {
            index: case_index
            for index, case_index in enumerate(eval_indices)
        }
        remapped_learned = {
            local_index: learned_by_case[global_index]
            for local_index, global_index in eval_case_by_local_index.items()
        }
        local_rows_by_case = {
            local_index: rows_by_case[global_index]
            for local_index, global_index in eval_case_by_local_index.items()
        }
        metrics = evaluate_cases(eval_cases, remapped_learned)
        metrics['oracle_pool'] = oracle_pool_metric(
            eval_cases,
            local_rows_by_case,
            top_k=args.top_k,
        )
        folds[dataset] = {
            'feature_count': int(model.weights.shape[0]),
            'model_bias': float(model.bias),
            'model_weights': model.weights.tolist(),
            'query_count': len(eval_cases),
            'rows_train': len(train_rows),
            'rows_eval': sum(len(rows_by_case[index]) for index in eval_indices),
            'sources': metrics,
        }
        best = max(
            (
                source for source in LEARNED_POLICIES
                if source in metrics
            ),
            key=lambda source: (
                metrics[source]['ndcg@10'],
                metrics[source]['map@100'],
                metrics[source]['recall@100'],
            ),
        )
        log(
            f'fold={dataset} best={best} '
            f'r100={metrics[best]["recall@100"]:.4f} '
            f'ndcg={metrics[best]["ndcg@10"]:.4f}',
        )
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


def format_metric(metrics: dict[str, float], key: str) -> str:
    return f'{metrics.get(key, 0.0):.4f}'


def write_report(payload: dict[str, Any], output_dir: Path) -> None:
    macro = payload['macro']
    lines = [
        '# ii42 M160 Admission Ranker Report',
        '',
        'This is a Stage-C/admission probe over existing official BEIR',
        'full-corpus ranking artifacts. It does not use dense features at',
        'runtime; dense and BM25+dense are controls only.',
        '',
        f'- Root: `{payload["config"]["root"]}`',
        f'- Split: `{payload["config"]["split"]}`',
        f'- Anchor source: `{payload["config"]["anchor_source"]}`',
        f'- Datasets: `{", ".join(payload["config"]["datasets"])}`',
        f'- LODO folds: `{len(payload["folds"])}`',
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
        'm160_admission_direct',
        'm160_admission_residual',
        'm160_admission_two_band',
        'dense',
        'bm25_dense_score_fusion',
        'oracle_pool',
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

    best_source = max(
        (
            source for source in LEARNED_POLICIES
            if source in macro
        ),
        key=lambda source: (
            macro[source]['ndcg@10'],
            macro[source]['map@100'],
            macro[source]['recall@100'],
        ),
    )
    fixed = macro.get('bm25_sae_score_fusion', {})
    best = macro[best_source]
    dense = macro.get('bm25_dense_score_fusion') or macro.get('dense', {})
    lines.extend([
        '',
        '## Decision Signals',
        '',
        f'- Best learned policy: `{best_source}`.',
        f'- Best learned vs current BM25+SAE NDCG delta: '
        f'`{best["ndcg@10"] - fixed.get("ndcg@10", 0.0):+.4f}`.',
        f'- Best learned vs BM25+dense NDCG delta: '
        f'`{best["ndcg@10"] - dense.get("ndcg@10", 0.0):+.4f}`.',
        f'- Best learned vs current BM25+SAE R@100 delta: '
        f'`{best["recall@100"] - fixed.get("recall@100", 0.0):+.4f}`.',
        '',
        '## Dataset Deltas',
        '',
        '| Dataset | Best learned | R@100 - current | NDCG - current | '
        'MAP - current | NDCG - BM25+dense | Oracle pool R@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, fold in sorted(payload['folds'].items()):
        sources = fold['sources']
        dataset_best_source = max(
            (
                source for source in LEARNED_POLICIES
                if source in sources
            ),
            key=lambda source: (
                sources[source]['ndcg@10'],
                sources[source]['map@100'],
                sources[source]['recall@100'],
            ),
        )
        learned = sources[dataset_best_source]
        current = sources['bm25_sae_score_fusion']
        dense_fusion = sources.get('bm25_dense_score_fusion', {})
        oracle = sources['oracle_pool']
        lines.append(
            f'| `{dataset}` | `{dataset_best_source}` | '
            f'{learned["recall@100"] - current["recall@100"]:+.4f} | '
            f'{learned["ndcg@10"] - current["ndcg@10"]:+.4f} | '
            f'{learned["map@100"] - current["map@100"]:+.4f} | '
            f'{learned["ndcg@10"] - dense_fusion.get("ndcg@10", 0.0):+.4f} | '
            f'{oracle["recall@100"]:.4f} |',
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If learned admission improves over current BM25+SAE but remains',
        '  below BM25+dense, runtime admission is useful but insufficient.',
        '- If oracle pool is also below BM25+dense, the blocker is semantic',
        '  coverage and Stage-B atom training must change.',
        '- If oracle pool has headroom but learned admission cannot capture it,',
        '  the next step is supervised admission/ranking with deeper query',
        '  context, not scalar fusion.',
    ])
    (output_dir / 'ii42-m160-admission-ranker-report.md').write_text(
        '\n'.join(lines) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    datasets = args.datasets or discover_datasets(args.root, args.split)
    if not datasets:
        raise SystemExit(f'no datasets found under {args.root / args.split}')
    cases = load_cases(args.root, args.split, datasets)
    if len({case.dataset for case in cases}) < 2:
        raise SystemExit('at least two datasets are required for LODO')
    log(f'loaded cases={len(cases)} datasets={len(set(case.dataset for case in cases))}')
    rows_by_case = {
        case_index: feature_rows_for_case(
            case,
            case_index=case_index,
            anchor_source=args.anchor_source,
            args=args,
        )
        for case_index, case in enumerate(cases)
    }
    log(f'feature rows={sum(len(rows) for rows in rows_by_case.values())}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds = run_lodo(cases, rows_by_case=rows_by_case, args=args)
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
    write_json(args.output_dir / 'm160_admission_ranker.json', payload)
    write_report(payload, args.output_dir)
    print(json.dumps({'macro': macro}, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
