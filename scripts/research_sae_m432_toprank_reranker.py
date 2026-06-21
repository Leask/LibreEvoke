#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from research_sae_m310_candidate_scorer import candidate_features
from research_sae_m310_policy_oracle import build_policy_scores, objective
from research_sae_m310_surface_taxonomy import (
    rank,
    ranking_metrics,
    read_jsonl,
    source_scores_for_row,
    surface_files,
    write_json,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
BASELINE_POLICIES = (
    'bm25',
    'sae',
    'latent_binary_bm25',
    'bm25_plus_latent_binary_bm25_additive_w0p35',
    'bm25_plus_latent_binary_bm25_additive_w0p5',
    'lin_latent1_bm250p75_sae1',
    'lin_latent1p25_bm250p75_sae0p5',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a pairwise top-rank reranker on M310 surfaces.',
    )
    parser.add_argument('--train-surface-root', type=Path, action='append')
    parser.add_argument('--validation-surface-root', type=Path, action='append')
    parser.add_argument('--old-scifact-surface-root', type=Path)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--lr', type=float, default=0.08)
    parser.add_argument('--l2', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hard-negatives-per-query', type=int, default=48)
    parser.add_argument(
        '--baseline-policy',
        default='lin_latent1_bm250p75_sae1',
        choices=BASELINE_POLICIES,
    )
    parser.add_argument('--gap-weight', type=float, default=4.0)
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def iter_rows(roots: Sequence[Path] | None) -> Iterable[tuple[Path, dict[str, Any]]]:
    if not roots:
        return
    for root in roots:
        for path in surface_files(root):
            for row in read_jsonl(path):
                yield path, row


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
        for metric in METRICS
    }


def first_positive_rank(
    doc_ids: Sequence[str],
    scores: Sequence[float],
    relevant: set[str],
    *,
    top_k: int,
) -> int | None:
    for index, (doc_id, _score) in enumerate(
        rank(doc_ids, scores, top_k=top_k),
        start=1,
    ):
        if doc_id in relevant:
            return index
    return None


def load_old_scifact_ranks(
    root: Path | None,
    *,
    args: argparse.Namespace,
) -> dict[str, int | None]:
    if root is None:
        return {}
    output: dict[str, int | None] = {}
    for path, row in iter_rows([root]):
        query_id = str(row.get('query_id') or '')
        relevant = set(str(value) for value in row.get('relevant') or [])
        if not query_id or not relevant:
            continue
        doc_ids, source_scores = source_scores_for_row(
            row,
            args=args,
            row_path=f'old-scifact:{query_id}',
        )
        policies = build_policy_scores(
            bm25_scores=source_scores['bm25'],
            sae_scores=source_scores['sae'],
            source_scores=source_scores,
        )
        output[query_id] = first_positive_rank(
            doc_ids,
            policies['lin_latent1_bm250p75_sae1'],
            relevant,
            top_k=args.top_k,
        )
    return output


def load_examples(
    roots: Sequence[Path] | None,
    *,
    args: argparse.Namespace,
    old_scifact_ranks: dict[str, int | None] | None = None,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    old_scifact_ranks = old_scifact_ranks or {}
    for path, row in iter_rows(roots):
        candidates = row.get('candidates') or []
        relevant = set(str(value) for value in row.get('relevant') or [])
        if not candidates or not relevant:
            continue
        dataset = str(row.get('dataset') or path.parent.name)
        query_id = str(row.get('query_id') or '')
        row_path = f'{dataset}:{query_id}:{len(examples)}'
        doc_ids, source_scores = source_scores_for_row(
            row,
            args=args,
            row_path=row_path,
        )
        policies = build_policy_scores(
            bm25_scores=source_scores['bm25'],
            sae_scores=source_scores['sae'],
            source_scores=source_scores,
        )
        features = candidate_features(
            bm25=source_scores['bm25'],
            sae=source_scores['sae'],
            latent=source_scores['latent_binary_bm25'],
            posting=source_scores['posting_score'],
        )
        current_rank = first_positive_rank(
            doc_ids,
            policies[args.baseline_policy],
            relevant,
            top_k=args.top_k,
        )
        old_rank = old_scifact_ranks.get(query_id)
        is_old_good_new_bad = (
            dataset == 'scifact'
            and old_rank is not None
            and old_rank <= 3
            and (current_rank is None or current_rank > 3)
        )
        examples.append({
            'dataset': dataset,
            'query_id': query_id,
            'doc_ids': doc_ids,
            'features': features,
            'policies': policies,
            'relevant': relevant,
            'old_good_new_bad': is_old_good_new_bad,
        })
    return examples


def normalize_examples(
    train_examples: Sequence[dict[str, Any]],
    validation_examples: Sequence[dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    train_matrix = np.vstack([row['features'] for row in train_examples])
    mean = train_matrix.mean(axis=0)
    std = train_matrix.std(axis=0)
    std[std < 1.0e-6] = 1.0
    train_features = [(row['features'] - mean) / std for row in train_examples]
    validation_features = [
        (row['features'] - mean) / std
        for row in validation_examples
    ]
    return train_features, validation_features, mean, std


def build_pairwise_matrix(
    examples: Sequence[dict[str, Any]],
    features: Sequence[np.ndarray],
    *,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    diffs: list[np.ndarray] = []
    weights: list[float] = []
    diagnostics = {
        'train_rows': len(examples),
        'pair_count': 0,
        'positive_count': 0,
        'gap_rows': 0,
        'dataset_rows': dict(Counter(row['dataset'] for row in examples)),
    }
    for row, row_features in zip(examples, features):
        y = np.asarray(
            [doc_id in row['relevant'] for doc_id in row['doc_ids']],
            dtype=bool,
        )
        positive_indices = np.flatnonzero(y)
        negative_indices = np.flatnonzero(~y)
        if len(positive_indices) == 0 or len(negative_indices) == 0:
            continue
        diagnostics['positive_count'] += int(len(positive_indices))
        if row['old_good_new_bad']:
            diagnostics['gap_rows'] += 1
        baseline_scores = np.asarray(row['policies'][args.baseline_policy])
        hard_order = negative_indices[
            np.argsort(-baseline_scores[negative_indices])
        ]
        hard = hard_order[:args.hard_negatives_per_query]
        row_weight = args.gap_weight if row['old_good_new_bad'] else 1.0
        for pos_index in positive_indices:
            pos_features = row_features[pos_index]
            for neg_index in hard:
                diffs.append(pos_features - row_features[neg_index])
                weights.append(row_weight)
    if not diffs:
        raise ValueError('no pairwise training examples')
    diagnostics['pair_count'] = len(diffs)
    return (
        np.vstack(diffs).astype(np.float64),
        np.asarray(weights, dtype=np.float64),
        diagnostics,
    )


def fit_pairwise(
    diffs: np.ndarray,
    weights: np.ndarray,
    *,
    epochs: int,
    lr: float,
    l2: float,
) -> np.ndarray:
    weights = weights / max(1.0e-12, weights.mean())
    coef = np.zeros(diffs.shape[1], dtype=np.float64)
    for _epoch in range(epochs):
        logits = np.clip(diffs @ coef, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(logits))
        grad = -((diffs.T @ (probs * weights)) / len(diffs)) + l2 * coef
        coef -= lr * grad
    return coef


def evaluate(
    examples: Sequence[dict[str, Any]],
    features: Sequence[np.ndarray],
    *,
    coef: np.ndarray,
    top_k: int,
) -> dict[str, Any]:
    rows_by_method: dict[str, list[dict[str, float]]] = defaultdict(list)
    rows_by_dataset: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for row, row_features in zip(examples, features):
        methods = {
            name: scores
            for name, scores in row['policies'].items()
            if name in BASELINE_POLICIES
        }
        methods['pairwise_toprank_reranker'] = (row_features @ coef).tolist()
        for name, scores in methods.items():
            ranked = rank(row['doc_ids'], scores, top_k=top_k)
            metrics = ranking_metrics(
                [doc_id for doc_id, _score in ranked],
                row['relevant'],
            )
            rows_by_method[name].append(metrics)
            rows_by_dataset[row['dataset']][name].append(metrics)
    overall = {
        name: average(rows)
        for name, rows in sorted(rows_by_method.items())
    }
    by_dataset = {
        dataset: {
            name: average(rows)
            for name, rows in sorted(methods.items())
        }
        for dataset, methods in sorted(rows_by_dataset.items())
    }
    best_fixed = max(
        (name for name in overall if name != 'pairwise_toprank_reranker'),
        key=lambda name: objective(overall[name]),
    )
    return {
        'overall': overall,
        'by_dataset': by_dataset,
        'best_fixed_policy': best_fixed,
        'best_fixed_metrics': overall[best_fixed],
        'pairwise_metrics': overall['pairwise_toprank_reranker'],
    }


def metric_delta(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(left.get(metric, 0.0)) - float(right.get(metric, 0.0))
        for metric in METRICS
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M432 Pairwise Top-Rank Reranker',
        '',
        f"Best fixed policy: `{payload['evaluation']['best_fixed_policy']}`",
        '',
        '## Overall',
        '',
        '| Method | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(
        payload['evaluation']['overall'].items(),
        key=lambda item: objective(item[1]),
        reverse=True,
    ):
        lines.append(
            '| '
            + ' | '.join([
                f'`{name}`',
                f"{row.get('recall@100', 0.0):.4f}",
                f"{row.get('mrr@20', 0.0):.4f}",
                f"{row.get('ndcg@10', 0.0):.4f}",
                f"{row.get('map@100', 0.0):.4f}",
                f'{objective(row):.4f}',
            ])
            + ' |',
        )
    lines.extend(['', '## By Dataset', ''])
    for dataset, methods in payload['evaluation']['by_dataset'].items():
        lines.extend([
            f'### {dataset}',
            '',
            '| Method | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, row in sorted(
            methods.items(),
            key=lambda item: objective(item[1]),
            reverse=True,
        ):
            lines.append(
                '| '
                + ' | '.join([
                    f'`{name}`',
                    f"{row.get('recall@100', 0.0):.4f}",
                    f"{row.get('mrr@20', 0.0):.4f}",
                    f"{row.get('ndcg@10', 0.0):.4f}",
                    f"{row.get('map@100', 0.0):.4f}",
                    f'{objective(row):.4f}',
                ])
                + ' |',
            )
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.fusion_bm25_weights = '0.35,0.50'
    old_scifact_ranks = load_old_scifact_ranks(
        args.old_scifact_surface_root,
        args=args,
    )
    train_examples = load_examples(
        args.train_surface_root,
        args=args,
        old_scifact_ranks=old_scifact_ranks,
    )
    validation_examples = load_examples(args.validation_surface_root, args=args)
    if not train_examples or not validation_examples:
        raise ValueError('empty train or validation examples')
    train_features, validation_features, mean, std = normalize_examples(
        train_examples,
        validation_examples,
    )
    diffs, pair_weights, diagnostics = build_pairwise_matrix(
        train_examples,
        train_features,
        args=args,
    )
    coef = fit_pairwise(
        diffs,
        pair_weights,
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
    )
    evaluation = evaluate(
        validation_examples,
        validation_features,
        coef=coef,
        top_k=args.top_k,
    )
    evaluation['delta_vs_best_fixed'] = metric_delta(
        evaluation['pairwise_metrics'],
        evaluation['best_fixed_metrics'],
    )
    payload = {
        'config': {
            'train_surface_root': [
                str(path) for path in args.train_surface_root or []
            ],
            'validation_surface_root': [
                str(path) for path in args.validation_surface_root or []
            ],
            'old_scifact_surface_root': (
                str(args.old_scifact_surface_root)
                if args.old_scifact_surface_root else None
            ),
            'baseline_policy': args.baseline_policy,
            'epochs': args.epochs,
            'lr': args.lr,
            'l2': args.l2,
            'hard_negatives_per_query': args.hard_negatives_per_query,
            'gap_weight': args.gap_weight,
            'feature_mean': mean.tolist(),
            'feature_std': std.tolist(),
            'coef': coef.tolist(),
        },
        'diagnostics': diagnostics,
        'evaluation': evaluation,
    }
    write_json(args.output_json, payload)
    if args.output_md is not None:
        write_markdown(args.output_md, payload)
    print(json.dumps({
        'best_fixed_policy': evaluation['best_fixed_policy'],
        'best_fixed_metrics': evaluation['best_fixed_metrics'],
        'pairwise_metrics': evaluation['pairwise_metrics'],
        'delta_vs_best_fixed': evaluation['delta_vs_best_fixed'],
        'diagnostics': diagnostics,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
