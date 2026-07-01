#!/usr/bin/env python3
"""M374 query-local dense-score posting transcoder.

M372's dense-score regression is the current best neural posting scorer. M374
keeps that objective, but enriches each candidate with query-local z-score and
rank features. The hypothesis is that dense ordering depends on a document's
relative position inside the current posting candidate pool, not only global
feature magnitudes.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_common import ensure_dir, write_json
from research_sae_m367_beir15_coordinate_posting_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    evaluate_rankings,
    ranking_overlap,
)
from research_sae_m371_neural_posting_transcoder import (
    DEFAULT_ACTIVE_DIMS,
    DEFAULT_BUDGETS,
    DEFAULT_ROTATIONS,
    build_contexts,
    candidate_features_for_query,
    dense_rerank_rows,
    feature_names as base_feature_names,
    frontier_rows,
    macro_rows,
    mean,
    parse_csv,
    parse_float_csv,
    parse_int_csv,
    predict_scores,
    rows_from_scores,
    select_budget,
    serializable_args,
)
from research_sae_m372_neural_dense_score_transcoder import (
    stratified_subsample,
    train_regression_model,
)


M374_OUTPUT_DIR = Path('/tmp/ii42-m374-query-local-dense-score-transcoder')
LOCAL_Z_COLUMNS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
DESC_RANK_COLUMNS = (0, 1, 2, 3, 4, 5, 6, 7, 9)
ASC_RANK_COLUMNS = (8,)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train dense-score transcoder with query-local features.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=M374_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--budgets', default=DEFAULT_BUDGETS)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--negatives-per-positive', type=int, default=8)
    parser.add_argument('--min-negatives-per-query', type=int, default=64)
    parser.add_argument('--max-positives-per-query', type=int, default=128)
    parser.add_argument('--max-train-examples', type=int, default=500000)
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=374)
    parser.add_argument('--report-name', default='m374_query_local_dense_score.md')
    parser.add_argument('--json-name', default='m374_query_local_dense_score.json')
    return parser.parse_args()


def feature_names() -> list[str]:
    names = list(base_feature_names())
    base = base_feature_names()
    names.extend([f'local_z_{base[index]}' for index in LOCAL_Z_COLUMNS])
    names.extend([f'local_desc_rank_{base[index]}' for index in DESC_RANK_COLUMNS])
    names.extend([f'local_asc_rank_{base[index]}' for index in ASC_RANK_COLUMNS])
    names.append('log_candidate_count')
    return names


def enriched_candidate_features_for_query(
    *,
    context: Any,
    query_index: int,
    prefix: int,
) -> tuple[np.ndarray, np.ndarray]:
    doc_indices, base = candidate_features_for_query(
        context=context,
        query_index=query_index,
        prefix=prefix,
    )
    if len(doc_indices) == 0:
        return doc_indices, np.empty((0, len(feature_names())), dtype=np.float32)
    return doc_indices, enrich_features(base)


def enrich_features(base: np.ndarray) -> np.ndarray:
    columns = [base.astype(np.float32)]
    local = base[:, LOCAL_Z_COLUMNS]
    means = local.mean(axis=0, keepdims=True)
    stds = local.std(axis=0, keepdims=True)
    stds[stds < 1.0e-6] = 1.0
    columns.append(((local - means) / stds).astype(np.float32))
    rank_columns = []
    for index in DESC_RANK_COLUMNS:
        rank_columns.append(rank_fraction(base[:, index], descending=True))
    for index in ASC_RANK_COLUMNS:
        rank_columns.append(rank_fraction(base[:, index], descending=False))
    columns.append(np.stack(rank_columns, axis=1).astype(np.float32))
    count_feature = np.full(
        (base.shape[0], 1),
        math.log1p(float(base.shape[0])),
        dtype=np.float32,
    )
    columns.append(count_feature)
    return np.concatenate(columns, axis=1).astype(np.float32)


def rank_fraction(values: np.ndarray, *, descending: bool) -> np.ndarray:
    if len(values) == 1:
        return np.zeros((1,), dtype=np.float32)
    order = np.argsort(-values if descending else values, kind='mergesort')
    ranks = np.empty((len(values),), dtype=np.float32)
    ranks[order] = np.arange(len(values), dtype=np.float32)
    return ranks / float(len(values) - 1)


def collect_regression_examples(
    *,
    contexts: Sequence[Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(args.seed)
    feature_batches = []
    target_batches = []
    weight_batches = []
    for context in contexts:
        query_indices = np.arange(len(context.query_ids))
        rng.shuffle(query_indices)
        train_count = max(
            1,
            int(round(len(query_indices) * args.train_query_fraction)),
        )
        for query_index in sorted(query_indices[:train_count].tolist()):
            features, targets, weights = collect_query_examples(
                context=context,
                query_index=query_index,
                prefix=args.prefix,
                rng=rng,
                negatives_per_positive=args.negatives_per_positive,
                min_negatives=args.min_negatives_per_query,
                max_positives=args.max_positives_per_query,
            )
            if len(targets) == 0:
                continue
            feature_batches.append(features)
            target_batches.append(targets)
            weight_batches.append(weights)
    if not feature_batches:
        raise ValueError('no training examples collected')
    features = np.concatenate(feature_batches, axis=0)
    targets = np.concatenate(target_batches, axis=0)
    weights = np.concatenate(weight_batches, axis=0)
    if len(targets) > args.max_train_examples:
        features, targets, weights = stratified_subsample(
            features,
            targets,
            weights,
            max_examples=args.max_train_examples,
            rng=rng,
        )
    return features, targets, weights


def collect_query_examples(
    *,
    context: Any,
    query_index: int,
    prefix: int,
    rng: np.random.Generator,
    negatives_per_positive: int,
    min_negatives: int,
    max_positives: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    doc_indices, features = enriched_candidate_features_for_query(
        context=context,
        query_index=query_index,
        prefix=prefix,
    )
    if len(doc_indices) == 0:
        return features, np.empty((0,), dtype=np.float32), np.empty((0,))
    dense_scores = context.doc_matrix[doc_indices] @ context.query_matrix[query_index]
    dense_ranks = context.dense_rank_by_query[query_index]
    labels = np.asarray(
        [1 if int(doc_index) in dense_ranks else 0 for doc_index in doc_indices],
        dtype=np.int8,
    )
    weights = np.full((len(doc_indices),), 0.25, dtype=np.float32)
    for row_index, doc_index in enumerate(doc_indices.tolist()):
        rank = dense_ranks.get(int(doc_index))
        if rank is not None:
            weights[row_index] = 1.0 + 6.0 / math.log2(float(rank) + 1.0)
    positive_indices = np.flatnonzero(labels == 1)
    negative_indices = np.flatnonzero(labels == 0)
    if len(positive_indices) > max_positives:
        positive_indices = rng.choice(
            positive_indices,
            size=max_positives,
            replace=False,
        )
    negative_limit = max(
        min_negatives,
        len(positive_indices) * max(1, negatives_per_positive),
    )
    negative_limit = min(negative_limit, len(negative_indices))
    if negative_limit > 0:
        negative_indices = rng.choice(
            negative_indices,
            size=negative_limit,
            replace=False,
        )
    selected = np.concatenate([positive_indices, negative_indices])
    if len(selected) == 0:
        return features[:0], dense_scores[:0], weights[:0]
    rng.shuffle(selected)
    return (
        features[selected],
        dense_scores[selected].astype(np.float32),
        weights[selected],
    )


def run_evaluation(
    *,
    contexts: Sequence[Any],
    model: Any,
    train_metadata: dict[str, Any],
    budgets: Sequence[float],
    prefix: int,
    top_k: int,
) -> list[dict[str, Any]]:
    means = np.asarray(train_metadata['feature_means'], dtype=np.float32)
    stds = np.asarray(train_metadata['feature_stds'], dtype=np.float32)
    rows = []
    for context in contexts:
        print(
            f'[m374] eval {context.dataset} '
            f'{context.rotation}_k{context.active_dims}',
            flush=True,
        )
        dense_metrics = evaluate_rankings(
            context.dense_rankings,
            context.qrels,
            top_k=top_k,
        )
        rows.append({
            'dataset': context.dataset,
            'source': 'dense_exact',
            'rotation': 'dense_exact',
            'active_dims': int(context.doc_matrix.shape[1]),
            'budget_ratio': 1.0,
            'metrics': dense_metrics,
            'dense_rerank_metrics': dense_metrics,
            'dense_overlap@10': 1.0,
            'dense_overlap@100': 1.0,
            'dense_rerank_overlap@10': 1.0,
            'dense_rerank_overlap@100': 1.0,
            'fanout': {'mean_touched_ratio': 1.0},
        })
        per_budget_rankings = {
            budget: {'score': {}, 'dense': {}, 'touched': []}
            for budget in budgets
        }
        for query_index, query_id in enumerate(context.query_ids):
            doc_indices, features = enriched_candidate_features_for_query(
                context=context,
                query_index=query_index,
                prefix=prefix,
            )
            model_scores = predict_scores(
                model=model,
                features=features,
                means=means,
                stds=stds,
            )
            for budget in budgets:
                budget_docs = max(
                    top_k,
                    int(math.ceil(len(context.doc_ids) * budget)),
                )
                selected = select_budget(doc_indices, model_scores, budget_docs)
                per_budget_rankings[budget]['touched'].append(len(selected))
                score_rows = rows_from_scores(
                    doc_ids=context.doc_ids,
                    doc_indices=selected,
                    scores=model_scores,
                    original_doc_indices=doc_indices,
                    top_k=top_k,
                )
                dense_rows = dense_rerank_rows(
                    context=context,
                    query_index=query_index,
                    doc_indices=selected,
                    top_k=top_k,
                )
                per_budget_rankings[budget]['score'][query_id] = score_rows
                per_budget_rankings[budget]['dense'][query_id] = dense_rows
        for budget in budgets:
            payload = per_budget_rankings[budget]
            source = (
                f'query_local_{context.rotation}_k{context.active_dims}_'
                f'budget{budget:.2f}'
            )
            rows.append({
                'dataset': context.dataset,
                'source': source,
                'rotation': context.rotation,
                'active_dims': context.active_dims,
                'budget_ratio': float(budget),
                'metrics': evaluate_rankings(
                    payload['score'],
                    context.qrels,
                    top_k=top_k,
                ),
                'dense_rerank_metrics': evaluate_rankings(
                    payload['dense'],
                    context.qrels,
                    top_k=top_k,
                ),
                'dense_overlap@10': ranking_overlap(
                    payload['score'],
                    context.dense_rankings,
                    k=10,
                ),
                'dense_overlap@100': ranking_overlap(
                    payload['score'],
                    context.dense_rankings,
                    k=100,
                ),
                'dense_rerank_overlap@10': ranking_overlap(
                    payload['dense'],
                    context.dense_rankings,
                    k=10,
                ),
                'dense_rerank_overlap@100': ranking_overlap(
                    payload['dense'],
                    context.dense_rankings,
                    k=100,
                ),
                'fanout': {
                    'mean_touched_docs': mean([
                        float(value) for value in payload['touched']
                    ]),
                    'mean_touched_ratio': mean([
                        float(value) for value in payload['touched']
                    ]) / float(len(context.doc_ids)),
                    'max_touched_docs': float(max(payload['touched'])),
                },
            })
    return rows


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dense = next(row for row in payload['macro'] if row['source'] == 'dense_exact')
    lines = [
        '# II-42 M374 Query-Local Dense-Score Transcoder Report',
        '',
        'M374 keeps M372 dense-score regression but enriches posting features '
        'with query-local z-score and rank features.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {payload['dataset_count']}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budgets: `{payload['arguments']['budgets']}`",
        f"- Feature count: {len(payload['feature_names'])}",
        f"- Train examples: {payload['train']['train_examples']}",
        f"- Weighted positive rate: "
        f"{payload['train']['weighted_positive_rate']:.4f}",
        f"- Losses: `{payload['train']['losses']}`",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Dense Baseline',
        '',
        '| R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        metric_row(dense['metrics']),
        '',
        '## Query-Local Frontier',
        '',
        '| Touched ratio <= | Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense O@10 | Dense O@100 | Dense-rerank NDCG@10 | Actual touched |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['frontier']:
        if row.get('source') is None:
            lines.append(f"| {row['threshold']:.2f} | none | | | | | | | | |")
            continue
        metrics = row['metrics']
        dense_metrics = row['dense_rerank_metrics']
        lines.append(
            f"| {row['threshold']:.2f} | {row['source']} | "
            f"{metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
            f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['dense_overlap@100']:.4f} | "
            f"{dense_metrics['ndcg@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        '## Macro Rows',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense-rerank NDCG@10 | Dense O@10 | Mean touched ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['macro']:
        metrics = row['metrics']
        dense_metrics = row['dense_rerank_metrics']
        lines.append(
            f"| {row['source']} | {metrics['recall@100']:.4f} | "
            f"{metrics['mrr@20']:.4f} | {metrics['ndcg@10']:.4f} | "
            f"{metrics['map@100']:.4f} | {dense_metrics['ndcg@10']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- M374 tests whether query-local calibration is the missing ranking '
        'signal after M372.',
        '- If it beats M372, the route should promote query-local features into '
        'the next held-out validation run.',
        '- If it does not beat M372, M372 remains the dense-only baseline and '
        'the next change should expose richer posting-list structure.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f"| {metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
        f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} |"
    )


def main() -> None:
    args = parse_args()
    started_at = time.perf_counter()
    datasets = parse_csv(args.datasets)
    contexts = build_contexts(
        data_root=args.data_root,
        datasets=datasets,
        rotations=parse_csv(args.rotations),
        active_dims_values=parse_int_csv(args.active_dims),
        top_k=args.top_k,
    )
    print('[m374] collecting query-local dense-score examples', flush=True)
    features, targets, weights = collect_regression_examples(
        contexts=contexts,
        args=args,
    )
    print('[m374] training query-local dense-score transcoder', flush=True)
    model, train_metadata = train_regression_model(
        features=features,
        targets=targets,
        weights=weights,
        args=args,
    )
    rows = run_evaluation(
        contexts=contexts,
        model=model,
        train_metadata=train_metadata,
        budgets=parse_float_csv(args.budgets),
        prefix=args.prefix,
        top_k=args.top_k,
    )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m374.query_local_dense_score_transcoder.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'dataset_count': len(datasets),
        'feature_names': feature_names(),
        'train': {
            'train_examples': train_metadata['train_examples'],
            'weighted_positive_rate': train_metadata['weighted_positive_rate'],
            'target_mean': train_metadata['target_mean'],
            'target_std': train_metadata['target_std'],
            'losses': train_metadata['losses'],
        },
        'macro': macro,
        'frontier': frontier_rows(macro),
        'rows': rows,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m374] wrote {json_path}', flush=True)
    print(f'[m374] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
