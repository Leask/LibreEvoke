#!/usr/bin/env python3
"""M378 anchored residual ranker.

M377 showed that the fixed sparse_pca scorer is already a strong dense-only
baseline, while unanchored neural scorers can damage ordering. M378 keeps the
sparse_pca score as the anchor and trains a residual model toward exact dense
scores. Alpha is selected on source dense-teacher rankings, not qrels.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_common import ensure_dir, write_json
from research_sae_m367_beir15_coordinate_posting_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    evaluate_rankings,
    ranking_overlap,
)
from research_sae_m371_neural_posting_transcoder import (
    PostingTranscoder,
    build_contexts,
    candidate_features_for_query,
    dense_rerank_rows,
    feature_names,
    frontier_rows,
    macro_rows,
    mean,
    parse_csv,
    parse_float_csv,
    parse_int_csv,
    rows_from_scores,
    select_budget,
    serializable_args,
    standardize_features,
)
from research_sae_m377_query_corpus_router import dense_teacher_score


M378_OUTPUT_DIR = Path('/tmp/ii42-m378-anchored-residual-ranker')
DEFAULT_HELDOUT = 'trec-covid,scifact,scidocs,fiqa'
DEFAULT_ALPHAS = '0.00,0.05,0.10,0.20,0.35,0.50,0.75,1.00'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate anchored dense-residual posting ranking.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=M378_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--heldout-datasets', default=DEFAULT_HELDOUT)
    parser.add_argument('--active-dims', default='128')
    parser.add_argument('--budget', type=float, default=0.10)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--source-train-query-fraction', type=float, default=0.5)
    parser.add_argument('--alpha-query-fraction', type=float, default=0.5)
    parser.add_argument('--alpha-grid', default=DEFAULT_ALPHAS)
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
    parser.add_argument('--seed', type=int, default=378)
    parser.add_argument(
        '--report-name',
        default='m378_anchored_residual_ranker.md',
    )
    parser.add_argument(
        '--json-name',
        default='m378_anchored_residual_ranker.json',
    )
    return parser.parse_args()


def zscore(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values.astype(np.float32)
    output = values.astype(np.float32)
    std = float(output.std())
    if std < 1.0e-6:
        std = 1.0
    return (output - float(output.mean())) / std


def query_indices_for_training(
    query_count: int,
    *,
    fraction: float,
    rng: np.random.Generator,
) -> list[int]:
    indices = np.arange(query_count)
    rng.shuffle(indices)
    count = max(1, int(round(query_count * fraction)))
    return sorted(indices[:count].tolist())


def collect_residual_examples(
    *,
    contexts: Sequence[Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(args.seed)
    feature_batches = []
    target_batches = []
    weight_batches = []
    for context in contexts:
        for query_index in query_indices_for_training(
            len(context.query_ids),
            fraction=args.source_train_query_fraction,
            rng=rng,
        ):
            features, targets, weights = collect_query_residual_examples(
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
        raise ValueError('no residual training examples collected')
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


def collect_query_residual_examples(
    *,
    context: Any,
    query_index: int,
    prefix: int,
    rng: np.random.Generator,
    negatives_per_positive: int,
    min_negatives: int,
    max_positives: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    doc_indices, features = candidate_features_for_query(
        context=context,
        query_index=query_index,
        prefix=prefix,
    )
    if len(doc_indices) == 0:
        return features, np.empty((0,), dtype=np.float32), np.empty((0,))

    sparse_scores = features[:, 0].astype(np.float32)
    dense_scores = (
        context.doc_matrix[doc_indices] @ context.query_matrix[query_index]
    ).astype(np.float32)
    targets = zscore(dense_scores) - zscore(sparse_scores)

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
        return features[:0], targets[:0], weights[:0]
    rng.shuffle(selected)
    return features[selected], targets[selected], weights[selected]


def stratified_subsample(
    features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    max_examples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    high_weight = np.flatnonzero(weights > 0.25)
    low_weight = np.flatnonzero(weights <= 0.25)
    high_keep = min(len(high_weight), max(1, max_examples // 4))
    low_keep = max_examples - high_keep
    high_selected = rng.choice(high_weight, size=high_keep, replace=False)
    low_selected = rng.choice(
        low_weight,
        size=min(len(low_weight), low_keep),
        replace=False,
    )
    selected = np.concatenate([high_selected, low_selected])
    rng.shuffle(selected)
    return features[selected], targets[selected], weights[selected]


def train_residual_model(
    *,
    features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    args: argparse.Namespace,
) -> tuple[PostingTranscoder, dict[str, Any]]:
    torch.manual_seed(args.seed)
    scaled, means, stds = standardize_features(features)
    target_mean = float(targets.mean())
    target_std = float(targets.std())
    if target_std < 1.0e-6:
        target_std = 1.0
    normalized_targets = (targets - target_mean) / target_std
    model = PostingTranscoder(scaled.shape[1], args.hidden_dims)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(scaled, dtype=torch.float32),
        torch.tensor(normalized_targets, dtype=torch.float32),
        torch.tensor(weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    losses = []
    model.train()
    for _epoch in range(args.epochs):
        batch_losses = []
        for batch_features, batch_targets, batch_weights in loader:
            predictions = model(batch_features)
            loss_values = nn.functional.smooth_l1_loss(
                predictions,
                batch_targets,
                reduction='none',
            )
            loss = (loss_values * batch_weights).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(batch_losses)) if batch_losses else 0.0)
    metadata = {
        'feature_means': [float(value) for value in means.tolist()],
        'feature_stds': [float(value) for value in stds.tolist()],
        'target_mean': target_mean,
        'target_std': target_std,
        'losses': losses,
        'train_examples': int(len(targets)),
        'weighted_positive_rate': float(np.mean(weights > 0.25)),
    }
    return model, metadata


def predict_residuals(
    *,
    model: PostingTranscoder,
    metadata: dict[str, Any],
    features: np.ndarray,
) -> np.ndarray:
    if len(features) == 0:
        return np.empty((0,), dtype=np.float32)
    means = np.asarray(metadata['feature_means'], dtype=np.float32)
    stds = np.asarray(metadata['feature_stds'], dtype=np.float32)
    scaled = (features.astype(np.float32) - means[None, :]) / stds[None, :]
    model.eval()
    with torch.no_grad():
        predictions = model(torch.tensor(scaled, dtype=torch.float32))
    output = predictions.detach().cpu().numpy().astype(np.float32)
    return output * float(metadata['target_std']) + float(metadata['target_mean'])


def score_query(
    *,
    context: Any,
    query_index: int,
    model: PostingTranscoder,
    metadata: dict[str, Any],
    alpha: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_indices, features = candidate_features_for_query(
        context=context,
        query_index=query_index,
        prefix=args.prefix,
    )
    sparse_scores = features[:, 0] if len(features) else np.empty((0,))
    residuals = predict_residuals(
        model=model,
        metadata=metadata,
        features=features,
    )
    anchored_scores = zscore(sparse_scores) + float(alpha) * residuals
    budget_docs = max(args.top_k, int(math.ceil(len(context.doc_ids) * args.budget)))
    sparse_selected = select_budget(doc_indices, sparse_scores, budget_docs)
    residual_selected = select_budget(doc_indices, anchored_scores, budget_docs)
    return {
        'doc_indices': doc_indices,
        'sparse_scores': sparse_scores,
        'anchored_scores': anchored_scores,
        'sparse_selected': sparse_selected,
        'residual_selected': residual_selected,
    }


def ranked_doc_indices(
    *,
    doc_indices: np.ndarray,
    selected: np.ndarray,
    scores: np.ndarray,
    top_k: int,
) -> list[int]:
    if len(selected) == 0:
        return []
    score_by_doc = {
        int(doc_index): float(score)
        for doc_index, score in zip(doc_indices.tolist(), scores.tolist())
    }
    ordered = sorted(
        (int(doc_index) for doc_index in selected.tolist()),
        key=lambda doc_index: (-score_by_doc[int(doc_index)], int(doc_index)),
    )
    return ordered[:top_k]


def teacher_score_for_policy(
    *,
    context: Any,
    query_index: int,
    scored: dict[str, Any],
    policy: str,
    top_k: int,
) -> float:
    if policy == 'select':
        selected = scored['residual_selected']
    elif policy == 'rerank':
        selected = scored['sparse_selected']
    else:
        raise ValueError(f'unknown policy: {policy}')
    ranked = ranked_doc_indices(
        doc_indices=scored['doc_indices'],
        selected=selected,
        scores=scored['anchored_scores'],
        top_k=top_k,
    )
    return dense_teacher_score(
        ranked,
        context.dense_rank_by_query[query_index],
        k=10,
    )


def choose_alphas(
    *,
    contexts: Sequence[Any],
    model: PostingTranscoder,
    metadata: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed + 17)
    alphas = parse_float_csv(args.alpha_grid)
    scores = {
        policy: {alpha: [] for alpha in alphas}
        for policy in ('select', 'rerank')
    }
    for context in contexts:
        for query_index in query_indices_for_training(
            len(context.query_ids),
            fraction=args.alpha_query_fraction,
            rng=rng,
        ):
            for alpha in alphas:
                scored = score_query(
                    context=context,
                    query_index=query_index,
                    model=model,
                    metadata=metadata,
                    alpha=alpha,
                    args=args,
                )
                for policy in ('select', 'rerank'):
                    scores[policy][alpha].append(
                        teacher_score_for_policy(
                            context=context,
                            query_index=query_index,
                            scored=scored,
                            policy=policy,
                            top_k=args.top_k,
                        ),
                    )
    best = {}
    for policy, policy_scores in scores.items():
        averages = {
            alpha: mean(values)
            for alpha, values in policy_scores.items()
        }
        best_alpha = sorted(
            averages,
            key=lambda alpha: (-averages[alpha], alpha),
        )[0]
        best[policy] = {
            'alpha': float(best_alpha),
            'scores': {
                f'{alpha:.2f}': float(value)
                for alpha, value in sorted(averages.items())
            },
        }
    return best


def rows_for_heldout(
    *,
    context: Any,
    model: PostingTranscoder,
    metadata: dict[str, Any],
    alpha_choices: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    dense_metrics = evaluate_rankings(
        context.dense_rankings,
        context.qrels,
        top_k=args.top_k,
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
    payloads = {
        'm378_sparse_pca': {'rankings': {}, 'dense': {}, 'touched': []},
        'm378_residual_select': {'rankings': {}, 'dense': {}, 'touched': []},
        'm378_residual_rerank': {'rankings': {}, 'dense': {}, 'touched': []},
    }
    choice_counter: Counter[str] = Counter()
    for query_index, query_id in enumerate(context.query_ids):
        select_alpha = float(alpha_choices['select']['alpha'])
        rerank_alpha = float(alpha_choices['rerank']['alpha'])
        scored_select = score_query(
            context=context,
            query_index=query_index,
            model=model,
            metadata=metadata,
            alpha=select_alpha,
            args=args,
        )
        scored_rerank = score_query(
            context=context,
            query_index=query_index,
            model=model,
            metadata=metadata,
            alpha=rerank_alpha,
            args=args,
        )
        add_sparse_payload(
            payload=payloads['m378_sparse_pca'],
            context=context,
            query_index=query_index,
            query_id=query_id,
            scored=scored_select,
            args=args,
        )
        add_residual_payload(
            payload=payloads['m378_residual_select'],
            context=context,
            query_index=query_index,
            query_id=query_id,
            scored=scored_select,
            selected=scored_select['residual_selected'],
            args=args,
        )
        add_residual_payload(
            payload=payloads['m378_residual_rerank'],
            context=context,
            query_index=query_index,
            query_id=query_id,
            scored=scored_rerank,
            selected=scored_rerank['sparse_selected'],
            args=args,
        )
        if select_alpha > 0.0:
            choice_counter['select_alpha_gt0'] += 1
        if rerank_alpha > 0.0:
            choice_counter['rerank_alpha_gt0'] += 1
    for source, payload in payloads.items():
        rows.append(build_eval_row(
            source=source,
            dataset=context.dataset,
            active_dims=context.active_dims,
            budget=args.budget,
            payload=payload,
            context=context,
            top_k=args.top_k,
        ))
    stats = {
        'heldout_dataset': context.dataset,
        'alpha_choices': alpha_choices,
        'choice_counts': dict(choice_counter),
    }
    return rows, stats


def add_sparse_payload(
    *,
    payload: dict[str, Any],
    context: Any,
    query_index: int,
    query_id: str,
    scored: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    selected = scored['sparse_selected']
    payload['rankings'][query_id] = rows_from_scores(
        doc_ids=context.doc_ids,
        doc_indices=selected,
        scores=scored['sparse_scores'],
        original_doc_indices=scored['doc_indices'],
        top_k=args.top_k,
    )
    payload['dense'][query_id] = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=args.top_k,
    )
    payload['touched'].append(len(selected))


def add_residual_payload(
    *,
    payload: dict[str, Any],
    context: Any,
    query_index: int,
    query_id: str,
    scored: dict[str, Any],
    selected: np.ndarray,
    args: argparse.Namespace,
) -> None:
    payload['rankings'][query_id] = rows_from_scores(
        doc_ids=context.doc_ids,
        doc_indices=selected,
        scores=scored['anchored_scores'],
        original_doc_indices=scored['doc_indices'],
        top_k=args.top_k,
    )
    payload['dense'][query_id] = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=args.top_k,
    )
    payload['touched'].append(len(selected))


def build_eval_row(
    *,
    source: str,
    dataset: str,
    active_dims: int,
    budget: float,
    payload: dict[str, Any],
    context: Any,
    top_k: int,
) -> dict[str, Any]:
    touched = [float(value) for value in payload['touched']]
    return {
        'dataset': dataset,
        'source': source,
        'rotation': 'pca_doc',
        'active_dims': active_dims,
        'budget_ratio': float(budget),
        'metrics': evaluate_rankings(
            payload['rankings'],
            context.qrels,
            top_k=top_k,
        ),
        'dense_rerank_metrics': evaluate_rankings(
            payload['dense'],
            context.qrels,
            top_k=top_k,
        ),
        'dense_overlap@10': ranking_overlap(
            payload['rankings'],
            context.dense_rankings,
            k=10,
        ),
        'dense_overlap@100': ranking_overlap(
            payload['rankings'],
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
            'mean_touched_docs': mean(touched),
            'mean_touched_ratio': mean(touched) / float(len(context.doc_ids)),
            'max_touched_docs': float(max(touched)),
        },
    }


def run_lodo(
    *,
    contexts: Sequence[Any],
    heldout_datasets: Sequence[str],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    folds = []
    by_dataset = {context.dataset: context for context in contexts}
    datasets = sorted(by_dataset)
    for fold_index, heldout in enumerate(heldout_datasets):
        print(
            f'[m378] fold {fold_index + 1}/{len(heldout_datasets)} '
            f'heldout={heldout}',
            flush=True,
        )
        fold_started = time.perf_counter()
        fold_args = argparse.Namespace(**vars(args))
        fold_args.seed = args.seed + 1009 * fold_index
        source_contexts = [
            by_dataset[dataset]
            for dataset in datasets
            if dataset != heldout
        ]
        print('[m378] collecting residual examples', flush=True)
        features, targets, weights = collect_residual_examples(
            contexts=source_contexts,
            args=fold_args,
        )
        print('[m378] training residual model', flush=True)
        model, metadata = train_residual_model(
            features=features,
            targets=targets,
            weights=weights,
            args=fold_args,
        )
        print('[m378] choosing source-teacher alphas', flush=True)
        alpha_choices = choose_alphas(
            contexts=source_contexts,
            model=model,
            metadata=metadata,
            args=fold_args,
        )
        print('[m378] evaluating heldout', flush=True)
        fold_rows, fold_stats = rows_for_heldout(
            context=by_dataset[heldout],
            model=model,
            metadata=metadata,
            alpha_choices=alpha_choices,
            args=fold_args,
        )
        rows.extend(fold_rows)
        folds.append({
            'heldout_dataset': heldout,
            'source_dataset_count': len(source_contexts),
            'train_examples': int(metadata['train_examples']),
            'weighted_positive_rate': metadata['weighted_positive_rate'],
            'losses': metadata['losses'],
            **fold_stats,
            'elapsed_seconds': time.perf_counter() - fold_started,
        })
    return rows, folds


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# II-42 M378 Anchored Residual Ranker Report',
        '',
        'M378 keeps sparse_pca as the ranking anchor and applies only a '
        'source-teacher-selected residual correction. It uses no dataset id '
        'and no qrels in training or alpha selection.',
        '',
        '## Setup',
        '',
        f"- Heldout datasets: `{payload['arguments']['heldout_datasets']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budget: {payload['arguments']['budget']:.2f}",
        f"- Alpha grid: `{payload['arguments']['alpha_grid']}`",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Macro',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense-rerank NDCG@10 | Dense O@10 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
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
        '## Per-Fold Alpha Choices',
        '',
        '| Heldout | Select alpha | Rerank alpha | Train examples | Seconds |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for fold in payload['folds']:
        lines.append(
            f"| {fold['heldout_dataset']} | "
            f"{fold['alpha_choices']['select']['alpha']:.2f} | "
            f"{fold['alpha_choices']['rerank']['alpha']:.2f} | "
            f"{fold['train_examples']} | {fold['elapsed_seconds']:.2f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Promotion requires residual rows to beat sparse_pca macro and avoid '
        'large per-dataset losses.',
        '- If alpha selection collapses to zero, the residual model is not '
        'trusted and the next step should be a richer posting set encoder.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started_at = time.perf_counter()
    active_dims_values = parse_int_csv(args.active_dims)
    if len(active_dims_values) != 1:
        raise ValueError('M378 expects exactly one active-dims value')
    contexts = build_contexts(
        data_root=args.data_root,
        datasets=parse_csv(args.datasets),
        rotations=['pca_doc'],
        active_dims_values=active_dims_values,
        top_k=args.top_k,
    )
    rows, folds = run_lodo(
        contexts=contexts,
        heldout_datasets=parse_csv(args.heldout_datasets),
        args=args,
    )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m378.anchored_residual_ranker.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'feature_names': feature_names(),
        'folds': folds,
        'macro': macro,
        'frontier': frontier_rows(macro),
        'rows': rows,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m378] wrote {json_path}', flush=True)
    print(f'[m378] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
