#!/usr/bin/env python3
"""M377 query/corpus adaptive scorer router.

M377 avoids dataset-specific adaptation. It trains a global router from
observable query/corpus/candidate-pool features to choose among fixed
dense-only posting scorers. The router never sees dataset id and is trained
against dense-teacher ranking proxies, not qrels.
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
    top_indices,
)
from research_sae_m371_neural_posting_transcoder import (
    build_contexts,
    candidate_features_for_query,
    dense_rerank_rows,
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
    standardize_features,
)
from research_sae_m372_neural_dense_score_transcoder import (
    collect_regression_examples,
    train_regression_model,
)


M377_OUTPUT_DIR = Path('/tmp/ii42-m377-query-corpus-router')
DEFAULT_HELDOUT = 'trec-covid,scifact,scidocs,fiqa'
DEFAULT_ROTATIONS = 'raw,pca_doc'
DEFAULT_ACTIVE_DIMS = '128'
DEFAULT_BUDGETS = '0.10'
VARIANTS = ('sparse_raw', 'sparse_pca', 'neural_raw', 'neural_pca')


class RouterNet(nn.Module):
    def __init__(self, input_dims: int, hidden_dims: int, output_dims: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dims, hidden_dims),
            nn.ReLU(),
            nn.LayerNorm(hidden_dims),
            nn.Linear(hidden_dims, hidden_dims // 2),
            nn.ReLU(),
            nn.Linear(hidden_dims // 2, output_dims),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train/evaluate query-corpus scorer router.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=M377_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--heldout-datasets', default=DEFAULT_HELDOUT)
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--budgets', default=DEFAULT_BUDGETS)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--source-train-query-fraction', type=float, default=0.5)
    parser.add_argument('--router-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-router-examples', type=int, default=20000)
    parser.add_argument('--negatives-per-positive', type=int, default=8)
    parser.add_argument('--min-negatives-per-query', type=int, default=64)
    parser.add_argument('--max-positives-per-query', type=int, default=128)
    parser.add_argument('--max-train-examples', type=int, default=500000)
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--router-hidden-dims', type=int, default=48)
    parser.add_argument('--router-epochs', type=int, default=20)
    parser.add_argument('--router-batch-size', type=int, default=1024)
    parser.add_argument('--router-learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=377)
    parser.add_argument('--report-name', default='m377_query_corpus_router.md')
    parser.add_argument('--json-name', default='m377_query_corpus_router.json')
    return parser.parse_args()


def context_map(contexts: Sequence[Any]) -> dict[tuple[str, str, int], Any]:
    return {
        (context.dataset, context.rotation, int(context.active_dims)): context
        for context in contexts
    }


def paired_contexts(
    ctx_map: dict[tuple[str, str, int], Any],
    dataset: str,
    active_dims: int,
) -> tuple[Any, Any]:
    return (
        ctx_map[(dataset, 'raw', active_dims)],
        ctx_map[(dataset, 'pca_doc', active_dims)],
    )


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


def build_variant_payloads(
    *,
    raw_context: Any,
    pca_context: Any,
    query_index: int,
    neural_model: Any,
    neural_metadata: dict[str, Any],
    budget: float,
    prefix: int,
    top_k: int,
) -> tuple[dict[str, dict[str, Any]], np.ndarray, list[str]]:
    raw_payload = score_context_query(
        context=raw_context,
        query_index=query_index,
        neural_model=neural_model,
        neural_metadata=neural_metadata,
        budget=budget,
        prefix=prefix,
        top_k=top_k,
    )
    pca_payload = score_context_query(
        context=pca_context,
        query_index=query_index,
        neural_model=neural_model,
        neural_metadata=neural_metadata,
        budget=budget,
        prefix=prefix,
        top_k=top_k,
    )
    variants = {
        'sparse_raw': raw_payload['sparse'],
        'sparse_pca': pca_payload['sparse'],
        'neural_raw': raw_payload['neural'],
        'neural_pca': pca_payload['neural'],
    }
    features, names = router_features(
        raw_context=raw_context,
        pca_context=pca_context,
        query_index=query_index,
        raw_payload=raw_payload,
        pca_payload=pca_payload,
        variants=variants,
    )
    return variants, features, names


def score_context_query(
    *,
    context: Any,
    query_index: int,
    neural_model: Any,
    neural_metadata: dict[str, Any],
    budget: float,
    prefix: int,
    top_k: int,
) -> dict[str, dict[str, Any]]:
    doc_indices, features = candidate_features_for_query(
        context=context,
        query_index=query_index,
        prefix=prefix,
    )
    sparse_scores = features[:, 0] if len(features) else np.empty((0,))
    neural_scores = predict_scores(
        model=neural_model,
        features=features,
        means=np.asarray(neural_metadata['feature_means'], dtype=np.float32),
        stds=np.asarray(neural_metadata['feature_stds'], dtype=np.float32),
    )
    budget_docs = max(top_k, int(math.ceil(len(context.doc_ids) * budget)))
    return {
        'sparse': variant_payload(
            context=context,
            query_index=query_index,
            doc_indices=doc_indices,
            scores=sparse_scores,
            budget_docs=budget_docs,
            top_k=top_k,
        ),
        'neural': variant_payload(
            context=context,
            query_index=query_index,
            doc_indices=doc_indices,
            scores=neural_scores,
            budget_docs=budget_docs,
            top_k=top_k,
        ),
        'candidate_count': int(len(doc_indices)),
        'sparse_scores': sparse_scores,
        'neural_scores': neural_scores,
    }


def variant_payload(
    *,
    context: Any,
    query_index: int,
    doc_indices: np.ndarray,
    scores: np.ndarray,
    budget_docs: int,
    top_k: int,
) -> dict[str, Any]:
    selected = select_budget(doc_indices, scores, budget_docs)
    ranking = rows_from_scores(
        doc_ids=context.doc_ids,
        doc_indices=selected,
        scores=scores,
        original_doc_indices=doc_indices,
        top_k=top_k,
    )
    dense_rows = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=top_k,
    )
    ranked_doc_indices = [
        context.doc_ids.index(doc_id)
        for doc_id, _score in ranking
    ]
    return {
        'selected': selected,
        'ranking': ranking,
        'dense_rerank': dense_rows,
        'ranked_doc_indices': ranked_doc_indices,
        'scores': scores,
        'candidate_doc_indices': doc_indices,
    }


def router_features(
    *,
    raw_context: Any,
    pca_context: Any,
    query_index: int,
    raw_payload: dict[str, Any],
    pca_payload: dict[str, Any],
    variants: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    values = []
    names = []

    def add(name: str, value: float) -> None:
        names.append(name)
        values.append(float(value))

    add_query_shape(add, pca_context, query_index)
    add('log_doc_count', math.log1p(len(pca_context.doc_ids)))
    add('active_dims', float(pca_context.active_dims))
    add('raw_candidate_ratio', raw_payload['candidate_count'] / len(raw_context.doc_ids))
    add('pca_candidate_ratio', pca_payload['candidate_count'] / len(pca_context.doc_ids))
    add('candidate_ratio_delta', (
        pca_payload['candidate_count'] - raw_payload['candidate_count']
    ) / max(len(pca_context.doc_ids), 1))

    for prefix, payload in [('raw_sparse', raw_payload), ('pca_sparse', pca_payload)]:
        add_score_stats(add, prefix, payload['sparse_scores'])
    for prefix, payload in [('raw_neural', raw_payload), ('pca_neural', pca_payload)]:
        add_score_stats(add, prefix, payload['neural_scores'])

    add_overlap_features(add, variants)
    return np.asarray(values, dtype=np.float32), names


def add_query_shape(add: Any, context: Any, query_index: int) -> None:
    query_vector = context.query_sparse[query_index]
    dims = np.flatnonzero(query_vector)
    abs_values = np.abs(query_vector[dims]) if len(dims) else np.empty((0,))
    mass = float(abs_values.sum())
    if len(abs_values) == 0 or mass <= 0.0:
        add('query_active_count', 0.0)
        add('query_mass', 0.0)
        add('query_top_mass_ratio', 0.0)
        add('query_mass_entropy', 0.0)
        add('query_l2', 0.0)
        return
    probs = abs_values / mass
    entropy = -float(np.sum(probs * np.log(probs + 1.0e-12)))
    add('query_active_count', float(len(dims)))
    add('query_mass', mass)
    add('query_top_mass_ratio', float(abs_values.max() / mass))
    add('query_mass_entropy', entropy / math.log(max(len(dims), 2)))
    add('query_l2', float(np.linalg.norm(query_vector)))
    df_values = []
    for dim in dims.tolist():
        sign = 1 if float(query_vector[dim]) >= 0.0 else -1
        df_values.append(len(context.postings.get((int(dim), sign), [])))
    add_distribution_stats(add, 'active_df', np.asarray(df_values, dtype=np.float32))


def add_score_stats(add: Any, prefix: str, scores: np.ndarray) -> None:
    if len(scores) == 0:
        for suffix in (
            'count',
            'mean',
            'std',
            'top1',
            'top2_gap',
            'top10_gap',
            'top10_mean',
            'entropy',
        ):
            add(f'{prefix}_{suffix}', 0.0)
        return
    sorted_scores = np.sort(scores.astype(np.float64))[::-1]
    top1 = sorted_scores[0]
    top2 = sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
    top10 = sorted_scores[:min(10, len(sorted_scores))]
    bottom_top10 = top10[-1]
    add(f'{prefix}_count', float(len(scores)))
    add(f'{prefix}_mean', float(np.mean(scores)))
    add(f'{prefix}_std', float(np.std(scores)))
    add(f'{prefix}_top1', float(top1))
    add(f'{prefix}_top2_gap', float(top1 - top2))
    add(f'{prefix}_top10_gap', float(top1 - bottom_top10))
    add(f'{prefix}_top10_mean', float(np.mean(top10)))
    add(f'{prefix}_entropy', softmax_entropy(sorted_scores[:min(100, len(scores))]))


def add_distribution_stats(add: Any, prefix: str, values: np.ndarray) -> None:
    if len(values) == 0:
        for suffix in ('mean', 'std', 'max', 'entropy'):
            add(f'{prefix}_{suffix}', 0.0)
        return
    add(f'{prefix}_mean', float(np.mean(values)))
    add(f'{prefix}_std', float(np.std(values)))
    add(f'{prefix}_max', float(np.max(values)))
    add(f'{prefix}_entropy', softmax_entropy(values.astype(np.float64)))


def softmax_entropy(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    centered = values - float(np.max(values))
    probs = np.exp(centered)
    total = float(np.sum(probs))
    if total <= 0.0:
        return 0.0
    probs = probs / total
    entropy = -float(np.sum(probs * np.log(probs + 1.0e-12)))
    return entropy / math.log(max(len(values), 2))


def add_overlap_features(
    add: Any,
    variants: dict[str, dict[str, Any]],
) -> None:
    for left_index, left in enumerate(VARIANTS):
        for right in VARIANTS[left_index + 1:]:
            add(
                f'overlap10_{left}_{right}',
                doc_overlap(
                    variants[left]['ranked_doc_indices'],
                    variants[right]['ranked_doc_indices'],
                    k=10,
                ),
            )
            add(
                f'overlap100_{left}_{right}',
                doc_overlap(
                    variants[left]['ranked_doc_indices'],
                    variants[right]['ranked_doc_indices'],
                    k=100,
                ),
            )


def doc_overlap(left: Sequence[int], right: Sequence[int], *, k: int) -> float:
    if not left or not right:
        return 0.0
    left_set = set(left[:k])
    right_set = set(right[:k])
    return len(left_set & right_set) / float(min(k, len(left_set), len(right_set)))


def dense_teacher_score(
    ranked_doc_indices: Sequence[int],
    dense_ranks: dict[int, int],
    *,
    k: int,
) -> float:
    if not ranked_doc_indices:
        return 0.0
    dcg = 0.0
    for rank, doc_index in enumerate(ranked_doc_indices[:k], start=1):
        dense_rank = dense_ranks.get(int(doc_index))
        if dense_rank is None:
            continue
        gain = 1.0 / math.log2(float(dense_rank) + 1.0)
        dcg += gain / math.log2(float(rank) + 1.0)
    ideal = 0.0
    for rank in range(1, k + 1):
        gain = 1.0 / math.log2(float(rank) + 1.0)
        ideal += gain / math.log2(float(rank) + 1.0)
    return dcg / max(ideal, 1.0e-12)


def collect_router_examples(
    *,
    ctx_map: dict[tuple[str, str, int], Any],
    source_datasets: Sequence[str],
    active_dims: int,
    neural_model: Any,
    neural_metadata: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    rng = np.random.default_rng(args.seed)
    feature_rows = []
    labels = []
    feature_names: list[str] | None = None
    label_counts: Counter[str] = Counter()
    for dataset in source_datasets:
        raw_context, pca_context = paired_contexts(ctx_map, dataset, active_dims)
        query_indices = query_indices_for_training(
            len(pca_context.query_ids),
            fraction=args.router_query_fraction,
            rng=rng,
        )
        for query_index in query_indices:
            variants, features, names = build_variant_payloads(
                raw_context=raw_context,
                pca_context=pca_context,
                query_index=query_index,
                neural_model=neural_model,
                neural_metadata=neural_metadata,
                budget=parse_float_csv(args.budgets)[0],
                prefix=args.prefix,
                top_k=args.top_k,
            )
            if feature_names is None:
                feature_names = names
            scores = [
                dense_teacher_score(
                    variants[name]['ranked_doc_indices'],
                    pca_context.dense_rank_by_query[query_index],
                    k=10,
                )
                for name in VARIANTS
            ]
            label = int(np.argmax(np.asarray(scores)))
            feature_rows.append(features)
            labels.append(label)
            label_counts[VARIANTS[label]] += 1
            if len(labels) >= args.max_router_examples:
                break
        if len(labels) >= args.max_router_examples:
            break
    if not feature_rows or feature_names is None:
        raise ValueError('no router training examples collected')
    return (
        np.stack(feature_rows).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
        feature_names,
        dict(label_counts),
    )


def train_router(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    args: argparse.Namespace,
) -> tuple[RouterNet, dict[str, Any]]:
    torch.manual_seed(args.seed)
    scaled, means, stds = standardize_features(features)
    model = RouterNet(
        input_dims=scaled.shape[1],
        hidden_dims=args.router_hidden_dims,
        output_dims=len(VARIANTS),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.router_learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(scaled, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.router_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    losses = []
    model.train()
    for _epoch in range(args.router_epochs):
        batch_losses = []
        for batch_features, batch_labels in loader:
            logits = model(batch_features)
            loss = nn.functional.cross_entropy(logits, batch_labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(batch_losses)) if batch_losses else 0.0)
    metadata = {
        'feature_means': [float(value) for value in means.tolist()],
        'feature_stds': [float(value) for value in stds.tolist()],
        'losses': losses,
        'train_examples': int(len(labels)),
        'label_counts': {
            VARIANTS[index]: int(np.sum(labels == index))
            for index in range(len(VARIANTS))
        },
    }
    return model, metadata


def predict_router(
    *,
    model: RouterNet,
    metadata: dict[str, Any],
    features: np.ndarray,
) -> tuple[str, float]:
    means = np.asarray(metadata['feature_means'], dtype=np.float32)
    stds = np.asarray(metadata['feature_stds'], dtype=np.float32)
    scaled = (features[None, :] - means[None, :]) / stds[None, :]
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(scaled, dtype=torch.float32))[0]
        probs = torch.softmax(logits, dim=0).detach().cpu().numpy()
    choice = int(np.argmax(probs))
    return VARIANTS[choice], float(probs[choice])


def evaluate_heldout(
    *,
    ctx_map: dict[tuple[str, str, int], Any],
    heldout_dataset: str,
    active_dims: int,
    neural_model: Any,
    neural_metadata: dict[str, Any],
    router_model: RouterNet,
    router_metadata: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_context, pca_context = paired_contexts(ctx_map, heldout_dataset, active_dims)
    rows = []
    dense_metrics = evaluate_rankings(
        pca_context.dense_rankings,
        pca_context.qrels,
        top_k=args.top_k,
    )
    rows.append({
        'dataset': heldout_dataset,
        'source': 'dense_exact',
        'rotation': 'dense_exact',
        'active_dims': int(pca_context.doc_matrix.shape[1]),
        'budget_ratio': 1.0,
        'metrics': dense_metrics,
        'dense_rerank_metrics': dense_metrics,
        'dense_overlap@10': 1.0,
        'dense_overlap@100': 1.0,
        'dense_rerank_overlap@10': 1.0,
        'dense_rerank_overlap@100': 1.0,
        'fanout': {'mean_touched_ratio': 1.0},
    })
    per_source = {
        source: {'rankings': {}, 'dense': {}, 'touched': []}
        for source in [*VARIANTS, 'router']
    }
    choice_counts: Counter[str] = Counter()
    confidences = []
    budget = parse_float_csv(args.budgets)[0]
    for query_index, query_id in enumerate(pca_context.query_ids):
        variants, features, _names = build_variant_payloads(
            raw_context=raw_context,
            pca_context=pca_context,
            query_index=query_index,
            neural_model=neural_model,
            neural_metadata=neural_metadata,
            budget=budget,
            prefix=args.prefix,
            top_k=args.top_k,
        )
        for source, payload in variants.items():
            per_source[source]['rankings'][query_id] = payload['ranking']
            per_source[source]['dense'][query_id] = payload['dense_rerank']
            per_source[source]['touched'].append(len(payload['selected']))
        choice, confidence = predict_router(
            model=router_model,
            metadata=router_metadata,
            features=features,
        )
        choice_counts[choice] += 1
        confidences.append(confidence)
        payload = variants[choice]
        per_source['router']['rankings'][query_id] = payload['ranking']
        per_source['router']['dense'][query_id] = payload['dense_rerank']
        per_source['router']['touched'].append(len(payload['selected']))
    for source, payload in per_source.items():
        rows.append(build_eval_row(
            source=f'm377_{source}',
            dataset=heldout_dataset,
            active_dims=active_dims,
            budget=budget,
            payload=payload,
            context=pca_context,
            top_k=args.top_k,
        ))
    stats = {
        'heldout_dataset': heldout_dataset,
        'router_choice_counts': dict(choice_counts),
        'mean_router_confidence': mean(confidences),
    }
    return rows, stats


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
        'rotation': 'router_or_fixed',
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


def run_lodo_router(
    *,
    contexts: Sequence[Any],
    heldout_datasets: Sequence[str],
    active_dims: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ctx_map = context_map(contexts)
    rows = []
    folds = []
    datasets = sorted({context.dataset for context in contexts})
    for fold_index, heldout in enumerate(heldout_datasets):
        source_datasets = [dataset for dataset in datasets if dataset != heldout]
        train_contexts = [
            context for context in contexts
            if context.dataset != heldout
        ]
        print(
            f'[m377] fold {fold_index + 1}/{len(heldout_datasets)} '
            f'heldout={heldout}',
            flush=True,
        )
        fold_started = time.perf_counter()
        scorer_args = args_for_fold(args, fold_index)
        print('[m377] training source M372 scorer', flush=True)
        features, targets, weights = collect_regression_examples(
            contexts=train_contexts,
            args=scorer_args,
        )
        neural_model, neural_metadata = train_regression_model(
            features=features,
            targets=targets,
            weights=weights,
            args=scorer_args,
        )
        print('[m377] collecting router examples', flush=True)
        router_features, labels, router_feature_names, label_counts = (
            collect_router_examples(
                ctx_map=ctx_map,
                source_datasets=source_datasets,
                active_dims=active_dims,
                neural_model=neural_model,
                neural_metadata=neural_metadata,
                args=scorer_args,
            )
        )
        router_model, router_metadata = train_router(
            features=router_features,
            labels=labels,
            args=scorer_args,
        )
        print('[m377] evaluating heldout router', flush=True)
        fold_rows, fold_stats = evaluate_heldout(
            ctx_map=ctx_map,
            heldout_dataset=heldout,
            active_dims=active_dims,
            neural_model=neural_model,
            neural_metadata=neural_metadata,
            router_model=router_model,
            router_metadata=router_metadata,
            args=args,
        )
        rows.extend(fold_rows)
        folds.append({
            'heldout_dataset': heldout,
            'source_dataset_count': len(source_datasets),
            'scorer_train_examples': int(neural_metadata['train_examples']),
            'scorer_losses': neural_metadata['losses'],
            'router_train_examples': int(router_metadata['train_examples']),
            'router_label_counts': label_counts,
            'router_training_label_counts': router_metadata['label_counts'],
            'router_losses': router_metadata['losses'],
            'router_feature_names': router_feature_names,
            **fold_stats,
            'elapsed_seconds': time.perf_counter() - fold_started,
        })
    return rows, folds


def args_for_fold(args: argparse.Namespace, fold_index: int) -> argparse.Namespace:
    fold_args = argparse.Namespace(**vars(args))
    fold_args.seed = args.seed + 1009 * fold_index
    fold_args.train_query_fraction = args.source_train_query_fraction
    return fold_args


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# II-42 M377 Query/Corpus Router Report',
        '',
        'M377A trains a global query/corpus-conditioned router without dataset '
        'ids. It chooses among fixed dense-only posting scorers using observable '
        'query/corpus/candidate-pool features.',
        '',
        '## Setup',
        '',
        f"- Heldout datasets: `{payload['arguments']['heldout_datasets']}`",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budget: `{payload['arguments']['budgets']}`",
        f"- Variants: `{','.join(payload['variants'])}`",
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
        '## Per-Fold Router Stats',
        '',
        '| Heldout | Choices | Mean confidence | Router examples | Seconds |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for fold in payload['folds']:
        choices = ', '.join(
            f'{key}:{value}'
            for key, value in sorted(fold['router_choice_counts'].items())
        )
        lines.append(
            f"| {fold['heldout_dataset']} | `{choices}` | "
            f"{fold['mean_router_confidence']:.4f} | "
            f"{fold['router_train_examples']} | "
            f"{fold['elapsed_seconds']:.2f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- The router is valid only if it beats strong fixed scorers without using '
        'dataset id.',
        '- If router gains are concentrated on one heldout dataset and fixed '
        'scorers degrade elsewhere, expand only after adding risk controls.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started_at = time.perf_counter()
    datasets = parse_csv(args.datasets)
    active_dims_values = parse_int_csv(args.active_dims)
    if active_dims_values != [128] and len(active_dims_values) != 1:
        raise ValueError('M377A expects one active-dims value')
    active_dims = active_dims_values[0]
    contexts = build_contexts(
        data_root=args.data_root,
        datasets=datasets,
        rotations=parse_csv(args.rotations),
        active_dims_values=[active_dims],
        top_k=args.top_k,
    )
    rows, folds = run_lodo_router(
        contexts=contexts,
        heldout_datasets=parse_csv(args.heldout_datasets),
        active_dims=active_dims,
        args=args,
    )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m377.query_corpus_router.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'variants': list(VARIANTS),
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
    print(f'[m377] wrote {json_path}', flush=True)
    print(f'[m377] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
