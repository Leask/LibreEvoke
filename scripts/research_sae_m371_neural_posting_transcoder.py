#!/usr/bin/env python3
"""M371 neural posting transcoder.

M370 showed that learned posting admission can produce near-dense candidate
sets at low touch budgets. M371 trains a small neural document scorer over
aggregated posting evidence, so candidate admission and candidate ranking are
optimized through the same posting-only score.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from dataclasses import dataclass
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
    average_metric_payloads,
    evaluate_rankings,
    filter_qrels,
    load_embedding_rows,
    load_quality_qrels,
    rank_all,
    ranking_overlap,
    rows_to_matrix,
    top_indices,
    topk_sparse,
)
from research_sae_m368_rotated_coordinate_posting_eval import pca_doc_rotation


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m371-neural-posting-transcoder')
DEFAULT_ROTATIONS = 'raw,pca_doc'
DEFAULT_ACTIVE_DIMS = '128'
DEFAULT_BUDGETS = '0.10,0.20,0.35,0.50,0.80'


@dataclass
class PostingContext:
    dataset: str
    rotation: str
    active_dims: int
    doc_ids: list[str]
    query_ids: list[str]
    doc_matrix: np.ndarray
    query_matrix: np.ndarray
    doc_sparse: np.ndarray
    query_sparse: np.ndarray
    postings: dict[tuple[int, int], list[tuple[int, float]]]
    qrels: dict[str, dict[str, float]]
    dense_rankings: dict[str, list[tuple[str, float]]]
    dense_top100: list[set[int]]
    dense_rank_by_query: list[dict[int, int]]


class PostingTranscoder(nn.Module):
    def __init__(self, input_dims: int, hidden_dims: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dims, hidden_dims),
            nn.ReLU(),
            nn.LayerNorm(hidden_dims),
            nn.Linear(hidden_dims, hidden_dims // 2),
            nn.ReLU(),
            nn.Linear(hidden_dims // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train/evaluate a neural posting transcoder.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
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
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=371)
    parser.add_argument('--report-name', default='m371_neural_transcoder.md')
    parser.add_argument('--json-name', default='m371_neural_transcoder.json')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    values = sorted({int(item) for item in parse_csv(raw)})
    if not values:
        raise ValueError('integer csv must not be empty')
    return values


def parse_float_csv(raw: str) -> list[float]:
    values = sorted({float(item) for item in parse_csv(raw)})
    if not values:
        raise ValueError('float csv must not be empty')
    return values


def feature_names() -> list[str]:
    return [
        'sparse_dot',
        'edge_count_fraction',
        'sum_impact',
        'max_impact',
        'mean_impact',
        'matched_query_mass_fraction',
        'sum_doc_abs',
        'sum_reciprocal_rank',
        'best_rank_fraction',
        'log_candidate_edges',
        'active_fraction',
        'is_pca_doc',
    ]


def apply_rotation(
    name: str,
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if name == 'raw':
        return doc_matrix, query_matrix
    if name == 'pca_doc':
        rotation = pca_doc_rotation(doc_matrix)
        return doc_matrix @ rotation, query_matrix @ rotation
    raise ValueError(f'unknown rotation: {name}')


def build_postings(
    doc_sparse: np.ndarray,
) -> dict[tuple[int, int], list[tuple[int, float, int]]]:
    postings: dict[tuple[int, int], list[tuple[int, float, int]]] = defaultdict(list)
    nonzero_rows, nonzero_cols = np.nonzero(doc_sparse)
    for doc_index, dim in zip(nonzero_rows.tolist(), nonzero_cols.tolist()):
        value = float(doc_sparse[doc_index, dim])
        if value > 0.0:
            postings[(int(dim), 1)].append((int(doc_index), value, 0))
        elif value < 0.0:
            postings[(int(dim), -1)].append((int(doc_index), value, 0))
    output = {}
    for key, rows in postings.items():
        if key[1] > 0:
            rows.sort(key=lambda item: item[1], reverse=True)
        else:
            rows.sort(key=lambda item: item[1])
        output[key] = [
            (doc_index, value, rank)
            for rank, (doc_index, value, _old_rank) in enumerate(rows, start=1)
        ]
    return output


def build_contexts(
    *,
    data_root: Path,
    datasets: Sequence[str],
    rotations: Sequence[str],
    active_dims_values: Sequence[int],
    top_k: int,
) -> list[PostingContext]:
    contexts = []
    for dataset in datasets:
        print(f'[m371] loading {dataset}', flush=True)
        dataset_dir = data_root / dataset
        documents = load_embedding_rows(dataset_dir / 'documents.jsonl')
        queries = load_embedding_rows(dataset_dir / 'queries.jsonl')
        doc_ids = [row.row_id for row in documents]
        query_ids = [row.row_id for row in queries]
        doc_matrix = rows_to_matrix(documents)
        query_matrix = rows_to_matrix(queries)
        qrels_raw = load_quality_qrels(dataset_dir / 'quality_qrels.json')
        qrels = filter_qrels(
            qrels_raw,
            query_ids=set(query_ids),
            doc_ids=set(doc_ids),
        )
        dense_rankings = rank_all(
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            query_ids=query_ids,
            doc_ids=doc_ids,
            top_k=top_k,
        )
        dense_top100 = dense_top_indices(
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            top_k=top_k,
        )
        dense_rank_by_query = [
            {doc_index: rank for rank, doc_index in enumerate(indices, start=1)}
            for indices in dense_top100
        ]
        for rotation in rotations:
            rotated_docs, rotated_queries = apply_rotation(
                rotation,
                doc_matrix=doc_matrix,
                query_matrix=query_matrix,
            )
            for active_dims in active_dims_values:
                doc_sparse = topk_sparse(rotated_docs, active_dims=active_dims)
                query_sparse = topk_sparse(
                    rotated_queries,
                    active_dims=active_dims,
                )
                contexts.append(
                    PostingContext(
                        dataset=dataset,
                        rotation=rotation,
                        active_dims=int(active_dims),
                        doc_ids=doc_ids,
                        query_ids=query_ids,
                        doc_matrix=doc_matrix,
                        query_matrix=query_matrix,
                        doc_sparse=doc_sparse,
                        query_sparse=query_sparse,
                        postings=build_postings(doc_sparse),
                        qrels=qrels,
                        dense_rankings=dense_rankings,
                        dense_top100=[set(row) for row in dense_top100],
                        dense_rank_by_query=dense_rank_by_query,
                    ),
                )
    return contexts


def dense_top_indices(
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    top_k: int,
) -> list[np.ndarray]:
    scores = query_matrix @ doc_matrix.T
    return [
        top_indices(scores[query_index], top_k=top_k)
        for query_index in range(scores.shape[0])
    ]


def query_active_dims(
    context: PostingContext,
    query_index: int,
) -> tuple[np.ndarray, float]:
    query_vector = context.query_sparse[query_index]
    dims = np.flatnonzero(query_vector)
    if len(dims) == 0:
        return dims, 0.0
    order = np.argsort(-np.abs(query_vector[dims]), kind='mergesort')
    sorted_dims = dims[order]
    query_mass = float(np.sum(np.abs(query_vector[sorted_dims])))
    return sorted_dims, query_mass


def candidate_features_for_query(
    *,
    context: PostingContext,
    query_index: int,
    prefix: int,
) -> tuple[np.ndarray, np.ndarray]:
    dims, query_mass = query_active_dims(context, query_index)
    if len(dims) == 0:
        empty = np.empty((0, len(feature_names())), dtype=np.float32)
        return np.empty((0,), dtype=np.int64), empty
    query_vector = context.query_sparse[query_index]
    aggregates: dict[int, list[float]] = {}
    for dim in dims.tolist():
        query_value = float(query_vector[dim])
        sign = 1 if query_value >= 0.0 else -1
        q_abs = abs(query_value)
        rows = context.postings.get((int(dim), sign), [])[:prefix]
        list_df = max(len(context.postings.get((int(dim), sign), [])), 1)
        for doc_index, doc_value, rank in rows:
            doc_abs = abs(float(doc_value))
            impact = q_abs * doc_abs
            rank_fraction = rank / float(list_df)
            values = aggregates.setdefault(
                int(doc_index),
                [
                    0.0,    # count
                    0.0,    # sum impact
                    0.0,    # max impact
                    0.0,    # matched query mass
                    0.0,    # sum doc abs
                    0.0,    # sum reciprocal rank
                    1.0,    # best rank fraction
                ],
            )
            values[0] += 1.0
            values[1] += impact
            values[2] = max(values[2], impact)
            values[3] += q_abs
            values[4] += doc_abs
            values[5] += 1.0 / float(rank)
            values[6] = min(values[6], rank_fraction)
    if not aggregates:
        empty = np.empty((0, len(feature_names())), dtype=np.float32)
        return np.empty((0,), dtype=np.int64), empty
    doc_indices = np.asarray(sorted(aggregates), dtype=np.int64)
    sparse_scores = context.doc_sparse[doc_indices] @ query_vector
    features = np.zeros((len(doc_indices), len(feature_names())), dtype=np.float32)
    for row_index, doc_index in enumerate(doc_indices.tolist()):
        values = aggregates[int(doc_index)]
        edge_count = values[0]
        sum_impact = values[1]
        max_impact = values[2]
        matched_query_mass = values[3]
        features[row_index, 0] = float(sparse_scores[row_index])
        features[row_index, 1] = edge_count / max(float(context.active_dims), 1.0)
        features[row_index, 2] = sum_impact
        features[row_index, 3] = max_impact
        features[row_index, 4] = sum_impact / max(edge_count, 1.0)
        features[row_index, 5] = matched_query_mass / max(query_mass, 1.0e-12)
        features[row_index, 6] = values[4]
        features[row_index, 7] = values[5]
        features[row_index, 8] = values[6]
        features[row_index, 9] = math.log1p(edge_count)
        features[row_index, 10] = (
            context.active_dims / float(context.doc_sparse.shape[1])
        )
        features[row_index, 11] = 1.0 if context.rotation == 'pca_doc' else 0.0
    return doc_indices, features


def collect_training_examples(
    *,
    contexts: Sequence[PostingContext],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(args.seed)
    feature_batches = []
    label_batches = []
    weight_batches = []
    for context in contexts:
        query_indices = np.arange(len(context.query_ids))
        rng.shuffle(query_indices)
        train_count = max(
            1,
            int(round(len(query_indices) * args.train_query_fraction)),
        )
        for query_index in sorted(query_indices[:train_count].tolist()):
            features, labels, weights = collect_query_examples(
                context=context,
                query_index=query_index,
                prefix=args.prefix,
                rng=rng,
                negatives_per_positive=args.negatives_per_positive,
                min_negatives=args.min_negatives_per_query,
                max_positives=args.max_positives_per_query,
            )
            if len(labels) == 0:
                continue
            feature_batches.append(features)
            label_batches.append(labels)
            weight_batches.append(weights)
    if not feature_batches:
        raise ValueError('no training examples collected')
    features = np.concatenate(feature_batches, axis=0)
    labels = np.concatenate(label_batches, axis=0)
    weights = np.concatenate(weight_batches, axis=0)
    if len(labels) > args.max_train_examples:
        features, labels, weights = stratified_subsample(
            features,
            labels,
            weights,
            max_examples=args.max_train_examples,
            rng=rng,
        )
    return features, labels, weights


def collect_query_examples(
    *,
    context: PostingContext,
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
    dense_ranks = context.dense_rank_by_query[query_index]
    labels = np.asarray(
        [1.0 if int(doc_index) in dense_ranks else 0.0 for doc_index in doc_indices],
        dtype=np.float32,
    )
    weights = np.ones_like(labels, dtype=np.float32)
    for row_index, doc_index in enumerate(doc_indices.tolist()):
        rank = dense_ranks.get(int(doc_index))
        if rank is not None:
            weights[row_index] = 1.0 + 4.0 / math.log2(float(rank) + 1.0)
    positive_indices = np.flatnonzero(labels > 0.0)
    negative_indices = np.flatnonzero(labels <= 0.0)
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
        return features[:0], labels[:0], weights[:0]
    rng.shuffle(selected)
    return features[selected], labels[selected], weights[selected]


def stratified_subsample(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    *,
    max_examples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positives = np.flatnonzero(labels > 0.0)
    negatives = np.flatnonzero(labels <= 0.0)
    positive_keep = min(len(positives), max(1, max_examples // 4))
    negative_keep = max_examples - positive_keep
    positive_selected = rng.choice(positives, size=positive_keep, replace=False)
    negative_selected = rng.choice(
        negatives,
        size=min(len(negatives), negative_keep),
        replace=False,
    )
    selected = np.concatenate([positive_selected, negative_selected])
    rng.shuffle(selected)
    return features[selected], labels[selected], weights[selected]


def standardize_features(
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = features.mean(axis=0, keepdims=True)
    stds = features.std(axis=0, keepdims=True)
    stds[stds < 1.0e-6] = 1.0
    return (features - means) / stds, means.squeeze(0), stds.squeeze(0)


def train_model(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    args: argparse.Namespace,
) -> tuple[PostingTranscoder, dict[str, Any]]:
    torch.manual_seed(args.seed)
    scaled, means, stds = standardize_features(features)
    model = PostingTranscoder(scaled.shape[1], args.hidden_dims)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(scaled, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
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
        for batch_features, batch_labels, batch_weights in loader:
            logits = model(batch_features)
            loss_values = nn.functional.binary_cross_entropy_with_logits(
                logits,
                batch_labels,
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
        'losses': losses,
        'train_examples': int(len(labels)),
        'positive_rate': float(np.mean(labels)),
    }
    return model, metadata


def predict_scores(
    *,
    model: PostingTranscoder,
    features: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    if len(features) == 0:
        return np.empty((0,), dtype=np.float32)
    scaled = (features - means[None, :]) / stds[None, :]
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(scaled, dtype=torch.float32))
    return logits.detach().cpu().numpy().astype(np.float32)


def run_evaluation(
    *,
    contexts: Sequence[PostingContext],
    model: PostingTranscoder,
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
            f'[m371] eval {context.dataset} '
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
            budget: {'neural': {}, 'dense': {}, 'touched': []}
            for budget in budgets
        }
        for query_index, query_id in enumerate(context.query_ids):
            doc_indices, features = candidate_features_for_query(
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
                neural_rows = rows_from_scores(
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
                per_budget_rankings[budget]['neural'][query_id] = neural_rows
                per_budget_rankings[budget]['dense'][query_id] = dense_rows
        for budget in budgets:
            payload = per_budget_rankings[budget]
            source = (
                f'neural_{context.rotation}_k{context.active_dims}_'
                f'budget{budget:.2f}'
            )
            rows.append({
                'dataset': context.dataset,
                'source': source,
                'rotation': context.rotation,
                'active_dims': context.active_dims,
                'budget_ratio': float(budget),
                'metrics': evaluate_rankings(
                    payload['neural'],
                    context.qrels,
                    top_k=top_k,
                ),
                'dense_rerank_metrics': evaluate_rankings(
                    payload['dense'],
                    context.qrels,
                    top_k=top_k,
                ),
                'dense_overlap@10': ranking_overlap(
                    payload['neural'],
                    context.dense_rankings,
                    k=10,
                ),
                'dense_overlap@100': ranking_overlap(
                    payload['neural'],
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


def select_budget(
    doc_indices: np.ndarray,
    scores: np.ndarray,
    budget_docs: int,
) -> np.ndarray:
    if len(doc_indices) == 0:
        return doc_indices
    if len(doc_indices) <= budget_docs:
        return doc_indices
    local_top = top_indices(scores, top_k=budget_docs)
    return doc_indices[local_top]


def rows_from_scores(
    *,
    doc_ids: Sequence[str],
    doc_indices: np.ndarray,
    scores: np.ndarray,
    original_doc_indices: np.ndarray,
    top_k: int,
) -> list[tuple[str, float]]:
    if len(doc_indices) == 0:
        return []
    score_by_doc = {
        int(doc_index): float(score)
        for doc_index, score in zip(original_doc_indices.tolist(), scores.tolist())
    }
    selected_scores = np.asarray(
        [score_by_doc[int(doc_index)] for doc_index in doc_indices],
        dtype=np.float32,
    )
    order = np.argsort(-selected_scores, kind='mergesort')[:top_k]
    return [
        (doc_ids[int(doc_indices[index])], float(selected_scores[index]))
        for index in order
    ]


def dense_rerank_rows(
    *,
    context: PostingContext,
    query_index: int,
    doc_indices: np.ndarray,
    top_k: int,
) -> list[tuple[str, float]]:
    if len(doc_indices) == 0:
        return []
    scores = context.doc_matrix[doc_indices] @ context.query_matrix[query_index]
    order = np.argsort(-scores, kind='mergesort')[:top_k]
    return [
        (context.doc_ids[int(doc_indices[index])], float(scores[index]))
        for index in order
    ]


def macro_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    source_names = []
    for row in rows:
        if row['source'] not in source_names:
            source_names.append(row['source'])
    output = []
    for source in source_names:
        selected = [row for row in rows if row['source'] == source]
        output.append({
            'source': source,
            'rotation': selected[0]['rotation'],
            'active_dims': int(selected[0]['active_dims']),
            'budget_ratio': float(selected[0]['budget_ratio']),
            'metrics': average_metric_payloads(
                [row['metrics'] for row in selected],
            ),
            'dense_rerank_metrics': average_metric_payloads(
                [row['dense_rerank_metrics'] for row in selected],
            ),
            'dense_overlap@10': mean([
                float(row['dense_overlap@10']) for row in selected
            ]),
            'dense_overlap@100': mean([
                float(row['dense_overlap@100']) for row in selected
            ]),
            'dense_rerank_overlap@10': mean([
                float(row['dense_rerank_overlap@10']) for row in selected
            ]),
            'dense_rerank_overlap@100': mean([
                float(row['dense_rerank_overlap@100']) for row in selected
            ]),
            'mean_touched_ratio': mean([
                float(row['fanout']['mean_touched_ratio'])
                for row in selected
            ]),
        })
    return output


def frontier_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for threshold in (0.10, 0.20, 0.35, 0.50, 0.80, 1.0):
        candidates = [
            row for row in rows
            if row['source'] != 'dense_exact'
            and row['mean_touched_ratio'] <= threshold
        ]
        if not candidates:
            output.append({'threshold': threshold, 'source': None})
            continue
        best = max(
            candidates,
            key=lambda row: (
                row['metrics']['ndcg@10'],
                row['metrics']['recall@100'],
                row['dense_rerank_metrics']['ndcg@10'],
            ),
        )
        output.append({'threshold': threshold, **best})
    return output


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dense = next(row for row in payload['macro'] if row['source'] == 'dense_exact')
    lines = [
        '# II-42 M371 Neural Posting Transcoder Report',
        '',
        'M371 trains a small neural document scorer over aggregated posting '
        'evidence. It directly scores candidates for both admission and ranking.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {payload['dataset_count']}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budgets: `{payload['arguments']['budgets']}`",
        f"- Train examples: {payload['train']['train_examples']}",
        f"- Positive rate: {payload['train']['positive_rate']:.4f}",
        f"- Losses: `{payload['train']['losses']}`",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Dense Baseline',
        '',
        '| R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        metric_row(dense['metrics']),
        '',
        '## Neural Frontier',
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
        '- Compare against M370 learned logistic admission, not only M369 caps.',
        '- If neural scoring beats M370 sparse score, the transcoder direction '
        'is validated.',
        '- If dense-rerank remains much higher than neural score, admission is '
        'working but ranking needs a stronger listwise scorer.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f"| {metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
        f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} |"
    )


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    output = {}
    for key, value in vars(args).items():
        output[key] = str(value) if isinstance(value, Path) else value
    return output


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
    print('[m371] collecting train examples', flush=True)
    features, labels, weights = collect_training_examples(
        contexts=contexts,
        args=args,
    )
    print('[m371] training neural transcoder', flush=True)
    model, train_metadata = train_model(
        features=features,
        labels=labels,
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
        'schema': 'ii42.m371.neural_posting_transcoder.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'dataset_count': len(datasets),
        'feature_names': feature_names(),
        'train': {
            'train_examples': train_metadata['train_examples'],
            'positive_rate': train_metadata['positive_rate'],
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
    print(f'[m371] wrote {json_path}', flush=True)
    print(f'[m371] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
