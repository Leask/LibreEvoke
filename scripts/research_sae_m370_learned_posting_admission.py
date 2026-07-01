#!/usr/bin/env python3
"""M370 learned posting-admission policy.

This dense-only diagnostic tests whether a lightweight model can learn which
shared coordinate postings are worth opening. The teacher is exact dense top100;
qrels are used only for final evaluation.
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m370-learned-posting-admission')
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


@dataclass
class AdmissionModel:
    scaler: StandardScaler
    classifier: LogisticRegression
    feature_names: list[str]
    train_examples: int
    positive_rate: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train/evaluate learned coordinate posting admission.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--budgets', default=DEFAULT_BUDGETS)
    parser.add_argument('--train-prefix', type=int, default=256)
    parser.add_argument('--eval-prefix', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--negatives-per-positive', type=int, default=5)
    parser.add_argument('--min-negatives-per-query', type=int, default=32)
    parser.add_argument('--max-positives-per-query', type=int, default=256)
    parser.add_argument('--max-train-examples', type=int, default=300000)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=370)
    parser.add_argument('--report-name', default='m370_learned_admission.md')
    parser.add_argument('--json-name', default='m370_learned_admission.json')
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


def build_postings(doc_sparse: np.ndarray) -> dict[tuple[int, int], list[tuple[int, float]]]:
    postings: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    nonzero_rows, nonzero_cols = np.nonzero(doc_sparse)
    for doc_index, dim in zip(nonzero_rows.tolist(), nonzero_cols.tolist()):
        value = float(doc_sparse[doc_index, dim])
        if value > 0.0:
            postings[(int(dim), 1)].append((int(doc_index), value))
        elif value < 0.0:
            postings[(int(dim), -1)].append((int(doc_index), value))
    for key, rows in postings.items():
        if key[1] > 0:
            rows.sort(key=lambda item: item[1], reverse=True)
        else:
            rows.sort(key=lambda item: item[1])
    return dict(postings)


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
        print(f'[m370] loading {dataset}', flush=True)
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
                        dense_top100=dense_top100,
                    ),
                )
    return contexts


def dense_top_indices(
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    top_k: int,
) -> list[set[int]]:
    scores = query_matrix @ doc_matrix.T
    rows = []
    for query_index in range(scores.shape[0]):
        rows.append(set(top_indices(scores[query_index], top_k=top_k).tolist()))
    return rows


def feature_names() -> list[str]:
    return [
        'q_abs',
        'doc_abs',
        'impact_abs',
        'log_rank',
        'rank_fraction',
        'log_df',
        'query_dim_rank_fraction',
        'query_mass_fraction',
        'active_fraction',
        'is_pca_doc',
    ]


def edge_features(
    *,
    context: PostingContext,
    query_index: int,
    dim: int,
    dim_rank: int,
    query_mass: float,
    rows: Sequence[tuple[int, float]],
    start_rank: int,
) -> np.ndarray:
    query_value = float(context.query_sparse[query_index, dim])
    q_abs = abs(query_value)
    list_df = max(len(rows), 1)
    active_fraction = context.active_dims / float(context.doc_sparse.shape[1])
    is_pca = 1.0 if context.rotation == 'pca_doc' else 0.0
    features = np.zeros((len(rows), len(feature_names())), dtype=np.float32)
    if not rows:
        return features
    doc_values = np.asarray([abs(value) for _idx, value in rows], dtype=np.float32)
    ranks = np.arange(start_rank, start_rank + len(rows), dtype=np.float32)
    features[:, 0] = q_abs
    features[:, 1] = doc_values
    features[:, 2] = q_abs * doc_values
    features[:, 3] = np.log1p(ranks)
    features[:, 4] = ranks / float(list_df)
    features[:, 5] = math.log1p(float(list_df))
    features[:, 6] = dim_rank / max(float(context.active_dims), 1.0)
    features[:, 7] = q_abs / max(query_mass, 1.0e-12)
    features[:, 8] = active_fraction
    features[:, 9] = is_pca
    return features


def query_active_dims(
    context: PostingContext,
    query_index: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    query_vector = context.query_sparse[query_index]
    dims = np.flatnonzero(query_vector)
    if len(dims) == 0:
        return dims, dims, 0.0
    order = np.argsort(-np.abs(query_vector[dims]), kind='mergesort')
    sorted_dims = dims[order]
    query_mass = float(np.sum(np.abs(query_vector[sorted_dims])))
    return dims, sorted_dims, query_mass


def collect_training_examples(
    *,
    contexts: Sequence[PostingContext],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(args.seed)
    feature_batches = []
    label_batches = []
    for context in contexts:
        query_count = len(context.query_ids)
        train_count = max(1, int(round(query_count * args.train_query_fraction)))
        train_indices = np.arange(query_count)
        rng.shuffle(train_indices)
        train_indices = sorted(train_indices[:train_count].tolist())
        for query_index in train_indices:
            features, labels = collect_query_examples(
                context=context,
                query_index=query_index,
                prefix=args.train_prefix,
                rng=rng,
                negatives_per_positive=args.negatives_per_positive,
                min_negatives=args.min_negatives_per_query,
                max_positives=args.max_positives_per_query,
            )
            if len(labels) == 0:
                continue
            feature_batches.append(features)
            label_batches.append(labels)
    if not feature_batches:
        raise ValueError('no training examples collected')
    features = np.concatenate(feature_batches, axis=0)
    labels = np.concatenate(label_batches, axis=0)
    if len(labels) > args.max_train_examples:
        features, labels = stratified_subsample(
            features,
            labels,
            max_examples=args.max_train_examples,
            rng=rng,
        )
    return features, labels


def collect_query_examples(
    *,
    context: PostingContext,
    query_index: int,
    prefix: int,
    rng: np.random.Generator,
    negatives_per_positive: int,
    min_negatives: int,
    max_positives: int,
) -> tuple[np.ndarray, np.ndarray]:
    _dims, sorted_dims, query_mass = query_active_dims(context, query_index)
    if len(sorted_dims) == 0:
        empty_features = np.empty((0, len(feature_names())), dtype=np.float32)
        return empty_features, np.empty((0,), dtype=np.int8)
    target = context.dense_top100[query_index]
    feature_rows = []
    labels = []
    dim_rank_by_dim = {int(dim): rank for rank, dim in enumerate(sorted_dims)}
    for dim in sorted_dims.tolist():
        query_value = float(context.query_sparse[query_index, dim])
        sign = 1 if query_value >= 0.0 else -1
        rows = context.postings.get((int(dim), sign), [])[:prefix]
        if not rows:
            continue
        features = edge_features(
            context=context,
            query_index=query_index,
            dim=int(dim),
            dim_rank=dim_rank_by_dim[int(dim)],
            query_mass=query_mass,
            rows=rows,
            start_rank=1,
        )
        edge_labels = np.asarray(
            [1 if doc_index in target else 0 for doc_index, _value in rows],
            dtype=np.int8,
        )
        feature_rows.append(features)
        labels.append(edge_labels)
    if not feature_rows:
        empty_features = np.empty((0, len(feature_names())), dtype=np.float32)
        return empty_features, np.empty((0,), dtype=np.int8)
    features = np.concatenate(feature_rows, axis=0)
    labels_array = np.concatenate(labels, axis=0)
    positive_indices = np.flatnonzero(labels_array == 1)
    negative_indices = np.flatnonzero(labels_array == 0)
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
        return features[:0], labels_array[:0]
    rng.shuffle(selected)
    return features[selected], labels_array[selected]


def stratified_subsample(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    max_examples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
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
    return features[selected], labels[selected]


def train_model(
    *,
    contexts: Sequence[PostingContext],
    args: argparse.Namespace,
) -> AdmissionModel:
    features, labels = collect_training_examples(contexts=contexts, args=args)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    classifier = LogisticRegression(
        class_weight='balanced',
        max_iter=200,
        n_jobs=1,
        random_state=args.seed,
    )
    classifier.fit(scaled, labels)
    return AdmissionModel(
        scaler=scaler,
        classifier=classifier,
        feature_names=feature_names(),
        train_examples=int(len(labels)),
        positive_rate=float(np.mean(labels)),
    )


def predict_scores(model: AdmissionModel, features: np.ndarray) -> np.ndarray:
    if len(features) == 0:
        return np.asarray([], dtype=np.float32)
    scaled = model.scaler.transform(features)
    probabilities = model.classifier.predict_proba(scaled)[:, 1]
    return probabilities.astype(np.float32)


def learned_budget_rankings(
    *,
    context: PostingContext,
    model: AdmissionModel,
    budget_ratio: float,
    eval_prefix: int,
    top_k: int,
) -> dict[str, Any]:
    sparse_rankings: dict[str, list[tuple[str, float]]] = {}
    dense_rerankings: dict[str, list[tuple[str, float]]] = {}
    touched_counts = []
    budget_docs = max(top_k, int(math.ceil(len(context.doc_ids) * budget_ratio)))
    for query_index, query_id in enumerate(context.query_ids):
        scores = admission_scores_for_query(
            context=context,
            model=model,
            query_index=query_index,
            prefix=eval_prefix,
        )
        nonzero = np.flatnonzero(scores > 0.0)
        if len(nonzero) == 0:
            sparse_rankings[query_id] = []
            dense_rerankings[query_id] = []
            touched_counts.append(0)
            continue
        if len(nonzero) <= budget_docs:
            candidates = nonzero
        else:
            local_top = top_indices(scores[nonzero], top_k=budget_docs)
            candidates = nonzero[local_top]
        touched_counts.append(len(candidates))
        sparse_rankings[query_id] = score_candidates(
            query_vector=context.query_sparse[query_index],
            doc_matrix=context.doc_sparse,
            doc_ids=context.doc_ids,
            candidates=candidates,
            top_k=top_k,
        )
        dense_rerankings[query_id] = score_candidates(
            query_vector=context.query_matrix[query_index],
            doc_matrix=context.doc_matrix,
            doc_ids=context.doc_ids,
            candidates=candidates,
            top_k=top_k,
        )
    fanout = {
        'budget_ratio': float(budget_ratio),
        'budget_docs': float(budget_docs),
        'mean_touched_docs': mean([float(value) for value in touched_counts]),
        'mean_touched_ratio': (
            mean([float(value) for value in touched_counts])
            / float(len(context.doc_ids))
        ),
        'max_touched_docs': float(max(touched_counts) if touched_counts else 0),
        'min_touched_docs': float(min(touched_counts) if touched_counts else 0),
    }
    return {
        'sparse_rankings': sparse_rankings,
        'dense_rerankings': dense_rerankings,
        'fanout': fanout,
    }


def admission_scores_for_query(
    *,
    context: PostingContext,
    model: AdmissionModel,
    query_index: int,
    prefix: int,
) -> np.ndarray:
    scores = np.zeros((len(context.doc_ids),), dtype=np.float32)
    _dims, sorted_dims, query_mass = query_active_dims(context, query_index)
    dim_rank_by_dim = {int(dim): rank for rank, dim in enumerate(sorted_dims)}
    for dim in sorted_dims.tolist():
        query_value = float(context.query_sparse[query_index, dim])
        sign = 1 if query_value >= 0.0 else -1
        rows = context.postings.get((int(dim), sign), [])[:prefix]
        if not rows:
            continue
        features = edge_features(
            context=context,
            query_index=query_index,
            dim=int(dim),
            dim_rank=dim_rank_by_dim[int(dim)],
            query_mass=query_mass,
            rows=rows,
            start_rank=1,
        )
        edge_scores = predict_scores(model, features)
        doc_indices = np.asarray([doc_index for doc_index, _value in rows])
        np.add.at(scores, doc_indices, edge_scores)
    return scores


def score_candidates(
    *,
    query_vector: np.ndarray,
    doc_matrix: np.ndarray,
    doc_ids: Sequence[str],
    candidates: np.ndarray,
    top_k: int,
) -> list[tuple[str, float]]:
    if len(candidates) == 0:
        return []
    candidate_scores = doc_matrix[candidates] @ query_vector
    order = np.argsort(-candidate_scores, kind='mergesort')[:top_k]
    return [
        (doc_ids[int(candidates[index])], float(candidate_scores[index]))
        for index in order
    ]


def run_evaluation(
    *,
    contexts: Sequence[PostingContext],
    model: AdmissionModel,
    budgets: Sequence[float],
    eval_prefix: int,
    top_k: int,
) -> list[dict[str, Any]]:
    rows = []
    for context in contexts:
        print(
            f'[m370] eval {context.dataset} '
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
            'fanout': {
                'mean_touched_docs': float(len(context.doc_ids)),
                'mean_touched_ratio': 1.0,
            },
        })
        for budget in budgets:
            result = learned_budget_rankings(
                context=context,
                model=model,
                budget_ratio=budget,
                eval_prefix=eval_prefix,
                top_k=top_k,
            )
            sparse_rankings = result['sparse_rankings']
            dense_rerankings = result['dense_rerankings']
            source = (
                f'learned_{context.rotation}_k{context.active_dims}_'
                f'budget{budget:.2f}'
            )
            rows.append({
                'dataset': context.dataset,
                'source': source,
                'rotation': context.rotation,
                'active_dims': context.active_dims,
                'budget_ratio': float(budget),
                'metrics': evaluate_rankings(
                    sparse_rankings,
                    context.qrels,
                    top_k=top_k,
                ),
                'dense_rerank_metrics': evaluate_rankings(
                    dense_rerankings,
                    context.qrels,
                    top_k=top_k,
                ),
                'dense_overlap@10': ranking_overlap(
                    sparse_rankings,
                    context.dense_rankings,
                    k=10,
                ),
                'dense_overlap@100': ranking_overlap(
                    sparse_rankings,
                    context.dense_rankings,
                    k=100,
                ),
                'dense_rerank_overlap@10': ranking_overlap(
                    dense_rerankings,
                    context.dense_rankings,
                    k=10,
                ),
                'dense_rerank_overlap@100': ranking_overlap(
                    dense_rerankings,
                    context.dense_rankings,
                    k=100,
                ),
                'fanout': result['fanout'],
            })
    return rows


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
        '# II-42 M370 Learned Posting Admission Report',
        '',
        'M370 trains a lightweight logistic posting-admission policy. Labels '
        'come from exact dense top100; qrels are used only for evaluation.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {payload['dataset_count']}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budgets: `{payload['arguments']['budgets']}`",
        f"- Train examples: {payload['model']['train_examples']}",
        f"- Positive rate: {payload['model']['positive_rate']:.4f}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Dense Baseline',
        '',
        '| R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        metric_row(dense['metrics']),
        '',
        '## Learned Frontier',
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
        '- The key comparison is M369 at the same touched-ratio bucket.',
        '- Dense-rerank NDCG tells whether candidate admission is good but '
        'sparse scoring is weak.',
        '- If learned admission beats fixed caps at low/medium budgets, then '
        'the next step is a better traversal model, not another encoder.',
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
    print('[m370] training admission policy', flush=True)
    model = train_model(contexts=contexts, args=args)
    rows = run_evaluation(
        contexts=contexts,
        model=model,
        budgets=parse_float_csv(args.budgets),
        eval_prefix=args.eval_prefix,
        top_k=args.top_k,
    )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m370.learned_posting_admission.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'dataset_count': len(datasets),
        'model': {
            'feature_names': model.feature_names,
            'train_examples': model.train_examples,
            'positive_rate': model.positive_rate,
            'coefficients': [
                float(value) for value in model.classifier.coef_[0].tolist()
            ],
            'intercept': float(model.classifier.intercept_[0]),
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
    print(f'[m370] wrote {json_path}', flush=True)
    print(f'[m370] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
