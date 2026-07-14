#!/usr/bin/env python3
"""Audit cross-corpus observability of safe learned-sparse residual latents."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1930b_one_index_additive_closure import (  # noqa: E402
    balanced_prune_rows,
    parse_strings,
    top_indices,
)
from audit_m1934_fixed_budget_transfer import (  # noqa: E402
    frozen_query_scales,
    load_transfer_surface,
)


SCHEMA = 'm1943_cross_corpus_latent_observability_v1'
DEFAULT_DATASETS = ('fiqa', 'scifact')
FEATURE_NAMES = (
    'boundary_max',
    'boundary_mean',
    'boundary_presence',
    'boundary_minus_head',
    'bm25_max',
    'bm25_mean',
    'bm25_presence',
    'bm25_minus_head',
    'combined_gap_95_100',
    'combined_gap_100_101',
    'document_df_ratio',
    'document_idf_like',
    'head_max',
    'head_mean',
    'head_presence',
    'proposal_score',
    'semantic_max',
    'semantic_mean',
    'semantic_presence',
    'semantic_minus_head',
    'source_group_count',
    'source_max',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-root', type=Path, required=True)
    parser.add_argument('--lexical-root', type=Path, required=True)
    parser.add_argument('--m1931-json', type=Path, required=True)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--source-k', type=int, default=32)
    parser.add_argument('--protected-k', type=int, default=95)
    parser.add_argument('--boundary-k', type=int, default=256)
    parser.add_argument('--proposal-k', type=int, default=64)
    parser.add_argument('--oracle-target-k', type=int, default=8)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--maximum-queries', type=int, default=0)
    parser.add_argument('--minimum-datasets', type=int, default=4)
    parser.add_argument('--minimum-residual-queries-per-dataset', type=int,
                        default=8)
    parser.add_argument('--minimum-target-queries', type=int, default=64)
    parser.add_argument('--minimum-target-entropy', type=float, default=0.50)
    parser.add_argument('--maximum-target-query-share', type=float,
                        default=0.25)
    parser.add_argument('--minimum-proposal-target-recall', type=float,
                        default=0.50)
    parser.add_argument('--minimum-proposal-hit-rate', type=float,
                        default=0.25)
    parser.add_argument('--minimum-row-proposal-target-recall', type=float,
                        default=0.25)
    parser.add_argument('--minimum-row-proposal-hit-rate', type=float,
                        default=0.10)
    parser.add_argument('--minimum-lodo-folds', type=int, default=3)
    parser.add_argument('--minimum-lodo-auc', type=float, default=0.60)
    parser.add_argument('--minimum-fold-auc', type=float, default=0.55)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'mtime_ns': stat.st_mtime_ns,
        'path': str(path.resolve()),
        'sha256': digest.hexdigest(),
        'size': stat.st_size,
    }


def rank_row(
    row: sparse.csr_matrix,
    document_ids: Sequence[str],
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = row.data
    ordinals = row.indices
    positive = values > 0.0
    values = values[positive]
    ordinals = ordinals[positive]
    if not values.size:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )
    if values.size > count:
        selected = np.argpartition(-values, count - 1)[:count]
        values = values[selected]
        ordinals = ordinals[selected]
    ids = np.asarray([document_ids[item] for item in ordinals], dtype=object)
    order = np.lexsort((ids, -values))
    return (
        ordinals[order].astype(np.int64, copy=False),
        values[order].astype(np.float32, copy=False),
    )


def dense_row_max(
    matrix: sparse.csr_matrix,
    rows: Sequence[int] | np.ndarray,
) -> np.ndarray:
    if len(rows) == 0:
        return np.zeros(matrix.shape[1], dtype=np.float32)
    selected = matrix[np.asarray(rows, dtype=np.int64)]
    maximum = selected.max(axis=0)
    if sparse.issparse(maximum):
        maximum = maximum.toarray()
    return np.asarray(maximum, dtype=np.float32).ravel()


def group_features(
    matrix: sparse.csr_matrix,
    rows: Sequence[int] | np.ndarray,
    dimensions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(rows) == 0 or dimensions.size == 0:
        zeros = np.zeros(dimensions.size, dtype=np.float32)
        return zeros, zeros.copy(), zeros.copy()
    selected = matrix[np.asarray(rows, dtype=np.int64)][:, dimensions].tocsc()
    maximum = selected.max(axis=0)
    if sparse.issparse(maximum):
        maximum = maximum.toarray()
    maxima = np.asarray(maximum, dtype=np.float32).ravel()
    means = np.asarray(selected.sum(axis=0), dtype=np.float32).ravel()
    means /= float(len(rows))
    presence = np.diff(selected.indptr).astype(np.float32)
    presence /= float(len(rows))
    return maxima, means, presence


def oracle_latent_labels(
    *,
    documents: sparse.csr_matrix,
    query: sparse.csr_matrix,
    missed_positive_ordinals: Sequence[int],
    competitor_ordinals: Sequence[int],
    target_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive_max = dense_row_max(documents, missed_positive_ordinals)
    competitor_max = dense_row_max(documents, competitor_ordinals)
    contrast = positive_max - competitor_max
    if query.nnz:
        contrast[query.indices] = 0.0
    positive_ids = np.flatnonzero(contrast > 0.0)
    negative_ids = np.flatnonzero(contrast < 0.0)
    targets = positive_ids[
        top_indices(contrast[positive_ids], min(target_k, positive_ids.size))
    ]
    harms = negative_ids[
        top_indices(-contrast[negative_ids], min(target_k, negative_ids.size))
    ]
    return (
        targets.astype(np.int64, copy=False),
        harms.astype(np.int64, copy=False),
        contrast,
    )


def proposal_dimensions(
    *,
    documents: sparse.csr_matrix,
    query: sparse.csr_matrix,
    bm25_ordinals: Sequence[int],
    semantic_ordinals: Sequence[int],
    head_ordinals: Sequence[int],
    boundary_ordinals: Sequence[int],
    proposal_k: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    maxima = {
        'bm25': dense_row_max(documents, bm25_ordinals),
        'semantic': dense_row_max(documents, semantic_ordinals),
        'head': dense_row_max(documents, head_ordinals),
        'boundary': dense_row_max(documents, boundary_ordinals),
    }
    source_max = np.maximum.reduce(
        [maxima['bm25'], maxima['semantic'], maxima['boundary']]
    )
    proposal_score = source_max - maxima['head']
    if query.nnz:
        proposal_score[query.indices] = 0.0
    eligible = np.flatnonzero(proposal_score > 0.0)
    selected = eligible[
        top_indices(
            proposal_score[eligible],
            min(proposal_k, eligible.size),
        )
    ]
    maxima['proposal_score'] = proposal_score
    maxima['source_max'] = source_max
    return selected.astype(np.int64, copy=False), maxima


def target_visibility(
    *,
    targets: set[int],
    proposal: set[int],
    maxima: Mapping[str, np.ndarray],
    full_tail_max: np.ndarray,
) -> dict[str, Any]:
    target_ids = np.asarray(sorted(targets), dtype=np.int64)
    if target_ids.size == 0:
        return {
            'assignments': 0,
            'positive_score': 0,
            'proposal': 0,
            'proposal_ranks': [],
            'source_boundary': 0,
            'source_bm25': 0,
            'source_full_tail': 0,
            'source_semantic': 0,
            'source_union': 0,
        }
    score = maxima['proposal_score']
    source_union = maxima['source_max']
    eligible = np.flatnonzero(score > 0.0)
    ranks = []
    for latent_id in target_ids:
        value = score[latent_id]
        if value <= 0.0:
            continue
        rank = 1 + int(np.count_nonzero(score[eligible] > value))
        rank += int(np.count_nonzero(
            (score[eligible] == value) & (eligible < latent_id)
        ))
        ranks.append(rank)
    return {
        'assignments': int(target_ids.size),
        'positive_score': int(np.count_nonzero(score[target_ids] > 0.0)),
        'proposal': sum(int(value in proposal) for value in target_ids),
        'proposal_ranks': ranks,
        'source_boundary': int(np.count_nonzero(
            maxima['boundary'][target_ids] > 0.0
        )),
        'source_bm25': int(np.count_nonzero(
            maxima['bm25'][target_ids] > 0.0
        )),
        'source_full_tail': int(np.count_nonzero(
            full_tail_max[target_ids] > 0.0
        )),
        'source_semantic': int(np.count_nonzero(
            maxima['semantic'][target_ids] > 0.0
        )),
        'source_union': int(np.count_nonzero(source_union[target_ids] > 0.0)),
    }


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def entropy_summary(
    target_sets: Sequence[Sequence[int]],
    document_frequencies: np.ndarray,
    document_count: int,
) -> dict[str, Any]:
    counts: Counter[int] = Counter()
    for values in target_sets:
        counts.update(set(int(value) for value in values))
    target_queries = sum(bool(values) for values in target_sets)
    total = sum(counts.values())
    if total and len(counts) > 1:
        probabilities = np.asarray(list(counts.values()), dtype=np.float64)
        probabilities /= probabilities.sum()
        entropy = float(-(probabilities * np.log(probabilities)).sum())
        normalized_entropy = entropy / math.log(len(counts))
    else:
        normalized_entropy = 0.0
    df_ratios = [
        float(document_frequencies[key] / document_count)
        for key in counts
    ]
    return {
        'distinct_latents': len(counts),
        'document_df_ratio_max': max(df_ratios, default=0.0),
        'document_df_ratio_median': (
            statistics.median(df_ratios) if df_ratios else 0.0
        ),
        'document_df_ratio_p95': (
            float(np.percentile(df_ratios, 95)) if df_ratios else 0.0
        ),
        'max_query_share': safe_divide(
            max(counts.values(), default=0),
            target_queries,
        ),
        'normalized_entropy': normalized_entropy,
        'target_assignments': total,
        'target_queries': target_queries,
    }


def candidate_feature_rows(
    *,
    dataset: str,
    query_id: str,
    documents: sparse.csr_matrix,
    document_frequencies: np.ndarray,
    proposal: np.ndarray,
    maxima: Mapping[str, np.ndarray],
    bm25_ordinals: Sequence[int],
    semantic_ordinals: Sequence[int],
    head_ordinals: Sequence[int],
    boundary_ordinals: Sequence[int],
    combined_values: np.ndarray,
    targets: set[int],
    harms: set[int],
) -> list[dict[str, Any]]:
    if proposal.size == 0:
        return []
    group_rows = {
        'bm25': bm25_ordinals,
        'semantic': semantic_ordinals,
        'head': head_ordinals,
        'boundary': boundary_ordinals,
    }
    grouped = {
        name: group_features(documents, rows, proposal)
        for name, rows in group_rows.items()
    }
    gap_95_100 = (
        float(combined_values[94] - combined_values[99])
        if combined_values.size > 99
        else 0.0
    )
    gap_100_101 = (
        float(combined_values[99] - combined_values[100])
        if combined_values.size > 100
        else 0.0
    )
    rows = []
    for offset, latent_id in enumerate(proposal.tolist()):
        group = {
            name: {
                'max': float(values[0][offset]),
                'mean': float(values[1][offset]),
                'presence': float(values[2][offset]),
            }
            for name, values in grouped.items()
        }
        head_max = group['head']['max']
        source_max = max(
            group['bm25']['max'],
            group['semantic']['max'],
            group['boundary']['max'],
        )
        df = float(document_frequencies[latent_id])
        features = {
            'boundary_max': group['boundary']['max'],
            'boundary_mean': group['boundary']['mean'],
            'boundary_presence': group['boundary']['presence'],
            'boundary_minus_head': group['boundary']['max'] - head_max,
            'bm25_max': group['bm25']['max'],
            'bm25_mean': group['bm25']['mean'],
            'bm25_presence': group['bm25']['presence'],
            'bm25_minus_head': group['bm25']['max'] - head_max,
            'combined_gap_95_100': gap_95_100,
            'combined_gap_100_101': gap_100_101,
            'document_df_ratio': df / documents.shape[0],
            'document_idf_like': math.log(
                (documents.shape[0] + 1.0) / (df + 0.5)
            ),
            'head_max': head_max,
            'head_mean': group['head']['mean'],
            'head_presence': group['head']['presence'],
            'proposal_score': float(maxima['proposal_score'][latent_id]),
            'semantic_max': group['semantic']['max'],
            'semantic_mean': group['semantic']['mean'],
            'semantic_presence': group['semantic']['presence'],
            'semantic_minus_head': group['semantic']['max'] - head_max,
            'source_group_count': float(sum(
                group[name]['max'] > 0.0
                for name in ('bm25', 'semantic', 'boundary')
            )),
            'source_max': source_max,
        }
        rows.append({
            'dataset': dataset,
            'features': features,
            'harm': int(latent_id in harms),
            'latent_id': latent_id,
            'query_id': query_id,
            'target': int(latent_id in targets),
        })
    return rows


def audit_dataset(
    *,
    dataset: str,
    semantic_root: Path,
    lexical_root: Path,
    m1931: dict[str, Any],
    candidate_k: int,
    source_k: int,
    protected_k: int,
    boundary_k: int,
    proposal_k: int,
    oracle_target_k: int,
    query_batch_size: int,
    maximum_queries: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[list[int]]]:
    surface = load_transfer_surface(
        dataset=dataset,
        semantic_root=semantic_root,
        lexical_root=lexical_root,
        candidate_k=candidate_k,
    )
    documents = balanced_prune_rows(
        surface.semantic_documents,
        surface.lexical_documents.nnz,
    )
    scales = frozen_query_scales(
        surface=surface,
        semantic_documents=documents,
        m1931=m1931,
    )
    document_ordinals = {
        document_id: ordinal
        for ordinal, document_id in enumerate(surface.document_ids)
    }
    document_frequencies = np.diff(documents.tocsc().indptr).astype(np.float64)
    query_count = len(surface.query_ids)
    if maximum_queries > 0:
        query_count = min(query_count, maximum_queries)
    records: list[dict[str, Any]] = []
    target_sets: list[list[int]] = []
    counters: Counter[str] = Counter()
    coverage_numerator = 0
    coverage_denominator = 0
    hit_queries = 0
    proposal_usage: Counter[int] = Counter()
    visibility_totals: Counter[str] = Counter()
    proposal_target_ranks: list[int] = []
    missed_positive_ranks: list[int] = []
    for start in range(0, query_count, query_batch_size):
        end = min(start + query_batch_size, query_count)
        lexical = (
            surface.lexical_queries[start:end]
            @ surface.lexical_documents.T
        ).tocsr()
        semantic = (
            surface.semantic_queries[start:end] @ documents.T
        ).tocsr()
        combined = (
            lexical
            + sparse.diags(scales[start:end].astype(np.float32)) @ semantic
        ).tocsr()
        for local_index, query_index in enumerate(range(start, end)):
            query_id = surface.query_ids[query_index]
            ranking, combined_values = rank_row(
                combined.getrow(local_index),
                surface.document_ids,
                candidate_k,
            )
            if ranking.size <= 100:
                counters['insufficient_candidates'] += 1
                continue
            relevant = {
                document_ordinals[document_id]
                for document_id, relevance in surface.qrels.get(
                    query_id,
                    {},
                ).items()
                if relevance > 0.0 and document_id in document_ordinals
            }
            top100 = set(int(value) for value in ranking[:100])
            missed = [
                int(value) for value in ranking[100:]
                if int(value) in relevant
            ]
            if not missed:
                counters['no_candidate_present_miss'] += 1
                continue
            missed_positive_ranks.extend(
                rank + 1
                for rank, ordinal in enumerate(ranking[100:], start=100)
                if int(ordinal) in relevant
            )
            competitors = [
                int(value) for value in ranking[protected_k:boundary_k]
                if int(value) not in relevant
            ]
            if not competitors:
                counters['no_nonrelevant_competitor'] += 1
                continue
            targets_array, harms_array, _contrast = oracle_latent_labels(
                documents=documents,
                query=surface.semantic_queries.getrow(query_index),
                missed_positive_ordinals=missed,
                competitor_ordinals=competitors,
                target_k=oracle_target_k,
            )
            targets = set(int(value) for value in targets_array)
            harms = set(int(value) for value in harms_array)
            target_sets.append(targets_array.tolist())
            if not targets:
                counters['residual_without_target'] += 1
                continue
            bm25_ranking, _ = rank_row(
                lexical.getrow(local_index),
                surface.document_ids,
                source_k,
            )
            semantic_ranking, _ = rank_row(
                semantic.getrow(local_index),
                surface.document_ids,
                source_k,
            )
            head = ranking[:protected_k]
            boundary = ranking[protected_k:boundary_k]
            proposal, maxima = proposal_dimensions(
                documents=documents,
                query=surface.semantic_queries.getrow(query_index),
                bm25_ordinals=bm25_ranking,
                semantic_ordinals=semantic_ranking,
                head_ordinals=head,
                boundary_ordinals=boundary,
                proposal_k=proposal_k,
            )
            proposal_set = set(int(value) for value in proposal)
            overlap = targets & proposal_set
            visibility = target_visibility(
                targets=targets,
                proposal=proposal_set,
                maxima=maxima,
                full_tail_max=dense_row_max(
                    documents,
                    ranking[protected_k:],
                ),
            )
            visibility_totals.update({
                key: int(value)
                for key, value in visibility.items()
                if key != 'proposal_ranks'
            })
            proposal_target_ranks.extend(visibility['proposal_ranks'])
            coverage_numerator += len(overlap)
            coverage_denominator += len(targets)
            hit_queries += bool(overlap)
            proposal_usage.update(proposal_set)
            records.extend(candidate_feature_rows(
                dataset=dataset,
                query_id=query_id,
                documents=documents,
                document_frequencies=document_frequencies,
                proposal=proposal,
                maxima=maxima,
                bm25_ordinals=bm25_ranking,
                semantic_ordinals=semantic_ranking,
                head_ordinals=head,
                boundary_ordinals=boundary,
                combined_values=combined_values,
                targets=targets,
                harms=harms,
            ))
            counters['residual_queries'] += 1
            counters['top100_relevant_before'] += len(top100 & relevant)
            counters['missed_relevant_candidates'] += len(missed)
        print(
            f'[m1943] {dataset} queries={end}/{query_count} '
            f'residual={counters["residual_queries"]}',
            flush=True,
        )
    proposal_queries = counters['residual_queries']
    return (
        {
            'candidate_k': candidate_k,
            'counters': dict(counters),
            'dataset': dataset,
            'documents': len(surface.document_ids),
            'lexical_document_postings': int(surface.lexical_documents.nnz),
            'proposal_any_target_hit_rate': safe_divide(
                hit_queries,
                proposal_queries,
            ),
            'proposal_max_latent_query_share': safe_divide(
                max(proposal_usage.values(), default=0),
                proposal_queries,
            ),
            'proposal_target_recall': safe_divide(
                coverage_numerator,
                coverage_denominator,
            ),
            'proposal_visibility': {
                **{
                    key: safe_divide(value, coverage_denominator)
                    for key, value in visibility_totals.items()
                    if key != 'assignments'
                },
                'assignments': coverage_denominator,
                'positive_score_rank_p50': (
                    statistics.median(proposal_target_ranks)
                    if proposal_target_ranks
                    else None
                ),
                'positive_score_rank_p95': (
                    float(np.percentile(proposal_target_ranks, 95))
                    if proposal_target_ranks
                    else None
                ),
            },
            'queries': query_count,
            'residual_positive_rank_p50': (
                statistics.median(missed_positive_ranks)
                if missed_positive_ranks
                else None
            ),
            'residual_positive_rank_p95': (
                float(np.percentile(missed_positive_ranks, 95))
                if missed_positive_ranks
                else None
            ),
            'semantic_b1_postings': int(documents.nnz),
            'source_manifest': surface_manifest(
                dataset=dataset,
                semantic_root=semantic_root,
                lexical_root=lexical_root,
            ),
            'target_entropy': entropy_summary(
                target_sets,
                document_frequencies,
                documents.shape[0],
            ),
        },
        records,
        target_sets,
    )


def surface_manifest(
    *,
    dataset: str,
    semantic_root: Path,
    lexical_root: Path,
) -> dict[str, Any]:
    semantic_dir = semantic_root / dataset
    lexical_dir = lexical_root / dataset
    return {
        'document_ids': file_signature(
            semantic_dir / f'{dataset}.document_ids.txt'
        ),
        'lexical_documents': file_signature(
            lexical_dir / f'{dataset}.lexical.documents.npz'
        ),
        'lexical_queries': file_signature(
            lexical_dir / f'{dataset}.lexical.queries.npz'
        ),
        'qrels': file_signature(
            semantic_dir / f'{dataset}.quality_qrels.json'
        ),
        'query_ids': file_signature(
            semantic_dir / f'{dataset}.query_ids.txt'
        ),
        'semantic_documents': file_signature(
            semantic_dir / f'{dataset}.documents.npz'
        ),
        'semantic_queries': file_signature(
            semantic_dir / f'{dataset}.queries.npz'
        ),
    }


def feature_matrix(records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([
        [float(record['features'][name]) for name in FEATURE_NAMES]
        for record in records
    ], dtype=np.float64)


def lodo_auc(
    records: Sequence[Mapping[str, Any]],
    datasets: Sequence[str],
) -> dict[str, Any]:
    labelled = [
        record for record in records
        if bool(record['target']) != bool(record['harm'])
    ]
    labels: list[int] = []
    predictions: list[float] = []
    folds = []
    for heldout in datasets:
        train = [row for row in labelled if row['dataset'] != heldout]
        test = [row for row in labelled if row['dataset'] == heldout]
        train_y = np.asarray([int(row['target']) for row in train])
        test_y = np.asarray([int(row['target']) for row in test])
        if (
            not train
            or not test
            or len(set(train_y.tolist())) < 2
            or len(set(test_y.tolist())) < 2
        ):
            folds.append({
                'auc': None,
                'heldout_dataset': heldout,
                'reason': 'insufficient_target_harm_classes',
                'test_records': len(test),
                'train_records': len(train),
            })
            continue
        model = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1943,
            ),
        )
        model.fit(feature_matrix(train), train_y)
        scores = model.predict_proba(feature_matrix(test))[:, 1]
        fold_auc = float(roc_auc_score(test_y, scores))
        labels.extend(test_y.tolist())
        predictions.extend(scores.tolist())
        folds.append({
            'auc': fold_auc,
            'heldout_dataset': heldout,
            'test_positive_share': float(test_y.mean()),
            'test_records': len(test),
            'train_positive_share': float(train_y.mean()),
            'train_records': len(train),
        })
    pooled = (
        float(roc_auc_score(labels, predictions))
        if len(set(labels)) >= 2
        else None
    )
    return {
        'feature_names': list(FEATURE_NAMES),
        'folds': folds,
        'pooled_auc': pooled,
        'records': len(labels),
    }


def merge_entropy(
    target_sets: Sequence[Sequence[int]],
    dataset_rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    counts: Counter[int] = Counter()
    for values in target_sets:
        counts.update(set(int(value) for value in values))
    target_queries = sum(bool(values) for values in target_sets)
    total = sum(counts.values())
    if total and len(counts) > 1:
        probabilities = np.asarray(list(counts.values()), dtype=np.float64)
        probabilities /= probabilities.sum()
        entropy = float(-(probabilities * np.log(probabilities)).sum())
        normalized = entropy / math.log(len(counts))
    else:
        normalized = 0.0
    return {
        'distinct_latents': len(counts),
        'max_query_share': safe_divide(
            max(counts.values(), default=0),
            target_queries,
        ),
        'normalized_entropy': normalized,
        'target_assignments': total,
        'target_queries': target_queries,
        'per_dataset_target_queries': {
            dataset: int(row['target_entropy']['target_queries'])
            for dataset, row in dataset_rows.items()
        },
    }


def build_gates(
    *,
    args: argparse.Namespace,
    datasets: Sequence[str],
    rows: Mapping[str, Mapping[str, Any]],
    entropy: Mapping[str, Any],
    lodo: Mapping[str, Any],
) -> dict[str, Any]:
    residual_rows = {
        dataset: int(row['counters'].get('residual_queries', 0))
        for dataset, row in rows.items()
    }
    weighted_target_numerator = sum(
        row['proposal_target_recall']
        * row['target_entropy']['target_assignments']
        for row in rows.values()
    )
    target_denominator = sum(
        row['target_entropy']['target_assignments']
        for row in rows.values()
    )
    weighted_hit_numerator = sum(
        row['proposal_any_target_hit_rate']
        * row['target_entropy']['target_queries']
        for row in rows.values()
    )
    hit_denominator = sum(
        row['target_entropy']['target_queries']
        for row in rows.values()
    )
    proposal_recall = safe_divide(
        weighted_target_numerator,
        target_denominator,
    )
    proposal_hit_rate = safe_divide(
        weighted_hit_numerator,
        hit_denominator,
    )
    valid_folds = [
        fold for fold in lodo['folds'] if fold.get('auc') is not None
    ]
    checks = {
        'dataset_count': len(datasets) >= args.minimum_datasets,
        'lodo_fold_count': len(valid_folds) >= args.minimum_lodo_folds,
        'lodo_min_fold_auc': bool(
            valid_folds
            and min(float(fold['auc']) for fold in valid_folds)
            >= args.minimum_fold_auc
        ),
        'lodo_pooled_auc': bool(
            lodo['pooled_auc'] is not None
            and float(lodo['pooled_auc']) >= args.minimum_lodo_auc
        ),
        'proposal_any_target_hit_rate': (
            proposal_hit_rate >= args.minimum_proposal_hit_rate
        ),
        'proposal_any_target_hit_rate_per_dataset': all(
            float(row['proposal_any_target_hit_rate'])
            >= args.minimum_row_proposal_hit_rate
            for row in rows.values()
        ),
        'proposal_target_recall': (
            proposal_recall >= args.minimum_proposal_target_recall
        ),
        'proposal_target_recall_per_dataset': all(
            float(row['proposal_target_recall'])
            >= args.minimum_row_proposal_target_recall
            for row in rows.values()
        ),
        'residual_queries_per_dataset': all(
            count >= args.minimum_residual_queries_per_dataset
            for count in residual_rows.values()
        ),
        'target_entropy': (
            float(entropy['normalized_entropy'])
            >= args.minimum_target_entropy
        ),
        'target_max_query_share': (
            float(entropy['max_query_share'])
            <= args.maximum_target_query_share
        ),
        'target_query_count': (
            int(entropy['target_queries']) >= args.minimum_target_queries
        ),
    }
    structural_names = (
        'proposal_any_target_hit_rate',
        'proposal_any_target_hit_rate_per_dataset',
        'proposal_target_recall',
        'proposal_target_recall_per_dataset',
        'residual_queries_per_dataset',
        'target_entropy',
        'target_max_query_share',
    )
    return {
        'authorize_residual_training': all(checks.values()),
        'checks': checks,
        'observed': {
            'lodo_min_fold_auc': min(
                (float(fold['auc']) for fold in valid_folds),
                default=None,
            ),
            'lodo_pooled_auc': lodo['pooled_auc'],
            'proposal_any_target_hit_rate': proposal_hit_rate,
            'proposal_target_recall': proposal_recall,
            'residual_queries_per_dataset': residual_rows,
            'target_entropy': entropy['normalized_entropy'],
            'target_max_query_share': entropy['max_query_share'],
            'target_queries': entropy['target_queries'],
            'valid_lodo_folds': len(valid_folds),
        },
        'structural_canary_passed': all(
            checks[name] for name in structural_names
        ),
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1943 Cross-Corpus Latent Observability',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '## Dataset Summary',
        '',
        '| Dataset | Queries | Residual | TargetQueries | TargetEntropy | '
        'TargetMaxShare | ProposalRecall | AnyHit |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['datasets'].items():
        entropy = row['target_entropy']
        lines.append(
            f'| {dataset} | {row["queries"]} | '
            f'{row["counters"].get("residual_queries", 0)} | '
            f'{entropy["target_queries"]} | '
            f'{entropy["normalized_entropy"]:.4f} | '
            f'{entropy["max_query_share"]:.4f} | '
            f'{row["proposal_target_recall"]:.4f} | '
            f'{row["proposal_any_target_hit_rate"]:.4f} |'
        )
    gates = payload['gates']
    lines.extend([
        '',
        '## Cross-Corpus Gate',
        '',
        f"- target queries: `{gates['observed']['target_queries']}`",
        f"- target entropy: `{gates['observed']['target_entropy']:.6f}`",
        '- target max query share: '
        f"`{gates['observed']['target_max_query_share']:.6f}`",
        '- proposal target recall: '
        f"`{gates['observed']['proposal_target_recall']:.6f}`",
        '- proposal any-hit rate: '
        f"`{gates['observed']['proposal_any_target_hit_rate']:.6f}`",
        '- pooled LODO AUC: '
        f"`{gates['observed']['lodo_pooled_auc']}`",
        '- minimum fold AUC: '
        f"`{gates['observed']['lodo_min_fold_auc']}`",
        '',
        '| Check | Passed |',
        '| --- | --- |',
    ])
    for name, passed in gates['checks'].items():
        lines.append(f'| `{name}` | `{str(passed).lower()}` |')
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        'This is a train-free observability audit. Qrels define labels only; '
        'proposal features are qrels-free.',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_strings(args.datasets)
    if not 0 < args.protected_k < args.boundary_k < args.candidate_k:
        raise ValueError('rank windows must satisfy 0 < protected < boundary < k')
    m1931 = json.loads(args.m1931_json.read_text(encoding='utf-8'))
    if m1931['selected_configuration'] != 'rms_m4':
        raise ValueError('M1943 requires the frozen M1931 rms_m4 selection')
    dataset_rows = {}
    records = []
    target_sets = []
    for dataset in datasets:
        row, dataset_records, dataset_targets = audit_dataset(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            m1931=m1931,
            candidate_k=args.candidate_k,
            source_k=args.source_k,
            protected_k=args.protected_k,
            boundary_k=args.boundary_k,
            proposal_k=args.proposal_k,
            oracle_target_k=args.oracle_target_k,
            query_batch_size=args.query_batch_size,
            maximum_queries=args.maximum_queries,
        )
        dataset_rows[dataset] = row
        records.extend(dataset_records)
        target_sets.extend(dataset_targets)
    entropy = merge_entropy(target_sets, dataset_rows)
    lodo = lodo_auc(records, datasets)
    gates = build_gates(
        args=args,
        datasets=datasets,
        rows=dataset_rows,
        entropy=entropy,
        lodo=lodo,
    )
    if gates['authorize_residual_training']:
        decision = 'authorize_load_balanced_residual_canary'
        interpretation = (
            'The target is diverse, visible to the fixed qrels-free proposal, '
            'and cross-corpus separable. One bounded training canary is '
            'scientifically authorized.'
        )
    elif gates['structural_canary_passed']:
        decision = 'continue_observability_validation'
        interpretation = (
            'The structural target/proposal gate passes, but the full '
            'cross-corpus authorization gate does not. Continue only to the '
            'predeclared broader observability surface; do not train yet.'
        )
    else:
        decision = 'stop_bounded_query_residual_family'
        interpretation = (
            'Target diversity or qrels-free proposal visibility is '
            'insufficient. More residual-head training is not justified.'
        )
    payload = {
        'contract': {
            'boundary_k': args.boundary_k,
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'maximum_queries': args.maximum_queries,
            'oracle_target_k': args.oracle_target_k,
            'proposal_k': args.proposal_k,
            'protected_k': args.protected_k,
            'source_k': args.source_k,
        },
        'datasets': dataset_rows,
        'decision': decision,
        'gates': gates,
        'interpretation': interpretation,
        'lodo': lodo,
        'm1931': file_signature(args.m1931_json),
        'schema': SCHEMA,
        'target_entropy': entropy,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps({
        'decision': decision,
        'gates': gates,
        'output_json': str(args.output_json),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
