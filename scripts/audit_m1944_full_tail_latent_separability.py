#!/usr/bin/env python3
"""Audit full-tail latent target separability before residual training."""

from __future__ import annotations

import argparse
from collections import Counter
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
from audit_m1943_cross_corpus_latent_observability import (  # noqa: E402
    dense_row_max,
    entropy_summary,
    file_signature,
    group_features,
    oracle_latent_labels,
    rank_row,
    safe_divide,
    surface_manifest,
)


SCHEMA = 'm1944_full_tail_latent_separability_v1'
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
    'full_tail_first_rank_fraction',
    'full_tail_max',
    'full_tail_mean',
    'full_tail_minus_head',
    'full_tail_presence',
    'full_tail_rank_weighted_mean',
    'head_max',
    'head_mean',
    'head_presence',
    'proposal_score',
    'proposal_score_percentile',
    'semantic_max',
    'semantic_mean',
    'semantic_presence',
    'semantic_minus_head',
    'source_dimension_ratio',
    'source_group_count',
    'source_max',
    'source_max_percentile',
)
LABEL_MODES = ('target_vs_harm', 'target_vs_rest')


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
    parser.add_argument('--oracle-target-k', type=int, default=8)
    parser.add_argument('--hard-neutral-k', type=int, default=32)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--maximum-queries', type=int, default=0)
    parser.add_argument('--minimum-datasets', type=int, default=4)
    parser.add_argument('--minimum-residual-queries-per-dataset', type=int,
                        default=8)
    parser.add_argument('--minimum-source-target-recall', type=float,
                        default=0.95)
    parser.add_argument('--minimum-row-source-target-recall', type=float,
                        default=0.90)
    parser.add_argument('--minimum-lodo-folds', type=int, default=3)
    parser.add_argument('--minimum-target-harm-auc', type=float, default=0.60)
    parser.add_argument('--minimum-target-rest-auc', type=float, default=0.65)
    parser.add_argument('--minimum-fold-auc', type=float, default=0.55)
    parser.add_argument('--maximum-source-dimensions-mean', type=float,
                        default=20_000.0)
    parser.add_argument('--maximum-source-dimensions-p95', type=float,
                        default=30_000.0)
    parser.add_argument('--maximum-source-postings-p95', type=float,
                        default=150_000.0)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def full_tail_features(
    documents: sparse.csr_matrix,
    rows: Sequence[int] | np.ndarray,
    dimensions: np.ndarray,
    *,
    first_rank: int,
    candidate_k: int,
) -> dict[str, np.ndarray]:
    if len(rows) == 0 or dimensions.size == 0:
        zeros = np.zeros(dimensions.size, dtype=np.float32)
        return {
            'first_rank_fraction': np.ones(dimensions.size, dtype=np.float32),
            'max': zeros,
            'mean': zeros.copy(),
            'presence': zeros.copy(),
            'rank_weighted_mean': zeros.copy(),
        }
    dense = documents[np.asarray(rows, dtype=np.int64)][:, dimensions].toarray()
    dense = np.asarray(dense, dtype=np.float32)
    present = dense > 0.0
    weights = 1.0 / np.log2(
        np.arange(first_rank, first_rank + len(rows), dtype=np.float32) + 2.0
    )
    weighted = (dense * weights[:, None]).sum(axis=0) / weights.sum()
    any_present = present.any(axis=0)
    first_offsets = np.argmax(present, axis=0)
    first_ranks = first_offsets + first_rank
    first_fractions = np.where(
        any_present,
        first_ranks / float(candidate_k),
        1.0,
    ).astype(np.float32)
    return {
        'first_rank_fraction': first_fractions,
        'max': dense.max(axis=0),
        'mean': dense.mean(axis=0),
        'presence': present.mean(axis=0, dtype=np.float32),
        'rank_weighted_mean': weighted.astype(np.float32),
    }


def source_dimensions(
    *,
    maxima: Mapping[str, np.ndarray],
    full_tail_max: np.ndarray,
    query: sparse.csr_matrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_max = np.maximum.reduce([
        maxima['bm25'],
        maxima['semantic'],
        full_tail_max,
    ])
    proposal_score = source_max - maxima['head']
    if query.nnz:
        source_max[query.indices] = 0.0
        proposal_score[query.indices] = 0.0
    dimensions = np.flatnonzero(source_max > 0.0)
    return (
        dimensions.astype(np.int64, copy=False),
        source_max,
        proposal_score,
    )


def diagnostic_dimensions(
    *,
    source: np.ndarray,
    proposal_score: np.ndarray,
    targets: set[int],
    harms: set[int],
    hard_neutral_k: int,
) -> tuple[np.ndarray, dict[str, int]]:
    source_set = set(int(value) for value in source)
    visible_targets = sorted(targets & source_set)
    visible_harms = sorted(harms & source_set)
    labelled = targets | harms
    neutral = np.asarray(
        [int(value) for value in source if int(value) not in labelled],
        dtype=np.int64,
    )
    selected_neutral = neutral[
        top_indices(
            proposal_score[neutral],
            min(hard_neutral_k, neutral.size),
        )
    ]
    dimensions = np.asarray(sorted({
        *visible_targets,
        *visible_harms,
        *selected_neutral.tolist(),
    }), dtype=np.int64)
    return dimensions, {
        'hard_neutral': int(selected_neutral.size),
        'visible_harm': len(visible_harms),
        'visible_target': len(visible_targets),
    }


def percentiles(values: np.ndarray, dimensions: np.ndarray) -> np.ndarray:
    if dimensions.size == 0:
        return np.empty(0, dtype=np.float32)
    source_values = values[values != 0.0]
    if source_values.size == 0:
        return np.zeros(dimensions.size, dtype=np.float32)
    ordered = np.sort(source_values)
    positions = np.searchsorted(
        ordered,
        values[dimensions],
        side='right',
    )
    return (positions / float(ordered.size)).astype(np.float32)


def feature_rows(
    *,
    dataset: str,
    query_id: str,
    documents: sparse.csr_matrix,
    document_frequencies: np.ndarray,
    dimensions: np.ndarray,
    source: np.ndarray,
    source_max: np.ndarray,
    proposal_score: np.ndarray,
    bm25_ordinals: Sequence[int],
    semantic_ordinals: Sequence[int],
    head_ordinals: Sequence[int],
    boundary_ordinals: Sequence[int],
    full_tail_ordinals: Sequence[int],
    combined_values: np.ndarray,
    targets: set[int],
    harms: set[int],
    protected_k: int,
    candidate_k: int,
) -> list[dict[str, Any]]:
    if dimensions.size == 0:
        return []
    groups = {
        'bm25': group_features(documents, bm25_ordinals, dimensions),
        'semantic': group_features(documents, semantic_ordinals, dimensions),
        'head': group_features(documents, head_ordinals, dimensions),
        'boundary': group_features(documents, boundary_ordinals, dimensions),
    }
    tail = full_tail_features(
        documents,
        full_tail_ordinals,
        dimensions,
        first_rank=protected_k + 1,
        candidate_k=candidate_k,
    )
    proposal_percentile = percentiles(proposal_score[source], np.searchsorted(
        source,
        dimensions,
    )) if source.size else np.zeros(dimensions.size, dtype=np.float32)
    source_percentile = percentiles(source_max[source], np.searchsorted(
        source,
        dimensions,
    )) if source.size else np.zeros(dimensions.size, dtype=np.float32)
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
    for offset, latent_id in enumerate(dimensions.tolist()):
        group = {
            name: {
                'max': float(values[0][offset]),
                'mean': float(values[1][offset]),
                'presence': float(values[2][offset]),
            }
            for name, values in groups.items()
        }
        head_max = group['head']['max']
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
            'full_tail_first_rank_fraction': float(
                tail['first_rank_fraction'][offset]
            ),
            'full_tail_max': float(tail['max'][offset]),
            'full_tail_mean': float(tail['mean'][offset]),
            'full_tail_minus_head': float(tail['max'][offset]) - head_max,
            'full_tail_presence': float(tail['presence'][offset]),
            'full_tail_rank_weighted_mean': float(
                tail['rank_weighted_mean'][offset]
            ),
            'head_max': head_max,
            'head_mean': group['head']['mean'],
            'head_presence': group['head']['presence'],
            'proposal_score': float(proposal_score[latent_id]),
            'proposal_score_percentile': float(proposal_percentile[offset]),
            'semantic_max': group['semantic']['max'],
            'semantic_mean': group['semantic']['mean'],
            'semantic_presence': group['semantic']['presence'],
            'semantic_minus_head': group['semantic']['max'] - head_max,
            'source_dimension_ratio': source.size / documents.shape[1],
            'source_group_count': float(sum((
                group['bm25']['max'] > 0.0,
                group['semantic']['max'] > 0.0,
                tail['max'][offset] > 0.0,
            ))),
            'source_max': float(source_max[latent_id]),
            'source_max_percentile': float(source_percentile[offset]),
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


def feature_matrix(records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([
        [float(record['features'][name]) for name in FEATURE_NAMES]
        for record in records
    ], dtype=np.float64)


def label_records(
    records: Sequence[Mapping[str, Any]],
    mode: str,
) -> list[Mapping[str, Any]]:
    if mode == 'target_vs_harm':
        return [
            row for row in records
            if bool(row['target']) != bool(row['harm'])
        ]
    if mode == 'target_vs_rest':
        return list(records)
    raise ValueError(f'unknown label mode: {mode}')


def lodo_auc(
    records: Sequence[Mapping[str, Any]],
    datasets: Sequence[str],
    *,
    mode: str,
) -> dict[str, Any]:
    labelled = label_records(records, mode)
    all_labels: list[int] = []
    all_scores: list[float] = []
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
                'reason': 'insufficient_classes',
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
                random_state=1944,
            ),
        )
        model.fit(feature_matrix(train), train_y)
        scores = model.predict_proba(feature_matrix(test))[:, 1]
        auc = float(roc_auc_score(test_y, scores))
        all_labels.extend(test_y.tolist())
        all_scores.extend(scores.tolist())
        folds.append({
            'auc': auc,
            'heldout_dataset': heldout,
            'test_positive_share': float(test_y.mean()),
            'test_records': len(test),
            'train_positive_share': float(train_y.mean()),
            'train_records': len(train),
        })
    pooled = (
        float(roc_auc_score(all_labels, all_scores))
        if len(set(all_labels)) >= 2
        else None
    )
    return {
        'folds': folds,
        'mode': mode,
        'pooled_auc': pooled,
        'records': len(all_labels),
    }


def directionless_auc(values: Sequence[float], labels: Sequence[int]) -> float:
    auc = float(roc_auc_score(labels, values))
    return max(auc, 1.0 - auc)


def feature_separation(
    records: Sequence[Mapping[str, Any]],
    *,
    mode: str,
) -> list[dict[str, Any]]:
    labelled = label_records(records, mode)
    labels = [int(row['target']) for row in labelled]
    if len(set(labels)) < 2:
        return []
    rows = []
    for name in FEATURE_NAMES:
        values = [float(row['features'][name]) for row in labelled]
        rows.append({
            'auc_directionless': directionless_auc(values, labels),
            'feature': name,
        })
    return sorted(
        rows,
        key=lambda row: row['auc_directionless'],
        reverse=True,
    )[:12]


def audit_dataset(
    *,
    dataset: str,
    semantic_root: Path,
    lexical_root: Path,
    m1931: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[list[int]]]:
    surface = load_transfer_surface(
        dataset=dataset,
        semantic_root=semantic_root,
        lexical_root=lexical_root,
        candidate_k=args.candidate_k,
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
    if args.maximum_queries > 0:
        query_count = min(query_count, args.maximum_queries)
    records: list[dict[str, Any]] = []
    target_sets: list[list[int]] = []
    counters: Counter[str] = Counter()
    source_dimensions_per_query: list[int] = []
    source_postings_per_query: list[int] = []
    target_assignments = 0
    visible_targets = 0
    visible_harms = 0
    harm_assignments = 0
    for start in range(0, query_count, args.query_batch_size):
        end = min(start + args.query_batch_size, query_count)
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
                args.candidate_k,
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
            missed = [
                int(value) for value in ranking[100:]
                if int(value) in relevant
            ]
            if not missed:
                counters['no_candidate_present_miss'] += 1
                continue
            competitors = [
                int(value)
                for value in ranking[args.protected_k:args.boundary_k]
                if int(value) not in relevant
            ]
            targets_array, harms_array, _ = oracle_latent_labels(
                documents=documents,
                query=surface.semantic_queries.getrow(query_index),
                missed_positive_ordinals=missed,
                competitor_ordinals=competitors,
                target_k=args.oracle_target_k,
            )
            targets = set(int(value) for value in targets_array)
            harms = set(int(value) for value in harms_array)
            target_sets.append(targets_array.tolist())
            if not targets or not harms:
                counters['missing_target_or_harm'] += 1
                continue
            bm25_ranking, _ = rank_row(
                lexical.getrow(local_index),
                surface.document_ids,
                args.source_k,
            )
            semantic_ranking, _ = rank_row(
                semantic.getrow(local_index),
                surface.document_ids,
                args.source_k,
            )
            head = ranking[:args.protected_k]
            boundary = ranking[args.protected_k:args.boundary_k]
            full_tail = ranking[args.protected_k:]
            maxima = {
                'bm25': dense_row_max(documents, bm25_ranking),
                'semantic': dense_row_max(documents, semantic_ranking),
                'head': dense_row_max(documents, head),
                'boundary': dense_row_max(documents, boundary),
            }
            full_tail_max = dense_row_max(documents, full_tail)
            source, source_max, proposal_score = source_dimensions(
                maxima=maxima,
                full_tail_max=full_tail_max,
                query=surface.semantic_queries.getrow(query_index),
            )
            dimensions, counts = diagnostic_dimensions(
                source=source,
                proposal_score=proposal_score,
                targets=targets,
                harms=harms,
                hard_neutral_k=args.hard_neutral_k,
            )
            source_dimensions_per_query.append(int(source.size))
            source_postings_per_query.append(int(
                np.diff(documents[full_tail].indptr).sum()
            ))
            target_assignments += len(targets)
            harm_assignments += len(harms)
            visible_targets += counts['visible_target']
            visible_harms += counts['visible_harm']
            records.extend(feature_rows(
                dataset=dataset,
                query_id=query_id,
                documents=documents,
                document_frequencies=document_frequencies,
                dimensions=dimensions,
                source=source,
                source_max=source_max,
                proposal_score=proposal_score,
                bm25_ordinals=bm25_ranking,
                semantic_ordinals=semantic_ranking,
                head_ordinals=head,
                boundary_ordinals=boundary,
                full_tail_ordinals=full_tail,
                combined_values=combined_values,
                targets=targets,
                harms=harms,
                protected_k=args.protected_k,
                candidate_k=args.candidate_k,
            ))
            counters['residual_queries'] += 1
        print(
            f'[m1944] {dataset} queries={end}/{query_count} '
            f'residual={counters["residual_queries"]}',
            flush=True,
        )
    return (
        {
            'counters': dict(counters),
            'dataset': dataset,
            'documents': len(surface.document_ids),
            'harm_assignments': harm_assignments,
            'harm_source_recall': safe_divide(
                visible_harms,
                harm_assignments,
            ),
            'queries': query_count,
            'source_dimensions_mean': statistics.fmean(
                source_dimensions_per_query
            ) if source_dimensions_per_query else 0.0,
            'source_dimensions_p95': float(np.percentile(
                source_dimensions_per_query,
                95,
            )) if source_dimensions_per_query else 0.0,
            'source_postings_mean': statistics.fmean(
                source_postings_per_query
            ) if source_postings_per_query else 0.0,
            'source_postings_p95': float(np.percentile(
                source_postings_per_query,
                95,
            )) if source_postings_per_query else 0.0,
            'source_manifest': surface_manifest(
                dataset=dataset,
                semantic_root=semantic_root,
                lexical_root=lexical_root,
            ),
            'target_assignments': target_assignments,
            'target_entropy': entropy_summary(
                target_sets,
                document_frequencies,
                documents.shape[0],
            ),
            'target_source_recall': safe_divide(
                visible_targets,
                target_assignments,
            ),
        },
        records,
        target_sets,
    )


def valid_folds(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [fold for fold in result['folds'] if fold.get('auc') is not None]


def minimum_fold_auc(result: Mapping[str, Any]) -> float | None:
    folds = valid_folds(result)
    return min((float(fold['auc']) for fold in folds), default=None)


def build_gates(
    *,
    args: argparse.Namespace,
    datasets: Sequence[str],
    rows: Mapping[str, Mapping[str, Any]],
    lodo: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    target_total = sum(int(row['target_assignments']) for row in rows.values())
    visible_total = sum(
        float(row['target_source_recall']) * int(row['target_assignments'])
        for row in rows.values()
    )
    source_target_recall = safe_divide(visible_total, target_total)
    target_harm = lodo['target_vs_harm']
    target_rest = lodo['target_vs_rest']
    checks = {
        'dataset_count': len(datasets) >= args.minimum_datasets,
        'residual_queries_per_dataset': all(
            int(row['counters'].get('residual_queries', 0))
            >= args.minimum_residual_queries_per_dataset
            for row in rows.values()
        ),
        'source_dimensions_mean': all(
            float(row['source_dimensions_mean'])
            <= args.maximum_source_dimensions_mean
            for row in rows.values()
        ),
        'source_dimensions_p95': all(
            float(row['source_dimensions_p95'])
            <= args.maximum_source_dimensions_p95
            for row in rows.values()
        ),
        'source_postings_p95': all(
            float(row['source_postings_p95'])
            <= args.maximum_source_postings_p95
            for row in rows.values()
        ),
        'source_target_recall': (
            source_target_recall >= args.minimum_source_target_recall
        ),
        'source_target_recall_per_dataset': all(
            float(row['target_source_recall'])
            >= args.minimum_row_source_target_recall
            for row in rows.values()
        ),
        'target_harm_fold_count': (
            len(valid_folds(target_harm)) >= args.minimum_lodo_folds
        ),
        'target_harm_min_fold_auc': bool(
            minimum_fold_auc(target_harm) is not None
            and minimum_fold_auc(target_harm) >= args.minimum_fold_auc
        ),
        'target_harm_pooled_auc': bool(
            target_harm['pooled_auc'] is not None
            and float(target_harm['pooled_auc'])
            >= args.minimum_target_harm_auc
        ),
        'target_rest_fold_count': (
            len(valid_folds(target_rest)) >= args.minimum_lodo_folds
        ),
        'target_rest_min_fold_auc': bool(
            minimum_fold_auc(target_rest) is not None
            and minimum_fold_auc(target_rest) >= args.minimum_fold_auc
        ),
        'target_rest_pooled_auc': bool(
            target_rest['pooled_auc'] is not None
            and float(target_rest['pooled_auc'])
            >= args.minimum_target_rest_auc
        ),
    }
    return {
        'authorize_selector_canary': all(checks.values()),
        'checks': checks,
        'observed': {
            'source_target_recall': source_target_recall,
            'target_harm_min_fold_auc': minimum_fold_auc(target_harm),
            'target_harm_pooled_auc': target_harm['pooled_auc'],
            'target_rest_min_fold_auc': minimum_fold_auc(target_rest),
            'target_rest_pooled_auc': target_rest['pooled_auc'],
        },
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1944 Full-Tail Latent Separability',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '## Dataset Summary',
        '',
        '| Dataset | Residual | TargetRecall | HarmRecall | SourceDimsMean | '
        'SourceDimsP95 | SourcePostingsP95 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['datasets'].items():
        lines.append(
            f'| {dataset} | {row["counters"].get("residual_queries", 0)} | '
            f'{row["target_source_recall"]:.4f} | '
            f'{row["harm_source_recall"]:.4f} | '
            f'{row["source_dimensions_mean"]:.1f} | '
            f'{row["source_dimensions_p95"]:.1f} | '
            f'{row["source_postings_p95"]:.1f} |'
        )
    lines.extend([
        '',
        '## LODO',
        '',
        '| Task | PooledAUC | MinFoldAUC | Records |',
        '| --- | ---: | ---: | ---: |',
    ])
    for mode in LABEL_MODES:
        result = payload['lodo'][mode]
        lines.append(
            f'| `{mode}` | {result["pooled_auc"]} | '
            f'{minimum_fold_auc(result)} | {result["records"]} |'
        )
    lines.extend([
        '',
        '## Gate',
        '',
        '| Check | Passed |',
        '| --- | --- |',
    ])
    for name, passed in payload['gates']['checks'].items():
        lines.append(f'| `{name}` | `{str(passed).lower()}` |')
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        'Qrels define diagnostic labels and sampling only. Every model feature '
        'is available from the frozen first-pass posting response.',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_strings(args.datasets)
    if not 0 < args.protected_k < args.boundary_k < args.candidate_k:
        raise ValueError('invalid rank windows')
    m1931 = json.loads(args.m1931_json.read_text(encoding='utf-8'))
    if m1931['selected_configuration'] != 'rms_m4':
        raise ValueError('M1944 requires frozen rms_m4 calibration')
    dataset_rows = {}
    records = []
    target_sets = []
    for dataset in datasets:
        row, dataset_records, dataset_targets = audit_dataset(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            m1931=m1931,
            args=args,
        )
        dataset_rows[dataset] = row
        records.extend(dataset_records)
        target_sets.extend(dataset_targets)
    lodo = {
        mode: lodo_auc(records, datasets, mode=mode)
        for mode in LABEL_MODES
    }
    gates = build_gates(
        args=args,
        datasets=datasets,
        rows=dataset_rows,
        lodo=lodo,
    )
    if gates['authorize_selector_canary']:
        decision = 'authorize_retrieval_conditioned_selector_canary'
        interpretation = (
            'Full-tail context exposes a cross-corpus separable target within '
            'the predeclared cost floors. One fixed-budget selector canary is '
            'authorized; native promotion is not.'
        )
    else:
        decision = 'close_retrieval_conditioned_residual_family'
        interpretation = (
            'The broad first-pass source is either not cross-corpus separable '
            'or not supportable at the declared cost. Do not train or sweep a '
            'residual selector.'
        )
    payload = {
        'contract': {
            'boundary_k': args.boundary_k,
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'hard_neutral_k': args.hard_neutral_k,
            'maximum_queries': args.maximum_queries,
            'oracle_target_k': args.oracle_target_k,
            'protected_k': args.protected_k,
            'source_k': args.source_k,
        },
        'datasets': dataset_rows,
        'decision': decision,
        'feature_names': list(FEATURE_NAMES),
        'feature_separation': {
            mode: feature_separation(records, mode=mode)
            for mode in LABEL_MODES
        },
        'gates': gates,
        'interpretation': interpretation,
        'lodo': lodo,
        'm1931': file_signature(args.m1931_json),
        'schema': SCHEMA,
        'target_sets': {
            'assignments': sum(len(values) for values in target_sets),
            'queries': sum(bool(values) for values in target_sets),
        },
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
