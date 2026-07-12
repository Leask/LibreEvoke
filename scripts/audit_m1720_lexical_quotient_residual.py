#!/usr/bin/env python3
"""Audit lexical-quotient dense residuals as a semantic posting source."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any

import numpy as np
from scipy import sparse

from audit_m1520_ursi_posting_surface import (
    file_signature,
    load_qrels,
    load_rankings,
    mean_fields,
    positive_docs,
    quality_metrics,
    residual_metrics,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    dense_rankings,
    ordered_ids,
    overlap,
)
from research_sae_m1542_corpus_route_posting_capacity import (
    build_route_index,
    route_candidates,
    spherical_kmeans,
)


SCHEMA = 'm1720_lexical_quotient_residual_v1'
TOKEN_PATTERN = re.compile(r"[\w]+(?:['-][\w]+)*", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--lexical-dimensions', type=int, default=2048)
    parser.add_argument('--lexical-rank', type=int, default=128)
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--budgets', default='0.08,0.15')
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=1720)
    parser.add_argument('--clearml-project', default='II42/M1720')
    parser.add_argument(
        '--clearml-task',
        default='m1720a-lexical-quotient-shared3',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1720] {message}', flush=True)


def parse_float_csv(raw: str) -> list[float]:
    values = sorted(
        {float(value.strip()) for value in raw.split(',') if value.strip()}
    )
    if not values or any(value <= 0.0 or value > 1.0 for value in values):
        raise ValueError('budgets must be in (0, 1]')
    return values


def load_embedded_rows(
    path: Path,
) -> tuple[list[str], list[str], np.ndarray]:
    row_ids: list[str] = []
    texts: list[str] = []
    embeddings: list[list[float]] = []
    dimension: int | None = None
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            row_id = str(payload.get('id') or '')
            text = payload.get('text')
            embedding = payload.get('embedding')
            if not row_id or not isinstance(text, str):
                raise ValueError(f'{path}:{line_number}: invalid text row')
            if not isinstance(embedding, list) or not embedding:
                raise ValueError(
                    f'{path}:{line_number}: missing frozen embedding'
                )
            if dimension is None:
                dimension = len(embedding)
            if len(embedding) != dimension:
                raise ValueError(
                    f'{path}:{line_number}: embedding dimension changed'
                )
            row_ids.append(row_id)
            texts.append(text)
            embeddings.append(embedding)
    if not row_ids:
        raise ValueError(f'{path}: no embedded rows')
    matrix = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(~np.isfinite(matrix)) or np.any(norms <= 1.0e-12):
        raise ValueError(f'{path}: invalid frozen embeddings')
    return row_ids, texts, matrix


def stable_bucket(token: str, dimensions: int) -> int:
    digest = hashlib.blake2b(
        token.encode('utf-8'),
        digest_size=8,
        person=b'ii42m1720',
    ).digest()
    return int.from_bytes(digest, 'little') % dimensions


def tokenize(text: str) -> list[str]:
    return [match.group(0).casefold() for match in TOKEN_PATTERN.finditer(text)]


def hashed_tfidf(
    texts: Sequence[str],
    *,
    dimensions: int,
) -> tuple[sparse.csr_matrix, dict[str, float]]:
    if dimensions <= 0:
        raise ValueError('lexical dimensions must be positive')
    indptr = [0]
    indices: list[int] = []
    values: list[float] = []
    document_frequency = np.zeros((dimensions,), dtype=np.int64)
    token_counts: list[int] = []
    for text in texts:
        tokens = tokenize(text)
        token_counts.append(len(tokens))
        counts = Counter(stable_bucket(token, dimensions) for token in tokens)
        for bucket, count in sorted(counts.items()):
            indices.append(bucket)
            values.append(1.0 + math.log(float(count)))
            document_frequency[bucket] += 1
        indptr.append(len(indices))
    idf = np.log(
        (len(texts) + 1.0) / (document_frequency.astype(np.float64) + 1.0)
    ) + 1.0
    data = np.asarray(values, dtype=np.float32)
    column_indices = np.asarray(indices, dtype=np.int32)
    if len(data):
        data *= idf[column_indices].astype(np.float32)
    matrix = sparse.csr_matrix(
        (
            data,
            column_indices,
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(texts), dimensions),
        dtype=np.float32,
    )
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    inverse = np.zeros_like(norms, dtype=np.float32)
    nonzero = norms > 1.0e-12
    inverse[nonzero] = 1.0 / norms[nonzero]
    matrix = sparse.diags(inverse) @ matrix
    active = int(np.count_nonzero(document_frequency))
    return matrix.tocsr(), {
        'dimensions': float(dimensions),
        'active_dimensions': float(active),
        'active_dimension_ratio': active / dimensions,
        'mean_tokens': statistics.fmean(token_counts),
        'mean_active_buckets': matrix.nnz / len(texts),
        'max_bucket_df_ratio': float(np.max(document_frequency))
        / len(texts),
    }


def fit_lexical_basis(
    documents: np.ndarray,
    lexical: sparse.csr_matrix,
    *,
    rank: int,
) -> tuple[np.ndarray, dict[str, float]]:
    if len(documents) != lexical.shape[0]:
        raise ValueError('document and lexical row counts differ')
    if rank <= 0 or rank > documents.shape[1]:
        raise ValueError('invalid lexical quotient rank')
    centered = documents - np.mean(documents, axis=0, keepdims=True)
    cross = np.asarray(lexical.T @ centered, dtype=np.float64).T
    gram = cross @ cross.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(-eigenvalues, kind='mergesort')
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    basis = eigenvectors[:, order[:rank]].astype(np.float32)
    identity = basis.T @ basis
    total = float(np.sum(eigenvalues))
    captured = float(np.sum(eigenvalues[:rank])) / total if total else 0.0
    return basis, {
        'rank': float(rank),
        'cross_covariance_energy_captured': captured,
        'cross_covariance_total_energy': total,
        'orthogonality_max_error': float(
            np.max(np.abs(identity - np.eye(rank)))
        ),
    }


def project_components(
    matrix: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lexical = (matrix @ basis) @ basis.T
    residual = matrix - lexical
    return (
        lexical.astype(np.float32, copy=False),
        residual.astype(np.float32, copy=False),
    )


def effective_rank(matrix: np.ndarray) -> float:
    centered = matrix.astype(np.float64) - np.mean(
        matrix,
        axis=0,
        keepdims=True,
        dtype=np.float64,
    )
    covariance = centered.T @ centered
    values = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
    total = float(np.sum(values))
    if total <= 1.0e-20:
        return 0.0
    probabilities = values[values > 0.0] / total
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    return math.exp(entropy)


def energy_ratio(component: np.ndarray, source: np.ndarray) -> float:
    numerator = float(np.sum(component.astype(np.float64) ** 2))
    denominator = float(np.sum(source.astype(np.float64) ** 2))
    return numerator / denominator if denominator else 0.0


def route_source_diagnostics(
    route: Any,
    *,
    doc_count: int,
) -> dict[str, float]:
    dfs = np.asarray([len(rows) for rows in route.postings], dtype=np.float64)
    return {
        'semantic_keys': float(len(route.postings)),
        'posting_edges': float(route.posting_edges),
        'postings_per_document': route.posting_edges / doc_count,
        'max_df_ratio': float(np.max(dfs)) / doc_count,
        'p99_df_ratio': float(np.percentile(dfs, 99)) / doc_count,
    }


def new_accumulator() -> dict[str, Any]:
    return {
        'direct_quality': [],
        'exact_quality': [],
        'dense_overlap_at_100': [],
        'dense_top100_admission': [],
        'dense_top1000_admission': [],
        'dense_minus_bm25_recovery': [],
        'relevant_miss_recovery': [],
        'relevant_miss_denominator': 0,
        'relevant_miss_numerator': 0,
        'unified_candidate_upper_bound': [],
        'posting_read_ratio': [],
        'touched_document_ratio': [],
        'route_probes': [],
    }


def safe_mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize_accumulator(values: Mapping[str, Any]) -> dict[str, Any]:
    denominator = int(values['relevant_miss_denominator'])
    numerator = int(values['relevant_miss_numerator'])
    return {
        'direct_quality': mean_fields(values['direct_quality']),
        'exact_upper_quality': mean_fields(values['exact_quality']),
        'dense_overlap_at_100': safe_mean(values['dense_overlap_at_100']),
        'dense_top100_admission': safe_mean(
            values['dense_top100_admission']
        ),
        'dense_top1000_admission': safe_mean(
            values['dense_top1000_admission']
        ),
        'dense_minus_bm25_recovery': safe_mean(
            values['dense_minus_bm25_recovery']
        ),
        'relevant_miss_recovery_macro': safe_mean(
            values['relevant_miss_recovery']
        ),
        'relevant_miss_recovery_micro': numerator / denominator
        if denominator
        else 0.0,
        'relevant_miss_denominator': denominator,
        'relevant_miss_numerator': numerator,
        'unified_candidate_upper_bound': safe_mean(
            values['unified_candidate_upper_bound']
        ),
        'posting_read_ratio_mean': safe_mean(
            values['posting_read_ratio']
        ),
        'posting_read_ratio_p95': float(
            np.percentile(values['posting_read_ratio'], 95)
        ),
        'touched_document_ratio_mean': safe_mean(
            values['touched_document_ratio']
        ),
        'route_probes_mean': safe_mean(values['route_probes']),
    }


def record_route_query(
    accumulator: dict[str, Any],
    *,
    direct_ranking: Sequence[str],
    exact_ranking: Sequence[str],
    touched: set[str],
    dense_ranking: Sequence[str],
    bm25_ranking: Sequence[str],
    qrel: dict[str, float],
    reads: int,
    probes: int,
    doc_count: int,
    candidate_k: int,
) -> None:
    positives = positive_docs(qrel)
    accumulator['direct_quality'].append(
        quality_metrics(direct_ranking, touched, qrel)
    )
    accumulator['exact_quality'].append(
        quality_metrics(exact_ranking, touched, qrel)
    )
    accumulator['dense_overlap_at_100'].append(
        overlap(exact_ranking, dense_ranking, 100)
    )
    dense_100 = set(dense_ranking[:100])
    dense_1000 = set(dense_ranking[:candidate_k])
    bm25_1000 = set(bm25_ranking[:candidate_k])
    accumulator['dense_top100_admission'].append(
        len(touched & dense_100) / max(len(dense_100), 1)
    )
    accumulator['dense_top1000_admission'].append(
        len(touched & dense_1000) / max(len(dense_1000), 1)
    )
    dense_minus_bm25 = dense_1000 - bm25_1000
    accumulator['dense_minus_bm25_recovery'].append(
        len(touched & dense_minus_bm25) / max(len(dense_minus_bm25), 1)
    )
    residual = residual_metrics(
        positives,
        touched,
        bm25_ranking,
        dense_ranking,
        candidate_k,
    )
    denominator = int(residual['dense_recoverable_bm25_miss'])
    numerator = int(residual['semantic_recovered_bm25_miss'])
    if denominator:
        accumulator['relevant_miss_recovery'].append(
            numerator / denominator
        )
    accumulator['relevant_miss_denominator'] += denominator
    accumulator['relevant_miss_numerator'] += numerator
    unified = touched | bm25_1000
    accumulator['unified_candidate_upper_bound'].append(
        len(unified & positives) / max(len(positives), 1)
    )
    accumulator['posting_read_ratio'].append(reads / doc_count)
    accumulator['touched_document_ratio'].append(len(touched) / doc_count)
    accumulator['route_probes'].append(float(probes))


def exact_reference_summary(
    rankings: Sequence[Sequence[str]],
    *,
    query_ids: Sequence[str],
    qrels: Mapping[str, dict[str, float]],
    bm25: Mapping[str, Sequence[str]],
    dense: Sequence[Sequence[str]],
    candidate_k: int,
) -> dict[str, Any]:
    quality = []
    recoveries = []
    denominator_total = 0
    numerator_total = 0
    unified_upper = []
    for query_id, ranking, dense_row in zip(
        query_ids,
        rankings,
        dense,
        strict=True,
    ):
        qrel = qrels[query_id]
        touched = set(ranking[:candidate_k])
        quality.append(quality_metrics(ranking, touched, qrel))
        row = residual_metrics(
            positive_docs(qrel),
            touched,
            bm25[query_id],
            dense_row,
            candidate_k,
        )
        denominator = int(row['dense_recoverable_bm25_miss'])
        numerator = int(row['semantic_recovered_bm25_miss'])
        if denominator:
            recoveries.append(numerator / denominator)
        denominator_total += denominator
        numerator_total += numerator
        positives = positive_docs(qrel)
        union = touched | set(bm25[query_id][:candidate_k])
        unified_upper.append(len(union & positives) / max(len(positives), 1))
    return {
        'quality': mean_fields(quality),
        'relevant_miss_recovery_macro': safe_mean(recoveries),
        'relevant_miss_recovery_micro': numerator_total / denominator_total
        if denominator_total
        else 0.0,
        'relevant_miss_denominator': denominator_total,
        'relevant_miss_numerator': numerator_total,
        'unified_candidate_upper_bound': safe_mean(unified_upper),
    }


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    budgets: Sequence[float],
) -> dict[str, Any]:
    dataset_root = args.data_root / dataset
    reference_root = args.reference_root / dataset
    doc_path = dataset_root / 'documents.jsonl'
    query_path = dataset_root / 'queries.jsonl'
    qrel_path = reference_root / 'quality_qrels.json'
    bm25_path = reference_root / 'bm25_rankings.jsonl'
    doc_ids, doc_texts, documents = load_embedded_rows(doc_path)
    all_query_ids, _query_texts, all_queries = load_embedded_rows(query_path)
    qrels = load_qrels(qrel_path, dataset)
    selected = [
        index
        for index, query_id in enumerate(all_query_ids)
        if query_id in qrels
    ]
    query_ids = [all_query_ids[index] for index in selected]
    queries = all_queries[selected]
    bm25 = load_rankings(bm25_path, dataset)
    log(
        f'dataset={dataset} docs={len(documents)} queries={len(queries)} '
        'building lexical quotient'
    )
    lexical_features, lexical_diagnostics = hashed_tfidf(
        doc_texts,
        dimensions=args.lexical_dimensions,
    )
    basis, basis_diagnostics = fit_lexical_basis(
        documents,
        lexical_features,
        rank=args.lexical_rank,
    )
    lexical_docs, residual_docs = project_components(documents, basis)
    lexical_queries, residual_queries = project_components(queries, basis)
    raw_rankings = dense_rankings(
        documents,
        queries,
        doc_ids,
        limit=args.candidate_k,
    )
    residual_rankings = dense_rankings(
        residual_docs,
        residual_queries,
        doc_ids,
        limit=args.candidate_k,
    )
    dense_reference = exact_reference_summary(
        raw_rankings,
        query_ids=query_ids,
        qrels=qrels,
        bm25=bm25,
        dense=raw_rankings,
        candidate_k=args.candidate_k,
    )
    bm25_rankings = [bm25[query_id] for query_id in query_ids]
    bm25_reference = exact_reference_summary(
        bm25_rankings,
        query_ids=query_ids,
        qrels=qrels,
        bm25=bm25,
        dense=raw_rankings,
        candidate_k=args.candidate_k,
    )
    residual_reference = exact_reference_summary(
        residual_rankings,
        query_ids=query_ids,
        qrels=qrels,
        bm25=bm25,
        dense=raw_rankings,
        candidate_k=args.candidate_k,
    )
    decomposition_error = 0.0
    decomposition_overlap = []
    for index, dense_row in enumerate(raw_rankings):
        raw_scores = documents @ queries[index]
        decomposed = (
            lexical_docs @ lexical_queries[index]
            + residual_docs @ residual_queries[index]
        )
        decomposition_error = max(
            decomposition_error,
            float(np.max(np.abs(raw_scores - decomposed))),
        )
        offsets = np.arange(len(documents), dtype=np.int64)
        reconstructed = ordered_ids(
            doc_ids,
            offsets,
            decomposed,
            limit=args.candidate_k,
        )
        decomposition_overlap.append(overlap(reconstructed, dense_row, 100))
    sources = {
        'raw_dense': (documents, queries),
        'lexical_quotient': (residual_docs, residual_queries),
    }
    cluster_count = int(math.ceil(len(documents) / args.target_cell_size))
    routes = {}
    histories = {}
    route_diagnostics = {}
    for source_index, (name, (source_docs, _source_queries)) in enumerate(
        sources.items()
    ):
        seed = (
            args.seed
            + sum(ord(value) for value in dataset)
            + source_index * 10000
        )
        centroids, _assignments, history = spherical_kmeans(
            source_docs,
            clusters=cluster_count,
            iterations=args.kmeans_iterations,
            seed=seed,
        )
        route = build_route_index(
            source_docs,
            centroids,
            assignments_per_document=1,
        )
        routes[name] = route
        histories[name] = history
        route_diagnostics[name] = route_source_diagnostics(
            route,
            doc_count=len(documents),
        )
    accumulators = {
        f'{name}_b{int(round(budget * 100)):02d}': new_accumulator()
        for name in sources
        for budget in budgets
    }
    for query_index, (query_id, dense_row) in enumerate(
        zip(query_ids, raw_rankings, strict=True)
    ):
        for name, (source_docs, source_queries) in sources.items():
            route = routes[name]
            for budget in budgets:
                candidate_budget = max(
                    100,
                    int(math.ceil(len(documents) * budget)),
                )
                candidates, direct_scores, reads, probes = route_candidates(
                    route,
                    source_queries[query_index],
                    candidate_budget=candidate_budget,
                )
                exact_scores = (
                    source_docs[candidates] @ source_queries[query_index]
                )
                direct_ranking = ordered_ids(
                    doc_ids,
                    candidates,
                    direct_scores,
                    limit=args.candidate_k,
                )
                exact_ranking = ordered_ids(
                    doc_ids,
                    candidates,
                    exact_scores,
                    limit=args.candidate_k,
                )
                touched = {doc_ids[int(value)] for value in candidates}
                key = f'{name}_b{int(round(budget * 100)):02d}'
                record_route_query(
                    accumulators[key],
                    direct_ranking=direct_ranking,
                    exact_ranking=exact_ranking,
                    touched=touched,
                    dense_ranking=dense_row,
                    bm25_ranking=bm25[query_id],
                    qrel=qrels[query_id],
                    reads=reads,
                    probes=probes,
                    doc_count=len(documents),
                    candidate_k=args.candidate_k,
                )
    structural = {
        'raw_effective_rank': effective_rank(documents),
        'residual_effective_rank': effective_rank(residual_docs),
        'lexical_energy_ratio': energy_ratio(lexical_docs, documents),
        'residual_energy_ratio': energy_ratio(residual_docs, documents),
        'score_decomposition_max_error': decomposition_error,
        'score_decomposition_overlap_at_100': safe_mean(
            decomposition_overlap
        ),
        'raw_cluster_cosine': histories['raw_dense'][-1]['mean_cosine'],
        'residual_cluster_cosine': histories['lexical_quotient'][-1][
            'mean_cosine'
        ],
    }
    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(queries),
        'cluster_count': cluster_count,
        'input_identities': {
            'documents': file_signature(doc_path),
            'queries': file_signature(query_path),
            'qrels': file_signature(qrel_path),
            'bm25_rankings': file_signature(bm25_path),
        },
        'lexical_features': lexical_diagnostics,
        'lexical_basis': basis_diagnostics,
        'structural': structural,
        'route_source': route_diagnostics,
        'kmeans_history': histories,
        'references': {
            'exact_bge_dense': dense_reference,
            'reference_bm25': bm25_reference,
            'exact_lexical_quotient': residual_reference,
        },
        'routes': {
            key: summarize_accumulator(value)
            for key, value in accumulators.items()
        },
    }


def add_gates(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    integrity_rows = []
    structural_rows = []
    complement_rows = []
    exact_rows = []
    for dataset in datasets:
        name = dataset['dataset']
        structural = dataset['structural']
        raw_source = dataset['route_source']['raw_dense']
        residual_source = dataset['route_source']['lexical_quotient']
        raw = dataset['routes']['raw_dense_b15']
        residual = dataset['routes']['lexical_quotient_b15']
        references = dataset['references']
        dense_cub = references['exact_bge_dense']['quality'][
            'candidate_upper_bound'
        ]
        bm25_cub = references['reference_bm25']['quality'][
            'candidate_upper_bound'
        ]
        stronger = max(dense_cub, bm25_cub)
        integrity = {
            'dataset': name,
            'decomposition_error_pass': structural[
                'score_decomposition_max_error'
            ] <= 1.0e-5,
            'decomposition_overlap_pass': structural[
                'score_decomposition_overlap_at_100'
            ] >= 0.999,
        }
        integrity['pass'] = all(
            value for key, value in integrity.items() if key.endswith('_pass')
        )
        integrity_rows.append(integrity)
        raw_rank = structural['raw_effective_rank']
        residual_rank = structural['residual_effective_rank']
        structure = {
            'dataset': name,
            'effective_rank_pass': residual_rank <= 0.90 * raw_rank,
            'cluster_cosine_pass': structural[
                'residual_cluster_cosine'
            ] >= structural['raw_cluster_cosine'] + 0.02,
            'max_df_pass': residual_source['max_df_ratio'] <= 0.02,
            'read_pass': residual['posting_read_ratio_mean'] <= 0.30,
        }
        structure['compressibility_pass'] = (
            structure['effective_rank_pass']
            or structure['cluster_cosine_pass']
        )
        structure['pass'] = (
            structure['compressibility_pass']
            and structure['max_df_pass']
            and structure['read_pass']
        )
        structure['raw_max_df_ratio'] = raw_source['max_df_ratio']
        structure['residual_max_df_ratio'] = residual_source['max_df_ratio']
        structural_rows.append(structure)
        complement = {
            'dataset': name,
            'qrels_free_recovery_pass': residual[
                'dense_minus_bm25_recovery'
            ] + 1.0e-12 >= raw['dense_minus_bm25_recovery'],
            'relevant_recovery_pass': residual[
                'relevant_miss_recovery_micro'
            ] >= 0.90,
            'unified_cub_pass': residual[
                'unified_candidate_upper_bound'
            ] >= 0.97 * stronger,
            'raw_route_floor_pass': residual[
                'unified_candidate_upper_bound'
            ] + 0.02 >= raw['unified_candidate_upper_bound'],
        }
        complement['pass'] = all(
            value
            for key, value in complement.items()
            if key.endswith('_pass')
        )
        complement_rows.append(complement)
        exact = references['exact_lexical_quotient']
        exact_row = {
            'dataset': name,
            'relevant_recovery_pass': exact[
                'relevant_miss_recovery_micro'
            ] >= 0.90,
            'unified_cub_pass': exact[
                'unified_candidate_upper_bound'
            ] >= 0.97 * stronger,
        }
        exact_row['pass'] = (
            exact_row['relevant_recovery_pass']
            and exact_row['unified_cub_pass']
        )
        exact_rows.append(exact_row)
    integrity_pass = all(row['pass'] for row in integrity_rows)
    structural_passes = sum(row['pass'] for row in structural_rows)
    complement_passes = sum(row['pass'] for row in complement_rows)
    exact_passes = sum(row['pass'] for row in exact_rows)
    raw_macro = statistics.fmean(
        dataset['routes']['raw_dense_b15']['relevant_miss_recovery_micro']
        for dataset in datasets
    )
    residual_macro = statistics.fmean(
        dataset['routes']['lexical_quotient_b15'][
            'relevant_miss_recovery_micro'
        ]
        for dataset in datasets
    )
    macro_improvement = residual_macro > raw_macro + 1.0e-6
    return {
        'evaluator_integrity': {
            'pass': integrity_pass,
            'datasets': integrity_rows,
        },
        'residual_structure': {
            'dataset_passes': structural_passes,
            'pass': structural_passes >= 2,
            'datasets': structural_rows,
        },
        'complementarity': {
            'dataset_passes': complement_passes,
            'macro_raw_recovery': raw_macro,
            'macro_residual_recovery': residual_macro,
            'macro_improvement_pass': macro_improvement,
            'pass': complement_passes >= 2 and macro_improvement,
            'datasets': complement_rows,
        },
        'exact_residual_capacity': {
            'dataset_passes': exact_passes,
            'pass': exact_passes >= 2,
            'datasets': exact_rows,
        },
    }


def decide(gates: Mapping[str, Any]) -> str:
    if not gates['evaluator_integrity']['pass']:
        return 'stop_m1720_evaluator_failure'
    if (
        gates['residual_structure']['pass']
        and gates['complementarity']['pass']
    ):
        return 'authorize_m1720b_balanced_residual_codebook'
    if gates['exact_residual_capacity']['pass']:
        return 'authorize_m1720b_access_structure_only'
    return 'stop_m1720_lexical_quotient_residual_source'


def macro_rows(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for route_name in datasets[0]['routes']:
        rows = [dataset['routes'][route_name] for dataset in datasets]
        output[route_name] = {
            key: statistics.fmean(float(row[key]) for row in rows)
            for key in (
                'dense_top100_admission',
                'dense_top1000_admission',
                'dense_minus_bm25_recovery',
                'relevant_miss_recovery_micro',
                'unified_candidate_upper_bound',
                'posting_read_ratio_mean',
                'touched_document_ratio_mean',
            )
        }
        output[route_name]['direct_quality'] = mean_fields(
            [row['direct_quality'] for row in rows]
        )
        output[route_name]['exact_upper_quality'] = mean_fields(
            [row['exact_upper_quality'] for row in rows]
        )
    return output


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    gates = payload['gates']
    lines = [
        '# M1720A Lexical-Quotient Residual Posting Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Gate Summary',
        '',
        '| Gate | Result |',
        '| --- | --- |',
        f"| Evaluator integrity | {gates['evaluator_integrity']['pass']} |",
        (
            '| Residual structure | '
            f"{gates['residual_structure']['dataset_passes']}/3 |"
        ),
        (
            '| Complementarity | '
            f"{gates['complementarity']['dataset_passes']}/3, "
            f"macro={gates['complementarity']['macro_improvement_pass']} |"
        ),
        (
            '| Exact residual capacity | '
            f"{gates['exact_residual_capacity']['dataset_passes']}/3 |"
        ),
        '',
        '## Structural Audit',
        '',
        '| Dataset | Lexical energy | Residual energy | Raw eff. rank | '
        'Residual eff. rank | Raw cluster cos | Residual cluster cos | '
        'Residual max DF |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        row = dataset['structural']
        source = dataset['route_source']['lexical_quotient']
        lines.append(
            f"| {dataset['dataset']} | {row['lexical_energy_ratio']:.6f} | "
            f"{row['residual_energy_ratio']:.6f} | "
            f"{row['raw_effective_rank']:.2f} | "
            f"{row['residual_effective_rank']:.2f} | "
            f"{row['raw_cluster_cosine']:.6f} | "
            f"{row['residual_cluster_cosine']:.6f} | "
            f"{source['max_df_ratio']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## Fixed 15% Route Surface',
            '',
            '| Dataset | Source | Dense-BM25 recovery | Relevant recovery | '
            'Unified CUB | Dense O@100 upper | Reads | Direct NDCG@10 | '
            'Upper NDCG@10 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset in payload['datasets']:
        for source in ('raw_dense_b15', 'lexical_quotient_b15'):
            row = dataset['routes'][source]
            lines.append(
                f"| {dataset['dataset']} | {source} | "
                f"{row['dense_minus_bm25_recovery']:.6f} | "
                f"{row['relevant_miss_recovery_micro']:.6f} | "
                f"{row['unified_candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['posting_read_ratio_mean']:.6f} | "
                f"{row['direct_quality']['ndcg_at_10']:.6f} | "
                f"{row['exact_upper_quality']['ndcg_at_10']:.6f} |"
            )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            payload['interpretation'],
            '',
            'Qrels were used for evaluation only. The lexical basis, routes,',
            'budgets, and decision thresholds were fixed without qrels.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def main() -> None:
    args = parse_args()
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    budgets = parse_float_csv(args.budgets)
    if budgets != [0.08, 0.15]:
        raise ValueError('M1720A requires the fixed 0.08,0.15 budgets')
    if args.lexical_dimensions != 2048 or args.lexical_rank != 128:
        raise ValueError('M1720A requires the locked 2048/rank-128 quotient')
    task = init_clearml(args)
    names = [value.strip() for value in args.datasets.split(',') if value.strip()]
    if names != ['nfcorpus', 'scifact', 'fiqa']:
        raise ValueError('M1720A requires the locked shared3 dataset order')
    datasets = [
        evaluate_dataset(dataset, args=args, budgets=budgets)
        for dataset in names
    ]
    gates = add_gates(datasets)
    decision = decide(gates)
    if decision == 'authorize_m1720b_balanced_residual_codebook':
        interpretation = (
            'The corpus-only lexical quotient made residual dense evidence '
            'more selective and preserved BM25-miss capacity. M1720B may '
            'replace per-corpus routes with one disjoint balanced codebook.'
        )
    elif decision == 'authorize_m1720b_access_structure_only':
        interpretation = (
            'Exact residual geometry retained complementary capacity, but '
            'the spherical route publisher did not expose it safely. M1720B '
            'may test one balanced codebook; encoder training is forbidden.'
        )
    elif decision == 'stop_m1720_evaluator_failure':
        interpretation = (
            'The orthogonal decomposition control failed. No representation '
            'conclusion is valid until the evaluator is repaired.'
        )
    else:
        interpretation = (
            'Removing dense directions predictable from corpus lexical '
            'features did not produce a sufficiently selective complementary '
            'posting source. Stop this quotient construction without rank, '
            'hash, seed, or loss sweeps.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only',
        'datasets': datasets,
        'macro': macro_rows(datasets),
        'gates': gates,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1720a-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
