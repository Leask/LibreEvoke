#!/usr/bin/env python3
"""Audit index-time static pruning on a frozen unified-posting surface."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from scipy import sparse

from benchmark_semantic_error_budget import (
    load_qrels,
    mean_metric,
    query_metrics,
)


DEFAULT_SURFACE_ROOT = Path(
    '/Users/leask/Documents/II/psql_bm25s_sae/'
    'runs/m1933_semantic_budget_frontier_v1/selected'
)
STRATEGY_NAMES = (
    'document_alpha_mass',
    'document_alpha_mass_capped',
    'document_max_ratio',
    'posting_alpha_mass',
    'posting_max_ratio',
)


@dataclass(frozen=True)
class Surface:
    name: str
    documents: sparse.csr_matrix
    queries: sparse.csr_matrix
    document_ids: list[str]
    query_ids: list[str]
    qrels: dict[str, dict[str, float]]
    lexical_dimensions: int
    semantic_source_documents: sparse.csr_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--surface-root',
        type=Path,
        default=DEFAULT_SURFACE_ROOT,
    )
    parser.add_argument(
        '--lexical-root',
        type=Path,
        default=Path(
            '/Users/leask/Documents/II/psql_bm25s_sae/'
            'runs/m1930_lexical_posting_cache_v1'
        ),
    )
    parser.add_argument(
        '--semantic-source-root',
        type=Path,
        help=(
            'Optional full semantic surface. When present, pruning variants '
            'are published from this source and compared with surface-root.'
        ),
    )
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact',
    )
    parser.add_argument(
        '--alpha-mass',
        default='0.99,0.95,0.90,0.85,0.75,0.50',
    )
    parser.add_argument(
        '--max-ratio',
        default='0.01,0.03,0.05,0.10,0.20,0.30',
    )
    parser.add_argument(
        '--strategies',
        default=','.join(STRATEGY_NAMES),
    )
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    return parser.parse_args()


def parse_floats(value: str) -> tuple[float, ...]:
    parsed = tuple(float(item) for item in value.split(',') if item)

    if not parsed or any(not 0.0 < item < 1.0 for item in parsed):
        raise ValueError('pruning parameters must be in (0, 1)')
    return parsed


def read_ids(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line]


def load_surface(
    root: Path,
    lexical_root: Path,
    dataset: str,
    semantic_source_root: Path | None = None,
) -> Surface:
    dataset_root = root / dataset
    documents = sparse.load_npz(
        dataset_root / f'{dataset}.documents.npz'
    ).tocsr()
    queries = sparse.load_npz(
        dataset_root / f'{dataset}.queries.npz'
    ).tocsr()
    lexical_documents = sparse.load_npz(
        lexical_root / dataset / f'{dataset}.lexical.documents.npz'
    ).tocsr()
    lexical_dimensions = lexical_documents.shape[1]
    if documents.shape[1] <= lexical_dimensions:
        raise ValueError(f'{dataset}: semantic namespace is missing')
    semantic_dimensions = documents.shape[1] - lexical_dimensions
    if semantic_source_root is None:
        semantic_source_documents = documents[:, lexical_dimensions:].tocsr()
    else:
        source_root = semantic_source_root / dataset
        semantic_source_documents = sparse.load_npz(
            source_root / f'{dataset}.documents.npz'
        ).tocsr()
        source_ids = read_ids(source_root / f'{dataset}.document_ids.txt')
        baseline_ids = read_ids(
            dataset_root / f'{dataset}.document_ids.txt'
        )
        if source_ids != baseline_ids:
            raise ValueError(f'{dataset}: semantic source ids differ')
        if semantic_source_documents.shape != (
            documents.shape[0],
            semantic_dimensions,
        ):
            raise ValueError(f'{dataset}: semantic source shape differs')
    return Surface(
        name=dataset,
        documents=documents,
        queries=queries,
        document_ids=read_ids(
            dataset_root / f'{dataset}.document_ids.txt'
        ),
        query_ids=read_ids(dataset_root / f'{dataset}.query_ids.txt'),
        qrels=load_qrels(
            dataset_root / f'{dataset}.quality_qrels.json'
        ),
        lexical_dimensions=lexical_dimensions,
        semantic_source_documents=semantic_source_documents,
    )


def topk_offsets(scores: np.ndarray, k: int) -> np.ndarray:
    count = min(k, scores.size)

    if count == 0:
        return np.empty(0, dtype=np.int64)
    unordered = np.argpartition(-scores, count - 1)[:count]
    order = np.lexsort((unordered, -scores[unordered]))
    return unordered[order].astype(np.int64, copy=False)


def _selected_offsets_by_mass(
    values: np.ndarray,
    ratio: float,
) -> np.ndarray:
    if values.size == 0:
        return np.empty(0, dtype=np.int64)
    offsets = np.arange(values.size, dtype=np.int64)
    order = np.lexsort((offsets, -np.abs(values)))
    ordered = np.abs(values[order]).astype(np.float64, copy=False)
    target = ratio * float(ordered.sum())
    count = int(np.searchsorted(np.cumsum(ordered), target, side='left')) + 1
    return order[:min(count, order.size)]


def _selected_offsets_by_max_ratio(
    values: np.ndarray,
    ratio: float,
) -> np.ndarray:
    if values.size == 0:
        return np.empty(0, dtype=np.int64)
    threshold = ratio * float(np.max(np.abs(values)))
    return np.flatnonzero(np.abs(values) >= threshold)


def prune_major_axis(
    matrix: sparse.spmatrix,
    parameter: float,
    selector: Callable[[np.ndarray, float], np.ndarray],
    *,
    rows: bool,
) -> sparse.csr_matrix:
    source = matrix.tocsr() if rows else matrix.tocsc()
    indices: list[np.ndarray] = []
    data: list[np.ndarray] = []
    indptr = [0]

    for major in range(source.shape[0] if rows else source.shape[1]):
        start = int(source.indptr[major])
        end = int(source.indptr[major + 1])
        offsets = selector(source.data[start:end], parameter)
        selected_indices = source.indices[start:end][offsets]
        selected_data = source.data[start:end][offsets]
        order = np.argsort(selected_indices, kind='stable')
        indices.append(selected_indices[order])
        data.append(selected_data[order])
        indptr.append(indptr[-1] + offsets.size)

    index_values = (
        np.concatenate(indices).astype(np.int32, copy=False)
        if indices
        else np.empty(0, dtype=np.int32)
    )
    data_values = (
        np.concatenate(data).astype(np.float32, copy=False)
        if data
        else np.empty(0, dtype=np.float32)
    )
    pointer_values = np.asarray(indptr, dtype=np.int64)
    if rows:
        return sparse.csr_matrix(
            (data_values, index_values, pointer_values),
            shape=source.shape,
        )
    return sparse.csc_matrix(
        (data_values, index_values, pointer_values),
        shape=source.shape,
    ).tocsr()


def prune_rows_alpha_mass(
    matrix: sparse.spmatrix,
    ratio: float,
) -> sparse.csr_matrix:
    return prune_major_axis(
        matrix,
        ratio,
        _selected_offsets_by_mass,
        rows=True,
    )


def prune_rows_max_ratio(
    matrix: sparse.spmatrix,
    ratio: float,
) -> sparse.csr_matrix:
    return prune_major_axis(
        matrix,
        ratio,
        _selected_offsets_by_max_ratio,
        rows=True,
    )


def prune_rows_alpha_mass_capped(
    matrix: sparse.spmatrix,
    baseline: sparse.spmatrix,
    ratio: float,
) -> sparse.csr_matrix:
    source = matrix.tocsr()
    baseline_rows = baseline.tocsr()
    if source.shape != baseline_rows.shape:
        raise ValueError('source and baseline shapes differ')
    indices: list[np.ndarray] = []
    data: list[np.ndarray] = []
    indptr = [0]

    for row in range(source.shape[0]):
        start = int(source.indptr[row])
        end = int(source.indptr[row + 1])
        offsets = _selected_offsets_by_mass(source.data[start:end], ratio)
        baseline_count = int(
            baseline_rows.indptr[row + 1] - baseline_rows.indptr[row]
        )
        offsets = offsets[:baseline_count]
        selected_indices = source.indices[start:end][offsets]
        selected_data = source.data[start:end][offsets]
        order = np.argsort(selected_indices, kind='stable')
        indices.append(selected_indices[order])
        data.append(selected_data[order])
        indptr.append(indptr[-1] + offsets.size)

    return sparse.csr_matrix(
        (
            np.concatenate(data).astype(np.float32, copy=False),
            np.concatenate(indices).astype(np.int32, copy=False),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=source.shape,
    )


def prune_postings_alpha_mass(
    matrix: sparse.spmatrix,
    ratio: float,
) -> sparse.csr_matrix:
    return prune_major_axis(
        matrix,
        ratio,
        _selected_offsets_by_mass,
        rows=False,
    )


def prune_postings_max_ratio(
    matrix: sparse.spmatrix,
    ratio: float,
) -> sparse.csr_matrix:
    return prune_major_axis(
        matrix,
        ratio,
        _selected_offsets_by_max_ratio,
        rows=False,
    )


def score_matrix(
    lexical_documents: sparse.csr_matrix,
    semantic_documents: sparse.csr_matrix,
    lexical_queries: sparse.csr_matrix,
    semantic_queries: sparse.csr_matrix,
) -> np.ndarray:
    lexical = lexical_queries @ lexical_documents.transpose()
    semantic = semantic_queries @ semantic_documents.transpose()
    return np.asarray((lexical + semantic).toarray(), dtype=np.float32)


def ranking_metrics(
    scores: np.ndarray,
    surface: Surface,
    k: int,
) -> tuple[dict[str, float], list[np.ndarray]]:
    rows: list[dict[str, float]] = []
    rankings: list[np.ndarray] = []

    for query_index, query_id in enumerate(surface.query_ids):
        ranking = topk_offsets(scores[query_index], k)
        rankings.append(ranking)
        external = [
            (
                surface.document_ids[int(document)],
                float(scores[query_index, int(document)]),
            )
            for document in ranking
        ]
        rows.append(query_metrics(external, surface.qrels.get(query_id, {})))
    metrics = {
        key: mean_metric(rows, key)
        for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20')
    }
    return metrics, rankings


def overlap_summary(
    baseline: Iterable[np.ndarray],
    candidate: Iterable[np.ndarray],
    k: int,
) -> dict[str, float]:
    values = [
        len(set(left[:k]) & set(right[:k])) / min(k, len(left))
        for left, right in zip(baseline, candidate, strict=True)
    ]
    return {
        'mean': statistics.fmean(values),
        'minimum': min(values),
        'p05': float(np.percentile(values, 5)),
    }


def posting_touches(
    queries: sparse.csr_matrix,
    documents: sparse.csr_matrix,
) -> np.ndarray:
    frequencies = np.asarray(documents.getnnz(axis=0)).reshape(-1)
    result = np.empty(queries.shape[0], dtype=np.int64)

    for row in range(queries.shape[0]):
        start = int(queries.indptr[row])
        end = int(queries.indptr[row + 1])
        result[row] = int(frequencies[queries.indices[start:end]].sum())
    return result


def high_df_pruning_profile(
    queries: sparse.csr_matrix,
    baseline_documents: sparse.csr_matrix,
    candidate_documents: sparse.csr_matrix,
) -> dict[str, Any]:
    baseline_df = np.asarray(
        baseline_documents.getnnz(axis=0)
    ).reshape(-1)
    candidate_df = np.asarray(
        candidate_documents.getnnz(axis=0)
    ).reshape(-1)
    query_frequency = np.asarray(queries.getnnz(axis=0)).reshape(-1)
    baseline_touches = query_frequency * baseline_df
    candidate_touches = query_frequency * candidate_df
    total_touches = int(baseline_touches.sum())
    rows: dict[str, Any] = {}

    for threshold in (0.01, 0.05, 0.10, 0.25, 0.50):
        minimum_df = math.ceil(threshold * baseline_documents.shape[0])
        mask = baseline_df >= minimum_df
        baseline_postings = int(baseline_df[mask].sum())
        candidate_postings = int(candidate_df[mask].sum())
        baseline_bucket_touches = int(baseline_touches[mask].sum())
        candidate_bucket_touches = int(candidate_touches[mask].sum())
        rows[f'{threshold:g}'] = {
            'baseline_postings': baseline_postings,
            'baseline_term_count': int(mask.sum()),
            'baseline_touch_share': (
                baseline_bucket_touches / max(1, total_touches)
            ),
            'candidate_posting_ratio': (
                candidate_postings / max(1, baseline_postings)
            ),
            'candidate_touch_ratio': (
                candidate_bucket_touches
                / max(1, baseline_bucket_touches)
            ),
        }
    return {
        'baseline_max_df_ratio': (
            int(baseline_df.max(initial=0))
            / max(1, baseline_documents.shape[0])
        ),
        'thresholds': rows,
    }


def evaluate_variant(
    surface: Surface,
    semantic_documents: sparse.csr_matrix,
    baseline_metrics: dict[str, float],
    baseline_rankings: list[np.ndarray],
    baseline_touches: np.ndarray,
    k: int,
) -> dict[str, Any]:
    split = surface.lexical_dimensions
    lexical_documents = surface.documents[:, :split].tocsr()
    lexical_queries = surface.queries[:, :split].tocsr()
    semantic_queries = surface.queries[:, split:].tocsr()
    scores = score_matrix(
        lexical_documents,
        semantic_documents,
        lexical_queries,
        semantic_queries,
    )
    metrics, rankings = ranking_metrics(scores, surface, k)
    documents = sparse.hstack(
        [lexical_documents, semantic_documents],
        format='csr',
    )
    touches = posting_touches(surface.queries, documents)
    touch_ratios = np.divide(
        touches,
        baseline_touches,
        out=np.ones(touches.shape, dtype=np.float64),
        where=baseline_touches != 0,
    )
    return {
        'metrics': metrics,
        'metric_delta': {
            key: metrics[key] - baseline_metrics[key] for key in metrics
        },
        'overlap_at_10': overlap_summary(
            baseline_rankings,
            rankings,
            min(10, k),
        ),
        'overlap_at_k': overlap_summary(baseline_rankings, rankings, k),
        'semantic_postings': int(semantic_documents.nnz),
        'semantic_posting_ratio': (
            semantic_documents.nnz
            / max(1, surface.documents[:, split:].nnz)
        ),
        'total_posting_ratio': documents.nnz / surface.documents.nnz,
        'query_weighted_touch_ratio': {
            'mean': float(touches.sum() / max(1, baseline_touches.sum())),
            'p50': float(np.median(touch_ratios)),
            'p95': float(np.percentile(touch_ratios, 95)),
            'maximum': float(np.max(touch_ratios)),
        },
        'semantic_high_df_profile': high_df_pruning_profile(
            semantic_queries,
            surface.documents[:, split:].tocsr(),
            semantic_documents,
        ),
    }


def audit_surface(
    surface: Surface,
    alpha_mass: Iterable[float],
    max_ratio: Iterable[float],
    strategy_names: Iterable[str],
    k: int,
) -> dict[str, Any]:
    split = surface.lexical_dimensions
    lexical_documents = surface.documents[:, :split].tocsr()
    semantic_documents = surface.documents[:, split:].tocsr()
    semantic_source_documents = surface.semantic_source_documents
    lexical_queries = surface.queries[:, :split].tocsr()
    semantic_queries = surface.queries[:, split:].tocsr()
    baseline_scores = score_matrix(
        lexical_documents,
        semantic_documents,
        lexical_queries,
        semantic_queries,
    )
    baseline_metrics, baseline_rankings = ranking_metrics(
        baseline_scores,
        surface,
        k,
    )
    baseline_touches = posting_touches(surface.queries, surface.documents)
    strategies: dict[
        str,
        Callable[[sparse.spmatrix, float], sparse.csr_matrix],
    ] = {
        'document_alpha_mass': prune_rows_alpha_mass,
        'document_max_ratio': prune_rows_max_ratio,
        'posting_alpha_mass': prune_postings_alpha_mass,
        'posting_max_ratio': prune_postings_max_ratio,
    }
    variants: dict[str, Any] = {}
    selected_strategies = tuple(strategy_names)

    for name, function in strategies.items():
        if name not in selected_strategies:
            continue
        parameters = alpha_mass if name.endswith('alpha_mass') else max_ratio
        variants[name] = {
            f'{parameter:g}': evaluate_variant(
                surface,
                function(semantic_source_documents, parameter),
                baseline_metrics,
                baseline_rankings,
                baseline_touches,
                k,
            )
            for parameter in parameters
        }
    if 'document_alpha_mass_capped' in selected_strategies:
        variants['document_alpha_mass_capped'] = {
            f'{parameter:g}': evaluate_variant(
                surface,
                prune_rows_alpha_mass_capped(
                    semantic_source_documents,
                    semantic_documents,
                    parameter,
                ),
                baseline_metrics,
                baseline_rankings,
                baseline_touches,
                k,
            )
            for parameter in alpha_mass
        }
    return {
        'baseline': {
            'metrics': baseline_metrics,
            'semantic_postings': int(semantic_documents.nnz),
            'total_postings': int(surface.documents.nnz),
            'query_weighted_touches': int(baseline_touches.sum()),
            'semantic_high_df_profile': high_df_pruning_profile(
                semantic_queries,
                semantic_documents,
                semantic_documents,
            ),
        },
        'documents': surface.documents.shape[0],
        'queries': surface.queries.shape[0],
        'semantic_source_postings': int(semantic_source_documents.nnz),
        'semantic_source_to_baseline_ratio': (
            semantic_source_documents.nnz / semantic_documents.nnz
        ),
        'variants': variants,
    }


def main() -> int:
    args = parse_args()
    if args.k <= 0:
        raise ValueError('k must be positive')
    alpha_mass = parse_floats(args.alpha_mass)
    max_ratio = parse_floats(args.max_ratio)
    datasets = tuple(item for item in args.datasets.split(',') if item)
    strategy_names = tuple(
        item for item in args.strategies.split(',') if item
    )
    unknown_strategies = set(strategy_names) - set(STRATEGY_NAMES)
    if not strategy_names or unknown_strategies:
        raise ValueError(
            f'unknown or empty strategies: {sorted(unknown_strategies)}'
        )
    results = {
        dataset: audit_surface(
            load_surface(
                args.surface_root,
                args.lexical_root,
                dataset,
                args.semantic_source_root,
            ),
            alpha_mass,
            max_ratio,
            strategy_names,
            args.k,
        )
        for dataset in datasets
    }
    payload = {
        'contract': {
            'alpha_mass': alpha_mass,
            'bit_exact_gate': False,
            'datasets': datasets,
            'k': args.k,
            'max_ratio': max_ratio,
            'semantic_source_root': (
                str(args.semantic_source_root)
                if args.semantic_source_root is not None
                else None
            ),
            'strategies': strategy_names,
            'quality_gates': [
                'ndcg_at_10',
                'map_at_100',
                'recall_at_100',
                'mrr_at_20',
                'overlap_at_10',
                'overlap_at_k',
            ],
            'work_gates': [
                'semantic_posting_ratio',
                'total_posting_ratio',
                'query_weighted_touch_ratio',
            ],
        },
        'results': results,
        'schema': 'ii42_static_index_pruning_audit_v1',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
