#!/usr/bin/env python3
"""Audit deterministic lexical-semantic closure as one sparse dot product."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import sparse


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1520_ursi_posting_surface import (  # noqa: E402
    load_qrels,
    load_rankings,
    mean_fields,
    quality_metrics,
)


DEFAULT_DATASETS = ('fiqa', 'arguana', 'nfcorpus', 'scifact')
QUALITY_KEYS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
)


@dataclass(frozen=True)
class Configuration:
    budget_ratio: float
    query_k: int
    scale_multiplier: float

    @property
    def key(self) -> str:
        query_label = 'all' if self.query_k <= 0 else str(self.query_k)
        return (
            f'b{self.budget_ratio:g}_q{query_label}_'
            f's{self.scale_multiplier:g}'
        )


@dataclass
class DatasetSurface:
    dataset: str
    document_ids: list[str]
    query_ids: list[str]
    lexical_documents: sparse.csr_matrix
    lexical_queries: sparse.csr_matrix
    semantic_documents: sparse.csr_matrix
    semantic_queries: sparse.csr_matrix
    qrels: dict[str, dict[str, float]]
    native_bm25_rankings: dict[str, list[str]]
    bm25_scores: sparse.csr_matrix
    bm25_metrics: dict[str, float]
    m1914_metrics: dict[str, float]
    baseline_validation: dict[str, Any]
    semantic_identity: dict[str, Any] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--lexical-root',
        type=Path,
        default=Path('runs/m1930_lexical_posting_cache_v1'),
    )
    parser.add_argument(
        '--semantic-root',
        type=Path,
        default=Path(
            'runs/m1916_p1_m1914_common_native_v1/m1914_surfaces'
        ),
    )
    parser.add_argument(
        '--m1914-results-root',
        type=Path,
        default=Path('runs/m1917_tri_parent_common_native_v1/results'),
    )
    parser.add_argument('--semantic-results-route', default='m1914')
    parser.add_argument('--semantic-route-label', default='m1914')
    parser.add_argument('--report-title', default=(
        'II-42 M1930B One-Index Additive Closure'
    ))
    parser.add_argument(
        '--output-schema',
        default='m1930b_one_index_additive_closure_v1',
    )
    parser.add_argument('--require-semantic-manifest', action='store_true')
    parser.add_argument('--expected-model-id')
    parser.add_argument('--expected-model-revision')
    parser.add_argument('--reference-id-root', type=Path)
    parser.add_argument(
        '--bm25-rankings-root',
        type=Path,
        default=Path('runs/m1520_native_bm25_rankings_v1'),
    )
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--budget-ratios', default='0.25,0.5,1.0')
    parser.add_argument('--query-ks', default='16,32,0')
    parser.add_argument('--scale-multipliers', default='0.5,1.0,2.0')
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--emit-selected-root', type=Path)
    parser.add_argument('--emit-datasets', default='nfcorpus,scifact')
    return parser.parse_args()


def parse_strings(value: str) -> tuple[str, ...]:
    result = tuple(item.strip() for item in value.split(',') if item.strip())
    if not result:
        raise ValueError('list cannot be empty')
    if len(result) != len(set(result)):
        raise ValueError('list values must be unique')
    return result


def parse_floats(value: str, *, positive: bool = True) -> tuple[float, ...]:
    result = tuple(float(item) for item in parse_strings(value))
    if any(not math.isfinite(item) for item in result):
        raise ValueError('float list must be finite')
    if positive and any(item <= 0.0 for item in result):
        raise ValueError('float list values must be positive')
    return result


def parse_ints(value: str, *, nonnegative: bool = True) -> tuple[int, ...]:
    result = tuple(int(item) for item in parse_strings(value))
    if nonnegative and any(item < 0 for item in result):
        raise ValueError('integer list values must be nonnegative')
    return result


def read_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if len(values) != len(set(values)):
        raise ValueError(f'duplicate IDs: {path}')
    return values


def top_indices(values: np.ndarray, count: int) -> np.ndarray:
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    if count >= values.size:
        return np.argsort(-values, kind='stable').astype(
            np.int64,
            copy=False,
        )
    partition = np.argpartition(values, values.size - count)[-count:]
    return partition[np.argsort(-values[partition], kind='stable')]


def topk_rows(matrix: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    source = matrix.tocsr()
    if k <= 0 or all(np.diff(source.indptr) <= k):
        return source.copy()
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for row_index in range(source.shape[0]):
        start = source.indptr[row_index]
        end = source.indptr[row_index + 1]
        row_data = source.data[start:end]
        row_indices = source.indices[start:end]
        selected = top_indices(row_data, min(k, row_data.size))
        by_column = selected[np.argsort(row_indices[selected])]
        indices.extend(row_indices[by_column].tolist())
        data.extend(row_data[by_column].tolist())
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (
            np.asarray(data, dtype=np.float32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=source.shape,
    )


def balanced_prune_rows(
    matrix: sparse.csr_matrix,
    target_postings: int,
) -> sparse.csr_matrix:
    source = matrix.tocsr()
    if target_postings <= 0:
        raise ValueError('target_postings must be positive')
    if target_postings >= source.nnz:
        return source.copy()
    lengths = np.diff(source.indptr)
    low = 0
    high = int(lengths.max(initial=0))
    while low < high:
        middle = (low + high + 1) // 2
        required = int(np.minimum(lengths, middle).sum())
        if required <= target_postings:
            low = middle
        else:
            high = middle - 1
    base_k = low
    selected_by_row: list[list[int]] = []
    extras: list[tuple[float, int, int]] = []
    base_count = 0
    for row_index in range(source.shape[0]):
        start = source.indptr[row_index]
        end = source.indptr[row_index + 1]
        row_data = source.data[start:end]
        count = min(base_k, row_data.size)
        candidates = top_indices(row_data, min(count + 1, row_data.size))
        selected = candidates[:count].tolist()
        selected_by_row.append(selected)
        base_count += len(selected)
        if candidates.size > count:
            next_offset = int(candidates[count])
            extras.append(
                (float(row_data[next_offset]), row_index, next_offset)
            )
    remainder = target_postings - base_count
    extras.sort(key=lambda item: (-item[0], item[1], item[2]))
    if remainder > len(extras):
        raise ValueError('balanced pruning could not satisfy target budget')
    for _value, row_index, offset in extras[:remainder]:
        selected_by_row[row_index].append(offset)

    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for row_index, selected in enumerate(selected_by_row):
        start = source.indptr[row_index]
        row_indices = source.indices[
            start:source.indptr[row_index + 1]
        ]
        row_data = source.data[start:source.indptr[row_index + 1]]
        offsets = np.asarray(selected, dtype=np.int64)
        offsets = offsets[np.argsort(row_indices[offsets])]
        indices.extend(row_indices[offsets].tolist())
        data.extend(row_data[offsets].tolist())
        indptr.append(len(indices))
    result = sparse.csr_matrix(
        (
            np.asarray(data, dtype=np.float32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=source.shape,
    )
    if result.nnz != target_postings:
        raise AssertionError('balanced pruning did not meet exact budget')
    return result


def rank_sparse_row(
    row: sparse.csr_matrix,
    document_ids: Sequence[str],
    candidate_k: int,
) -> list[str]:
    values = row.data
    ordinals = row.indices
    positive = values > 0.0
    values = values[positive]
    ordinals = ordinals[positive]
    if not values.size:
        return []
    if values.size > candidate_k:
        selected = np.argpartition(-values, candidate_k - 1)[:candidate_k]
        values = values[selected]
        ordinals = ordinals[selected]
    ids = np.asarray([document_ids[item] for item in ordinals], dtype=object)
    order = np.lexsort((ids, -values))
    return [str(ids[item]) for item in order[:candidate_k]]


def evaluate_scores(
    scores: sparse.csr_matrix,
    *,
    query_ids: Sequence[str],
    document_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
    candidate_k: int,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    rows: list[dict[str, float]] = []
    rankings: dict[str, list[str]] = {}
    for row_index, query_id in enumerate(query_ids):
        ranking = rank_sparse_row(
            scores.getrow(row_index),
            document_ids,
            candidate_k,
        )
        rankings[query_id] = ranking
        rows.append(
            quality_metrics(
                ranking,
                set(ranking),
                qrels.get(query_id, {}),
            )
        )
    return mean_fields(rows), rankings


def native_ranking_metrics(
    rankings: dict[str, list[str]],
    *,
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
) -> dict[str, float]:
    rows = [
        quality_metrics(
            rankings.get(query_id, []),
            set(rankings.get(query_id, [])),
            qrels.get(query_id, {}),
        )
        for query_id in query_ids
    ]
    return mean_fields(rows)


def validate_bm25_replay(
    replay_rankings: dict[str, list[str]],
    native_rankings: dict[str, list[str]],
    *,
    replay_metrics: dict[str, float],
    native_metrics: dict[str, float],
    query_ids: Sequence[str],
) -> dict[str, Any]:
    overlaps: list[float] = []
    for query_id in query_ids:
        replay = set(replay_rankings.get(query_id, [])[:100])
        native = set(native_rankings.get(query_id, [])[:100])
        union = replay | native
        overlaps.append(len(replay & native) / len(union) if union else 1.0)
    metric_deltas = {
        key: replay_metrics[key] - native_metrics[key]
        for key in QUALITY_KEYS
    }
    overlap_mean = statistics.fmean(overlaps)
    overlap_min = min(overlaps)
    passed = (
        overlap_mean >= 0.999
        and overlap_min >= 0.98
        and max(abs(value) for value in metric_deltas.values()) <= 0.002
    )
    return {
        'metric_deltas': metric_deltas,
        'passed': passed,
        'tie_aware_thresholds': {
            'max_metric_delta': 0.002,
            'top100_set_overlap_mean': 0.999,
            'top100_set_overlap_min': 0.98,
        },
        'top100_set_overlap_mean': overlap_mean,
        'top100_set_overlap_min': overlap_min,
    }


def load_semantic_metrics(
    results_root: Path,
    dataset: str,
    route: str,
) -> dict[str, float]:
    path = results_root / dataset / route / 'summary.json'
    payload = json.loads(path.read_text(encoding='utf-8'))['summary']
    return {key: float(payload[key]) for key in QUALITY_KEYS}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_semantic_identity(
    semantic_dir: Path,
    dataset: str,
    *,
    require_manifest: bool,
    expected_model_id: str | None,
    expected_model_revision: str | None,
) -> dict[str, Any] | None:
    path = semantic_dir / 'manifest.json'
    if not path.exists():
        if require_manifest:
            raise ValueError(f'{dataset}: semantic manifest is required')
        return None
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('dataset') != dataset:
        raise ValueError(f'{dataset}: semantic manifest dataset mismatch')
    if expected_model_id and payload.get('model_id') != expected_model_id:
        raise ValueError(f'{dataset}: semantic model ID mismatch')
    if (
        expected_model_revision
        and payload.get('model_revision') != expected_model_revision
    ):
        raise ValueError(f'{dataset}: semantic model revision mismatch')
    for kind in ('documents', 'queries'):
        artifact = payload.get(kind)
        artifact_path = semantic_dir / f'{dataset}.{kind}.npz'
        if not isinstance(artifact, dict):
            raise ValueError(f'{dataset}: missing {kind} manifest entry')
        if int(artifact.get('size', -1)) != artifact_path.stat().st_size:
            raise ValueError(f'{dataset}: {kind} size mismatch')
        if artifact.get('sha256') != sha256(artifact_path):
            raise ValueError(f'{dataset}: {kind} checksum mismatch')
    return {
        'manifest_schema': payload.get('schema'),
        'model_id': payload.get('model_id'),
        'model_revision': payload.get('model_revision'),
        'path': str(path.resolve()),
        'sha256': sha256(path),
    }


def alignment_order(
    source_ids: Sequence[str],
    reference_ids: Sequence[str],
    *,
    label: str,
) -> np.ndarray:
    if len(source_ids) != len(reference_ids):
        raise ValueError(f'{label}: ID count mismatch')
    source_ordinals = {
        value: index for index, value in enumerate(source_ids)
    }
    if len(source_ordinals) != len(source_ids):
        raise ValueError(f'{label}: duplicate source IDs')
    if set(source_ordinals) != set(reference_ids):
        raise ValueError(f'{label}: ID set mismatch')
    return np.asarray(
        [source_ordinals[value] for value in reference_ids],
        dtype=np.int64,
    )


def load_surface(
    *,
    dataset: str,
    lexical_root: Path,
    semantic_root: Path,
    results_root: Path,
    rankings_root: Path,
    candidate_k: int,
    semantic_results_route: str = 'm1914',
    require_semantic_manifest: bool = False,
    expected_model_id: str | None = None,
    expected_model_revision: str | None = None,
    reference_id_root: Path | None = None,
) -> DatasetSurface:
    lexical_dir = lexical_root / dataset
    semantic_dir = semantic_root / dataset
    document_ids = read_ids(semantic_dir / f'{dataset}.document_ids.txt')
    query_ids = read_ids(semantic_dir / f'{dataset}.query_ids.txt')
    lexical_documents = sparse.load_npz(
        lexical_dir / f'{dataset}.lexical.documents.npz'
    ).tocsr()
    lexical_queries = sparse.load_npz(
        lexical_dir / f'{dataset}.lexical.queries.npz'
    ).tocsr()
    semantic_documents = sparse.load_npz(
        semantic_dir / f'{dataset}.documents.npz'
    ).tocsr()
    semantic_queries = sparse.load_npz(
        semantic_dir / f'{dataset}.queries.npz'
    ).tocsr()
    semantic_identity = load_semantic_identity(
        semantic_dir,
        dataset,
        require_manifest=require_semantic_manifest,
        expected_model_id=expected_model_id,
        expected_model_revision=expected_model_revision,
    )
    alignment = {
        'document_rows_reordered': 0,
        'query_rows_reordered': 0,
    }
    if reference_id_root is not None:
        reference_dir = reference_id_root / dataset
        reference_document_ids = read_ids(
            reference_dir / f'{dataset}.document_ids.txt'
        )
        document_order = alignment_order(
            document_ids,
            reference_document_ids,
            label=f'{dataset} documents',
        )
        alignment['document_rows_reordered'] = int(np.count_nonzero(
            document_order != np.arange(document_order.size)
        ))
        semantic_documents = semantic_documents[document_order].tocsr()
        document_ids = reference_document_ids

        reference_query_ids = read_ids(
            reference_dir / f'{dataset}.query_ids.txt'
        )
        query_order = alignment_order(
            query_ids,
            reference_query_ids,
            label=f'{dataset} queries',
        )
        alignment['query_rows_reordered'] = int(np.count_nonzero(
            query_order != np.arange(query_order.size)
        ))
        semantic_queries = semantic_queries[query_order].tocsr()
        query_ids = reference_query_ids
    if semantic_identity is not None:
        semantic_identity['alignment'] = alignment
    if lexical_documents.shape[0] != len(document_ids):
        raise ValueError(f'{dataset}: lexical document count mismatch')
    if semantic_documents.shape[0] != len(document_ids):
        raise ValueError(f'{dataset}: semantic document count mismatch')
    if lexical_queries.shape[0] != len(query_ids):
        raise ValueError(f'{dataset}: lexical query count mismatch')
    if semantic_queries.shape[0] != len(query_ids):
        raise ValueError(f'{dataset}: semantic query count mismatch')
    qrels = load_qrels(
        semantic_dir / f'{dataset}.quality_qrels.json',
        dataset,
    )
    native_rankings = load_rankings(
        rankings_root / dataset / 'bm25_rankings.jsonl',
        dataset,
    )
    bm25_scores = (lexical_queries @ lexical_documents.T).tocsr()
    replay_metrics, replay_rankings = evaluate_scores(
        bm25_scores,
        query_ids=query_ids,
        document_ids=document_ids,
        qrels=qrels,
        candidate_k=candidate_k,
    )
    native_metrics = native_ranking_metrics(
        native_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    validation = validate_bm25_replay(
        replay_rankings,
        native_rankings,
        replay_metrics=replay_metrics,
        native_metrics=native_metrics,
        query_ids=query_ids,
    )
    if not validation['passed']:
        raise ValueError(f'{dataset}: lexical replay failed native gate')
    return DatasetSurface(
        dataset=dataset,
        document_ids=document_ids,
        query_ids=query_ids,
        lexical_documents=lexical_documents,
        lexical_queries=lexical_queries,
        semantic_documents=semantic_documents,
        semantic_queries=semantic_queries,
        qrels=qrels,
        native_bm25_rankings=native_rankings,
        bm25_scores=bm25_scores,
        bm25_metrics=native_metrics,
        m1914_metrics=load_semantic_metrics(
            results_root,
            dataset,
            semantic_results_route,
        ),
        baseline_validation=validation,
        semantic_identity=semantic_identity,
    )


def matrix_row_maxima(matrix: sparse.csr_matrix) -> list[float]:
    result: list[float] = []
    for row_index in range(matrix.shape[0]):
        start = matrix.indptr[row_index]
        end = matrix.indptr[row_index + 1]
        if end > start:
            result.append(float(matrix.data[start:end].max()))
    return result


def posting_stats(matrix: sparse.csr_matrix) -> dict[str, float | int]:
    counts = np.diff(matrix.tocsc().indptr)
    total = int(matrix.nnz)
    head_count = max(1, math.ceil(matrix.shape[1] * 0.01))
    ordered = np.sort(counts)[::-1]
    return {
        'active_atoms': int(np.count_nonzero(counts)),
        'head_1pct_posting_share': float(
            ordered[:head_count].sum() / max(total, 1)
        ),
        'max_df_ratio': float(counts.max(initial=0) / matrix.shape[0]),
        'postings': total,
        'postings_per_document_mean': float(total / matrix.shape[0]),
    }


def macro_metrics(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    values = list(rows)
    return {
        key: statistics.fmean(row[key] for row in values)
        for key in QUALITY_KEYS
    }


def better_single_parent(
    surface: DatasetSurface,
) -> dict[str, float]:
    return {
        key: max(surface.bm25_metrics[key], surface.m1914_metrics[key])
        for key in QUALITY_KEYS
    }


def configuration_passes(
    row_metrics: dict[str, dict[str, float]],
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
) -> tuple[bool, dict[str, Any]]:
    combined_macro = macro_metrics(row_metrics[dataset] for dataset in datasets)
    parent_macro = macro_metrics(
        better_single_parent(surfaces[dataset]) for dataset in datasets
    )
    row_recall_losses = {
        dataset: (
            row_metrics[dataset]['recall_at_100']
            - better_single_parent(surfaces[dataset])['recall_at_100']
        )
        for dataset in datasets
    }
    passed = (
        combined_macro['ndcg_at_10']
        >= 0.99 * parent_macro['ndcg_at_10']
        and combined_macro['mrr_at_20']
        >= 0.99 * parent_macro['mrr_at_20']
        and min(row_recall_losses.values()) >= -0.02
        and (
            combined_macro['recall_at_100']
            > macro_metrics(
                surfaces[dataset].bm25_metrics for dataset in datasets
            )['recall_at_100']
            or combined_macro['candidate_upper_bound']
            > macro_metrics(
                surfaces[dataset].bm25_metrics for dataset in datasets
            )['candidate_upper_bound']
        )
    )
    return passed, {
        'combined_macro': combined_macro,
        'parent_macro': parent_macro,
        'row_recall_deltas': row_recall_losses,
    }


def select_configuration(
    results: dict[str, dict[str, Any]],
    *,
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
) -> tuple[str | None, dict[str, Any]]:
    candidates: list[tuple[tuple[float, ...], str, dict[str, Any]]] = []
    audits: dict[str, Any] = {}
    bm25_macro = macro_metrics(
        surfaces[dataset].bm25_metrics for dataset in datasets
    )
    for key, result in results.items():
        row_metrics = {
            dataset: result['datasets'][dataset]['metrics']
            for dataset in datasets
        }
        passed, audit = configuration_passes(
            row_metrics,
            surfaces,
            datasets,
        )
        audits[key] = {'passed': passed, **audit}
        if not passed:
            continue
        macro = audit['combined_macro']
        rank = (
            macro['recall_at_100'] - bm25_macro['recall_at_100'],
            macro['candidate_upper_bound']
            - bm25_macro['candidate_upper_bound'],
            macro['map_at_100'],
            macro['ndcg_at_10'],
            -float(result['configuration']['budget_ratio']),
        )
        candidates.append((rank, key, audit))
    if not candidates:
        return None, audits
    candidates.sort(reverse=True)
    return candidates[0][1], audits


def leave_one_dataset_out_audit(
    results: dict[str, dict[str, Any]],
    *,
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    heldout_rows: list[dict[str, float]] = []
    for heldout in datasets:
        train = tuple(dataset for dataset in datasets if dataset != heldout)
        selected, _audits = select_configuration(
            results,
            surfaces=surfaces,
            datasets=train,
        )
        if selected is None:
            folds[heldout] = {
                'passed': False,
                'reason': 'no_train_selected_configuration',
                'train_datasets': train,
            }
            continue
        metrics = results[selected]['datasets'][heldout]['metrics']
        parent = better_single_parent(surfaces[heldout])
        deltas = {key: metrics[key] - parent[key] for key in QUALITY_KEYS}
        fold_passed = (
            metrics['recall_at_100'] - parent['recall_at_100'] >= -0.02
            and metrics['ndcg_at_10'] >= 0.97 * parent['ndcg_at_10']
            and metrics['mrr_at_20'] >= 0.97 * parent['mrr_at_20']
        )
        folds[heldout] = {
            'deltas_from_better_parent': deltas,
            'heldout_metrics': metrics,
            'passed': fold_passed,
            'selected_configuration': selected,
            'train_datasets': train,
        }
        heldout_rows.append(metrics)

    complete = len(heldout_rows) == len(datasets)
    heldout_macro = macro_metrics(heldout_rows) if complete else None
    parent_macro = macro_metrics(
        better_single_parent(surfaces[dataset]) for dataset in datasets
    )
    bm25_macro = macro_metrics(
        surfaces[dataset].bm25_metrics for dataset in datasets
    )
    passed = bool(
        complete
        and all(fold['passed'] for fold in folds.values())
        and heldout_macro is not None
        and heldout_macro['ndcg_at_10']
        >= 0.99 * parent_macro['ndcg_at_10']
        and heldout_macro['mrr_at_20']
        >= 0.99 * parent_macro['mrr_at_20']
        and heldout_macro['recall_at_100'] > bm25_macro['recall_at_100']
        and heldout_macro['candidate_upper_bound']
        > bm25_macro['candidate_upper_bound']
    )
    return {
        'better_parent_macro': parent_macro,
        'bm25_macro': bm25_macro,
        'folds': folds,
        'heldout_macro': heldout_macro,
        'passed': passed,
    }


def emit_configuration(
    *,
    root: Path,
    configuration: Configuration,
    scale_by_budget_query: dict[tuple[float, int], float],
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
) -> dict[str, Any]:
    manifests: dict[str, Any] = {}
    scale = (
        scale_by_budget_query[
            (configuration.budget_ratio, configuration.query_k)
        ]
        * configuration.scale_multiplier
    )
    for dataset in datasets:
        surface = surfaces[dataset]
        target = min(
            surface.semantic_documents.nnz,
            max(
                1,
                round(
                    surface.lexical_documents.nnz
                    * configuration.budget_ratio
                ),
            ),
        )
        semantic_documents = balanced_prune_rows(
            surface.semantic_documents,
            target,
        )
        semantic_queries = topk_rows(
            surface.semantic_queries,
            configuration.query_k,
        )
        documents = sparse.hstack(
            [
                surface.lexical_documents,
                semantic_documents * scale,
            ],
            format='csr',
            dtype=np.float32,
        )
        queries = sparse.hstack(
            [surface.lexical_queries, semantic_queries],
            format='csr',
            dtype=np.float32,
        )
        output = root / dataset
        output.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(output / f'{dataset}.documents.npz', documents)
        sparse.save_npz(output / f'{dataset}.queries.npz', queries)
        semantic_dir = Path(
            'runs/m1916_p1_m1914_common_native_v1/m1914_surfaces'
        ) / dataset
        for suffix in (
            'document_ids.txt',
            'query_ids.txt',
            'quality_qrels.json',
        ):
            source = semantic_dir / f'{dataset}.{suffix}'
            shutil.copyfile(source, output / source.name)
        manifests[dataset] = {
            'documents_shape': list(documents.shape),
            'document_postings': int(documents.nnz),
            'lexical_dimensions': surface.lexical_documents.shape[1],
            'queries_shape': list(queries.shape),
            'query_postings': int(queries.nnz),
            'semantic_dimensions': surface.semantic_documents.shape[1],
            'semantic_scale': scale,
        }
    manifest = {
        'configuration': configuration.__dict__,
        'datasets': manifests,
        'schema': 'm1930b_selected_one_index_surface_v1',
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return manifest


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        f"# {payload['report_title']}",
        '',
        '## Decision',
        '',
        f"`{payload['decision']}`",
        '',
        'Lexical and semantic dimensions are disjoint columns of one sparse '
        'vector. Every evaluated score is one additive sparse dot product; '
        'there is no ANN, RRF, post-hoc reranker, or two-engine merge.',
        '',
        '## Native BM25 Replay Gate',
        '',
        '| Dataset | Pass | Top100 set min | Max metric delta |',
        '| --- | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['baseline_validation'].items():
        max_delta = max(abs(value) for value in row['metric_deltas'].values())
        lines.append(
            f"| {dataset} | {str(row['passed']).lower()} | "
            f"{row['top100_set_overlap_min']:.6f} | {max_delta:.6f} |"
        )
    lines.extend([
        '',
        '## Selected Global Configuration',
        '',
    ])
    selected = payload.get('selected_configuration')
    if selected is None:
        lines.append('No configuration passed the declared M1930B gate.')
    else:
        lines.append(f"`{selected}`")
        row = payload['results'][selected]
        config = row['configuration']
        lines.extend([
            '',
            f"Budget ratio: `{config['budget_ratio']}`; query K: "
            f"`{config['query_k']}`; scale multiplier: "
            f"`{config['scale_multiplier']}`.",
            '',
            '| Dataset | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB@1000 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for dataset, dataset_row in row['datasets'].items():
            metrics = dataset_row['metrics']
            lines.append(
                f"| {dataset} | {metrics['ndcg_at_10']:.6f} | "
                f"{metrics['map_at_100']:.6f} | "
                f"{metrics['recall_at_100']:.6f} | "
                f"{metrics['mrr_at_20']:.6f} | "
                f"{metrics['candidate_upper_bound']:.6f} |"
            )
        metrics = row['macro']
        lines.append(
            f"| **macro** | **{metrics['ndcg_at_10']:.6f}** | "
            f"**{metrics['map_at_100']:.6f}** | "
            f"**{metrics['recall_at_100']:.6f}** | "
            f"**{metrics['mrr_at_20']:.6f}** | "
            f"**{metrics['candidate_upper_bound']:.6f}** |"
        )
    lodo = payload['leave_one_dataset_out']
    lines.extend([
        '',
        '## Leave-One-Dataset-Out Gate',
        '',
        f"Pass: `{str(lodo['passed']).lower()}`",
        '',
        '| Held out | Train-selected configuration | Pass | R@100 delta |',
        '| --- | --- | ---: | ---: |',
    ])
    for dataset, fold in lodo['folds'].items():
        delta = fold.get('deltas_from_better_parent', {}).get(
            'recall_at_100',
            float('nan'),
        )
        lines.append(
            f"| {dataset} | {fold.get('selected_configuration', '-')} | "
            f"{str(fold['passed']).lower()} | {delta:.6f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_strings(args.datasets)
    budget_ratios = parse_floats(args.budget_ratios)
    query_ks = parse_ints(args.query_ks)
    scale_multipliers = parse_floats(args.scale_multipliers)
    if args.candidate_k < 1000:
        raise ValueError('--candidate-k must be at least 1000')

    surfaces = {
        dataset: load_surface(
            dataset=dataset,
            lexical_root=args.lexical_root,
            semantic_root=args.semantic_root,
            results_root=args.m1914_results_root,
            rankings_root=args.bm25_rankings_root,
            candidate_k=args.candidate_k,
            semantic_results_route=args.semantic_results_route,
            require_semantic_manifest=args.require_semantic_manifest,
            expected_model_id=args.expected_model_id,
            expected_model_revision=args.expected_model_revision,
            reference_id_root=args.reference_id_root,
        )
        for dataset in datasets
    }
    print('[m1930b] native BM25 replay passed', flush=True)
    results: dict[str, dict[str, Any]] = {}
    scale_by_budget_query: dict[tuple[float, int], float] = {}
    pruned_cache: dict[tuple[str, float], sparse.csr_matrix] = {}

    for budget_ratio in budget_ratios:
        for dataset, surface in surfaces.items():
            target = min(
                surface.semantic_documents.nnz,
                max(1, round(surface.lexical_documents.nnz * budget_ratio)),
            )
            pruned_cache[(dataset, budget_ratio)] = balanced_prune_rows(
                surface.semantic_documents,
                target,
            )
        for query_k in query_ks:
            semantic_scores: dict[str, sparse.csr_matrix] = {}
            lexical_maxima: list[float] = []
            semantic_maxima: list[float] = []
            for dataset, surface in surfaces.items():
                pruned_queries = topk_rows(surface.semantic_queries, query_k)
                scores = (
                    pruned_queries
                    @ pruned_cache[(dataset, budget_ratio)].T
                ).tocsr()
                semantic_scores[dataset] = scores
                lexical_maxima.extend(matrix_row_maxima(surface.bm25_scores))
                semantic_maxima.extend(matrix_row_maxima(scores))
            if not semantic_maxima:
                raise ValueError('semantic configuration produced no scores')
            base_scale = (
                statistics.median(lexical_maxima)
                / statistics.median(semantic_maxima)
            )
            scale_by_budget_query[(budget_ratio, query_k)] = base_scale
            for multiplier in scale_multipliers:
                configuration = Configuration(
                    budget_ratio=budget_ratio,
                    query_k=query_k,
                    scale_multiplier=multiplier,
                )
                scale = base_scale * multiplier
                dataset_results: dict[str, Any] = {}
                for dataset, surface in surfaces.items():
                    combined = (
                        surface.bm25_scores
                        + semantic_scores[dataset] * scale
                    ).tocsr()
                    metrics, _rankings = evaluate_scores(
                        combined,
                        query_ids=surface.query_ids,
                        document_ids=surface.document_ids,
                        qrels=surface.qrels,
                        candidate_k=args.candidate_k,
                    )
                    semantic_stats = posting_stats(
                        pruned_cache[(dataset, budget_ratio)]
                    )
                    dataset_results[dataset] = {
                        'lexical_postings': int(
                            surface.lexical_documents.nnz
                        ),
                        'metrics': metrics,
                        'semantic_stats': semantic_stats,
                        'total_to_lexical_posting_ratio': (
                            surface.lexical_documents.nnz
                            + semantic_stats['postings']
                        ) / surface.lexical_documents.nnz,
                    }
                results[configuration.key] = {
                    'configuration': configuration.__dict__,
                    'datasets': dataset_results,
                    'macro': macro_metrics(
                        row['metrics'] for row in dataset_results.values()
                    ),
                    'qrels_free_base_scale': base_scale,
                    'semantic_scale': scale,
                }
                print(f'[m1930b] configuration={configuration.key}', flush=True)

    selected, selection_audit = select_configuration(
        results,
        surfaces=surfaces,
        datasets=datasets,
    )
    lodo = leave_one_dataset_out_audit(
        results,
        surfaces=surfaces,
        datasets=datasets,
    )
    decision = (
        'authorize_m1930c_residual_training'
        if selected is not None and lodo['passed']
        else 'stop_before_residual_training'
    )
    payload: dict[str, Any] = {
        'baseline_validation': {
            dataset: surface.baseline_validation
            for dataset, surface in surfaces.items()
        },
        'baselines': {
            dataset: {
                'bm25': surface.bm25_metrics,
                args.semantic_route_label: surface.m1914_metrics,
            }
            for dataset, surface in surfaces.items()
        },
        'contract': {
            'budget_ratios': budget_ratios,
            'candidate_k': args.candidate_k,
            'datasets': datasets,
            'query_ks': query_ks,
            'scale_calibration': 'global_unlabeled_median_top1_ratio',
            'scale_multipliers': scale_multipliers,
            'semantic_pruning': 'balanced_per_document_top_impact',
            'semantic_results_route': args.semantic_results_route,
            'semantic_route_label': args.semantic_route_label,
            'reference_id_root': (
                str(args.reference_id_root.resolve())
                if args.reference_id_root
                else None
            ),
        },
        'decision': decision,
        'leave_one_dataset_out': lodo,
        'results': results,
        'report_title': args.report_title,
        'schema': args.output_schema,
        'semantic_identity': {
            dataset: surface.semantic_identity
            for dataset, surface in surfaces.items()
        },
        'selected_configuration': selected,
        'selection_audit': selection_audit,
    }
    if selected is None or not lodo['passed']:
        payload['interpretation'] = (
            'Semantic complementarity exists, but deterministic one-dot '
            'closure cannot meet both the declared quality gate and the '
            'leave-one-dataset-out row-safety gate. Residual training is not '
            'authorized on this representation.'
        )
    else:
        payload['interpretation'] = (
            'A single global additive sparse configuration passed the '
            'predeclared quality and row-safety gate. This authorizes a '
            'native one-index canary before residual-head training.'
        )
    if selected and lodo['passed'] and args.emit_selected_root:
        selected_payload = results[selected]['configuration']
        emit_datasets = tuple(
            dataset
            for dataset in parse_strings(args.emit_datasets)
            if dataset in surfaces
        )
        payload['emitted_surface'] = emit_configuration(
            root=args.emit_selected_root,
            configuration=Configuration(**selected_payload),
            scale_by_budget_query=scale_by_budget_query,
            surfaces=surfaces,
            datasets=emit_datasets,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown_report(payload), encoding='utf-8')
    print(
        f'[m1930b] decision={decision} selected={selected}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
