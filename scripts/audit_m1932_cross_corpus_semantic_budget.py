#!/usr/bin/env python3
"""Audit cross-corpus semantic posting allocation at a fixed budget."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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

from audit_m1930b_one_index_additive_closure import (  # noqa: E402
    DatasetSurface,
    QUALITY_KEYS,
    evaluate_scores,
    load_surface,
    macro_metrics,
    parse_strings,
    posting_stats,
    top_indices,
)
from audit_m1931_query_local_source_calibration import (  # noqa: E402
    constrain_scales,
    query_scales,
)


DEFAULT_DATASETS = ('fiqa', 'arguana', 'nfcorpus', 'scifact')


@dataclass(frozen=True)
class AllocationSpec:
    key: str
    query_mode: str | None
    query_gamma: float
    idf_gamma: float


DEFAULT_SPECS = (
    AllocationSpec('impact', None, 0.0, 0.0),
    AllocationSpec('idf_g0.5', None, 0.0, 0.5),
    AllocationSpec('idf_g1', None, 0.0, 1.0),
    AllocationSpec('qmean', 'mean', 1.0, 0.0),
    AllocationSpec('qrms', 'rms', 1.0, 0.0),
    AllocationSpec('qdf', 'df', 1.0, 0.0),
    AllocationSpec('qrms_idf_g0.5', 'rms', 1.0, 0.5),
    AllocationSpec('qrms_idf_g1', 'rms', 1.0, 1.0),
    AllocationSpec('qdf_idf_g0.5', 'df', 1.0, 0.5),
    AllocationSpec('qrms_p0.5_idf_g0.5', 'rms', 0.5, 0.5),
    AllocationSpec('qrms_p0.5_idf_g1', 'rms', 0.5, 1.0),
    AllocationSpec('qrms_p0.5_idf_g2', 'rms', 0.5, 2.0),
    AllocationSpec('qrms_p0.25_idf_g1', 'rms', 0.25, 1.0),
    AllocationSpec('qrms_p0.25_idf_g1.25', 'rms', 0.25, 1.25),
    AllocationSpec('qrms_p0.25_idf_g1.5', 'rms', 0.25, 1.5),
    AllocationSpec('qrms_p0.25_idf_g2', 'rms', 0.25, 2.0),
    AllocationSpec('qrms_p0.2_idf_g1', 'rms', 0.2, 1.0),
    AllocationSpec('qrms_p0.2_idf_g1.25', 'rms', 0.2, 1.25),
    AllocationSpec('qrms_p0.125_idf_g1', 'rms', 0.125, 1.0),
    AllocationSpec('qdf_p0.5_idf_g1', 'df', 0.5, 1.0),
    AllocationSpec('qdf_p0.25_idf_g1', 'df', 0.25, 1.0),
)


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
    parser.add_argument(
        '--bm25-rankings-root',
        type=Path,
        default=Path('runs/m1520_native_bm25_rankings_v1'),
    )
    parser.add_argument(
        '--m1931-json',
        type=Path,
        default=Path('runs/m1931_query_local_calibration_v2/matrix.json'),
    )
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument(
        '--specs',
        default=','.join(spec.key for spec in DEFAULT_SPECS),
    )
    parser.add_argument('--utility-floor-ratio', type=float, default=0.05)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--emit-selected-root', type=Path)
    parser.add_argument('--emit-datasets', default='nfcorpus,scifact')
    return parser.parse_args()


def selected_specs(value: str) -> tuple[AllocationSpec, ...]:
    keys = parse_strings(value)
    by_key = {spec.key: spec for spec in DEFAULT_SPECS}
    unknown = sorted(set(keys) - set(by_key))
    if unknown:
        raise ValueError(f'unknown allocation specs: {unknown}')
    return tuple(by_key[key] for key in keys)


def query_utility(
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
    mode: str,
) -> np.ndarray:
    if not datasets:
        raise ValueError('query utility requires at least one dataset')
    dimensions = {
        surfaces[dataset].semantic_queries.shape[1] for dataset in datasets
    }
    if len(dimensions) != 1:
        raise ValueError('semantic query dimensions do not match')
    dimension = dimensions.pop()
    total_queries = sum(
        surfaces[dataset].semantic_queries.shape[0] for dataset in datasets
    )
    if total_queries <= 0:
        raise ValueError('query utility requires at least one query')
    aggregate = np.zeros(dimension, dtype=np.float64)
    for dataset in datasets:
        queries = surfaces[dataset].semantic_queries.tocsr()
        if mode == 'mean':
            aggregate += np.asarray(queries.sum(axis=0)).ravel()
        elif mode == 'rms':
            aggregate += np.asarray(
                queries.power(2).sum(axis=0)
            ).ravel()
        elif mode == 'df':
            aggregate += np.bincount(
                queries.indices,
                minlength=dimension,
            )
        else:
            raise ValueError(f'unsupported query utility mode: {mode}')
    aggregate /= total_queries
    if mode == 'rms':
        aggregate = np.sqrt(aggregate)
    return aggregate


def semantic_idf(documents: sparse.csr_matrix) -> np.ndarray:
    source = documents.tocsc()
    frequencies = np.diff(source.indptr).astype(np.float64, copy=False)
    return np.log((source.shape[0] + 1.0) / (frequencies + 1.0)) + 1.0


def smooth_utility(values: np.ndarray, floor_ratio: float) -> np.ndarray:
    if floor_ratio <= 0.0 or not math.isfinite(floor_ratio):
        raise ValueError('utility floor ratio must be finite and positive')
    values = np.asarray(values, dtype=np.float64)
    positive = values[np.isfinite(values) & (values > 0.0)]
    if not positive.size:
        raise ValueError('query utility has no positive values')
    median = float(np.median(positive))
    result = np.maximum(values, 0.0) + median * floor_ratio
    return result / median


def atom_priority_factor(
    spec: AllocationSpec,
    *,
    query_utilities: dict[str, np.ndarray],
    documents: sparse.csr_matrix,
    floor_ratio: float,
) -> np.ndarray:
    factor = np.ones(documents.shape[1], dtype=np.float64)
    if spec.query_mode is not None:
        factor *= np.power(
            smooth_utility(
                query_utilities[spec.query_mode],
                floor_ratio,
            ),
            spec.query_gamma,
        )
    if spec.idf_gamma > 0.0:
        factor *= np.power(semantic_idf(documents), spec.idf_gamma)
    if not np.all(np.isfinite(factor)) or np.any(factor <= 0.0):
        raise ValueError(f'{spec.key}: invalid atom priority factor')
    return factor


def balanced_prune_rows_by_priority(
    matrix: sparse.csr_matrix,
    target_postings: int,
    atom_factor: np.ndarray,
) -> sparse.csr_matrix:
    source = matrix.tocsr()
    factor = np.asarray(atom_factor, dtype=np.float64)
    if factor.shape != (source.shape[1],):
        raise ValueError('atom priority factor shape mismatch')
    if target_postings <= 0:
        raise ValueError('target postings must be positive')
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
        row_indices = source.indices[start:end]
        priority = row_data.astype(np.float64) * factor[row_indices]
        count = min(base_k, row_data.size)
        candidates = top_indices(priority, min(count + 1, row_data.size))
        selected = candidates[:count].tolist()
        selected_by_row.append(selected)
        base_count += len(selected)
        if candidates.size > count:
            offset = int(candidates[count])
            extras.append((float(priority[offset]), row_index, offset))

    remainder = target_postings - base_count
    extras.sort(key=lambda item: (-item[0], item[1], item[2]))
    if remainder > len(extras):
        raise ValueError('priority pruning could not meet posting budget')
    for _priority, row_index, offset in extras[:remainder]:
        selected_by_row[row_index].append(offset)

    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for row_index, selected in enumerate(selected_by_row):
        start = source.indptr[row_index]
        end = source.indptr[row_index + 1]
        row_indices = source.indices[start:end]
        row_data = source.data[start:end]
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
        raise AssertionError('priority pruning did not meet exact budget')
    return result


def retrieval_cost_stats(
    queries: sparse.csr_matrix,
    documents: sparse.csr_matrix,
    scores: sparse.csr_matrix,
) -> dict[str, float]:
    frequencies = np.diff(documents.tocsc().indptr).astype(
        np.float64,
        copy=False,
    )
    query_support = queries.copy().tocsr()
    query_support.data = np.ones(query_support.nnz, dtype=np.float32)
    posting_touches = np.asarray(query_support @ frequencies).ravel()
    matched_documents = np.diff(scores.tocsr().indptr).astype(np.float64)
    return {
        'matched_documents_mean': float(np.mean(matched_documents)),
        'matched_documents_p95': float(
            np.percentile(matched_documents, 95)
        ),
        'posting_touches_mean': float(np.mean(posting_touches)),
        'posting_touches_p95': float(np.percentile(posting_touches, 95)),
    }


def cost_summary(rows: Iterable[dict[str, Any]]) -> dict[str, float | int]:
    values = list(rows)
    stats = [row['semantic_stats'] for row in values]
    retrieval = [row['retrieval_cost'] for row in values]
    return {
        'head_1pct_posting_share_macro': statistics.fmean(
            float(row['head_1pct_posting_share']) for row in stats
        ),
        'head_1pct_posting_share_worst': max(
            float(row['head_1pct_posting_share']) for row in stats
        ),
        'max_df_ratio_macro': statistics.fmean(
            float(row['max_df_ratio']) for row in stats
        ),
        'max_df_ratio_worst': max(
            float(row['max_df_ratio']) for row in stats
        ),
        'matched_documents_mean_macro': statistics.fmean(
            float(row['matched_documents_mean']) for row in retrieval
        ),
        'matched_documents_p95_worst': max(
            float(row['matched_documents_p95']) for row in retrieval
        ),
        'posting_touches_mean_macro': statistics.fmean(
            float(row['posting_touches_mean']) for row in retrieval
        ),
        'posting_touches_p95_worst': max(
            float(row['posting_touches_p95']) for row in retrieval
        ),
        'semantic_postings': sum(int(row['postings']) for row in stats),
    }


def utility_diagnostics(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    positive = values[values > 0.0]
    ordered = np.sort(np.maximum(values, 0.0))[::-1]
    head = max(1, math.ceil(values.size * 0.01))
    return {
        'active_atoms': int(positive.size),
        'head_1pct_mass_share': float(
            ordered[:head].sum() / max(ordered.sum(), 1e-12)
        ),
        'max': float(values.max(initial=0.0)),
        'median_positive': float(np.median(positive)) if positive.size else 0.0,
    }


def evaluate_specs(
    *,
    specs: Sequence[AllocationSpec],
    utility_datasets: Sequence[str],
    evaluation_datasets: Sequence[str],
    surfaces: dict[str, DatasetSurface],
    m1931: dict[str, Any],
    floor_ratio: float,
    candidate_k: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    utility_modes = sorted(
        {spec.query_mode for spec in specs if spec.query_mode is not None}
    )
    utilities = {
        mode: query_utility(surfaces, utility_datasets, mode)
        for mode in utility_modes
    }
    utility_audit = {
        mode: utility_diagnostics(values)
        for mode, values in utilities.items()
    }
    selected_key = m1931['selected_configuration']
    selected = m1931['results'][selected_key]
    global_scale = float(m1931['contract']['global_scale'])
    clip_min = float(m1931['contract']['clip_min'])
    clip_max = float(m1931['contract']['clip_max'])

    results: dict[str, dict[str, Any]] = {}
    for spec in specs:
        dataset_rows: dict[str, Any] = {}
        for dataset in evaluation_datasets:
            surface = surfaces[dataset]
            target = min(
                surface.semantic_documents.nnz,
                surface.lexical_documents.nnz,
            )
            factor = atom_priority_factor(
                spec,
                query_utilities=utilities,
                documents=surface.semantic_documents,
                floor_ratio=floor_ratio,
            )
            documents = balanced_prune_rows_by_priority(
                surface.semantic_documents,
                target,
                factor,
            )
            semantic_scores = (
                surface.semantic_queries @ documents.T
            ).tocsr()
            scales = query_scales(
                surface,
                documents,
                semantic_scores,
                mode=selected['mode'],
                global_scale=global_scale,
            )
            scales = constrain_scales(
                scales,
                multiplier=float(selected['multiplier']),
                global_scale=global_scale,
                clip_min=clip_min,
                clip_max=clip_max,
            )
            combined = (
                surface.bm25_scores
                + sparse.diags(scales.astype(np.float32)) @ semantic_scores
            ).tocsr()
            metrics, _rankings = evaluate_scores(
                combined,
                query_ids=surface.query_ids,
                document_ids=surface.document_ids,
                qrels=surface.qrels,
                candidate_k=candidate_k,
            )
            stats = posting_stats(documents)
            dataset_rows[dataset] = {
                'metrics': metrics,
                'posting_budget_matches': bool(stats['postings'] == target),
                'retrieval_cost': retrieval_cost_stats(
                    surface.semantic_queries,
                    documents,
                    semantic_scores,
                ),
                'scale_max': float(scales.max()),
                'scale_median': float(np.median(scales)),
                'scale_min': float(scales.min()),
                'semantic_stats': stats,
            }
        results[spec.key] = {
            'cost': cost_summary(dataset_rows.values()),
            'datasets': dataset_rows,
            'macro': macro_metrics(
                row['metrics'] for row in dataset_rows.values()
            ),
            'spec': {
                'idf_gamma': spec.idf_gamma,
                'query_mode': spec.query_mode,
                'query_gamma': spec.query_gamma,
            },
        }
        print(
            f'[m1932] utility={",".join(utility_datasets)} '
            f'configuration={spec.key}',
            flush=True,
        )
    return results, utility_audit


def result_audit(
    result: dict[str, Any],
    baseline: dict[str, Any],
    datasets: Sequence[str],
) -> dict[str, Any]:
    macro = macro_metrics(
        result['datasets'][dataset]['metrics'] for dataset in datasets
    )
    base_macro = macro_metrics(
        baseline['datasets'][dataset]['metrics'] for dataset in datasets
    )
    cost = cost_summary(result['datasets'][dataset] for dataset in datasets)
    base_cost = cost_summary(
        baseline['datasets'][dataset] for dataset in datasets
    )
    row_deltas: dict[str, dict[str, float]] = {}
    row_safe = True
    budget_safe = True
    for dataset in datasets:
        metrics = result['datasets'][dataset]['metrics']
        parent = baseline['datasets'][dataset]['metrics']
        deltas = {key: metrics[key] - parent[key] for key in QUALITY_KEYS}
        row_deltas[dataset] = deltas
        row_safe = bool(
            row_safe
            and deltas['recall_at_100'] >= -0.01
            and metrics['ndcg_at_10'] >= 0.985 * parent['ndcg_at_10']
            and metrics['mrr_at_20'] >= 0.985 * parent['mrr_at_20']
        )
        budget_safe = bool(
            budget_safe
            and result['datasets'][dataset]['posting_budget_matches']
        )
    cost_safe = bool(
        cost['max_df_ratio_macro']
        <= base_cost['max_df_ratio_macro'] + 1e-12
        and cost['head_1pct_posting_share_macro']
        <= base_cost['head_1pct_posting_share_macro'] + 1e-12
        and cost['matched_documents_mean_macro']
        <= base_cost['matched_documents_mean_macro'] + 1e-12
        and cost['posting_touches_mean_macro']
        <= base_cost['posting_touches_mean_macro'] + 1e-12
    )
    head_safe = all(
        macro[key] >= 0.995 * base_macro[key]
        for key in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
    )
    return {
        'baseline_cost': base_cost,
        'baseline_macro': base_macro,
        'budget_safe': budget_safe,
        'cost': cost,
        'cost_safe': cost_safe,
        'head_safe': head_safe,
        'macro': macro,
        'macro_deltas': {
            key: macro[key] - base_macro[key] for key in QUALITY_KEYS
        },
        'passed': bool(row_safe and budget_safe and cost_safe and head_safe),
        'row_deltas': row_deltas,
        'row_safe': row_safe,
    }


def select_policy(
    results: dict[str, dict[str, Any]],
    datasets: Sequence[str],
) -> tuple[str, dict[str, Any]]:
    baseline = results['impact']
    audits: dict[str, Any] = {}
    candidates: list[tuple[tuple[float, ...], str]] = []
    for key, result in results.items():
        audit = result_audit(result, baseline, datasets)
        audits[key] = audit
        if not audit['passed']:
            continue
        deltas = audit['macro_deltas']
        rank = (
            deltas['recall_at_100']
            + deltas['candidate_upper_bound'],
            deltas['recall_at_100'],
            deltas['candidate_upper_bound'],
            deltas['ndcg_at_10'],
            deltas['map_at_100'],
            deltas['mrr_at_20'],
            -float(audit['cost']['max_df_ratio_macro']),
            -float(audit['cost']['head_1pct_posting_share_macro']),
        )
        candidates.append((rank, key))
    if not candidates:
        raise AssertionError('impact baseline must always pass selection')
    candidates.sort(reverse=True)
    return candidates[0][1], audits


def validate_baseline_reproduction(
    results: dict[str, dict[str, Any]],
    m1931: dict[str, Any],
    datasets: Sequence[str],
) -> dict[str, Any]:
    expected = m1931['results'][m1931['selected_configuration']]['datasets']
    deltas: dict[str, dict[str, float]] = {}
    for dataset in datasets:
        actual = results['impact']['datasets'][dataset]['metrics']
        deltas[dataset] = {
            key: actual[key] - expected[dataset]['metrics'][key]
            for key in QUALITY_KEYS
        }
    maximum = max(
        abs(value)
        for row in deltas.values()
        for value in row.values()
    )
    return {
        'deltas': deltas,
        'max_absolute_metric_delta': maximum,
        'passed': bool(maximum <= 1e-5),
    }


def leave_one_dataset_out(
    *,
    specs: Sequence[AllocationSpec],
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
    m1931: dict[str, Any],
    floor_ratio: float,
    candidate_k: int,
) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    heldout_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    for heldout in datasets:
        train = tuple(dataset for dataset in datasets if dataset != heldout)
        results, utility_audit = evaluate_specs(
            specs=specs,
            utility_datasets=train,
            evaluation_datasets=datasets,
            surfaces=surfaces,
            m1931=m1931,
            floor_ratio=floor_ratio,
            candidate_k=candidate_k,
        )
        selected, selection_audit = select_policy(results, train)
        row = results[selected]['datasets'][heldout]
        baseline = results['impact']['datasets'][heldout]
        metrics = row['metrics']
        parent = baseline['metrics']
        deltas = {key: metrics[key] - parent[key] for key in QUALITY_KEYS}
        stats = row['semantic_stats']
        parent_stats = baseline['semantic_stats']
        passed = bool(
            deltas['recall_at_100'] >= -0.01
            and metrics['ndcg_at_10'] >= 0.985 * parent['ndcg_at_10']
            and metrics['mrr_at_20'] >= 0.985 * parent['mrr_at_20']
            and stats['max_df_ratio'] <= parent_stats['max_df_ratio'] + 1e-12
            and stats['head_1pct_posting_share']
            <= parent_stats['head_1pct_posting_share'] + 1e-12
            and row['retrieval_cost']['matched_documents_mean']
            <= baseline['retrieval_cost']['matched_documents_mean'] + 1e-12
            and row['retrieval_cost']['posting_touches_mean']
            <= baseline['retrieval_cost']['posting_touches_mean'] + 1e-12
            and row['posting_budget_matches']
        )
        folds[heldout] = {
            'deltas_from_m1931': deltas,
            'heldout_cost': stats,
            'heldout_metrics': metrics,
            'm1931_cost': parent_stats,
            'm1931_metrics': parent,
            'passed': passed,
            'selected_configuration': selected,
            'selection_audit': selection_audit,
            'train_datasets': train,
            'utility_audit': utility_audit,
        }
        heldout_rows.append(row)
        baseline_rows.append(baseline)

    heldout_macro = macro_metrics(row['metrics'] for row in heldout_rows)
    baseline_macro = macro_metrics(row['metrics'] for row in baseline_rows)
    heldout_cost = cost_summary(heldout_rows)
    baseline_cost = cost_summary(baseline_rows)
    deltas = {
        key: heldout_macro[key] - baseline_macro[key] for key in QUALITY_KEYS
    }
    quality_gain = bool(
        deltas['recall_at_100'] >= 0.002
        or deltas['candidate_upper_bound'] >= 0.002
    )
    head_safe = all(
        heldout_macro[key] >= 0.995 * baseline_macro[key]
        for key in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
    )
    cost_safe = bool(
        heldout_cost['max_df_ratio_macro']
        <= baseline_cost['max_df_ratio_macro'] + 1e-12
        and heldout_cost['head_1pct_posting_share_macro']
        <= baseline_cost['head_1pct_posting_share_macro'] + 1e-12
        and heldout_cost['matched_documents_mean_macro']
        <= baseline_cost['matched_documents_mean_macro'] + 1e-12
        and heldout_cost['posting_touches_mean_macro']
        <= baseline_cost['posting_touches_mean_macro'] + 1e-12
    )
    passed = bool(
        all(fold['passed'] for fold in folds.values())
        and quality_gain
        and head_safe
        and cost_safe
    )
    return {
        'baseline_cost': baseline_cost,
        'baseline_macro': baseline_macro,
        'cost_safe': cost_safe,
        'folds': folds,
        'head_safe': head_safe,
        'heldout_cost': heldout_cost,
        'heldout_macro': heldout_macro,
        'macro_deltas_from_m1931': deltas,
        'passed': passed,
        'quality_gain': quality_gain,
    }


def emit_selected(
    *,
    root: Path,
    spec: AllocationSpec,
    utility_datasets: Sequence[str],
    surfaces: dict[str, DatasetSurface],
    m1931: dict[str, Any],
    floor_ratio: float,
    datasets: Sequence[str],
    semantic_root: Path,
) -> dict[str, Any]:
    modes = sorted(
        {spec.query_mode} if spec.query_mode is not None else set()
    )
    utilities = {
        mode: query_utility(surfaces, utility_datasets, mode)
        for mode in modes
    }
    selected = m1931['results'][m1931['selected_configuration']]
    global_scale = float(m1931['contract']['global_scale'])
    clip_min = float(m1931['contract']['clip_min'])
    clip_max = float(m1931['contract']['clip_max'])
    manifests: dict[str, Any] = {}
    for dataset in datasets:
        surface = surfaces[dataset]
        target = min(
            surface.semantic_documents.nnz,
            surface.lexical_documents.nnz,
        )
        factor = atom_priority_factor(
            spec,
            query_utilities=utilities,
            documents=surface.semantic_documents,
            floor_ratio=floor_ratio,
        )
        semantic_documents = balanced_prune_rows_by_priority(
            surface.semantic_documents,
            target,
            factor,
        )
        semantic_scores = (
            surface.semantic_queries @ semantic_documents.T
        ).tocsr()
        scales = query_scales(
            surface,
            semantic_documents,
            semantic_scores,
            mode=selected['mode'],
            global_scale=global_scale,
        )
        scales = constrain_scales(
            scales,
            multiplier=float(selected['multiplier']),
            global_scale=global_scale,
            clip_min=clip_min,
            clip_max=clip_max,
        )
        documents = sparse.hstack(
            [surface.lexical_documents, semantic_documents],
            format='csr',
            dtype=np.float32,
        )
        queries = sparse.hstack(
            [
                surface.lexical_queries,
                sparse.diags(scales.astype(np.float32))
                @ surface.semantic_queries,
            ],
            format='csr',
            dtype=np.float32,
        )
        output = root / dataset
        output.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(output / f'{dataset}.documents.npz', documents)
        sparse.save_npz(output / f'{dataset}.queries.npz', queries)
        source = semantic_root / dataset
        for suffix in (
            'document_ids.txt',
            'query_ids.txt',
            'quality_qrels.json',
        ):
            path = source / f'{dataset}.{suffix}'
            shutil.copyfile(path, output / path.name)
        np.save(output / f'{dataset}.semantic_atom_factor.npy', factor)
        manifests[dataset] = {
            'document_postings': int(documents.nnz),
            'query_postings': int(queries.nnz),
            'semantic_stats': posting_stats(semantic_documents),
        }
    manifest = {
        'allocation_spec': spec.key,
        'datasets': manifests,
        'm1931_configuration': m1931['selected_configuration'],
        'schema': 'm1932_cross_corpus_semantic_budget_surface_v1',
        'utility_datasets': list(utility_datasets),
        'utility_floor_ratio': floor_ratio,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return manifest


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        '# II-42 M1932 Cross-Corpus Semantic Budget',
        '',
        '## Decision',
        '',
        f"`{payload['decision']}`",
        '',
        'M1932 changes only which M1914 document atoms survive at the exact '
        'M1931 semantic posting budget. Query calibration and posting scores '
        'remain frozen.',
        '',
        '## All-Corpus Diagnostic',
        '',
        f"Selected: `{payload['selected_configuration']}`",
        '',
        '| Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB@1000 | '
        'maxDF | head1% |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for key, row in payload['global_results'].items():
        metrics = row['macro']
        cost = row['cost']
        lines.append(
            f"| {key} | {metrics['ndcg_at_10']:.6f} | "
            f"{metrics['map_at_100']:.6f} | "
            f"{metrics['recall_at_100']:.6f} | "
            f"{metrics['mrr_at_20']:.6f} | "
            f"{metrics['candidate_upper_bound']:.6f} | "
            f"{cost['max_df_ratio_macro']:.6f} | "
            f"{cost['head_1pct_posting_share_macro']:.6f} |"
        )
    lodo = payload['leave_one_dataset_out']
    lines.extend([
        '',
        '## Leave-One-Dataset-Out',
        '',
        f"Pass: `{str(lodo['passed']).lower()}`",
        '',
        '| Held out | Train-selected policy | Pass | R delta | CUB delta |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for dataset, fold in lodo['folds'].items():
        deltas = fold['deltas_from_m1931']
        lines.append(
            f"| {dataset} | {fold['selected_configuration']} | "
            f"{str(fold['passed']).lower()} | "
            f"{deltas['recall_at_100']:.6f} | "
            f"{deltas['candidate_upper_bound']:.6f} |"
        )
    macro = lodo['heldout_macro']
    deltas = lodo['macro_deltas_from_m1931']
    lines.extend([
        '',
        'Heldout macro:',
        '',
        f"- NDCG@10 `{macro['ndcg_at_10']:.6f}` "
        f"(delta `{deltas['ndcg_at_10']:+.6f}`)",
        f"- MAP@100 `{macro['map_at_100']:.6f}` "
        f"(delta `{deltas['map_at_100']:+.6f}`)",
        f"- Recall@100 `{macro['recall_at_100']:.6f}` "
        f"(delta `{deltas['recall_at_100']:+.6f}`)",
        f"- MRR@20 `{macro['mrr_at_20']:.6f}` "
        f"(delta `{deltas['mrr_at_20']:+.6f}`)",
        f"- CUB@1000 `{macro['candidate_upper_bound']:.6f}` "
        f"(delta `{deltas['candidate_upper_bound']:+.6f}`)",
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
    specs = selected_specs(args.specs)
    if 'impact' not in {spec.key for spec in specs}:
        raise ValueError('specs must include impact baseline')
    if args.utility_floor_ratio <= 0.0:
        raise ValueError('utility floor ratio must be positive')

    m1931 = json.loads(args.m1931_json.read_text(encoding='utf-8'))
    if m1931['decision'] != 'authorize_native_query_calibration_canary':
        raise ValueError('M1931 parent is not authorized')
    surfaces = {
        dataset: load_surface(
            dataset=dataset,
            lexical_root=args.lexical_root,
            semantic_root=args.semantic_root,
            results_root=args.m1914_results_root,
            rankings_root=args.bm25_rankings_root,
            candidate_k=args.candidate_k,
        )
        for dataset in datasets
    }
    global_results, global_utility_audit = evaluate_specs(
        specs=specs,
        utility_datasets=datasets,
        evaluation_datasets=datasets,
        surfaces=surfaces,
        m1931=m1931,
        floor_ratio=args.utility_floor_ratio,
        candidate_k=args.candidate_k,
    )
    reproduction = validate_baseline_reproduction(
        global_results,
        m1931,
        datasets,
    )
    if not reproduction['passed']:
        raise ValueError(
            'M1931 impact baseline reproduction failed: '
            f"{reproduction['max_absolute_metric_delta']:.6g}"
        )
    selected, global_selection_audit = select_policy(
        global_results,
        datasets,
    )
    lodo = leave_one_dataset_out(
        specs=specs,
        surfaces=surfaces,
        datasets=datasets,
        m1931=m1931,
        floor_ratio=args.utility_floor_ratio,
        candidate_k=args.candidate_k,
    )
    authorized = bool(lodo['passed'] and selected != 'impact')
    decision = (
        'authorize_native_allocation_canary'
        if authorized
        else 'retain_m1931_stop_before_residual_training'
    )
    payload: dict[str, Any] = {
        'baseline_reproduction': reproduction,
        'contract': {
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'm1931_configuration': m1931['selected_configuration'],
            'posting_budget': 'semantic_equals_lexical_exact_count',
            'specs': [spec.key for spec in specs],
            'utility_floor_ratio': args.utility_floor_ratio,
        },
        'decision': decision,
        'global_results': global_results,
        'global_selection_audit': global_selection_audit,
        'global_utility_audit': global_utility_audit,
        'leave_one_dataset_out': lodo,
        'schema': 'm1932_cross_corpus_semantic_budget_v1',
        'selected_configuration': selected,
    }
    if authorized:
        payload['interpretation'] = (
            'Cross-corpus qrels-free atom utility improves heldout retrieval '
            'at the exact M1931 posting budget without worsening corpus-wide '
            'DF shape. Native replay is authorized before any neural training.'
        )
    else:
        payload['interpretation'] = (
            'Query-utility and DF-aware allocation do not improve heldout '
            'retrieval safely at the fixed M1914 support and budget. Neural '
            'residual training on this teacher is not authorized.'
        )
    if authorized and args.emit_selected_root:
        emit_datasets = tuple(
            dataset
            for dataset in parse_strings(args.emit_datasets)
            if dataset in surfaces
        )
        spec = next(item for item in specs if item.key == selected)
        payload['emitted_surface'] = emit_selected(
            root=args.emit_selected_root,
            spec=spec,
            utility_datasets=datasets,
            surfaces=surfaces,
            m1931=m1931,
            floor_ratio=args.utility_floor_ratio,
            datasets=emit_datasets,
            semantic_root=args.semantic_root,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown_report(payload), encoding='utf-8')
    print(
        f'[m1932] decision={decision} selected={selected}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
