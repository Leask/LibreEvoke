#!/usr/bin/env python3
"""Audit qrels-free query-local calibration for one unified posting dot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import statistics
import sys
from typing import Any, Sequence

import numpy as np
from scipy import sparse


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1930b_one_index_additive_closure import (  # noqa: E402
    DatasetSurface,
    QUALITY_KEYS,
    balanced_prune_rows,
    better_single_parent,
    evaluate_scores,
    load_surface,
    macro_metrics,
    matrix_row_maxima,
    parse_floats,
    parse_strings,
    posting_stats,
)


DEFAULT_DATASETS = ('fiqa', 'arguana', 'nfcorpus', 'scifact')
DEPLOYABLE_MODES = frozenset({'global', 'mean', 'rms', 'upper'})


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
        '--semantic-results-root',
        dest='semantic_results_root',
        type=Path,
        default=Path('runs/m1917_tri_parent_common_native_v1/results'),
    )
    parser.add_argument('--semantic-results-route', default='m1914')
    parser.add_argument('--semantic-route-label', default='m1914')
    parser.add_argument(
        '--report-title',
        default='II-42 M1931 Query-Local Source Calibration',
    )
    parser.add_argument(
        '--output-schema',
        default='m1931_query_local_source_calibration_v1',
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
    parser.add_argument('--budget-ratio', type=float, default=1.0)
    parser.add_argument(
        '--modes',
        default='global,mean,rms,upper,top1',
    )
    parser.add_argument('--multipliers', default='0.25,0.5,1,2,4')
    parser.add_argument('--clip-min', type=float, default=0.25)
    parser.add_argument('--clip-max', type=float, default=4.0)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--emit-selected-root', type=Path)
    parser.add_argument('--emit-datasets', default='nfcorpus,scifact')
    return parser.parse_args()


def column_statistic(
    documents: sparse.csr_matrix,
    mode: str,
) -> np.ndarray:
    if mode == 'upper':
        return np.asarray(documents.max(axis=0).toarray()).ravel()
    if mode == 'mean':
        return np.asarray(documents.sum(axis=0)).ravel() / documents.shape[0]
    if mode == 'rms':
        squared = np.asarray(documents.power(2).sum(axis=0)).ravel()
        return np.sqrt(squared / documents.shape[0])
    raise ValueError(f'unsupported column statistic: {mode}')


def query_proxy(
    queries: sparse.csr_matrix,
    documents: sparse.csr_matrix,
    mode: str,
) -> np.ndarray:
    statistic = column_statistic(documents, mode)
    return np.asarray(queries @ statistic).ravel()


def score_top1(matrix: sparse.csr_matrix) -> np.ndarray:
    maxima = np.zeros(matrix.shape[0], dtype=np.float64)
    for row_index in range(matrix.shape[0]):
        start = matrix.indptr[row_index]
        end = matrix.indptr[row_index + 1]
        if end > start:
            maxima[row_index] = float(matrix.data[start:end].max())
    return maxima


def safe_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    fallback: float,
) -> np.ndarray:
    result = np.full(numerator.shape, fallback, dtype=np.float64)
    valid = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (numerator > 0.0)
        & (denominator > 0.0)
    )
    np.divide(numerator, denominator, out=result, where=valid)
    return result


def query_scales(
    surface: DatasetSurface,
    semantic_documents: sparse.csr_matrix,
    semantic_scores: sparse.csr_matrix,
    *,
    mode: str,
    global_scale: float,
) -> np.ndarray:
    if mode == 'global':
        raw = np.full(len(surface.query_ids), global_scale)
    elif mode == 'top1':
        raw = safe_ratio(
            score_top1(surface.bm25_scores),
            score_top1(semantic_scores),
            fallback=global_scale,
        )
    elif mode in {'mean', 'rms', 'upper'}:
        raw = safe_ratio(
            query_proxy(
                surface.lexical_queries,
                surface.lexical_documents,
                mode,
            ),
            query_proxy(
                surface.semantic_queries,
                semantic_documents,
                mode,
            ),
            fallback=global_scale,
        )
    else:
        raise ValueError(f'unsupported calibration mode: {mode}')
    return raw


def constrain_scales(
    raw: np.ndarray,
    *,
    multiplier: float,
    global_scale: float,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    return np.clip(
        raw * multiplier,
        global_scale * clip_min,
        global_scale * clip_max,
    )


def result_passes(
    result: dict[str, Any],
    *,
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
) -> tuple[bool, dict[str, Any]]:
    metrics = macro_metrics(
        result['datasets'][dataset]['metrics'] for dataset in datasets
    )
    parent = macro_metrics(
        better_single_parent(surfaces[dataset]) for dataset in datasets
    )
    row_deltas: dict[str, dict[str, float]] = {}
    row_safe = True
    for dataset in datasets:
        row = result['datasets'][dataset]['metrics']
        row_parent = better_single_parent(surfaces[dataset])
        deltas = {key: row[key] - row_parent[key] for key in QUALITY_KEYS}
        row_deltas[dataset] = deltas
        row_safe = bool(
            row_safe
            and deltas['recall_at_100'] >= -0.02
            and row['ndcg_at_10'] >= 0.97 * row_parent['ndcg_at_10']
            and row['mrr_at_20'] >= 0.97 * row_parent['mrr_at_20']
        )
    passed = bool(
        row_safe
        and metrics['ndcg_at_10'] >= 0.99 * parent['ndcg_at_10']
        and metrics['mrr_at_20'] >= 0.99 * parent['mrr_at_20']
        and metrics['recall_at_100'] >= 0.98 * parent['recall_at_100']
        and metrics['candidate_upper_bound']
        >= 0.98 * parent['candidate_upper_bound']
    )
    return passed, {
        'metrics': metrics,
        'parent': parent,
        'row_deltas': row_deltas,
    }


def select_result(
    results: dict[str, dict[str, Any]],
    *,
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
) -> tuple[str | None, dict[str, Any]]:
    candidates: list[tuple[tuple[float, ...], str]] = []
    audits: dict[str, Any] = {}
    for key, result in results.items():
        if result['mode'] not in DEPLOYABLE_MODES:
            continue
        passed, audit = result_passes(
            result,
            surfaces=surfaces,
            datasets=datasets,
        )
        audits[key] = {'passed': passed, **audit}
        if not passed:
            continue
        metrics = audit['metrics']
        parent = audit['parent']
        improved_head_metrics = sum(
            metrics[name] > parent[name]
            for name in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
        )
        rank = (
            float(improved_head_metrics),
            metrics['ndcg_at_10'] - parent['ndcg_at_10'],
            metrics['map_at_100'] - parent['map_at_100'],
            metrics['mrr_at_20'] - parent['mrr_at_20'],
            metrics['recall_at_100'] - parent['recall_at_100'],
            metrics['candidate_upper_bound']
            - parent['candidate_upper_bound'],
            -result['multiplier'],
        )
        candidates.append((rank, key))
    if not candidates:
        return None, audits
    candidates.sort(reverse=True)
    return candidates[0][1], audits


def lodo_audit(
    results: dict[str, dict[str, Any]],
    *,
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    heldout_rows: list[dict[str, float]] = []
    for heldout in datasets:
        train = tuple(dataset for dataset in datasets if dataset != heldout)
        selected, _audits = select_result(
            results,
            surfaces=surfaces,
            datasets=train,
        )
        if selected is None:
            folds[heldout] = {
                'passed': False,
                'reason': 'no_train_selected_configuration',
            }
            continue
        metrics = results[selected]['datasets'][heldout]['metrics']
        parent = better_single_parent(surfaces[heldout])
        deltas = {key: metrics[key] - parent[key] for key in QUALITY_KEYS}
        passed = bool(
            deltas['recall_at_100'] >= -0.02
            and metrics['ndcg_at_10'] >= 0.97 * parent['ndcg_at_10']
            and metrics['mrr_at_20'] >= 0.97 * parent['mrr_at_20']
        )
        folds[heldout] = {
            'deltas_from_better_parent': deltas,
            'heldout_metrics': metrics,
            'passed': passed,
            'selected_configuration': selected,
            'train_datasets': train,
        }
        heldout_rows.append(metrics)
    complete = len(heldout_rows) == len(datasets)
    heldout_macro = macro_metrics(heldout_rows) if complete else None
    parent_macro = macro_metrics(
        better_single_parent(surfaces[dataset]) for dataset in datasets
    )
    passed = bool(
        complete
        and all(fold['passed'] for fold in folds.values())
        and heldout_macro is not None
        and heldout_macro['ndcg_at_10']
        >= 0.99 * parent_macro['ndcg_at_10']
        and heldout_macro['mrr_at_20']
        >= 0.99 * parent_macro['mrr_at_20']
        and heldout_macro['recall_at_100']
        >= 0.98 * parent_macro['recall_at_100']
    )
    return {
        'better_parent_macro': parent_macro,
        'folds': folds,
        'heldout_macro': heldout_macro,
        'passed': passed,
    }


def emit_selected(
    *,
    root: Path,
    selected: dict[str, Any],
    surfaces: dict[str, DatasetSurface],
    semantic_documents: dict[str, sparse.csr_matrix],
    semantic_scores: dict[str, sparse.csr_matrix],
    global_scale: float,
    clip_min: float,
    clip_max: float,
    datasets: Sequence[str],
    semantic_root: Path,
) -> dict[str, Any]:
    manifests: dict[str, Any] = {}
    for dataset in datasets:
        surface = surfaces[dataset]
        scales = query_scales(
            surface,
            semantic_documents[dataset],
            semantic_scores[dataset],
            mode=selected['mode'],
            global_scale=global_scale,
        )
        scales = constrain_scales(
            scales,
            multiplier=selected['multiplier'],
            global_scale=global_scale,
            clip_min=clip_min,
            clip_max=clip_max,
        )
        scaled_queries = sparse.diags(scales.astype(np.float32)) @ (
            surface.semantic_queries
        )
        documents = sparse.hstack(
            [surface.lexical_documents, semantic_documents[dataset]],
            format='csr',
            dtype=np.float32,
        )
        queries = sparse.hstack(
            [surface.lexical_queries, scaled_queries],
            format='csr',
            dtype=np.float32,
        )
        output = root / dataset
        output.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(output / f'{dataset}.documents.npz', documents)
        sparse.save_npz(output / f'{dataset}.queries.npz', queries)
        (output / f'{dataset}.document_ids.txt').write_text(
            '\n'.join(surface.document_ids) + '\n',
            encoding='utf-8',
        )
        (output / f'{dataset}.query_ids.txt').write_text(
            '\n'.join(surface.query_ids) + '\n',
            encoding='utf-8',
        )
        source_qrels = (
            semantic_root / dataset / f'{dataset}.quality_qrels.json'
        )
        shutil.copyfile(
            source_qrels,
            output / f'{dataset}.quality_qrels.json',
        )
        manifests[dataset] = {
            'document_postings': int(documents.nnz),
            'query_postings': int(queries.nnz),
            'scale_max': float(scales.max()),
            'scale_median': float(np.median(scales)),
            'scale_min': float(scales.min()),
        }
    manifest = {
        'configuration': {
            'clip_max': clip_max,
            'clip_min': clip_min,
            'global_scale': global_scale,
            'mode': selected['mode'],
            'multiplier': selected['multiplier'],
            'scale_constraint_order': 'multiply_then_clip',
        },
        'datasets': manifests,
        'schema': 'm1931_query_local_calibrated_surface_v1',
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
        'All deployable modes derive a semantic scale from query postings and '
        'qrels-free corpus statistics before retrieval. The final score remains '
        'one sparse dot product over one disjoint-namespace posting map.',
        '',
        '## Selected Configuration',
        '',
    ]
    selected = payload.get('selected_configuration')
    if selected is None:
        lines.append('No deployable configuration passed the gate.')
    else:
        row = payload['results'][selected]
        lines.extend([
            f"`{selected}`",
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
    lines.extend([
        '',
        '## Leave-One-Dataset-Out',
        '',
        f"Pass: `{str(payload['leave_one_dataset_out']['passed']).lower()}`",
        '',
        '| Held out | Train-selected configuration | Pass | R@100 delta |',
        '| --- | --- | ---: | ---: |',
    ])
    for dataset, fold in payload['leave_one_dataset_out']['folds'].items():
        delta = fold.get('deltas_from_better_parent', {}).get(
            'recall_at_100',
            float('nan'),
        )
        lines.append(
            f"| {dataset} | {fold.get('selected_configuration', '-')} | "
            f"{str(fold['passed']).lower()} | {delta:.6f} |"
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_strings(args.datasets)
    modes = parse_strings(args.modes)
    multipliers = parse_floats(args.multipliers)
    if args.budget_ratio <= 0.0:
        raise ValueError('--budget-ratio must be positive')
    if not 0.0 < args.clip_min <= args.clip_max:
        raise ValueError('invalid clipping interval')
    if any(mode not in DEPLOYABLE_MODES | {'top1'} for mode in modes):
        raise ValueError('unsupported calibration mode')

    surfaces = {
        dataset: load_surface(
            dataset=dataset,
            lexical_root=args.lexical_root,
            semantic_root=args.semantic_root,
            results_root=args.semantic_results_root,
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
    semantic_documents: dict[str, sparse.csr_matrix] = {}
    semantic_scores: dict[str, sparse.csr_matrix] = {}
    lexical_maxima: list[float] = []
    semantic_maxima: list[float] = []
    for dataset, surface in surfaces.items():
        target = min(
            surface.semantic_documents.nnz,
            max(1, round(surface.lexical_documents.nnz * args.budget_ratio)),
        )
        semantic_documents[dataset] = balanced_prune_rows(
            surface.semantic_documents,
            target,
        )
        semantic_scores[dataset] = (
            surface.semantic_queries @ semantic_documents[dataset].T
        ).tocsr()
        lexical_maxima.extend(matrix_row_maxima(surface.bm25_scores))
        semantic_maxima.extend(matrix_row_maxima(semantic_scores[dataset]))
    global_scale = (
        statistics.median(lexical_maxima)
        / statistics.median(semantic_maxima)
    )

    results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        for multiplier in multipliers:
            key = f'{mode}_m{multiplier:g}'
            dataset_rows: dict[str, Any] = {}
            for dataset, surface in surfaces.items():
                scales = query_scales(
                    surface,
                    semantic_documents[dataset],
                    semantic_scores[dataset],
                    mode=mode,
                    global_scale=global_scale,
                )
                scales = constrain_scales(
                    scales,
                    multiplier=multiplier,
                    global_scale=global_scale,
                    clip_min=args.clip_min,
                    clip_max=args.clip_max,
                )
                combined = (
                    surface.bm25_scores
                    + sparse.diags(scales.astype(np.float32))
                    @ semantic_scores[dataset]
                ).tocsr()
                metrics, _rankings = evaluate_scores(
                    combined,
                    query_ids=surface.query_ids,
                    document_ids=surface.document_ids,
                    qrels=surface.qrels,
                    candidate_k=args.candidate_k,
                )
                dataset_rows[dataset] = {
                    'metrics': metrics,
                    'scale_max': float(scales.max()),
                    'scale_median': float(np.median(scales)),
                    'scale_min': float(scales.min()),
                    'semantic_stats': posting_stats(
                        semantic_documents[dataset]
                    ),
                }
            results[key] = {
                'datasets': dataset_rows,
                'deployable': mode in DEPLOYABLE_MODES,
                'macro': macro_metrics(
                    row['metrics'] for row in dataset_rows.values()
                ),
                'mode': mode,
                'multiplier': multiplier,
            }
            print(f'[m1931] configuration={key}', flush=True)

    selected, selection_audit = select_result(
        results,
        surfaces=surfaces,
        datasets=datasets,
    )
    lodo = lodo_audit(results, surfaces=surfaces, datasets=datasets)
    authorized = selected is not None and lodo['passed']
    decision = (
        'authorize_native_query_calibration_canary'
        if authorized
        else 'stop_query_local_calibration'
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
            'budget_ratio': args.budget_ratio,
            'clip_max': args.clip_max,
            'clip_min': args.clip_min,
            'datasets': datasets,
            'global_scale': global_scale,
            'modes': modes,
            'multipliers': multipliers,
            'scale_constraint_order': 'multiply_then_clip',
            'semantic_results_route': args.semantic_results_route,
            'semantic_route_label': args.semantic_route_label,
        },
        'decision': decision,
        'leave_one_dataset_out': lodo,
        'report_title': args.report_title,
        'results': results,
        'schema': args.output_schema,
        'selected_configuration': selected,
        'selection_audit': selection_audit,
        'semantic_identity': {
            dataset: surface.semantic_identity
            for dataset, surface in surfaces.items()
            if surface.semantic_identity is not None
        },
    }
    if authorized:
        payload['interpretation'] = (
            'Query-local qrels-free source calibration removes the fixed-scale '
            'head inversion while preserving the one-vector, one-dot product '
            'contract. Native replay is authorized before any neural training.'
        )
    else:
        payload['interpretation'] = (
            'Query-local scalar calibration cannot close the row-safety gap. '
            'The remaining error is term-level and scalar training should stop.'
        )
    if authorized and args.emit_selected_root and selected is not None:
        emit_datasets = tuple(
            dataset
            for dataset in parse_strings(args.emit_datasets)
            if dataset in surfaces
        )
        payload['emitted_surface'] = emit_selected(
            root=args.emit_selected_root,
            selected=results[selected],
            surfaces=surfaces,
            semantic_documents=semantic_documents,
            semantic_scores=semantic_scores,
            global_scale=global_scale,
            clip_min=args.clip_min,
            clip_max=args.clip_max,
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
    print(f'[m1931] decision={decision} selected={selected}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
