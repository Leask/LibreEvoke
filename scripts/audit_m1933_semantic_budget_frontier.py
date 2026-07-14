#!/usr/bin/env python3
"""Audit the M1931 quality-cost frontier across semantic posting budgets."""

from __future__ import annotations

import argparse
import json
import math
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
    evaluate_scores,
    load_surface,
    macro_metrics,
    parse_strings,
    posting_stats,
)
from audit_m1931_query_local_source_calibration import (  # noqa: E402
    constrain_scales,
    query_scales,
)
from audit_m1932_cross_corpus_semantic_budget import (  # noqa: E402
    cost_summary,
    retrieval_cost_stats,
)


DEFAULT_DATASETS = ('fiqa', 'arguana', 'nfcorpus', 'scifact')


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
        '--budget-ratios',
        default='1,1.125,1.25,1.375,1.5,full',
    )
    parser.add_argument('--product-max-ratio', type=float, default=1.5)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--emit-selected-root', type=Path)
    parser.add_argument('--emit-datasets', default='nfcorpus,scifact')
    return parser.parse_args()


def parse_budget_ratios(value: str) -> tuple[float | None, ...]:
    result: list[float | None] = []
    for item in parse_strings(value):
        if item == 'full':
            parsed = None
        else:
            parsed = float(item)
            if not math.isfinite(parsed) or parsed <= 0.0:
                raise ValueError('budget ratios must be finite and positive')
        if parsed in result:
            raise ValueError('budget ratios must be unique')
        result.append(parsed)
    if 1.0 not in result:
        raise ValueError('budget ratios must include the M1931 1.0 baseline')
    return tuple(result)


def ratio_key(ratio: float | None) -> str:
    return 'full' if ratio is None else f'b{ratio:g}'


def target_postings(
    surface: DatasetSurface,
    ratio: float | None,
) -> int:
    if ratio is None:
        return surface.semantic_documents.nnz
    return min(
        surface.semantic_documents.nnz,
        max(1, round(surface.lexical_documents.nnz * ratio)),
    )


def evaluate_budgets(
    *,
    ratios: Sequence[float | None],
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
    m1931: dict[str, Any],
    candidate_k: int,
) -> dict[str, dict[str, Any]]:
    selected = m1931['results'][m1931['selected_configuration']]
    global_scale = float(m1931['contract']['global_scale'])
    clip_min = float(m1931['contract']['clip_min'])
    clip_max = float(m1931['contract']['clip_max'])
    results: dict[str, dict[str, Any]] = {}
    for ratio in ratios:
        dataset_rows: dict[str, Any] = {}
        for dataset in datasets:
            surface = surfaces[dataset]
            target = target_postings(surface, ratio)
            documents = balanced_prune_rows(
                surface.semantic_documents,
                target,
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
            semantic_ratio = documents.nnz / surface.lexical_documents.nnz
            dataset_rows[dataset] = {
                'metrics': metrics,
                'retrieval_cost': retrieval_cost_stats(
                    surface.semantic_queries,
                    documents,
                    semantic_scores,
                ),
                'scale_max': float(scales.max()),
                'scale_median': float(np.median(scales)),
                'scale_min': float(scales.min()),
                'semantic_stats': posting_stats(documents),
                'semantic_to_lexical_posting_ratio': semantic_ratio,
                'source_semantic_to_lexical_ratio': (
                    surface.semantic_documents.nnz
                    / surface.lexical_documents.nnz
                ),
                'total_to_lexical_posting_ratio': 1.0 + semantic_ratio,
            }
        key = ratio_key(ratio)
        results[key] = {
            'cost': cost_summary(dataset_rows.values()),
            'datasets': dataset_rows,
            'declared_semantic_budget_ratio': ratio,
            'macro': macro_metrics(
                row['metrics'] for row in dataset_rows.values()
            ),
        }
        print(f'[m1933] configuration={key}', flush=True)
    return results


def audit_candidate(
    result: dict[str, Any],
    baseline: dict[str, Any],
    datasets: Sequence[str],
    *,
    product_max_ratio: float,
) -> dict[str, Any]:
    macro = macro_metrics(
        result['datasets'][dataset]['metrics'] for dataset in datasets
    )
    base_macro = macro_metrics(
        baseline['datasets'][dataset]['metrics'] for dataset in datasets
    )
    deltas = {key: macro[key] - base_macro[key] for key in QUALITY_KEYS}
    rows: dict[str, dict[str, float]] = {}
    row_safe = True
    cost_safe = True
    for dataset in datasets:
        metrics = result['datasets'][dataset]['metrics']
        parent = baseline['datasets'][dataset]['metrics']
        row_deltas = {
            key: metrics[key] - parent[key] for key in QUALITY_KEYS
        }
        rows[dataset] = row_deltas
        row_safe = bool(
            row_safe
            and row_deltas['recall_at_100'] >= -0.01
            and metrics['ndcg_at_10'] >= 0.985 * parent['ndcg_at_10']
            and metrics['mrr_at_20'] >= 0.985 * parent['mrr_at_20']
        )
        cost_safe = bool(
            cost_safe
            and result['datasets'][dataset][
                'semantic_to_lexical_posting_ratio'
            ]
            <= product_max_ratio + 1e-12
        )
    head_safe = all(
        macro[key] >= 0.995 * base_macro[key]
        for key in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
    )
    quality_gain = bool(
        deltas['recall_at_100'] >= 0.002
        or deltas['candidate_upper_bound'] >= 0.002
    )
    return {
        'baseline_macro': base_macro,
        'cost_safe': cost_safe,
        'head_safe': head_safe,
        'macro': macro,
        'macro_deltas': deltas,
        'passed': bool(row_safe and cost_safe and head_safe and quality_gain),
        'quality_gain': quality_gain,
        'row_deltas': rows,
        'row_safe': row_safe,
    }


def select_budget(
    results: dict[str, dict[str, Any]],
    datasets: Sequence[str],
    *,
    product_max_ratio: float,
) -> tuple[str, dict[str, Any]]:
    baseline = results['b1']
    audits: dict[str, Any] = {}
    candidates: list[tuple[tuple[float, ...], str]] = []
    for key, result in results.items():
        audit = audit_candidate(
            result,
            baseline,
            datasets,
            product_max_ratio=product_max_ratio,
        )
        audits[key] = audit
        ratio = result['declared_semantic_budget_ratio']
        if not audit['passed'] or ratio is None:
            continue
        deltas = audit['macro_deltas']
        rank = (
            -ratio,
            deltas['recall_at_100']
            + deltas['candidate_upper_bound'],
            deltas['ndcg_at_10'],
            deltas['map_at_100'],
            deltas['mrr_at_20'],
        )
        candidates.append((rank, key))
    if not candidates:
        return 'b1', audits
    candidates.sort(reverse=True)
    return candidates[0][1], audits


def validate_baseline(
    results: dict[str, dict[str, Any]],
    m1931: dict[str, Any],
    datasets: Sequence[str],
) -> dict[str, Any]:
    expected = m1931['results'][m1931['selected_configuration']]['datasets']
    deltas = {
        dataset: {
            key: (
                results['b1']['datasets'][dataset]['metrics'][key]
                - expected[dataset]['metrics'][key]
            )
            for key in QUALITY_KEYS
        }
        for dataset in datasets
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
    results: dict[str, dict[str, Any]],
    datasets: Sequence[str],
    *,
    product_max_ratio: float,
) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    heldout_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    for heldout in datasets:
        train = tuple(dataset for dataset in datasets if dataset != heldout)
        selected, audits = select_budget(
            results,
            train,
            product_max_ratio=product_max_ratio,
        )
        row = results[selected]['datasets'][heldout]
        baseline = results['b1']['datasets'][heldout]
        metrics = row['metrics']
        parent = baseline['metrics']
        deltas = {key: metrics[key] - parent[key] for key in QUALITY_KEYS}
        passed = bool(
            deltas['recall_at_100'] >= -0.01
            and metrics['ndcg_at_10'] >= 0.985 * parent['ndcg_at_10']
            and metrics['mrr_at_20'] >= 0.985 * parent['mrr_at_20']
            and row['semantic_to_lexical_posting_ratio']
            <= product_max_ratio + 1e-12
        )
        folds[heldout] = {
            'deltas_from_m1931': deltas,
            'heldout_metrics': metrics,
            'passed': passed,
            'selected_configuration': selected,
            'selection_audit': audits,
            'train_datasets': train,
        }
        heldout_rows.append(row)
        baseline_rows.append(baseline)

    heldout_macro = macro_metrics(row['metrics'] for row in heldout_rows)
    baseline_macro = macro_metrics(row['metrics'] for row in baseline_rows)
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
    return {
        'baseline_macro': baseline_macro,
        'folds': folds,
        'head_safe': head_safe,
        'heldout_macro': heldout_macro,
        'macro_deltas_from_m1931': deltas,
        'passed': bool(
            all(fold['passed'] for fold in folds.values())
            and quality_gain
            and head_safe
        ),
        'quality_gain': quality_gain,
    }


def emit_selected(
    *,
    root: Path,
    ratio: float,
    surfaces: dict[str, DatasetSurface],
    m1931: dict[str, Any],
    datasets: Sequence[str],
    semantic_root: Path,
) -> dict[str, Any]:
    selected = m1931['results'][m1931['selected_configuration']]
    global_scale = float(m1931['contract']['global_scale'])
    clip_min = float(m1931['contract']['clip_min'])
    clip_max = float(m1931['contract']['clip_max'])
    manifests: dict[str, Any] = {}
    for dataset in datasets:
        surface = surfaces[dataset]
        documents_semantic = balanced_prune_rows(
            surface.semantic_documents,
            target_postings(surface, ratio),
        )
        semantic_scores = (
            surface.semantic_queries @ documents_semantic.T
        ).tocsr()
        scales = query_scales(
            surface,
            documents_semantic,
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
            [surface.lexical_documents, documents_semantic],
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
        manifests[dataset] = {
            'document_postings': int(documents.nnz),
            'query_postings': int(queries.nnz),
            'semantic_postings': int(documents_semantic.nnz),
        }
    manifest = {
        'datasets': manifests,
        'm1931_configuration': m1931['selected_configuration'],
        'schema': 'm1933_semantic_budget_surface_v1',
        'semantic_budget_ratio': ratio,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return manifest


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        '# II-42 M1933 Semantic Budget Frontier',
        '',
        '## Decision',
        '',
        f"`{payload['decision']}`",
        '',
        f"Selected: `{payload['selected_configuration']}`",
        '',
        '| Budget | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB@1000 | '
        'touches | maxDF |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for key, row in payload['results'].items():
        metrics = row['macro']
        cost = row['cost']
        lines.append(
            f"| {key} | {metrics['ndcg_at_10']:.6f} | "
            f"{metrics['map_at_100']:.6f} | "
            f"{metrics['recall_at_100']:.6f} | "
            f"{metrics['mrr_at_20']:.6f} | "
            f"{metrics['candidate_upper_bound']:.6f} | "
            f"{cost['posting_touches_mean_macro']:.1f} | "
            f"{cost['max_df_ratio_macro']:.6f} |"
        )
    lodo = payload['leave_one_dataset_out']
    lines.extend([
        '',
        '## Leave-One-Dataset-Out',
        '',
        f"Pass: `{str(lodo['passed']).lower()}`",
        '',
        '| Held out | Train-selected budget | Pass | R delta | CUB delta |',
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
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_strings(args.datasets)
    ratios = parse_budget_ratios(args.budget_ratios)
    if args.product_max_ratio < 1.0:
        raise ValueError('product max ratio must be at least 1.0')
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
    results = evaluate_budgets(
        ratios=ratios,
        surfaces=surfaces,
        datasets=datasets,
        m1931=m1931,
        candidate_k=args.candidate_k,
    )
    reproduction = validate_baseline(results, m1931, datasets)
    if not reproduction['passed']:
        raise ValueError('M1931 baseline reproduction failed')
    selected, selection_audit = select_budget(
        results,
        datasets,
        product_max_ratio=args.product_max_ratio,
    )
    lodo = leave_one_dataset_out(
        results,
        datasets,
        product_max_ratio=args.product_max_ratio,
    )
    authorized = bool(selected != 'b1' and lodo['passed'])
    decision = (
        'authorize_native_budget_canary'
        if authorized
        else 'stop_semantic_budget_expansion'
    )
    payload: dict[str, Any] = {
        'baseline_reproduction': reproduction,
        'contract': {
            'budget_ratios': [
                'full' if ratio is None else ratio for ratio in ratios
            ],
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'm1931_configuration': m1931['selected_configuration'],
            'product_max_ratio': args.product_max_ratio,
        },
        'decision': decision,
        'leave_one_dataset_out': lodo,
        'results': results,
        'schema': 'm1933_semantic_budget_frontier_v1',
        'selected_configuration': selected,
        'selection_audit': selection_audit,
    }
    if authorized:
        payload['interpretation'] = (
            'A modest global semantic budget increase recovers heldout '
            'quality under the declared product cost cap. Native compact-index '
            'latency and bytes now decide promotion.'
        )
    else:
        payload['interpretation'] = (
            'No global semantic budget at or below the product cap recovers '
            'quality safely across heldout corpora. Scalar budget expansion '
            'must stop before model training.'
        )
    if authorized and args.emit_selected_root:
        ratio = results[selected]['declared_semantic_budget_ratio']
        if ratio is None:
            raise AssertionError('full support cannot be product-selected')
        emit_datasets = tuple(
            dataset
            for dataset in parse_strings(args.emit_datasets)
            if dataset in surfaces
        )
        payload['emitted_surface'] = emit_selected(
            root=args.emit_selected_root,
            ratio=float(ratio),
            surfaces=surfaces,
            m1931=m1931,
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
    print(f'[m1933] decision={decision} selected={selected}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
