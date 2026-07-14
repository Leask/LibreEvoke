#!/usr/bin/env python3
"""Attribute M1934's incremental semantic tail by corpus document frequency."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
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
    macro_metrics,
    posting_stats,
    top_indices,
)
from audit_m1932_cross_corpus_semantic_budget import (  # noqa: E402
    cost_summary,
)
from audit_m1933_semantic_budget_frontier import (  # noqa: E402
    target_postings,
)
from audit_m1934_fixed_budget_transfer import (  # noqa: E402
    frozen_query_scales,
    load_transfer_surface,
    streaming_combined_metrics,
)


DEFAULT_DATASETS = ('scidocs', 'quora', 'trec-covid')
DF_CUTOFFS = (0.01, 0.10, 0.50, 1.00)
HEAD_KEYS = ('ndcg_at_10', 'map_at_100', 'mrr_at_20')


@dataclass(frozen=True)
class TailSurface:
    surface: DatasetSurface
    baseline: sparse.csr_matrix
    candidate: sparse.csr_matrix
    additions: sparse.csr_matrix
    atom_df_ratio: np.ndarray
    reference_swap_stats: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-root', type=Path, required=True)
    parser.add_argument('--lexical-root', type=Path, required=True)
    parser.add_argument(
        '--m1931-json',
        type=Path,
        default=Path('runs/m1931_query_local_calibration_v2/matrix.json'),
    )
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--progress-every', type=int, default=1000)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def parse_datasets(value: str) -> tuple[str, ...]:
    datasets = tuple(item.strip() for item in value.split(',') if item.strip())
    if not datasets:
        raise ValueError('at least one dataset is required')
    if len(datasets) != len(set(datasets)):
        raise ValueError('datasets must be unique')
    return datasets


def support_matrix(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    result = matrix.copy().tocsr()
    result.data = np.ones(result.nnz, dtype=np.int8)
    return result


def nested_expand_rows(
    source: sparse.csr_matrix,
    baseline: sparse.csr_matrix,
    target_postings_count: int,
) -> sparse.csr_matrix:
    source = source.tocsr()
    baseline = baseline.tocsr()
    if source.shape != baseline.shape:
        raise ValueError('source and baseline shapes differ')
    if not baseline.nnz < target_postings_count <= source.nnz:
        raise ValueError('nested target must be above baseline and within source')

    missing_by_row: list[np.ndarray] = []
    capacities = np.zeros(source.shape[0], dtype=np.int64)
    for row_index in range(source.shape[0]):
        source_start = source.indptr[row_index]
        source_end = source.indptr[row_index + 1]
        base_start = baseline.indptr[row_index]
        base_end = baseline.indptr[row_index + 1]
        source_indices = source.indices[source_start:source_end]
        base_indices = baseline.indices[base_start:base_end]
        missing = np.flatnonzero(~np.isin(source_indices, base_indices))
        missing_by_row.append(missing)
        capacities[row_index] = missing.size

    required = target_postings_count - baseline.nnz
    low = 0
    high = int(capacities.max(initial=0))
    while low < high:
        middle = (low + high + 1) // 2
        count = int(np.minimum(capacities, middle).sum())
        if count <= required:
            low = middle
        else:
            high = middle - 1
    base_k = low

    selected_by_row: list[list[int]] = []
    extras: list[tuple[float, int, int]] = []
    selected_count = 0
    for row_index, missing in enumerate(missing_by_row):
        start = source.indptr[row_index]
        end = source.indptr[row_index + 1]
        row_data = source.data[start:end]
        count = min(base_k, missing.size)
        ranked = top_indices(row_data[missing], min(count + 1, missing.size))
        selected = missing[ranked[:count]].tolist()
        selected_by_row.append(selected)
        selected_count += len(selected)
        if ranked.size > count:
            offset = int(missing[int(ranked[count])])
            extras.append((float(row_data[offset]), row_index, offset))

    remainder = required - selected_count
    extras.sort(key=lambda item: (-item[0], item[1], item[2]))
    if remainder > len(extras):
        raise AssertionError('nested expansion cannot satisfy exact target')
    for _impact, row_index, offset in extras[:remainder]:
        selected_by_row[row_index].append(offset)

    additions_rows: list[int] = []
    additions_columns: list[int] = []
    additions_data: list[float] = []
    for row_index, offsets in enumerate(selected_by_row):
        start = source.indptr[row_index]
        row_indices = source.indices[start:source.indptr[row_index + 1]]
        row_data = source.data[start:source.indptr[row_index + 1]]
        for offset in offsets:
            additions_rows.append(row_index)
            additions_columns.append(int(row_indices[offset]))
            additions_data.append(float(row_data[offset]))
    additions = sparse.coo_matrix(
        (
            np.asarray(additions_data, dtype=np.float32),
            (
                np.asarray(additions_rows, dtype=np.int64),
                np.asarray(additions_columns, dtype=np.int64),
            ),
        ),
        shape=source.shape,
        dtype=np.float32,
    ).tocsr()
    result = (baseline + additions).tocsr()
    result.eliminate_zeros()
    if result.nnz != target_postings_count:
        raise AssertionError('nested expansion missed exact posting target')
    return result


def prepare_tail_surface(surface: DatasetSurface) -> TailSurface:
    baseline = balanced_prune_rows(
        surface.semantic_documents,
        target_postings(surface, 1.0),
    )
    reference_candidate = balanced_prune_rows(
        surface.semantic_documents,
        target_postings(surface, 1.125),
    )
    candidate = nested_expand_rows(
        surface.semantic_documents,
        baseline,
        target_postings(surface, 1.125),
    )
    base_support = support_matrix(baseline)
    reference_support = support_matrix(reference_candidate)
    reference_shared = base_support.multiply(reference_support)
    reference_removed = baseline.nnz - reference_shared.nnz
    reference_added = reference_candidate.nnz - reference_shared.nnz
    additions = (candidate - baseline).tocsr()
    additions.eliminate_zeros()
    if additions.nnz != candidate.nnz - baseline.nnz:
        raise AssertionError('incremental tail posting count mismatch')
    frequencies = np.bincount(
        candidate.indices,
        minlength=candidate.shape[1],
    ).astype(np.float64, copy=False)
    atom_df_ratio = frequencies / candidate.shape[0]
    return TailSurface(
        surface=surface,
        baseline=baseline,
        candidate=candidate,
        additions=additions,
        atom_df_ratio=atom_df_ratio,
        reference_swap_stats={
            'reference_added': reference_added,
            'reference_removed': reference_removed,
            'reference_shared': int(reference_shared.nnz),
        },
    )


def filter_additions(
    tail: TailSurface,
    cutoff: float,
) -> sparse.csr_matrix:
    if not 0.0 < cutoff <= 1.0:
        raise ValueError('DF cutoff must be in (0, 1]')
    allowed = tail.atom_df_ratio <= cutoff
    result = tail.additions.multiply(allowed.astype(np.float32)).tocsr()
    result.eliminate_zeros()
    return result


def route_documents(
    tail: TailSurface,
    cutoff: float | None,
) -> sparse.csr_matrix:
    if cutoff is None:
        return tail.baseline.copy()
    additions = filter_additions(tail, cutoff)
    result = (tail.baseline + additions).tocsr()
    result.eliminate_zeros()
    if cutoff == 1.0:
        delta = (result - tail.candidate).tocsr()
        delta.eliminate_zeros()
        if delta.nnz:
            raise AssertionError('DF<=1 route does not reproduce b1.125')
    return result


def addition_stats(
    tail: TailSurface,
    documents: sparse.csr_matrix,
) -> dict[str, float | int]:
    additions = (documents - tail.baseline).tocsr()
    additions.eliminate_zeros()
    frequencies = np.bincount(
        additions.indices,
        minlength=additions.shape[1],
    ).astype(np.float64, copy=False)
    query_frequency = np.bincount(
        tail.surface.semantic_queries.indices,
        minlength=additions.shape[1],
    ).astype(np.float64, copy=False)
    full_extra = tail.candidate.nnz - tail.baseline.nnz
    return {
        'active_atoms': int(np.count_nonzero(frequencies)),
        'mean_query_touches': float(
            np.dot(frequencies, query_frequency)
            / len(tail.surface.query_ids)
        ),
        'posting_fraction_of_full_expansion': (
            additions.nnz / full_extra if full_extra else 0.0
        ),
        'postings': int(additions.nnz),
    }


def route_key(cutoff: float | None) -> str:
    if cutoff is None:
        return 'b1'
    if cutoff == 1.0:
        return 'nested_b1.125'
    return f'df_le_{cutoff:g}'


def evaluate_route(
    *,
    cutoff: float | None,
    tails: dict[str, TailSurface],
    datasets: Sequence[str],
    m1931: dict[str, Any],
    candidate_k: int,
    query_batch_size: int,
    progress_every: int,
) -> dict[str, Any]:
    key = route_key(cutoff)
    rows: dict[str, Any] = {}
    for dataset in datasets:
        tail = tails[dataset]
        documents = route_documents(tail, cutoff)
        scales = frozen_query_scales(
            surface=tail.surface,
            semantic_documents=documents,
            m1931=m1931,
        )
        metrics, retrieval_cost = streaming_combined_metrics(
            surface=tail.surface,
            semantic_documents=documents,
            scales=scales,
            candidate_k=candidate_k,
            query_batch_size=query_batch_size,
            progress_every=progress_every,
            progress_label=f'{dataset}:{key}',
        )
        rows[dataset] = {
            'addition_stats': addition_stats(tail, documents),
            'metrics': metrics,
            'retrieval_cost': retrieval_cost,
            'semantic_stats': posting_stats(documents),
        }
    return {
        'cost': cost_summary(rows.values()),
        'datasets': rows,
        'macro': macro_metrics(row['metrics'] for row in rows.values()),
    }


def gain_retention(
    value: float,
    baseline: float,
    full: float,
) -> float | None:
    gain = full - baseline
    if gain <= 1e-12:
        return None
    return (value - baseline) / gain


def assess_routes(
    results: dict[str, dict[str, Any]],
    datasets: Sequence[str],
) -> dict[str, Any]:
    baseline = results['b1']
    full = results['nested_b1.125']
    full_added_postings = (
        full['cost']['semantic_postings']
        - baseline['cost']['semantic_postings']
    )
    full_touch_delta = (
        full['cost']['posting_touches_mean_macro']
        - baseline['cost']['posting_touches_mean_macro']
    )
    candidates: list[tuple[float, str]] = []
    audits: dict[str, Any] = {}
    for key, result in results.items():
        if key in {'b1', 'nested_b1.125'}:
            continue
        retention = {
            metric: gain_retention(
                result['macro'][metric],
                baseline['macro'][metric],
                full['macro'][metric],
            )
            for metric in QUALITY_KEYS
        }
        added_postings = (
            result['cost']['semantic_postings']
            - baseline['cost']['semantic_postings']
        )
        posting_fraction = added_postings / full_added_postings
        touch_delta = (
            result['cost']['posting_touches_mean_macro']
            - baseline['cost']['posting_touches_mean_macro']
        )
        touch_fraction = (
            touch_delta / full_touch_delta if full_touch_delta > 0.0 else 0.0
        )
        rows: dict[str, Any] = {}
        row_safe = True
        for dataset in datasets:
            base_metrics = baseline['datasets'][dataset]['metrics']
            metrics = result['datasets'][dataset]['metrics']
            passed = bool(
                metrics['recall_at_100'] - base_metrics['recall_at_100']
                >= -0.01
                and metrics['ndcg_at_10']
                >= 0.985 * base_metrics['ndcg_at_10']
                and metrics['mrr_at_20']
                >= 0.985 * base_metrics['mrr_at_20']
            )
            rows[dataset] = {'passed': passed}
            row_safe = bool(row_safe and passed)
        head_retention = all(
            retention[metric] is not None
            and retention[metric] >= 0.70
            for metric in HEAD_KEYS
        )
        recall_safe = (
            result['macro']['recall_at_100']
            >= baseline['macro']['recall_at_100']
        )
        cub_retention = retention['candidate_upper_bound']
        passed = bool(
            row_safe
            and head_retention
            and recall_safe
            and cub_retention is not None
            and cub_retention >= 0.50
            and posting_fraction <= 0.75
            and touch_fraction <= 0.75
        )
        audits[key] = {
            'gain_retention': retention,
            'passed': passed,
            'posting_fraction_of_full_expansion': posting_fraction,
            'row_safety': rows,
            'touch_fraction_of_full_expansion': touch_fraction,
        }
        if passed:
            candidates.append((touch_fraction, key))
    candidates.sort()
    selected = candidates[0][1] if candidates else None
    return {
        'decision': (
            'authorize_seven_row_lodo'
            if selected
            else 'close_df_only_incremental_tail'
        ),
        'routes': audits,
        'selected_diagnostic_route': selected,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        '# II-42 M1935 Incremental-Tail Attribution',
        '',
        f"Decision: `{payload['assessment']['decision']}`",
        '',
        '| Route | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB@1000 | '
        'Extra postings | Mean touches |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for key, result in payload['results'].items():
        metrics = result['macro']
        extra = sum(
            row['addition_stats']['postings']
            for row in result['datasets'].values()
        )
        lines.append(
            f"| {key} | {metrics['ndcg_at_10']:.6f} | "
            f"{metrics['map_at_100']:.6f} | "
            f"{metrics['recall_at_100']:.6f} | "
            f"{metrics['mrr_at_20']:.6f} | "
            f"{metrics['candidate_upper_bound']:.6f} | {extra:,} | "
            f"{result['cost']['posting_touches_mean_macro']:.0f} |"
        )
    lines.extend(['', '## Diagnostic Routes', ''])
    for key, audit in payload['assessment']['routes'].items():
        lines.append(
            f"- `{key}`: pass={str(audit['passed']).lower()}, "
            f"posting_fraction="
            f"{audit['posting_fraction_of_full_expansion']:.4f}, "
            f"touch_fraction="
            f"{audit['touch_fraction_of_full_expansion']:.4f}."
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_datasets(args.datasets)
    if args.candidate_k != 1000:
        raise ValueError('M1935 candidate-k is locked to 1000')
    if args.query_batch_size <= 0 or args.progress_every <= 0:
        raise ValueError('batch and progress sizes must be positive')
    m1931 = json.loads(args.m1931_json.read_text(encoding='utf-8'))
    if m1931['selected_configuration'] != 'rms_m4':
        raise ValueError('M1935 requires the frozen M1931 rms_m4 parent')
    tails: dict[str, TailSurface] = {}
    for dataset in datasets:
        surface = load_transfer_surface(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            candidate_k=args.candidate_k,
        )
        tails[dataset] = prepare_tail_surface(surface)
    routes: tuple[float | None, ...] = (None, *DF_CUTOFFS)
    results = {
        route_key(cutoff): evaluate_route(
            cutoff=cutoff,
            tails=tails,
            datasets=datasets,
            m1931=m1931,
            candidate_k=args.candidate_k,
            query_batch_size=args.query_batch_size,
            progress_every=args.progress_every,
        )
        for cutoff in routes
    }
    assessment = assess_routes(results, datasets)
    payload = {
        'assessment': assessment,
        'contract': {
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'df_cutoffs': list(DF_CUTOFFS),
            'm1931_configuration': m1931['selected_configuration'],
            'query_batch_size': args.query_batch_size,
        },
        'reference_support_audit': {
            dataset: tail.reference_swap_stats
            for dataset, tail in tails.items()
        },
        'results': results,
        'schema': 'm1935_incremental_tail_attribution_v1',
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown_report(payload), encoding='utf-8')
    print(f"[m1935] decision={assessment['decision']}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
