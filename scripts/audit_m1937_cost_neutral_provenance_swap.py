#!/usr/bin/env python3
"""Replace lexical-aligned b1 postings with learned-expansion tail postings."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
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
    macro_metrics,
    posting_stats,
)
from audit_m1932_cross_corpus_semantic_budget import (  # noqa: E402
    cost_summary,
)
from audit_m1934_fixed_budget_transfer import (  # noqa: E402
    frozen_query_scales,
    load_transfer_surface,
    streaming_combined_metrics,
)
from audit_m1935_incremental_tail_attribution import (  # noqa: E402
    TailSurface,
    addition_stats,
    gain_retention,
    prepare_tail_surface,
)
from audit_m1936_semantic_tail_provenance import (  # noqa: E402
    parse_datasets,
    tokenized_input_ids,
)


DEFAULT_DATASETS = ('scidocs',)
HEAD_KEYS = ('ndcg_at_10', 'map_at_100', 'mrr_at_20')


@dataclass(frozen=True)
class SwapSurface:
    tail: TailSurface
    swapped: sparse.csr_matrix
    swap_stats: dict[str, float | int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-root', type=Path, required=True)
    parser.add_argument('--lexical-root', type=Path, required=True)
    parser.add_argument('--documents-root', type=Path, required=True)
    parser.add_argument('--tokenizer-path', type=Path, required=True)
    parser.add_argument(
        '--m1931-json',
        type=Path,
        default=Path('runs/m1931_query_local_calibration_v2/matrix.json'),
    )
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--token-batch-size', type=int, default=256)
    parser.add_argument('--progress-every', type=int, default=1000)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def cost_neutral_swap(
    baseline: sparse.csr_matrix,
    additions: sparse.csr_matrix,
    *,
    document_ids: Sequence[str],
    input_rows: Iterable[tuple[str, np.ndarray]],
    special_ids: frozenset[int],
) -> tuple[sparse.csr_matrix, dict[str, float | int]]:
    baseline = baseline.tocsr()
    additions = additions.tocsr()
    if baseline.shape != additions.shape:
        raise ValueError('baseline and additions shapes differ')
    if baseline.shape[0] != len(document_ids):
        raise ValueError('document ID count does not match matrices')

    result_indices: list[np.ndarray] = []
    result_data: list[np.ndarray] = []
    indptr = [0]
    available_aligned = 0
    available_expansion = 0
    swapped = 0
    count = 0
    special_array = np.fromiter(special_ids, dtype=np.int32)
    for row_index, (document_id, raw_ids) in enumerate(input_rows):
        if row_index >= len(document_ids):
            raise ValueError('tokenized input contains extra documents')
        if document_id != document_ids[row_index]:
            raise ValueError(
                f'document order mismatch at {row_index}: '
                f'{document_id} != {document_ids[row_index]}'
            )
        ids = np.unique(raw_ids)
        if special_array.size:
            ids = ids[~np.isin(ids, special_array)]

        base_start = baseline.indptr[row_index]
        base_end = baseline.indptr[row_index + 1]
        base_indices = baseline.indices[base_start:base_end]
        base_data = baseline.data[base_start:base_end]
        aligned_offsets = np.flatnonzero(
            np.isin(base_indices, ids, assume_unique=True)
        )

        add_start = additions.indptr[row_index]
        add_end = additions.indptr[row_index + 1]
        add_indices = additions.indices[add_start:add_end]
        add_data = additions.data[add_start:add_end]
        expansion_offsets = np.flatnonzero(
            ~np.isin(add_indices, ids, assume_unique=True)
        )
        available_aligned += int(aligned_offsets.size)
        available_expansion += int(expansion_offsets.size)
        swap_count = min(aligned_offsets.size, expansion_offsets.size)

        if swap_count:
            remove_rank = np.argsort(
                base_data[aligned_offsets],
                kind='stable',
            )[:swap_count]
            remove_offsets = aligned_offsets[remove_rank]
            add_rank = np.argsort(
                -add_data[expansion_offsets],
                kind='stable',
            )[:swap_count]
            add_offsets = expansion_offsets[add_rank]
            keep = np.ones(base_indices.size, dtype=np.bool_)
            keep[remove_offsets] = False
            row_indices = np.concatenate(
                (base_indices[keep], add_indices[add_offsets])
            )
            row_data = np.concatenate(
                (base_data[keep], add_data[add_offsets])
            )
            order = np.argsort(row_indices, kind='stable')
            row_indices = row_indices[order]
            row_data = row_data[order]
            swapped += int(swap_count)
        else:
            row_indices = base_indices.copy()
            row_data = base_data.copy()
        result_indices.append(row_indices)
        result_data.append(row_data)
        indptr.append(indptr[-1] + row_indices.size)
        count += 1
    if count != len(document_ids):
        raise ValueError(
            f'tokenized input ended after {count} of {len(document_ids)} rows'
        )

    result = sparse.csr_matrix(
        (
            np.concatenate(result_data)
            if result_data
            else np.empty(0, dtype=np.float32),
            np.concatenate(result_indices)
            if result_indices
            else np.empty(0, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=baseline.shape,
        dtype=np.float32,
    )
    result.sort_indices()
    if result.nnz != baseline.nnz:
        raise AssertionError('cost-neutral swap changed posting count')
    return result, {
        'available_input_aligned_baseline': available_aligned,
        'available_learned_expansion_tail': available_expansion,
        'fraction_of_baseline_swapped': (
            swapped / baseline.nnz if baseline.nnz else 0.0
        ),
        'fraction_of_expansion_tail_admitted': (
            swapped / available_expansion if available_expansion else 0.0
        ),
        'swapped_postings': swapped,
    }


def prepare_swap_surface(
    *,
    surface: DatasetSurface,
    documents_path: Path,
    tokenizer: Any,
    token_batch_size: int,
    progress_every: int,
) -> SwapSurface:
    tail = prepare_tail_surface(surface)
    rows = tokenized_input_ids(
        path=documents_path,
        dataset=surface.dataset,
        tokenizer=tokenizer,
        batch_size=token_batch_size,
        progress_every=progress_every,
    )
    swapped, stats = cost_neutral_swap(
        tail.baseline,
        tail.additions,
        document_ids=surface.document_ids,
        input_rows=rows,
        special_ids=frozenset(int(value) for value in tokenizer.all_special_ids),
    )
    return SwapSurface(tail=tail, swapped=swapped, swap_stats=stats)


def route_documents(surface: SwapSurface, route: str) -> sparse.csr_matrix:
    if route == 'b1':
        return surface.tail.baseline.copy()
    if route == 'cost_neutral_swap':
        return surface.swapped.copy()
    if route == 'nested_b1.125':
        return surface.tail.candidate.copy()
    raise ValueError(f'unknown route: {route}')


def evaluate_route(
    *,
    route: str,
    surfaces: dict[str, SwapSurface],
    datasets: Sequence[str],
    m1931: dict[str, Any],
    candidate_k: int,
    query_batch_size: int,
    progress_every: int,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for dataset in datasets:
        value = surfaces[dataset]
        documents = route_documents(value, route)
        scales = frozen_query_scales(
            surface=value.tail.surface,
            semantic_documents=documents,
            m1931=m1931,
        )
        metrics, retrieval_cost = streaming_combined_metrics(
            surface=value.tail.surface,
            semantic_documents=documents,
            scales=scales,
            candidate_k=candidate_k,
            query_batch_size=query_batch_size,
            progress_every=progress_every,
            progress_label=f'{dataset}:{route}',
        )
        rows[dataset] = {
            'addition_stats': addition_stats(value.tail, documents),
            'metrics': metrics,
            'retrieval_cost': retrieval_cost,
            'semantic_stats': posting_stats(documents),
        }
    return {
        'cost': cost_summary(rows.values()),
        'datasets': rows,
        'macro': macro_metrics(row['metrics'] for row in rows.values()),
    }


def assess_swap(
    results: dict[str, dict[str, Any]],
    datasets: Sequence[str],
) -> dict[str, Any]:
    baseline = results['b1']
    candidate = results['cost_neutral_swap']
    full = results['nested_b1.125']
    retention = {
        metric: gain_retention(
            candidate['macro'][metric],
            baseline['macro'][metric],
            full['macro'][metric],
        )
        for metric in QUALITY_KEYS
    }
    rows: dict[str, Any] = {}
    rows_safe = True
    posting_count_exact = True
    for dataset in datasets:
        base_row = baseline['datasets'][dataset]
        row = candidate['datasets'][dataset]
        passed = bool(
            row['metrics']['recall_at_100']
            - base_row['metrics']['recall_at_100']
            >= -0.01
            and row['metrics']['ndcg_at_10']
            >= 0.985 * base_row['metrics']['ndcg_at_10']
            and row['metrics']['mrr_at_20']
            >= 0.985 * base_row['metrics']['mrr_at_20']
        )
        exact = bool(
            row['semantic_stats']['postings']
            == base_row['semantic_stats']['postings']
        )
        rows[dataset] = {
            'passed': passed,
            'posting_count_exact': exact,
        }
        rows_safe = bool(rows_safe and passed)
        posting_count_exact = bool(posting_count_exact and exact)
    head_safe = all(
        candidate['macro'][key] >= 0.995 * baseline['macro'][key]
        for key in HEAD_KEYS
    )
    recall_safe = (
        candidate['macro']['recall_at_100']
        >= baseline['macro']['recall_at_100']
    )
    cub_safe = (
        candidate['macro']['candidate_upper_bound']
        >= baseline['macro']['candidate_upper_bound']
    )
    meaningful_gain = any(
        retention[key] is not None and retention[key] >= 0.25
        for key in ('recall_at_100', 'candidate_upper_bound')
    )
    touch_safe = bool(
        candidate['cost']['posting_touches_mean_macro']
        <= 1.05 * baseline['cost']['posting_touches_mean_macro']
    )
    passed = bool(
        rows_safe
        and posting_count_exact
        and head_safe
        and recall_safe
        and cub_safe
        and meaningful_gain
        and touch_safe
    )
    if passed and len(datasets) == 1:
        decision = 'authorize_three_row_cost_neutral_swap'
    elif passed and len(datasets) >= 3:
        decision = 'authorize_seven_row_lodo'
    else:
        decision = 'close_cost_neutral_provenance_swap'
    return {
        'decision': decision,
        'gain_retention': retention,
        'gates': {
            'cub_safe': cub_safe,
            'head_safe': head_safe,
            'meaningful_gain': meaningful_gain,
            'posting_count_exact': posting_count_exact,
            'recall_safe': recall_safe,
            'rows_safe': rows_safe,
            'touch_safe': touch_safe,
        },
        'passed': passed,
        'row_safety': rows,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        '# II-42 M1937 Cost-Neutral Provenance Swap',
        '',
        f"Decision: `{payload['assessment']['decision']}`",
        '',
        '| Route | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB@1000 | '
        'Semantic postings | Mean touches |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for route, result in payload['results'].items():
        metrics = result['macro']
        lines.append(
            f"| {route} | {metrics['ndcg_at_10']:.6f} | "
            f"{metrics['map_at_100']:.6f} | "
            f"{metrics['recall_at_100']:.6f} | "
            f"{metrics['mrr_at_20']:.6f} | "
            f"{metrics['candidate_upper_bound']:.6f} | "
            f"{result['cost']['semantic_postings']:,} | "
            f"{result['cost']['posting_touches_mean_macro']:.0f} |"
        )
    lines.extend(['', '## Swap', ''])
    for dataset, stats in payload['swap'].items():
        lines.append(
            f"- `{dataset}`: swapped={stats['swapped_postings']:,}, "
            f"baseline_fraction="
            f"{stats['fraction_of_baseline_swapped']:.4f}, "
            f"tail_admission="
            f"{stats['fraction_of_expansion_tail_admitted']:.4f}."
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_datasets(args.datasets)
    if args.candidate_k != 1000:
        raise ValueError('M1937 candidate-k is locked to 1000')
    if min(
        args.query_batch_size,
        args.token_batch_size,
        args.progress_every,
    ) <= 0:
        raise ValueError('batch and progress sizes must be positive')
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        local_files_only=True,
        use_fast=True,
    )
    m1931 = json.loads(args.m1931_json.read_text(encoding='utf-8'))
    if m1931['selected_configuration'] != 'rms_m4':
        raise ValueError('M1937 requires the frozen M1931 rms_m4 parent')
    surfaces: dict[str, SwapSurface] = {}
    for dataset in datasets:
        surface = load_transfer_surface(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            candidate_k=args.candidate_k,
        )
        surfaces[dataset] = prepare_swap_surface(
            surface=surface,
            documents_path=(
                args.documents_root / dataset / 'documents.input.jsonl'
            ),
            tokenizer=tokenizer,
            token_batch_size=args.token_batch_size,
            progress_every=args.progress_every,
        )
    routes = ('b1', 'cost_neutral_swap', 'nested_b1.125')
    results = {
        route: evaluate_route(
            route=route,
            surfaces=surfaces,
            datasets=datasets,
            m1931=m1931,
            candidate_k=args.candidate_k,
            query_batch_size=args.query_batch_size,
            progress_every=args.progress_every,
        )
        for route in routes
    }
    payload = {
        'assessment': assess_swap(results, datasets),
        'contract': {
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'm1931_configuration': m1931['selected_configuration'],
            'query_batch_size': args.query_batch_size,
            'token_batch_size': args.token_batch_size,
        },
        'results': results,
        'schema': 'm1937_cost_neutral_provenance_swap_v1',
        'swap': {
            dataset: value.swap_stats
            for dataset, value in surfaces.items()
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(markdown_report(payload), encoding='utf-8')
    print(
        f"[m1937] decision={payload['assessment']['decision']}",
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
