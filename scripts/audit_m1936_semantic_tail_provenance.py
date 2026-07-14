#!/usr/bin/env python3
"""Audit input-aligned versus learned-expansion semantic tail postings."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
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
from prepare_m1934_granite_transfer_surface import (  # noqa: E402
    MAX_LENGTH,
    TextRow,
    iter_text_rows,
)


DEFAULT_DATASETS = ('scidocs',)
HEAD_KEYS = ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
PARTIAL_ROUTES = ('input_aligned_tail', 'learned_expansion_tail')


@dataclass(frozen=True)
class ProvenanceTail:
    tail: TailSurface
    input_aligned: sparse.csr_matrix
    learned_expansion: sparse.csr_matrix
    provenance_stats: dict[str, float | int]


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


def parse_datasets(value: str) -> tuple[str, ...]:
    datasets = tuple(item.strip() for item in value.split(',') if item.strip())
    if not datasets:
        raise ValueError('at least one dataset is required')
    if len(datasets) != len(set(datasets)):
        raise ValueError('datasets must be unique')
    return datasets


def batched_rows(
    rows: Iterable[TextRow],
    size: int,
) -> Iterator[list[TextRow]]:
    batch: list[TextRow] = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def tokenized_input_ids(
    *,
    path: Path,
    dataset: str,
    tokenizer: Any,
    batch_size: int,
    progress_every: int,
) -> Iterator[tuple[str, np.ndarray]]:
    completed = 0
    rows = iter_text_rows(path, dataset=dataset, kind='d')
    for batch in batched_rows(rows, batch_size):
        encoded = tokenizer(
            [row.text for row in batch],
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_LENGTH,
        )
        for row, input_ids in zip(
            batch,
            encoded['input_ids'],
            strict=True,
        ):
            yield row.row_id, np.asarray(input_ids, dtype=np.int32)
        completed += len(batch)
        if (
            completed % progress_every < len(batch)
            or len(batch) < batch_size
        ):
            print(
                f'[m1936] {dataset}:tokenized_documents={completed}',
                flush=True,
            )


def partition_additions(
    additions: sparse.csr_matrix,
    *,
    document_ids: Sequence[str],
    input_rows: Iterable[tuple[str, np.ndarray]],
    special_ids: frozenset[int],
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict[str, float | int]]:
    additions = additions.tocsr()
    if additions.shape[0] != len(document_ids):
        raise ValueError('document ID count does not match additions')
    aligned_mask = np.zeros(additions.nnz, dtype=np.bool_)
    input_dimensions = 0
    count = 0
    for row_index, (document_id, raw_ids) in enumerate(input_rows):
        if row_index >= len(document_ids):
            raise ValueError('tokenized input contains extra documents')
        if document_id != document_ids[row_index]:
            raise ValueError(
                f'document order mismatch at {row_index}: '
                f'{document_id} != {document_ids[row_index]}'
            )
        ids = np.unique(raw_ids)
        if special_ids:
            ids = ids[
                ~np.isin(
                    ids,
                    np.fromiter(special_ids, dtype=np.int32),
                )
            ]
        input_dimensions += int(ids.size)
        start = additions.indptr[row_index]
        end = additions.indptr[row_index + 1]
        aligned_mask[start:end] = np.isin(
            additions.indices[start:end],
            ids,
            assume_unique=True,
        )
        count += 1
    if count != len(document_ids):
        raise ValueError(
            f'tokenized input ended after {count} of {len(document_ids)} rows'
        )

    input_aligned = additions.copy()
    input_aligned.data[~aligned_mask] = 0.0
    input_aligned.eliminate_zeros()
    learned_expansion = additions.copy()
    learned_expansion.data[aligned_mask] = 0.0
    learned_expansion.eliminate_zeros()
    if input_aligned.nnz + learned_expansion.nnz != additions.nnz:
        raise AssertionError('provenance partition lost incremental postings')
    return input_aligned, learned_expansion, {
        'documents': len(document_ids),
        'input_aligned_fraction': (
            input_aligned.nnz / additions.nnz if additions.nnz else 0.0
        ),
        'input_aligned_postings': int(input_aligned.nnz),
        'learned_expansion_fraction': (
            learned_expansion.nnz / additions.nnz if additions.nnz else 0.0
        ),
        'learned_expansion_postings': int(learned_expansion.nnz),
        'mean_unique_input_dimensions': (
            input_dimensions / len(document_ids) if document_ids else 0.0
        ),
    }


def prepare_provenance_tail(
    *,
    surface: DatasetSurface,
    documents_path: Path,
    tokenizer: Any,
    token_batch_size: int,
    progress_every: int,
) -> ProvenanceTail:
    tail = prepare_tail_surface(surface)
    rows = tokenized_input_ids(
        path=documents_path,
        dataset=surface.dataset,
        tokenizer=tokenizer,
        batch_size=token_batch_size,
        progress_every=progress_every,
    )
    input_aligned, learned_expansion, stats = partition_additions(
        tail.additions,
        document_ids=surface.document_ids,
        input_rows=rows,
        special_ids=frozenset(int(value) for value in tokenizer.all_special_ids),
    )
    return ProvenanceTail(
        tail=tail,
        input_aligned=input_aligned,
        learned_expansion=learned_expansion,
        provenance_stats=stats,
    )


def route_documents(
    provenance: ProvenanceTail,
    route: str,
) -> sparse.csr_matrix:
    if route == 'b1':
        additions = None
    elif route == 'input_aligned_tail':
        additions = provenance.input_aligned
    elif route == 'learned_expansion_tail':
        additions = provenance.learned_expansion
    elif route == 'nested_b1.125':
        additions = provenance.tail.additions
    else:
        raise ValueError(f'unknown route: {route}')
    if additions is None:
        return provenance.tail.baseline.copy()
    result = (provenance.tail.baseline + additions).tocsr()
    result.eliminate_zeros()
    return result


def evaluate_route(
    *,
    route: str,
    surfaces: dict[str, ProvenanceTail],
    datasets: Sequence[str],
    m1931: dict[str, Any],
    candidate_k: int,
    query_batch_size: int,
    progress_every: int,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for dataset in datasets:
        provenance = surfaces[dataset]
        documents = route_documents(provenance, route)
        scales = frozen_query_scales(
            surface=provenance.tail.surface,
            semantic_documents=documents,
            m1931=m1931,
        )
        metrics, retrieval_cost = streaming_combined_metrics(
            surface=provenance.tail.surface,
            semantic_documents=documents,
            scales=scales,
            candidate_k=candidate_k,
            query_batch_size=query_batch_size,
            progress_every=progress_every,
            progress_label=f'{dataset}:{route}',
        )
        rows[dataset] = {
            'addition_stats': addition_stats(provenance.tail, documents),
            'metrics': metrics,
            'retrieval_cost': retrieval_cost,
            'semantic_stats': posting_stats(documents),
        }
    return {
        'cost': cost_summary(rows.values()),
        'datasets': rows,
        'macro': macro_metrics(row['metrics'] for row in rows.values()),
    }


def assess_routes(
    results: dict[str, dict[str, Any]],
    datasets: Sequence[str],
) -> dict[str, Any]:
    baseline = results['b1']
    full = results['nested_b1.125']
    full_added = (
        full['cost']['semantic_postings']
        - baseline['cost']['semantic_postings']
    )
    full_touch_delta = (
        full['cost']['posting_touches_mean_macro']
        - baseline['cost']['posting_touches_mean_macro']
    )
    candidates: list[tuple[float, str]] = []
    audits: dict[str, Any] = {}
    for route in PARTIAL_ROUTES:
        result = results[route]
        retention = {
            metric: gain_retention(
                result['macro'][metric],
                baseline['macro'][metric],
                full['macro'][metric],
            )
            for metric in QUALITY_KEYS
        }
        added = (
            result['cost']['semantic_postings']
            - baseline['cost']['semantic_postings']
        )
        posting_fraction = added / full_added if full_added else 0.0
        touch_delta = (
            result['cost']['posting_touches_mean_macro']
            - baseline['cost']['posting_touches_mean_macro']
        )
        touch_fraction = (
            touch_delta / full_touch_delta
            if full_touch_delta > 0.0
            else 0.0
        )
        row_safety: dict[str, Any] = {}
        rows_safe = True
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
            row_safety[dataset] = {'passed': passed}
            rows_safe = bool(rows_safe and passed)
        head_retention = all(
            retention[key] is not None and retention[key] >= 0.70
            for key in HEAD_KEYS
        )
        cub_retention = retention['candidate_upper_bound']
        passed = bool(
            rows_safe
            and head_retention
            and result['macro']['recall_at_100']
            >= baseline['macro']['recall_at_100']
            and cub_retention is not None
            and cub_retention >= 0.50
            and posting_fraction <= 0.75
            and touch_fraction <= 0.75
        )
        audits[route] = {
            'gain_retention': retention,
            'passed': passed,
            'posting_fraction_of_full_expansion': posting_fraction,
            'row_safety': row_safety,
            'touch_fraction_of_full_expansion': touch_fraction,
        }
        if passed:
            candidates.append((touch_fraction, route))
    candidates.sort()
    selected = candidates[0][1] if candidates else None
    if selected and len(datasets) == 1:
        decision = 'authorize_three_row_provenance'
    elif selected and len(datasets) >= 3:
        decision = 'authorize_seven_row_lodo'
    else:
        decision = 'close_input_provenance_tail'
    return {
        'decision': decision,
        'routes': audits,
        'selected_route': selected,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        '# II-42 M1936 Semantic-Tail Provenance',
        '',
        f"Decision: `{payload['assessment']['decision']}`",
        '',
        '| Route | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB@1000 | '
        'Extra postings | Mean touches |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for route, result in payload['results'].items():
        metrics = result['macro']
        extra = sum(
            row['addition_stats']['postings']
            for row in result['datasets'].values()
        )
        lines.append(
            f"| {route} | {metrics['ndcg_at_10']:.6f} | "
            f"{metrics['map_at_100']:.6f} | "
            f"{metrics['recall_at_100']:.6f} | "
            f"{metrics['mrr_at_20']:.6f} | "
            f"{metrics['candidate_upper_bound']:.6f} | {extra:,} | "
            f"{result['cost']['posting_touches_mean_macro']:.0f} |"
        )
    lines.extend(['', '## Provenance', ''])
    for dataset, stats in payload['provenance'].items():
        lines.append(
            f"- `{dataset}`: input_aligned="
            f"{stats['input_aligned_fraction']:.4f}, "
            f"learned_expansion={stats['learned_expansion_fraction']:.4f}."
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_datasets(args.datasets)
    if args.candidate_k != 1000:
        raise ValueError('M1936 candidate-k is locked to 1000')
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
        raise ValueError('M1936 requires the frozen M1931 rms_m4 parent')
    surfaces: dict[str, ProvenanceTail] = {}
    for dataset in datasets:
        surface = load_transfer_surface(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            candidate_k=args.candidate_k,
        )
        surfaces[dataset] = prepare_provenance_tail(
            surface=surface,
            documents_path=(
                args.documents_root / dataset / 'documents.input.jsonl'
            ),
            tokenizer=tokenizer,
            token_batch_size=args.token_batch_size,
            progress_every=args.progress_every,
        )
    route_order = (
        'b1',
        'input_aligned_tail',
        'learned_expansion_tail',
        'nested_b1.125',
    )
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
        for route in route_order
    }
    payload = {
        'assessment': assess_routes(results, datasets),
        'contract': {
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'max_length': MAX_LENGTH,
            'm1931_configuration': m1931['selected_configuration'],
            'query_batch_size': args.query_batch_size,
            'token_batch_size': args.token_batch_size,
        },
        'provenance': {
            dataset: value.provenance_stats
            for dataset, value in surfaces.items()
        },
        'reference_support_audit': {
            dataset: value.tail.reference_swap_stats
            for dataset, value in surfaces.items()
        },
        'results': results,
        'schema': 'm1936_semantic_tail_provenance_v1',
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(markdown_report(payload), encoding='utf-8')
    print(
        f"[m1936] decision={payload['assessment']['decision']} "
        f"selected={payload['assessment']['selected_route']}",
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
