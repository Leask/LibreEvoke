#!/usr/bin/env python3
"""Evaluate exact block64 traversal over frozen dense-root signed postings."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1520_ursi_posting_surface import (
    load_qrels,
    mean_fields,
    quality_metrics,
)
from build_m1520_ursi_codebook import TextRow, iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    resolve_device,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    CoordinateIndex,
    QuantizedSketch,
    build_index,
    build_postings,
    dense_rankings,
    document_rotation,
    encode_dense_rows,
    ordered_ids,
    topk_sparse,
)


SCHEMA = 'm1630_exact_signed_block_engine_v1'


@dataclass(frozen=True)
class SignedBlockMetadata:
    masks: dict[tuple[int, int], dict[int, int]]
    maxes: dict[tuple[int, int], dict[int, float]]
    counts: dict[tuple[int, int], dict[int, int]]
    bytes_estimate: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-active', type=int, default=128)
    parser.add_argument('--query-active', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--block-size', type=int, default=64)
    parser.add_argument(
        '--document-order',
        choices=('source', 'balanced-active-tree'),
        default='source',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--clearml-project', default='II42/M1630')
    parser.add_argument('--clearml-task', default='m1630-exact-signed-block')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1630a] {message}', flush=True)


def source_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def cache_manifest(
    *,
    dataset_root: Path,
    qrels_path: Path,
    model_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        'schema': f'{SCHEMA}_dense_cache_v1',
        'documents': source_signature(dataset_root / 'documents.jsonl'),
        'queries': source_signature(dataset_root / 'queries.jsonl'),
        'qrels': source_signature(qrels_path),
        'model_config': source_signature(model_path / 'config.json'),
        'max_length': args.max_length,
        'query_max_length': args.query_max_length,
        'query_prefix': args.query_prefix,
    }


def load_or_encode(
    dataset: str,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    encoder: Any,
    device: Any,
) -> tuple[
    list[TextRow],
    list[TextRow],
    dict[str, dict[str, float]],
    np.ndarray,
    np.ndarray,
]:
    dataset_root = args.data_root / dataset
    qrels_path = args.reference_root / dataset / 'quality_qrels.json'
    qrels = load_qrels(qrels_path, dataset)
    documents = list(
        iter_text_rows(dataset_root / 'documents.jsonl', allow_empty=True)
    )
    query_rows = list(iter_text_rows(dataset_root / 'queries.jsonl'))
    queries = [row for row in query_rows if row.row_id in qrels]
    manifest = cache_manifest(
        dataset_root=dataset_root,
        qrels_path=qrels_path,
        model_path=args.model_path,
        args=args,
    )
    cache_path = args.cache_dir / f'{dataset}.npz'
    manifest_path = args.cache_dir / f'{dataset}.manifest.json'
    if cache_path.is_file() and manifest_path.is_file():
        actual = json.loads(manifest_path.read_text(encoding='utf-8'))
        if actual == manifest:
            payload = np.load(cache_path, allow_pickle=False)
            log(f'validated cache dataset={dataset}')
            return (
                documents,
                queries,
                qrels,
                payload['documents'],
                payload['queries'],
            )
    log(
        f'encoding dataset={dataset} docs={len(documents)} '
        f'queries={len(queries)}'
    )
    document_matrix = encode_dense_rows(
        documents,
        kind='document',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        query_prefix=args.query_prefix,
    )
    query_matrix = encode_dense_rows(
        queries,
        kind='query',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=args.batch_size,
        max_length=args.query_max_length,
        query_prefix=args.query_prefix,
    )
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez(
        temporary,
        documents=document_matrix,
        queries=query_matrix,
    )
    temporary.replace(cache_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return documents, queries, qrels, document_matrix, query_matrix


def build_signed_metadata(
    index: CoordinateIndex,
    *,
    block_size: int,
) -> SignedBlockMetadata:
    if block_size <= 0 or block_size > 64:
        raise ValueError('block size must be in [1, 64]')
    masks: dict[tuple[int, int], dict[int, int]] = {}
    maxes: dict[tuple[int, int], dict[int, float]] = {}
    counts: dict[tuple[int, int], dict[int, int]] = {}
    entries = 0
    for term, rows in index.postings.items():
        term_masks: dict[int, int] = defaultdict(int)
        term_maxes: dict[int, float] = {}
        term_counts: dict[int, int] = defaultdict(int)
        for document, impact in rows:
            block = int(document) // block_size
            offset = int(document) % block_size
            value = abs(float(impact))
            term_masks[block] |= 1 << offset
            term_counts[block] += 1
            term_maxes[block] = max(term_maxes.get(block, 0.0), value)
        if term_masks:
            masks[term] = dict(term_masks)
            maxes[term] = term_maxes
            counts[term] = dict(term_counts)
            entries += len(term_masks)
    return SignedBlockMetadata(
        masks=masks,
        maxes=maxes,
        counts=counts,
        bytes_estimate=entries * 16,
    )


def balanced_active_order(
    matrix: np.ndarray,
    *,
    block_size: int,
) -> np.ndarray:
    """Group similar signed posting vectors into deterministic fixed blocks."""
    if matrix.ndim != 2:
        raise ValueError('matrix must be two-dimensional')
    if block_size <= 0:
        raise ValueError('block size must be positive')
    leaves: list[np.ndarray] = []

    def visit(indices: np.ndarray) -> None:
        if len(indices) <= block_size:
            leaves.append(indices)
            return
        values = matrix[indices]
        dimension = int(np.argmax(np.var(values, axis=0)))
        order = np.lexsort((indices, values[:, dimension]))
        ordered = indices[order]
        split = (len(indices) // 2 // block_size) * block_size
        split = max(block_size, min(split, len(indices) - 1))
        visit(ordered[:split])
        visit(ordered[split:])

    visit(np.arange(len(matrix), dtype=np.int64))
    return np.concatenate(leaves) if leaves else np.empty(0, dtype=np.int64)


def reorder_index(
    index: CoordinateIndex,
    order: np.ndarray,
) -> CoordinateIndex:
    if sorted(order.tolist()) != list(range(len(index.doc_ids))):
        raise ValueError('document order must be a permutation')
    active = index.doc_active[order]
    return CoordinateIndex(
        doc_ids=tuple(index.doc_ids[int(offset)] for offset in order),
        doc_active=active,
        doc_sketch=QuantizedSketch(
            values=index.doc_sketch.values[order],
            scales=index.doc_sketch.scales,
        ),
        projection=index.projection,
        postings=build_postings(active),
    )


def mask_to_bool(mask: int, *, block_size: int) -> np.ndarray:
    shifts = np.arange(block_size, dtype=np.uint64)
    return ((np.uint64(mask) >> shifts) & np.uint64(1)).astype(bool)


def exact_sparse_ranking(
    index: CoordinateIndex,
    query: np.ndarray,
    *,
    limit: int,
) -> tuple[list[str], np.ndarray]:
    scores = index.doc_active @ query
    indices = np.arange(len(index.doc_ids), dtype=np.int64)
    return (
        ordered_ids(index.doc_ids, indices, scores, limit=limit),
        scores,
    )


def exact_block_query(
    index: CoordinateIndex,
    metadata: SignedBlockMetadata,
    query: np.ndarray,
    *,
    top_k: int,
    block_size: int,
    epsilon: float = 1.0e-9,
) -> tuple[list[str], dict[str, float], np.ndarray]:
    exact_scores = index.doc_active @ query
    block_count = math.ceil(len(index.doc_ids) / block_size)
    upper_arrays = {
        block: np.zeros(block_size, dtype=np.float64)
        for block in range(block_count)
    }
    decoded_by_block: dict[int, int] = defaultdict(int)
    active_terms = 0
    word_ops = 0
    full_postings = 0
    mask_cache: dict[int, np.ndarray] = {}
    for dimension, query_value in enumerate(query.tolist()):
        value = float(query_value)
        if value == 0.0:
            continue
        sign = 1 if value > 0.0 else -1
        term = (int(dimension), sign)
        term_masks = metadata.masks.get(term)
        if not term_masks:
            continue
        active_terms += 1
        full_postings += len(index.postings[term])
        for block, mask in term_masks.items():
            word_ops += 1
            decoded_by_block[block] += metadata.counts[term][block]
            bits = mask_cache.get(mask)
            if bits is None:
                bits = mask_to_bool(mask, block_size=block_size)
                mask_cache[mask] = bits
            contribution = abs(value) * metadata.maxes[term][block]
            upper_arrays[block][bits] += contribution
    block_upper = {
        block: float(values.max())
        for block, values in upper_arrays.items()
    }
    ranked_blocks = sorted(
        block_upper.items(),
        key=lambda item: (-item[1], item[0]),
    )
    opened: list[int] = []
    opened_block_count = 0
    threshold = float('-inf')
    decoded_postings = 0
    bound_ratios = []
    for offset, (block, upper) in enumerate(ranked_blocks):
        if threshold != float('-inf') and upper < threshold - epsilon:
            skipped_blocks = len(ranked_blocks) - offset
            break
        start = block * block_size
        end = min(start + block_size, len(index.doc_ids))
        opened.extend(range(start, end))
        opened_block_count += 1
        decoded_postings += decoded_by_block.get(block, 0)
        exact_max = max(float(exact_scores[start:end].max()), 0.0)
        if exact_max > 0.0:
            bound_ratios.append(upper / exact_max)
        if len(opened) >= top_k:
            opened_array = np.asarray(opened, dtype=np.int64)
            kth = min(top_k, len(opened_array))
            selected = np.argpartition(
                exact_scores[opened_array],
                -kth,
            )[-kth:]
            threshold = float(exact_scores[opened_array[selected]].min())
    else:
        skipped_blocks = 0
    opened_array = np.asarray(opened, dtype=np.int64)
    ranking = ordered_ids(
        index.doc_ids,
        opened_array,
        exact_scores[opened_array],
        limit=top_k,
    )
    return ranking, {
        'active_terms': float(active_terms),
        'block_count': float(block_count),
        'opened_blocks': float(opened_block_count),
        'skipped_blocks': float(skipped_blocks),
        'skip_block_ratio': skipped_blocks / max(block_count, 1),
        'documents_finalized': float(len(opened)),
        'documents_finalized_ratio': len(opened) / len(index.doc_ids),
        'full_postings': float(full_postings),
        'decoded_postings': float(decoded_postings),
        'decoded_full_ratio': decoded_postings / max(full_postings, 1),
        'bitset_word_ops': float(word_ops),
        'bitset_word_full_ratio': word_ops / max(full_postings, 1),
        'bound_upper_exact_ratio': (
            statistics.fmean(bound_ratios) if bound_ratios else 0.0
        ),
    }, opened_array


def fixed_overlap(
    ranking: Sequence[str],
    dense: Sequence[str],
    depth: int,
) -> float:
    denominator = min(depth, len(dense))
    if denominator <= 0:
        return 0.0
    return len(set(ranking[:depth]) & set(dense[:depth])) / denominator


def summarize_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        'quality': mean_fields([row['quality'] for row in rows]),
        'dense_overlap_at_10': statistics.fmean(
            row['dense_overlap_at_10'] for row in rows
        ),
        'dense_overlap_at_100': statistics.fmean(
            row['dense_overlap_at_100'] for row in rows
        ),
    }


def summarize_cost(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    keys = rows[0].keys()
    return {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in keys
    }


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    encoder: Any,
    device: Any,
) -> dict[str, Any]:
    started = time.monotonic()
    documents, queries, qrels, doc_matrix, query_matrix = load_or_encode(
        dataset,
        args=args,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
    )
    doc_ids = [row.row_id for row in documents]
    query_ids = [row.row_id for row in queries]
    dense = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    rotation = document_rotation(doc_matrix)
    rotated_docs = doc_matrix @ rotation
    rotated_queries = query_matrix @ rotation
    if args.query_active <= 0:
        query_surface = rotated_queries
    else:
        query_surface = topk_sparse(rotated_queries, args.query_active)
    index = build_index(
        doc_ids,
        rotated_docs,
        active=args.document_active,
        sketch_dims=args.sketch_dims,
    )
    if args.document_order == 'balanced-active-tree':
        order = balanced_active_order(
            index.doc_active,
            block_size=args.block_size,
        )
        index = reorder_index(index, order)
    metadata = build_signed_metadata(index, block_size=args.block_size)
    dense_rows = []
    sparse_rows = []
    block_rows = []
    costs = []
    parity = 0
    for offset, query_id in enumerate(query_ids):
        dense_row = dense[offset]
        qrel = qrels[query_id]
        sparse_row, _scores = exact_sparse_ranking(
            index,
            query_surface[offset],
            limit=args.candidate_k,
        )
        block_row, cost, opened_indices = exact_block_query(
            index,
            metadata,
            query_surface[offset],
            top_k=args.top_k,
            block_size=args.block_size,
        )
        parity += int(block_row == sparse_row[:args.top_k])
        dense_rows.append(
            {
                'quality': quality_metrics(dense_row, set(dense_row), qrel),
                'dense_overlap_at_10': 1.0,
                'dense_overlap_at_100': 1.0,
            }
        )
        sparse_rows.append(
            {
                'quality': quality_metrics(sparse_row, set(doc_ids), qrel),
                'dense_overlap_at_10': fixed_overlap(sparse_row, dense_row, 10),
                'dense_overlap_at_100': fixed_overlap(
                    sparse_row, dense_row, 100
                ),
            }
        )
        block_rows.append(
            {
                'quality': quality_metrics(
                    block_row,
                    {doc_ids[index] for index in opened_indices.tolist()},
                    qrel,
                ),
                'dense_overlap_at_10': fixed_overlap(block_row, dense_row, 10),
                'dense_overlap_at_100': fixed_overlap(
                    block_row, dense_row, 100
                ),
            }
        )
        costs.append(cost)
    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(queries),
        'elapsed_seconds': time.monotonic() - started,
        'parity_queries': parity,
        'parity_ratio': parity / max(len(queries), 1),
        'metadata_bytes_estimate': metadata.bytes_estimate,
        'metadata_bytes_per_document': (
            metadata.bytes_estimate / max(len(documents), 1)
        ),
        'dense': summarize_metrics(dense_rows),
        'full_sparse': summarize_metrics(sparse_rows),
        'block64': summarize_metrics(block_rows),
        'cost': summarize_cost(costs),
    }


def metric_ratio(value: float, baseline: float) -> float:
    if baseline <= 0.0:
        return float(value >= baseline)
    return value / baseline


def gate(datasets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = []
    for dataset in datasets:
        dense = dataset['dense']['quality']
        sparse = dataset['full_sparse']['quality']
        representation = (
            metric_ratio(
                sparse['recall_at_100'], dense['recall_at_100']
            ) >= 0.95
            and metric_ratio(sparse['ndcg_at_10'], dense['ndcg_at_10']) >= 0.95
        )
        exact = dataset['parity_ratio'] == 1.0
        cost = (
            dataset['cost']['decoded_full_ratio'] <= 0.60
            and dataset['cost']['bitset_word_full_ratio'] <= 0.30
        )
        rows.append(
            {
                'dataset': dataset['dataset'],
                'representation_pass': representation,
                'exact_engine_pass': exact,
                'cost_pass': cost,
                'pass': representation and exact and cost,
            }
        )
    return {
        'datasets': rows,
        'all_exact': all(row['exact_engine_pass'] for row in rows),
        'representation_passes': sum(
            int(row['representation_pass']) for row in rows
        ),
        'cost_passes': sum(int(row['cost_pass']) for row in rows),
        'stage_pass': (
            len(rows) >= 2
            and sum(int(row['pass']) for row in rows) >= 2
        ),
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1630 Exact Signed Block Engine',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Dataset | Surface | NDCG@10 | Recall@100 | O@10 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for surface in ('dense', 'full_sparse', 'block64'):
            row = dataset[surface]
            lines.append(
                f"| {dataset['dataset']} | {surface} | "
                f"{row['quality']['ndcg_at_10']:.6f} | "
                f"{row['quality']['recall_at_100']:.6f} | "
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} |"
            )
    lines.extend(
        [
            '',
            '| Dataset | Parity | Decoded/full | Word/full | Finalized | Bound/exact | Metadata/doc |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset in payload['datasets']:
        cost = dataset['cost']
        lines.append(
            f"| {dataset['dataset']} | {dataset['parity_ratio']:.6f} | "
            f"{cost['decoded_full_ratio']:.6f} | "
            f"{cost['bitset_word_full_ratio']:.6f} | "
            f"{cost['documents_finalized_ratio']:.6f} | "
            f"{cost['bound_upper_exact_ratio']:.6f} | "
            f"{dataset['metadata_bytes_per_document']:.1f} |"
        )
    lines.extend(
        [
            '',
            '## Gate',
            '',
            '```json',
            json.dumps(payload['gate'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    device = resolve_device(args.device)
    task = init_clearml(args)
    tokenizer, encoder = load_encoder(args.model_path, device)
    datasets = []
    for dataset in (
        value.strip() for value in args.datasets.split(',') if value.strip()
    ):
        datasets.append(
            evaluate_dataset(
                dataset,
                args=args,
                tokenizer=tokenizer,
                encoder=encoder,
                device=device,
            )
        )
    result_gate = gate(datasets)
    if result_gate['stage_pass']:
        decision = 'authorize_dense_root_sparse_head_canary'
    elif result_gate['all_exact']:
        decision = 'stop_or_repair_representation_or_bound_cost'
    else:
        decision = 'repair_exact_engine_before_research'
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only',
        'datasets': datasets,
        'gate': result_gate,
    }
    json_path = args.output_dir / 'summary.json'
    markdown_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    markdown_path.write_text(render(payload), encoding='utf-8')
    if task is not None:
        task.upload_artifact('m1630-summary', artifact_object=str(json_path))
        task.close()
    log(f'decision={decision}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
