#!/usr/bin/env python3
"""Evaluate a frozen SPLADE vocabulary surface with exact block traversal."""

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
from scipy import sparse

from audit_m1520_ursi_posting_surface import (
    load_qrels,
    mean_fields,
    quality_metrics,
)
from build_m1520_ursi_codebook import TextRow, iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    init_clearml,
    resolve_device,
)
from research_sae_m1541_pooled_dense_posting_capacity import dense_rankings


SCHEMA = 'm1640_splade_engine_control_v2'


@dataclass(frozen=True)
class SparseSurface:
    row_ids: tuple[str, ...]
    matrix: sparse.csr_matrix


@dataclass(frozen=True)
class BlockMetadata:
    masks: dict[int, dict[int, int]]
    maxes: dict[int, dict[int, float]]
    counts: dict[int, dict[int, int]]
    bytes_estimate: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--model-revision', required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--dense-cache-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--document-batch-size', type=int, default=4)
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--block-size', type=int, default=64)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--engine-only', action='store_true')
    parser.add_argument('--clearml-project', default='II42/M1640')
    parser.add_argument('--clearml-task', default='m1640-splade-control')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1640a] {message}', flush=True)


def canonical_rows(
    rows: Sequence[TextRow],
    *,
    dataset: str,
    kind: str,
) -> list[TextRow]:
    prefix = f'beir15:{dataset}:{kind}:'
    return [
        TextRow(row_id=row.row_id.removeprefix(prefix), text=row.text)
        for row in rows
    ]


def source_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def batches(rows: Sequence[TextRow], size: int) -> Sequence[Sequence[TextRow]]:
    if size <= 0:
        raise ValueError('batch size must be positive')
    return [rows[offset:offset + size] for offset in range(0, len(rows), size)]


def load_splade(
    model_path: Path,
    device: Any,
    checkpoint: Path | None = None,
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(
        model_path,
        dtype=dtype,
        local_files_only=True,
    ).to(device).eval()
    if checkpoint is not None:
        payload = torch.load(
            checkpoint,
            map_location='cpu',
            weights_only=False,
        )
        load_checkpoint_payload(model, payload, checkpoint)
    return tokenizer, model


def load_checkpoint_payload(
    model: Any,
    payload: Mapping[str, Any],
    checkpoint: Path,
) -> str:
    """Load either a full model or an audited partial adapter checkpoint."""
    state_dict = payload.get('state_dict')
    if isinstance(state_dict, dict):
        model.load_state_dict(state_dict, strict=True)
        return 'full'

    partial_state = payload.get('trainable_state_dict')
    if not isinstance(partial_state, dict) or not partial_state:
        raise ValueError(
            f'checkpoint lacks state_dict or trainable_state_dict: {checkpoint}'
        )
    model_state = model.state_dict()
    unexpected = sorted(set(partial_state) - set(model_state))
    if unexpected:
        raise ValueError(
            f'partial checkpoint has unexpected keys: {unexpected[:5]}'
        )
    mismatched = sorted(
        name
        for name, value in partial_state.items()
        if tuple(value.shape) != tuple(model_state[name].shape)
    )
    if mismatched:
        raise ValueError(
            f'partial checkpoint has shape mismatches: {mismatched[:5]}'
        )
    incompatible = model.load_state_dict(partial_state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            'partial checkpoint load returned unexpected keys: '
            f'{incompatible.unexpected_keys[:5]}'
        )
    return 'partial'


def encode_sparse_rows(
    rows: Sequence[TextRow],
    *,
    tokenizer: Any,
    model: Any,
    device: Any,
    batch_size: int,
    max_length: int,
) -> SparseSurface:
    import torch

    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    indptr = [0]
    vocab_size = int(model.config.vocab_size)
    with torch.inference_mode():
        for batch in batches(rows, batch_size):
            encoded = tokenizer(
                [row.text for row in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt',
            ).to(device)
            logits = model(**encoded).logits
            logits.relu_().log1p_()
            mask = encoded['attention_mask'].unsqueeze(-1).bool()
            logits.masked_fill_(~mask, 0.0)
            pooled = logits.amax(dim=1).float().cpu()
            pooled[:, tokenizer.all_special_ids] = 0.0
            for row in pooled:
                active = torch.nonzero(row > 0.0, as_tuple=False).flatten()
                row_values = row[active]
                indices.append(active.numpy().astype(np.int32, copy=False))
                values.append(row_values.numpy().astype(np.float32, copy=False))
                indptr.append(indptr[-1] + len(active))
    all_indices = (
        np.concatenate(indices) if indices else np.empty(0, dtype=np.int32)
    )
    all_values = (
        np.concatenate(values) if values else np.empty(0, dtype=np.float32)
    )
    matrix = sparse.csr_matrix(
        (
            all_values,
            all_indices,
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(rows), vocab_size),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return SparseSurface(
        row_ids=tuple(row.row_id for row in rows),
        matrix=matrix,
    )


def cache_manifest(
    *,
    input_path: Path,
    qrels_path: Path,
    model_path: Path,
    checkpoint: Path | None,
    kind: str,
    max_length: int,
) -> dict[str, Any]:
    weight_path = model_path / 'model.safetensors'
    if not weight_path.is_file():
        weight_path = model_path / 'pytorch_model.bin'
    manifest = {
        'schema': f'{SCHEMA}_cache_v1',
        'kind': kind,
        'input': source_signature(input_path),
        'qrels': source_signature(qrels_path),
        'model_config': source_signature(model_path / 'config.json'),
        'model_weights': source_signature(weight_path),
        'max_length': max_length,
        'zero_special_token_dimensions': True,
    }
    if checkpoint is not None:
        manifest['checkpoint'] = source_signature(checkpoint)
    return manifest


def load_or_encode_surface(
    dataset: str,
    *,
    kind: str,
    rows: Sequence[TextRow],
    input_path: Path,
    qrels_path: Path,
    args: argparse.Namespace,
    tokenizer: Any,
    model: Any,
    device: Any,
) -> SparseSurface:
    max_length = (
        args.document_max_length
        if kind == 'documents'
        else args.query_max_length
    )
    batch_size = (
        args.document_batch_size
        if kind == 'documents'
        else args.query_batch_size
    )
    manifest = cache_manifest(
        input_path=input_path,
        qrels_path=qrels_path,
        model_path=args.model_path,
        checkpoint=args.checkpoint,
        kind=kind,
        max_length=max_length,
    )
    path = args.cache_dir / f'{dataset}.{kind}.npz'
    manifest_path = args.cache_dir / f'{dataset}.{kind}.manifest.json'
    if path.is_file() and manifest_path.is_file():
        actual = json.loads(manifest_path.read_text(encoding='utf-8'))
        if actual == manifest:
            matrix = sparse.load_npz(path).tocsr()
            if matrix.shape[0] != len(rows):
                raise RuntimeError(f'cache row mismatch: {path}')
            log(f'validated cache dataset={dataset} kind={kind}')
            return SparseSurface(
                row_ids=tuple(row.row_id for row in rows),
                matrix=matrix,
            )
    log(f'encoding dataset={dataset} kind={kind} rows={len(rows)}')
    surface = encode_sparse_rows(
        rows,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.npz')
    sparse.save_npz(temporary, surface.matrix, compressed=True)
    temporary.replace(path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return surface


def build_block_metadata(
    documents: sparse.csc_matrix,
    *,
    block_size: int,
) -> BlockMetadata:
    if block_size <= 0 or block_size > 64:
        raise ValueError('block size must be in [1, 64]')
    masks: dict[int, dict[int, int]] = {}
    maxes: dict[int, dict[int, float]] = {}
    counts: dict[int, dict[int, int]] = {}
    entries = 0
    for term in np.flatnonzero(np.diff(documents.indptr)).tolist():
        start = int(documents.indptr[term])
        end = int(documents.indptr[term + 1])
        term_masks: dict[int, int] = defaultdict(int)
        term_maxes: dict[int, float] = {}
        term_counts: dict[int, int] = defaultdict(int)
        for document, impact in zip(
            documents.indices[start:end].tolist(),
            documents.data[start:end].tolist(),
            strict=True,
        ):
            block = int(document) // block_size
            offset = int(document) % block_size
            value = float(impact)
            term_masks[block] |= 1 << offset
            term_counts[block] += 1
            term_maxes[block] = max(term_maxes.get(block, 0.0), value)
        masks[term] = dict(term_masks)
        maxes[term] = term_maxes
        counts[term] = dict(term_counts)
        entries += len(term_masks)
    return BlockMetadata(
        masks=masks,
        maxes=maxes,
        counts=counts,
        bytes_estimate=entries * 16,
    )


def mask_to_bool(mask: int, *, block_size: int) -> np.ndarray:
    shifts = np.arange(block_size, dtype=np.uint64)
    return ((np.uint64(mask) >> shifts) & np.uint64(1)).astype(bool)


def ranking_ids(
    row_ids: Sequence[str],
    scores: np.ndarray,
    *,
    limit: int,
    candidates: np.ndarray | None = None,
) -> list[str]:
    if candidates is None:
        candidates = np.arange(len(row_ids), dtype=np.int64)
    order = sorted(
        candidates.tolist(),
        key=lambda index: (-float(scores[index]), row_ids[index]),
    )[:limit]
    return [row_ids[index] for index in order]


def sparse_dot_scores(
    documents: sparse.csr_matrix,
    query: sparse.csr_matrix,
) -> np.ndarray:
    return (documents @ query.T).toarray().reshape(-1)


def exact_block_query(
    row_ids: Sequence[str],
    documents: sparse.csc_matrix,
    metadata: BlockMetadata,
    query: sparse.csr_matrix,
    exact_scores: np.ndarray,
    *,
    top_k: int,
    block_size: int,
    epsilon: float = 1.0e-9,
) -> tuple[list[str], dict[str, float], np.ndarray]:
    block_count = math.ceil(len(row_ids) / block_size)
    upper_arrays = {
        block: np.zeros(block_size, dtype=np.float64)
        for block in range(block_count)
    }
    decoded_by_block: dict[int, int] = defaultdict(int)
    word_ops = 0
    full_postings = 0
    active_terms = 0
    mask_cache: dict[int, np.ndarray] = {}
    for term, query_value in zip(
        query.indices.tolist(),
        query.data.tolist(),
        strict=True,
    ):
        term_masks = metadata.masks.get(int(term))
        if not term_masks:
            continue
        active_terms += 1
        posting_count = int(
            documents.indptr[term + 1] - documents.indptr[term]
        )
        full_postings += posting_count
        for block, mask in term_masks.items():
            word_ops += 1
            decoded_by_block[block] += metadata.counts[int(term)][block]
            bits = mask_cache.get(mask)
            if bits is None:
                bits = mask_to_bool(mask, block_size=block_size)
                mask_cache[mask] = bits
            upper_arrays[block][bits] += (
                float(query_value) * metadata.maxes[int(term)][block]
            )
    ranked_blocks = sorted(
        (
            (block, float(values.max()))
            for block, values in upper_arrays.items()
        ),
        key=lambda item: (-item[1], item[0]),
    )
    opened: list[int] = []
    opened_blocks = 0
    decoded_postings = 0
    threshold = float('-inf')
    ratios = []
    for offset, (block, upper) in enumerate(ranked_blocks):
        if threshold != float('-inf') and upper < threshold - epsilon:
            skipped_blocks = len(ranked_blocks) - offset
            break
        start = block * block_size
        end = min(start + block_size, len(row_ids))
        opened.extend(range(start, end))
        opened_blocks += 1
        decoded_postings += decoded_by_block.get(block, 0)
        exact_max = max(float(exact_scores[start:end].max()), 0.0)
        if exact_max > 0.0:
            ratios.append(upper / exact_max)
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
    ranking = ranking_ids(
        row_ids,
        exact_scores,
        limit=top_k,
        candidates=opened_array,
    )
    return ranking, {
        'active_terms': float(active_terms),
        'block_count': float(block_count),
        'opened_blocks': float(opened_blocks),
        'skipped_blocks': float(skipped_blocks),
        'skip_block_ratio': skipped_blocks / max(block_count, 1),
        'documents_finalized': float(len(opened)),
        'documents_finalized_ratio': len(opened) / max(len(row_ids), 1),
        'full_postings': float(full_postings),
        'decoded_postings': float(decoded_postings),
        'decoded_full_ratio': decoded_postings / max(full_postings, 1),
        'bitset_word_ops': float(word_ops),
        'bitset_word_full_ratio': word_ops / max(full_postings, 1),
        'bound_upper_exact_ratio': (
            statistics.fmean(ratios) if ratios else 0.0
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


def sparse_stats(surface: SparseSurface) -> dict[str, float]:
    nnz = np.diff(surface.matrix.indptr)
    csc = surface.matrix.tocsc()
    df = np.diff(csc.indptr)
    nonzero_df = df[df > 0]
    return {
        'rows': float(surface.matrix.shape[0]),
        'dimensions': float(surface.matrix.shape[1]),
        'total_nonzero': float(surface.matrix.nnz),
        'mean_nonzero': float(nnz.mean()) if len(nnz) else 0.0,
        'p95_nonzero': (
            float(np.quantile(nnz, 0.95)) if len(nnz) else 0.0
        ),
        'active_dimensions': float(len(nonzero_df)),
        'max_df_ratio': (
            float(nonzero_df.max() / len(nnz))
            if len(nonzero_df) and len(nnz)
            else 0.0
        ),
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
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
    return {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in rows[0]
    }


def metric_ratio(value: float, baseline: float) -> float:
    if baseline <= 0.0:
        return float(value >= baseline)
    return value / baseline


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    model: Any,
    device: Any,
) -> dict[str, Any]:
    started = time.monotonic()
    dataset_root = args.data_root / dataset
    qrels_path = args.reference_root / dataset / 'quality_qrels.json'
    qrels = load_qrels(qrels_path, dataset)
    document_path = dataset_root / 'documents.jsonl'
    query_path = dataset_root / 'queries.jsonl'
    documents = canonical_rows(
        list(iter_text_rows(document_path, allow_empty=True)),
        dataset=dataset,
        kind='d',
    )
    query_rows = canonical_rows(
        list(iter_text_rows(query_path)),
        dataset=dataset,
        kind='q',
    )
    queries = [row for row in query_rows if row.row_id in qrels]
    document_surface = load_or_encode_surface(
        dataset,
        kind='documents',
        rows=documents,
        input_path=document_path,
        qrels_path=qrels_path,
        args=args,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )
    query_surface = load_or_encode_surface(
        dataset,
        kind='queries',
        rows=queries,
        input_path=query_path,
        qrels_path=qrels_path,
        args=args,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )
    dense = None
    if not args.engine_only:
        dense_payload = np.load(
            args.dense_cache_dir / f'{dataset}.npz',
            allow_pickle=False,
        )
        if dense_payload['documents'].shape[0] != len(documents):
            raise RuntimeError(f'dense document cache mismatch: {dataset}')
        if dense_payload['queries'].shape[0] != len(queries):
            raise RuntimeError(f'dense query cache mismatch: {dataset}')
        dense = dense_rankings(
            dense_payload['documents'],
            dense_payload['queries'],
            document_surface.row_ids,
            limit=args.candidate_k,
        )
    document_csc = document_surface.matrix.tocsc()
    metadata = build_block_metadata(
        document_csc,
        block_size=args.block_size,
    )
    dense_rows = []
    splade_rows = []
    block_rows = []
    costs = []
    touch_ratios = []
    parity = 0
    for offset, query_id in enumerate(query_surface.row_ids):
        query = query_surface.matrix.getrow(offset)
        exact_scores = sparse_dot_scores(document_surface.matrix, query)
        full_ranking = ranking_ids(
            document_surface.row_ids,
            exact_scores,
            limit=args.candidate_k,
        )
        touched_indices = np.flatnonzero(exact_scores > 0.0)
        touched_ids = {
            document_surface.row_ids[index]
            for index in touched_indices.tolist()
        }
        block_ranking, cost, opened = exact_block_query(
            document_surface.row_ids,
            document_csc,
            metadata,
            query,
            exact_scores,
            top_k=args.top_k,
            block_size=args.block_size,
        )
        parity += int(block_ranking == full_ranking[:args.top_k])
        dense_row = dense[offset] if dense is not None else []
        qrel = qrels[query_id]
        if dense is not None:
            dense_rows.append(
                {
                    'quality': quality_metrics(
                        dense_row,
                        set(dense_row),
                        qrel,
                    ),
                    'dense_overlap_at_10': 1.0,
                    'dense_overlap_at_100': 1.0,
                }
            )
        splade_rows.append(
            {
                'quality': quality_metrics(
                    full_ranking,
                    touched_ids,
                    qrel,
                ),
                'dense_overlap_at_10': fixed_overlap(
                    full_ranking, dense_row, 10
                ),
                'dense_overlap_at_100': fixed_overlap(
                    full_ranking, dense_row, 100
                ),
            }
        )
        block_rows.append(
            {
                'quality': quality_metrics(
                    block_ranking,
                    {
                        document_surface.row_ids[index]
                        for index in opened.tolist()
                    },
                    qrel,
                ),
                'dense_overlap_at_10': fixed_overlap(
                    block_ranking, dense_row, 10
                ),
                'dense_overlap_at_100': fixed_overlap(
                    block_ranking, dense_row, 100
                ),
            }
        )
        touch_ratios.append(len(touched_indices) / max(len(documents), 1))
        costs.append(cost)
    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(queries),
        'elapsed_seconds': time.monotonic() - started,
        'document_surface': sparse_stats(document_surface),
        'query_surface': sparse_stats(query_surface),
        'mean_touched_document_ratio': statistics.fmean(touch_ratios),
        'metadata_bytes_estimate': metadata.bytes_estimate,
        'metadata_bytes_per_document': (
            metadata.bytes_estimate / max(len(documents), 1)
        ),
        'parity_queries': parity,
        'parity_ratio': parity / max(len(queries), 1),
        'dense': summarize_rows(dense_rows) if dense_rows else None,
        'splade': summarize_rows(splade_rows),
        'block64': summarize_rows(block_rows),
        'cost': summarize_cost(costs),
    }


def gate(
    datasets: Sequence[Mapping[str, Any]],
    *,
    engine_only: bool,
) -> dict[str, Any]:
    rows = []
    for dataset in datasets:
        splade = dataset['splade']['quality']
        if engine_only:
            representation = True
        else:
            dense = dataset['dense']['quality']
            representation = (
                metric_ratio(
                    splade['recall_at_100'], dense['recall_at_100']
                ) >= 0.85
                and metric_ratio(
                    splade['ndcg_at_10'], dense['ndcg_at_10']
                ) >= 0.85
            )
        exact = dataset['parity_ratio'] == 1.0
        metadata = dataset['cost']['bitset_word_full_ratio'] <= 0.30
        traversal = (
            not engine_only
            or dataset['cost']['decoded_full_ratio'] <= 0.60
        )
        rows.append(
            {
                'dataset': dataset['dataset'],
                'representation_pass': representation,
                'exact_engine_pass': exact,
                'metadata_work_pass': metadata,
                'traversal_cost_pass': traversal,
                'pass': representation and exact and metadata and traversal,
            }
        )
    return {
        'datasets': rows,
        'authorize_full_fiqa': bool(rows) and all(row['pass'] for row in rows),
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1640 SPLADE Engine Control',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Dataset | Surface | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        surfaces = ('splade', 'block64')
        if dataset['dense'] is not None:
            surfaces = ('dense',) + surfaces
        for surface in surfaces:
            row = dataset[surface]
            lines.append(
                f"| {dataset['dataset']} | {surface} | "
                f"{row['quality']['ndcg_at_10']:.6f} | "
                f"{row['quality']['map_at_100']:.6f} | "
                f"{row['quality']['recall_at_100']:.6f} | "
                f"{row['quality']['mrr_at_20']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} |"
            )
    lines.extend(
        [
            '',
            '| Dataset | Doc nnz | Query nnz | Max DF | Touch | Parity | Decoded/full | Word/full | Finalized |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset in payload['datasets']:
        cost = dataset['cost']
        lines.append(
            f"| {dataset['dataset']} | "
            f"{dataset['document_surface']['mean_nonzero']:.1f} | "
            f"{dataset['query_surface']['mean_nonzero']:.1f} | "
            f"{dataset['document_surface']['max_df_ratio']:.6f} | "
            f"{dataset['mean_touched_document_ratio']:.6f} | "
            f"{dataset['parity_ratio']:.6f} | "
            f"{cost['decoded_full_ratio']:.6f} | "
            f"{cost['bitset_word_full_ratio']:.6f} | "
            f"{cost['documents_finalized_ratio']:.6f} |"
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
    tokenizer, model = load_splade(
        args.model_path,
        device,
        args.checkpoint,
    )
    datasets = []
    for dataset in (
        value.strip() for value in args.datasets.split(',') if value.strip()
    ):
        datasets.append(
            evaluate_dataset(
                dataset,
                args=args,
                tokenizer=tokenizer,
                model=model,
                device=device,
            )
        )
    result_gate = gate(datasets, engine_only=args.engine_only)
    if result_gate['authorize_full_fiqa'] and args.engine_only:
        decision = 'authorize_vocabulary_transfer_capacity_audit'
    elif result_gate['authorize_full_fiqa']:
        decision = 'authorize_full_fiqa_engine_control'
    else:
        decision = 'stop_before_dense_root_training'
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'model_id': args.model_id,
        'model_revision': args.model_revision,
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
        task.upload_artifact('m1640-summary', artifact_object=str(json_path))
        task.close()
    log(f'decision={decision}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
