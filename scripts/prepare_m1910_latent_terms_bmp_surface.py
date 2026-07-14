#!/usr/bin/env python3
"""Compile a frozen Latent Terms checkpoint into BMP-ready BM25 surfaces."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse

from audit_m1520_ursi_posting_surface import (
    file_signature,
    load_qrels,
    mean_fields,
    quality_metrics,
)
from build_m1520_ursi_codebook import TextRow, batched, iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    LatentTermsSAE,
    non_special_states,
    resolve_device,
)


SCHEMA = 'm1910_latent_terms_bmp_surface_v1'
LOCKED_K1 = 8.0
LOCKED_B = 0.7
LOCKED_LATENT_DIMS = 32_768
LOCKED_ACTIVE_K = 16


def canonicalize_text_rows(
    rows: Sequence[TextRow],
    *,
    dataset: str,
    kind: str,
) -> list[TextRow]:
    if kind not in {'d', 'q'}:
        raise ValueError(f'unsupported BEIR row kind: {kind}')
    prefix = f'beir15:{dataset}:{kind}:'
    return [
        TextRow(row_id=row.row_id.removeprefix(prefix), text=row.text)
        for row in rows
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dataset', default='fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--hidden-batch-size', type=int, default=16)
    parser.add_argument('--token-batch-size', type=int, default=512)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-k1', type=float, default=LOCKED_K1)
    parser.add_argument('--bm25-b', type=float, default=LOCKED_B)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--progress-every', type=int, default=1000)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1910] {message}', flush=True)


def load_checkpoint(
    path: Path,
    *,
    input_dim: int,
    device: torch.device,
) -> tuple[LatentTermsSAE, Mapping[str, Any]]:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    config = payload.get('config')
    state_dict = payload.get('state_dict')
    if not isinstance(config, Mapping) or not isinstance(state_dict, Mapping):
        raise ValueError(f'invalid M1540 checkpoint: {path}')
    latent_dims = int(config['latent_dims'])
    active_k = int(config['active_k'])
    if latent_dims != LOCKED_LATENT_DIMS or active_k != LOCKED_ACTIVE_K:
        raise ValueError(
            'M1910 requires the frozen M1540 32768/TopK16 checkpoint'
        )
    model = LatentTermsSAE(
        input_dim=input_dim,
        latent_dims=latent_dims,
        active_k=active_k,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, config


def load_encoder(
    model_path: Path,
    device: torch.device,
) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    model = AutoModel.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=dtype,
    ).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


@torch.no_grad()
def encode_sparse_rows(
    rows: Sequence[TextRow],
    *,
    kind: str,
    tokenizer: Any,
    encoder: Any,
    sae: LatentTermsSAE,
    device: torch.device,
    hidden_batch_size: int,
    token_batch_size: int,
    max_length: int,
    query_prefix: str,
    progress_every: int,
) -> sparse.csr_matrix:
    if kind not in {'document', 'query'}:
        raise ValueError(f'unsupported row kind: {kind}')
    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    indptr = [0]
    completed = 0
    for batch in batched(rows, hidden_batch_size):
        texts = [row.text for row in batch]
        if kind == 'query':
            texts = [f'{query_prefix}{text}' for text in texts]
        hidden, valid, _dense = non_special_states(
            texts,
            tokenizer=tokenizer,
            model=encoder,
            device=device,
            max_length=max_length,
        )
        for row_index in range(len(batch)):
            states = hidden[row_index][valid[row_index]]
            pooled: dict[int, float] = {}
            for offset in range(0, len(states), token_batch_size):
                atom_values, atom_indices = sae.encode_topk(
                    states[offset:offset + token_batch_size].float()
                )
                for token_values, token_indices in zip(
                    atom_values.cpu().tolist(),
                    atom_indices.cpu().tolist(),
                    strict=True,
                ):
                    for atom, value in zip(
                        token_indices,
                        token_values,
                        strict=True,
                    ):
                        pooled[int(atom)] = pooled.get(int(atom), 0.0) + float(
                            value
                        )
            ordered = sorted(
                (atom, math.sqrt(value))
                for atom, value in pooled.items()
                if value > 0.0
            )
            indices.append(
                np.asarray([atom for atom, _value in ordered], dtype=np.int32)
            )
            values.append(
                np.asarray([value for _atom, value in ordered], dtype=np.float32)
            )
            indptr.append(indptr[-1] + len(ordered))
        completed += len(batch)
        if completed % progress_every < len(batch) or completed == len(rows):
            log(f'encoded kind={kind} rows={completed}/{len(rows)}')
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
        shape=(len(rows), LOCKED_LATENT_DIMS),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return matrix


def bm25_document_impacts(
    raw_documents: sparse.csr_matrix,
    *,
    k1: float,
    b: float,
) -> tuple[sparse.csr_matrix, dict[str, Any]]:
    if raw_documents.nnz == 0:
        raise ValueError('document surface is empty')
    document_count = raw_documents.shape[0]
    frequencies = np.diff(raw_documents.tocsc().indptr).astype(np.float64)
    idf = np.log1p(
        (document_count - frequencies + 0.5) / (frequencies + 0.5)
    )
    lengths = np.asarray(raw_documents.sum(axis=1)).reshape(-1)
    average_length = float(np.mean(lengths))
    length_norm = 1.0 - b + b * lengths / max(average_length, 1.0e-12)
    impacts = raw_documents.copy().astype(np.float32)
    row_counts = np.diff(impacts.indptr)
    denominators = impacts.data + k1 * np.repeat(length_norm, row_counts)
    impacts.data = (
        idf[impacts.indices]
        * impacts.data
        * (k1 + 1.0)
        / denominators
    ).astype(np.float32)
    impacts.eliminate_zeros()
    return impacts, {
        'document_count': document_count,
        'average_length': average_length,
        'mean_nonzero': raw_documents.nnz / max(document_count, 1),
        'max_df_ratio': float(frequencies.max(initial=0.0) / document_count),
        'idf_min': float(idf.min(initial=0.0)),
        'idf_max': float(idf.max(initial=0.0)),
    }


def prune_high_df(
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    *,
    fraction: float,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    if not 0.0 <= fraction < 1.0:
        raise ValueError('prune fraction must be in [0, 1)')
    count = int(math.floor(documents.shape[1] * fraction))
    if count == 0:
        return documents.copy(), queries.copy(), np.empty(0, dtype=np.int32)
    frequencies = np.diff(documents.tocsc().indptr)
    order = np.lexsort((np.arange(len(frequencies)), -frequencies))
    removed = np.sort(order[:count].astype(np.int32, copy=False))
    keep = np.ones(documents.shape[1], dtype=np.float32)
    keep[removed] = 0.0
    diagonal = sparse.diags(keep, format='csr')
    pruned_documents = (documents @ diagonal).tocsr()
    pruned_queries = (queries @ diagonal).tocsr()
    pruned_documents.eliminate_zeros()
    pruned_queries.eliminate_zeros()
    return pruned_documents, pruned_queries, removed


def rank_sparse(
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    document_ids: Sequence[str],
    *,
    candidate_k: int,
) -> list[list[str]]:
    rankings: list[list[str]] = []
    id_array = np.asarray(document_ids)
    for offset in range(queries.shape[0]):
        scores = (documents @ queries.getrow(offset).T).toarray().reshape(-1)
        order = np.lexsort((id_array, -scores))[:candidate_k]
        rankings.append([document_ids[int(index)] for index in order])
    return rankings


def evaluate_quality(
    query_ids: Sequence[str],
    rankings: Sequence[Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    rows = [
        quality_metrics(ranking, set(ranking), qrels[query_id])
        for query_id, ranking in zip(query_ids, rankings, strict=True)
    ]
    return mean_fields(rows)


def write_surface(
    name: str,
    *,
    raw_documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    document_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    output_dir: Path,
    candidate_k: int,
    k1: float,
    b: float,
    removed: np.ndarray,
) -> dict[str, Any]:
    documents, statistics = bm25_document_impacts(
        raw_documents,
        k1=k1,
        b=b,
    )
    rankings = rank_sparse(
        documents,
        queries,
        document_ids,
        candidate_k=candidate_k,
    )
    quality = evaluate_quality(query_ids, rankings, qrels)
    surface_dir = output_dir / name
    surface_dir.mkdir(parents=True, exist_ok=False)
    sparse.save_npz(surface_dir / 'fiqa.documents.npz', documents, compressed=True)
    sparse.save_npz(surface_dir / 'fiqa.queries.npz', queries, compressed=True)
    (surface_dir / 'fiqa.document_ids.txt').write_text(
        '\n'.join(document_ids) + '\n',
        encoding='utf-8',
    )
    (surface_dir / 'fiqa.query_ids.txt').write_text(
        '\n'.join(query_ids) + '\n',
        encoding='utf-8',
    )
    (surface_dir / 'fiqa.quality_qrels.json').write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    reference = {
        'schema': f'{SCHEMA}_float_reference_v1',
        'surface': name,
        'datasets': [
            {
                'dataset': 'fiqa',
                'splade': {'quality': quality},
            }
        ],
    }
    (surface_dir / 'float_reference.json').write_text(
        json.dumps(reference, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return {
        'name': name,
        'quality': quality,
        'documents': {
            **statistics,
            'nonzeros': int(documents.nnz),
        },
        'queries': {
            'mean_nonzero': queries.nnz / max(queries.shape[0], 1),
            'nonzeros': int(queries.nnz),
        },
        'removed_features': removed.tolist(),
        'path': str(surface_dir.resolve()),
    }


def validate_args(args: argparse.Namespace) -> None:
    if args.dataset != 'fiqa':
        raise ValueError('M1910 is locked to complete official FiQA')
    if args.bm25_k1 != LOCKED_K1 or args.bm25_b != LOCKED_B:
        raise ValueError('M1910 BM25 parameters are locked to k1=8,b=0.7')
    if args.candidate_k != 1000:
        raise ValueError('M1910 candidate-k is locked to 1000')


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    device = resolve_device(args.device)
    tokenizer, encoder = load_encoder(args.model_path, device)
    sae, checkpoint_config = load_checkpoint(
        args.checkpoint,
        input_dim=int(encoder.config.hidden_size),
        device=device,
    )
    root = args.data_root / args.dataset
    documents_path = root / 'documents.input.jsonl'
    queries_path = root / 'queries.input.jsonl'
    documents = canonicalize_text_rows(
        list(iter_text_rows(documents_path, allow_empty=True)),
        dataset=args.dataset,
        kind='d',
    )
    all_queries = canonicalize_text_rows(
        list(iter_text_rows(queries_path)),
        dataset=args.dataset,
        kind='q',
    )
    qrels = load_qrels(root / 'quality_qrels.json', args.dataset)
    queries = [row for row in all_queries if row.row_id in qrels]
    if len(documents) != 57_638 or len(queries) != 648:
        raise ValueError(
            f'unexpected FiQA shape documents={len(documents)} '
            f'queries={len(queries)}'
        )
    log(f'encoding official FiQA documents={len(documents)} queries={len(queries)}')
    raw_documents = encode_sparse_rows(
        documents,
        kind='document',
        tokenizer=tokenizer,
        encoder=encoder,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        token_batch_size=args.token_batch_size,
        max_length=args.document_max_length,
        query_prefix=args.query_prefix,
        progress_every=args.progress_every,
    )
    raw_queries = encode_sparse_rows(
        queries,
        kind='query',
        tokenizer=tokenizer,
        encoder=encoder,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        token_batch_size=args.token_batch_size,
        max_length=args.query_max_length,
        query_prefix=args.query_prefix,
        progress_every=args.progress_every,
    )
    full = write_surface(
        'full',
        raw_documents=raw_documents,
        queries=raw_queries,
        document_ids=[row.row_id for row in documents],
        query_ids=[row.row_id for row in queries],
        qrels=qrels,
        output_dir=args.output_dir,
        candidate_k=args.candidate_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
        removed=np.empty(0, dtype=np.int32),
    )
    pruned_documents, pruned_queries, removed = prune_high_df(
        raw_documents,
        raw_queries,
        fraction=0.01,
    )
    prune1 = write_surface(
        'prune1',
        raw_documents=pruned_documents,
        queries=pruned_queries,
        document_ids=[row.row_id for row in documents],
        query_ids=[row.row_id for row in queries],
        qrels=qrels,
        output_dir=args.output_dir,
        candidate_k=args.candidate_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
        removed=removed,
    )
    payload = {
        'schema': SCHEMA,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'checkpoint_config': dict(checkpoint_config),
        'inputs': {
            'model_config': file_signature(args.model_path / 'config.json'),
            'checkpoint': file_signature(args.checkpoint),
            'documents': file_signature(documents_path),
            'queries': file_signature(queries_path),
            'qrels': file_signature(root / 'quality_qrels.json'),
        },
        'surface': {
            'documents': len(documents),
            'queries': len(queries),
            'latent_dims': LOCKED_LATENT_DIMS,
            'active_k': LOCKED_ACTIVE_K,
        },
        'surfaces': [full, prune1],
        'qrels_usage': 'evaluation_only_after_frozen_encoding',
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    log(f'wrote {args.output_dir / "summary.json"}')


if __name__ == '__main__':
    main()
