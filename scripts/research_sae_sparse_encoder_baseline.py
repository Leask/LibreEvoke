#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from research_sae_common import (
    LatentRecord,
    evaluate_rankings,
    latent_density_report,
    load_embedding_records,
    qrels_from_queries,
    render_summary_markdown,
    sparse_rankings,
    write_json,
    write_latent_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a SentenceTransformers SparseEncoder baseline.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--model',
        default='naver/splade-cocondenser-ensembledistil',
    )
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-active-dims', type=int, default=128)
    parser.add_argument('--score-mode', default='dot')
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def sparse_tensor_rows(value: Any) -> list[torch.Tensor]:
    if isinstance(value, list):
        return [item.coalesce().cpu() for item in value]
    if isinstance(value, np.ndarray):
        return [torch.tensor(row).to_sparse().coalesce() for row in value]
    if isinstance(value, torch.Tensor):
        tensor = value.cpu()
        if not tensor.is_sparse:
            tensor = tensor.to_sparse()
        tensor = tensor.coalesce()
        if tensor.dim() == 1:
            return [tensor]
        rows = []
        for index in range(tensor.shape[0]):
            rows.append(tensor[index].coalesce())
        return rows
    raise TypeError(f'Unsupported sparse encoder output: {type(value)!r}')


def tensor_to_latent(
    *,
    record_id: str,
    tensor: torch.Tensor,
    metadata: dict[str, Any],
) -> LatentRecord:
    tensor = tensor.coalesce()
    indices = tensor.indices()
    values = tensor.values()
    if indices.dim() == 2:
        dims = indices[-1].tolist()
    else:
        dims = indices.tolist()
    weights = [float(value) for value in values.tolist()]
    norm = float(torch.linalg.vector_norm(values).item()) if len(weights) else 0.0
    pairs = sorted(zip(dims, weights), key=lambda item: item[0])
    return LatentRecord(
        record_id=record_id,
        dimensions=[int(dim) for dim, _ in pairs],
        weights=[float(weight) for _, weight in pairs],
        norm=norm,
        metadata=metadata,
    )


def encode_latents(
    *,
    model: Any,
    texts: Sequence[str],
    record_ids: Sequence[str],
    batch_size: int,
    device: str,
    max_active_dims: int,
    query: bool,
) -> list[LatentRecord]:
    encode = model.encode_query if query else model.encode_document
    encoded = encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_tensor=True,
        convert_to_sparse_tensor=True,
        save_to_cpu=True,
        device=device,
        max_active_dims=max_active_dims,
    )
    return [
        tensor_to_latent(
            record_id=record_id,
            tensor=tensor,
            metadata={'query': query},
        )
        for record_id, tensor in zip(record_ids, sparse_tensor_rows(encoded))
    ]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from sentence_transformers import SparseEncoder
    except ImportError as exc:
        raise RuntimeError('sentence-transformers SparseEncoder is required') from exc

    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    model = SparseEncoder(
        args.model,
        device=args.device,
        max_active_dims=args.max_active_dims,
    )
    doc_latents = encode_latents(
        model=model,
        texts=[record.text for record in documents],
        record_ids=[record.record_id for record in documents],
        batch_size=args.batch_size,
        device=args.device,
        max_active_dims=args.max_active_dims,
        query=False,
    )
    query_latents = encode_latents(
        model=model,
        texts=[record.text for record in queries],
        record_ids=[record.record_id for record in queries],
        batch_size=args.batch_size,
        device=args.device,
        max_active_dims=args.max_active_dims,
        query=True,
    )
    rankings = sparse_rankings(
        doc_latents,
        query_latents,
        top_k=args.top_k,
        score_mode=args.score_mode,
    )
    qrels = qrels_from_queries(queries)
    metrics = {
        'config': {
            'model': args.model,
            'device': args.device,
            'max_active_dims': args.max_active_dims,
            'score_mode': args.score_mode,
        },
        'density': {
            'documents': latent_density_report(doc_latents),
            'queries': latent_density_report(query_latents),
        },
        'sparse_encoder': evaluate_rankings(
            rankings,
            qrels,
            ks=(20, args.top_k),
        ),
    }
    write_latent_records(args.output_dir / 'doc_latents.jsonl', doc_latents)
    write_latent_records(args.output_dir / 'query_latents.jsonl', query_latents)
    write_json(args.output_dir / 'sparse_encoder_metrics.json', metrics)
    render_summary_markdown(
        title='SparseEncoder Baseline Report',
        metrics=metrics,
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote SparseEncoder baseline -> {args.output_dir}')


if __name__ == '__main__':
    main()
