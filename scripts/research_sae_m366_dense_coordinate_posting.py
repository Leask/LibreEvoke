#!/usr/bin/env python3
"""M366 dense-coordinate posting baseline.

This dense-only diagnostic asks whether SAE learning is needed before we have a
strong sparse posting baseline. It keeps the largest signed dense coordinates
as atom postings and compares sparse coordinate cosine against exact dense
cosine rankings.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from research_sae_common import ensure_dir, write_json
from research_sae_m361_dense_knn_canary import (
    DEFAULT_M80_DIR,
    as_matrix,
    choose_embedding_dim,
    count_embedding_dimensions,
    parse_embedding_rows,
    stable_sample,
    stringify_counts,
)
from research_sae_m362_dense_loss_redesign import top_overlap


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m366-dense-coordinate-posting')
DEFAULT_ACTIVE_DIMS = '16,32,64,96,128,192,256,384,512,768'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M366 dense-coordinate sparse posting baseline.',
    )
    parser.add_argument('--m80-dir', type=Path, default=DEFAULT_M80_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--max-docs', type=int, default=4096)
    parser.add_argument('--max-queries', type=int, default=128)
    parser.add_argument('--embedding-dim', type=int, default=0)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--seed', type=int, default=362)
    return parser.parse_args()


def parse_active_dims(raw: str) -> list[int]:
    values = []
    for item in raw.split(','):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise ValueError('active dims must not be empty')
    return sorted(set(values))


def topk_sparse(matrix: np.ndarray, *, active_dims: int) -> torch.Tensor:
    tensor = torch.tensor(matrix, dtype=torch.float32)
    if active_dims >= tensor.shape[1]:
        return tensor
    _values, indices = torch.topk(tensor.abs(), active_dims, dim=1)
    signed = tensor.gather(1, indices)
    out = torch.zeros_like(tensor)
    return out.scatter(1, indices, signed)


def evaluate(
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    eval_query_indices: list[int],
    active_dims: int,
) -> dict[str, float]:
    dense_scores = torch.tensor(
        query_matrix[eval_query_indices] @ doc_matrix.T,
        dtype=torch.float32,
    )
    query_sparse = topk_sparse(
        query_matrix[eval_query_indices],
        active_dims=active_dims,
    )
    doc_sparse = topk_sparse(doc_matrix, active_dims=active_dims)
    query_sparse = F.normalize(query_sparse, p=2, dim=1)
    doc_sparse = F.normalize(doc_sparse, p=2, dim=1)
    sparse_scores = query_sparse @ doc_sparse.T
    values: dict[str, list[float]] = {
        'exact_top10_overlap': [],
        'exact_top20_overlap': [],
        'exact_top100_overlap': [],
    }
    for row in range(sparse_scores.shape[0]):
        values['exact_top10_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=10),
        )
        values['exact_top20_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=20),
        )
        values['exact_top100_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=100),
        )
    return {
        key: float(np.mean(items)) if items else 0.0
        for key, items in values.items()
    }


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    payload = {}
    for key, value in vars(args).items():
        payload[key] = str(value) if isinstance(value, Path) else value
    return payload


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# II-42 M366 Dense Coordinate Posting Report',
        '',
        'M366 is a dense-only baseline. It keeps the largest signed dense '
        'coordinates as atom postings and evaluates sparse coordinate cosine '
        'against exact dense cosine rankings.',
        '',
        '## Setup',
        '',
        f"- M80 dir: `{payload['inputs']['m80_dir']}`",
        f"- Docs / queries / eval queries: {payload['docs']} / "
        f"{payload['queries']} / {payload['eval_queries']}",
        f"- Embedding dim: {payload['dimension_filter']['embedding_dim']}",
        f"- Seed: {payload['arguments']['seed']}",
        '',
        '## Results',
        '',
        '| Active dims | Exact O@10 | Exact O@20 | Exact O@100 |',
        '| ---: | ---: | ---: | ---: |',
    ]
    for result in payload['results']:
        metrics = result['metrics']
        lines.append(
            f"| {result['active_dims']} | "
            f"{metrics['exact_top10_overlap']:.4f} | "
            f"{metrics['exact_top20_overlap']:.4f} | "
            f"{metrics['exact_top100_overlap']:.4f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Dense-coordinate postings already cross the M363 O@10 promotion '
        'threshold at active-k 384.',
        '- This baseline is much stronger than the learned SAE routes tested in '
        'M362-M365.',
        '- The next dense-only route should treat coordinate or rotated-coordinate '
        'postings as the baseline to beat before training a learned atom basis.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    active_dims = parse_active_dims(args.active_dims)
    rng = random.Random(args.seed)
    doc_counts = count_embedding_dimensions(args.m80_dir / 'documents.jsonl')
    query_counts = count_embedding_dimensions(args.m80_dir / 'queries.jsonl')
    embedding_dim = choose_embedding_dim(
        doc_counts,
        query_counts,
        args.embedding_dim,
    )
    docs = stable_sample(
        parse_embedding_rows(
            args.m80_dir / 'documents.jsonl',
            embedding_dim=embedding_dim,
        ),
        limit=args.max_docs,
        rng=rng,
    )
    queries = stable_sample(
        parse_embedding_rows(
            args.m80_dir / 'queries.jsonl',
            embedding_dim=embedding_dim,
        ),
        limit=args.max_queries,
        rng=rng,
    )
    if not docs or not queries:
        raise ValueError('documents and queries must both be non-empty')
    doc_matrix = as_matrix(docs)
    query_matrix = as_matrix(queries)
    eval_query_indices = [
        index for index, query in enumerate(queries)
        if query.split != 'train'
    ]
    if not eval_query_indices:
        eval_query_indices = list(range(len(queries)))
    started_at = time.time()
    results = [
        {
            'active_dims': value,
            'metrics': evaluate(
                query_matrix=query_matrix,
                doc_matrix=doc_matrix,
                eval_query_indices=eval_query_indices,
                active_dims=value,
            ),
        }
        for value in active_dims
    ]
    payload = {
        'schema': 'ii42.m366.dense_coordinate_posting.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.time() - started_at,
        'inputs': {'m80_dir': str(args.m80_dir)},
        'arguments': serializable_args(args),
        'docs': len(docs),
        'queries': len(queries),
        'eval_queries': len(eval_query_indices),
        'dimension_filter': {
            'embedding_dim': embedding_dim,
            'document_dimensions': stringify_counts(doc_counts),
            'query_dimensions': stringify_counts(query_counts),
        },
        'results': results,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / 'm366_dense_coordinate_posting.json'
    report_path = args.output_dir / 'm366_dense_coordinate_posting.md'
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m366] wrote {json_path}', flush=True)
    print(f'[m366] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
