#!/usr/bin/env python3
"""Compare M320 atom-only rankings against exact dense rankings.

This is the M361A representation-fidelity export. It intentionally avoids
BM25, IDF, scorer, and qrel reranking. The only comparison is:

    dense hidden-mean cosine top-k vs pooled atom-vector top-k
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from research_sae_common import ensure_dir, write_json
from research_sae_m1020_token_hidden_posting_sae import (
    TopKTokenSAE,
    hidden_state_batches,
    load_hf_model,
    load_qrels,
    load_rows,
    normalize_rows,
    resolve_device,
    text_of,
)


DEFAULT_DATASETS_ROOT = (
    Path('/Volumes/Betty/Tmp')
    / 'ii42-m1000'
    / 'official-unified-v1'
    / 'all-test'
)
DEFAULT_CHECKPOINT = (
    Path('/Volumes/Betty/Tmp')
    / 'm320_nfcorpus_scifact_seed1050_admission_prior005.pt'
)
DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m361-atom-dense-overlap')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M361A exact dense-vs-atom overlap export.',
    )
    parser.add_argument('--datasets-root', type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument('--dataset', action='append', default=[])
    parser.add_argument('--checkpoint-path', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--model-id',
        default='perplexity-ai/pplx-embed-v1-0.6B',
    )
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=361)
    parser.add_argument('--max-docs-per-dataset', type=int, default=0)
    parser.add_argument('--max-queries-per-dataset', type=int, default=64)
    parser.add_argument('--hidden-batch-size', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--doc-post-active-k', type=int, default=96)
    parser.add_argument('--query-post-active-k', type=int, default=80)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def stable_sample(
    rows: Sequence[dict[str, Any]],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    values = list(rows)
    if limit <= 0 or len(values) <= limit:
        return values
    rng = random.Random(seed)
    indices = list(range(len(values)))
    rng.shuffle(indices)
    return [values[index] for index in sorted(indices[:limit])]


def load_checkpoint(path: Path, device: torch.device) -> TopKTokenSAE:
    payload = torch.load(path, map_location='cpu')
    model = TopKTokenSAE(
        input_dim=int(payload['input_dim']),
        latent_dims=int(payload['latent_dims']),
        active_k=int(payload['active_k']),
    )
    model.load_state_dict(payload['state_dict'])
    model.to(device)
    model.eval()
    return model


def clip_tensor(vector: torch.Tensor, *, active_k: int) -> torch.Tensor:
    if active_k <= 0 or active_k >= int(vector.numel()):
        return F.relu(vector)
    values, indices = torch.topk(vector, k=active_k)
    clipped = torch.zeros_like(vector)
    return clipped.scatter(0, indices, F.relu(values))


@torch.no_grad()
def encode_rows(
    rows: Sequence[dict[str, Any]],
    *,
    tokenizer: Any,
    hf_model: Any,
    sae: TopKTokenSAE,
    device: torch.device,
    hidden_batch_size: int,
    max_length: int,
    post_active_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    dense_vectors: list[np.ndarray] = []
    sparse_vectors: list[np.ndarray] = []
    texts = [text_of(row) for row in rows]
    for hidden_rows in hidden_state_batches(
        texts,
        tokenizer=tokenizer,
        model=hf_model,
        device=device,
        batch_size=hidden_batch_size,
        max_length=max_length,
    ):
        for states in hidden_rows:
            states = normalize_rows(states.cpu())
            dense = F.normalize(states.float().mean(dim=0), p=2, dim=0)
            sparse_tokens = sae.encode_topk(states.to(device))
            sparse = sparse_tokens.sum(dim=0).detach().cpu()
            sparse = clip_tensor(sparse, active_k=post_active_k)
            dense_vectors.append(dense.cpu().numpy().astype(np.float32))
            sparse_vectors.append(sparse.numpy().astype(np.float32))
    return np.stack(dense_vectors), np.stack(sparse_vectors)


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def top_indices(scores: np.ndarray, *, k: int) -> list[int]:
    k = min(k, int(scores.shape[0]))
    if k <= 0:
        return []
    values = np.argpartition(-scores, k - 1)[:k]
    return sorted(
        (int(index) for index in values),
        key=lambda index: float(scores[index]),
        reverse=True,
    )


def ndcg_against_dense(
    ranking: Sequence[int],
    dense_positive: set[int],
    *,
    k: int,
) -> float:
    gains = [1.0 if index in dense_positive else 0.0 for index in ranking[:k]]
    dcg = sum(gain / math.log2(offset + 2.0) for offset, gain in enumerate(gains))
    ideal_count = min(k, len(dense_positive))
    idcg = sum(1.0 / math.log2(offset + 2.0) for offset in range(ideal_count))
    return float(dcg / idcg) if idcg else 0.0


def mrr_against_dense(ranking: Sequence[int], dense_positive: set[int]) -> float:
    for offset, index in enumerate(ranking):
        if index in dense_positive:
            return 1.0 / float(offset + 1)
    return 0.0


def compare_rankings(
    *,
    doc_dense: np.ndarray,
    query_dense: np.ndarray,
    doc_sparse: np.ndarray,
    query_sparse: np.ndarray,
    top_k: int,
) -> dict[str, Any]:
    doc_dense_norm = normalize_matrix(doc_dense)
    query_dense_norm = normalize_matrix(query_dense)
    doc_sparse_norm = normalize_matrix(doc_sparse)
    query_sparse_norm = normalize_matrix(query_sparse)
    dense_scores = query_dense_norm @ doc_dense_norm.T
    sparse_cosine_scores = query_sparse_norm @ doc_sparse_norm.T
    sparse_dot_scores = query_sparse @ doc_sparse.T
    rows = []
    for query_index in range(query_dense_norm.shape[0]):
        dense_top = top_indices(dense_scores[query_index], k=top_k)
        dense_top10 = set(dense_top[:min(10, len(dense_top))])
        dense_top20 = set(dense_top[:min(20, len(dense_top))])
        dense_topk = set(dense_top)
        query_row = {'query_index': query_index}
        for name, score_matrix in (
            ('sparse_cosine', sparse_cosine_scores),
            ('sparse_dot', sparse_dot_scores),
        ):
            sparse_top = top_indices(score_matrix[query_index], k=top_k)
            sparse_top10 = set(sparse_top[:min(10, len(sparse_top))])
            sparse_top20 = set(sparse_top[:min(20, len(sparse_top))])
            sparse_topk = set(sparse_top)
            query_row[name] = {
                'overlap_at_10': len(dense_top10 & sparse_top10)
                / float(max(1, len(dense_top10))),
                'overlap_at_20': len(dense_top20 & sparse_top20)
                / float(max(1, len(dense_top20))),
                'overlap_at_top_k': len(dense_topk & sparse_topk)
                / float(max(1, len(dense_topk))),
                'ndcg_at_10_dense_top_k': ndcg_against_dense(
                    sparse_top,
                    dense_topk,
                    k=10,
                ),
                'mrr_dense_top_k': mrr_against_dense(sparse_top, dense_topk),
            }
        rows.append(query_row)
    return {
        'rows': rows,
        'summary': summarize_rows(rows),
    }


def summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name in ('sparse_cosine', 'sparse_dot'):
        keys = sorted(rows[0][name]) if rows else []
        summary[name] = {
            key: float(np.mean([row[name][key] for row in rows])) if rows else 0.0
            for key in keys
        }
    return summary


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M361A Atom-vs-Dense Exact Overlap',
        '',
        'This report compares exact dense hidden-mean cosine top-k against M320 '
        'pooled atom-vector top-k. It deliberately excludes BM25, IDF, scorer, '
        'and qrel reranking.',
        '',
        '## Setup',
        '',
        f"- `checkpoint`: `{payload['checkpoint_path']}`",
        f"- `datasets_root`: `{payload['datasets_root']}`",
        f"- `device`: `{payload['device']}`",
        f"- `top_k`: `{payload['top_k']}`",
        '',
        '## Results',
        '',
        '| Dataset | Docs | Queries | Score | Overlap@10 | Overlap@20 | '
        'Overlap@K | NDCG@10 vs denseK | MRR vs denseK |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for result in payload['datasets']:
        dataset = result['dataset']
        docs = result['docs']
        queries = result['queries']
        for name, metrics in result['comparison']['summary'].items():
            lines.append(
                f"| `{dataset}` | {docs} | {queries} | `{name}` | "
                f"{metrics['overlap_at_10']:.4f} | "
                f"{metrics['overlap_at_20']:.4f} | "
                f"{metrics['overlap_at_top_k']:.4f} | "
                f"{metrics['ndcg_at_10_dense_top_k']:.4f} | "
                f"{metrics['mrr_dense_top_k']:.4f} |"
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- `sparse_cosine` is the primary representation-fidelity score because '
        'it removes vector norm effects.',
        '- `sparse_dot` is reported as a norm-contamination check.',
        '- If both overlap scores remain low, the atom representation is not '
        'dense-faithful even before BM25 or final admission/ranking logic.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    tokenizer, hf_model = load_hf_model(args, device)
    sae = load_checkpoint(args.checkpoint_path, device)
    dataset_results = []
    datasets = args.dataset or ['nfcorpus']
    for dataset in datasets:
        root = args.datasets_root / dataset
        doc_rows = load_rows(root / 'documents.input.jsonl')
        query_rows_all = load_rows(root / 'queries.input.jsonl')
        qrels = load_qrels(root / 'quality_qrels.json')
        query_rows = [
            row for row in query_rows_all
            if str(row.get('id')) in set(qrels)
        ]
        doc_rows = stable_sample(
            doc_rows,
            limit=args.max_docs_per_dataset,
            seed=args.seed + len(dataset),
        )
        query_rows = stable_sample(
            query_rows,
            limit=args.max_queries_per_dataset,
            seed=args.seed + 17 + len(dataset),
        )
        doc_dense, doc_sparse = encode_rows(
            doc_rows,
            tokenizer=tokenizer,
            hf_model=hf_model,
            sae=sae,
            device=device,
            hidden_batch_size=args.hidden_batch_size,
            max_length=args.max_length,
            post_active_k=args.doc_post_active_k,
        )
        query_dense, query_sparse = encode_rows(
            query_rows,
            tokenizer=tokenizer,
            hf_model=hf_model,
            sae=sae,
            device=device,
            hidden_batch_size=args.hidden_batch_size,
            max_length=args.max_length,
            post_active_k=args.query_post_active_k,
        )
        comparison = compare_rankings(
            doc_dense=doc_dense,
            query_dense=query_dense,
            doc_sparse=doc_sparse,
            query_sparse=query_sparse,
            top_k=args.top_k,
        )
        dataset_results.append({
            'dataset': dataset,
            'docs': len(doc_rows),
            'queries': len(query_rows),
            'comparison': comparison,
        })
    payload = {
        'schema': 'ii42_m361_atom_dense_overlap_v1',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'checkpoint_path': str(args.checkpoint_path),
        'datasets_root': str(args.datasets_root),
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'device': str(device),
        'top_k': args.top_k,
        'datasets': dataset_results,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / 'm361_atom_dense_overlap.json'
    md_path = args.output_dir / 'm361_atom_dense_overlap.md'
    write_json(json_path, payload)
    render_report(md_path, payload)
    print(f'wrote M361A atom-dense overlap JSON -> {json_path}')
    print(f'wrote M361A atom-dense overlap report -> {md_path}')


if __name__ == '__main__':
    main()
