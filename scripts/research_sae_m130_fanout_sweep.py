#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any, Sequence

import torch

from diffsae import SparseDotConfig
from diffsae.index import SparseInvertedIndex, SparseVector, encode_sparse_vectors
from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    dense_search,
    evaluate_rankings,
    load_bm25_rankings_cache,
    load_embeddings,
    load_queries,
    load_retriever,
    minmax_score_fusion,
    read_jsonl,
)


DEFAULT_CORPUS_ROOT = Path('/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus')
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/bm25sae-pplx16384k96-stagec-v1'
    '/bm25sae_stageb_best.pt',
)
DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/bm25sae-m130-fanout-sweep')
DEFAULT_BM25_RANKINGS = Path(
    '/home/huoju/leask/runs/bm25sae-pplx-all-data-eval-dense-baseline'
    '/m110_full_corpus_rankings.jsonl',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Post-hoc fanout/latency sweep for M130 BM25+SAE.',
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--bm25-rankings-cache', type=Path, default=DEFAULT_BM25_RANKINGS)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--doc-active-ks', default='96')
    parser.add_argument('--query-active-ks', default='32,48,64,80,96')
    parser.add_argument('--max-df-ratios', default='1.0,0.05,0.03,0.02,0.01')
    parser.add_argument(
        '--max-queries',
        type=int,
        default=0,
        help='Use a deterministic evenly-spaced query sample for fast sweeps.',
    )
    parser.add_argument('--score-fusion-sae-weight', type=float, default=0.9168398380279541)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=0.9139894247055054)
    parser.add_argument('--include-dense', action='store_true')
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    output = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not output:
        raise ValueError('expected at least one integer')
    return output


def parse_floats(value: str) -> list[float]:
    output = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not output:
        raise ValueError('expected at least one float')
    return output


def clip_vector(
    vector: SparseVector,
    *,
    active_k: int,
    allowed: set[int] | None = None,
) -> SparseVector:
    indices = vector.indices
    values = vector.values
    if allowed is not None:
        mask = torch.tensor(
            [int(index) in allowed for index in indices.tolist()],
            dtype=torch.bool,
        )
        indices = indices[mask]
        values = values[mask]
    if active_k > 0 and indices.numel() > active_k:
        order = values.abs().argsort(descending=True)[:active_k]
        indices = indices[order]
        values = values[order]
    return SparseVector(indices=indices.cpu(), values=values.cpu())


def clip_vectors(
    vectors: Sequence[SparseVector],
    *,
    active_k: int,
    allowed: set[int] | None = None,
) -> list[SparseVector]:
    return [
        clip_vector(vector, active_k=active_k, allowed=allowed)
        for vector in vectors
    ]


def df_counter(vectors: Sequence[SparseVector]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for vector in vectors:
        counts.update(int(index) for index in vector.indices.tolist())
    return counts


def run_sparse_search(
    *,
    index: SparseInvertedIndex,
    query_vectors: Sequence[SparseVector],
    top_k: int,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    rankings: list[list[tuple[str, float]]] = []
    postings: list[float] = []
    accumulators: list[float] = []
    elapsed: list[float] = []
    for offset, vector in enumerate(query_vectors, start=1):
        if offset % 100 == 0:
            print(f'[m130_fanout] sparse queries={offset}/{len(query_vectors)}', flush=True)
        result = index.search_with_stats(vector, top_k=top_k)
        rankings.append(
            [(str(row.doc_id), float(row.score)) for row in result.results],
        )
        postings.append(float(result.stats.postings_touched))
        accumulators.append(float(result.stats.accumulator_entries))
        elapsed.append(float(result.stats.elapsed_sec))
    denom = max(1, len(query_vectors))
    return (
        rankings,
        {
            'accumulator_entries': sum(accumulators) / denom,
            'elapsed_sec': sum(elapsed) / denom,
            'postings_touched': sum(postings) / denom,
        },
    )


def load_checkpoint_weights(checkpoint: Path) -> tuple[float, float]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    return (
        float(config.get('score_fusion_sae_weight', 1.0)),
        float(config.get('score_fusion_bm25_weight', 1.0)),
    )


def evenly_spaced_indices(total: int, wanted: int) -> list[int]:
    if wanted <= 0 or wanted >= total:
        return list(range(total))
    if wanted == 1:
        return [0]
    return sorted({
        round(index * (total - 1) / (wanted - 1))
        for index in range(wanted)
    })


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    doc_active_ks = parse_ints(args.doc_active_ks)
    query_active_ks = parse_ints(args.query_active_ks)
    max_df_ratios = parse_floats(args.max_df_ratios)
    learned_sae_weight, learned_bm25_weight = load_checkpoint_weights(args.checkpoint)
    sae_weight = args.score_fusion_sae_weight or learned_sae_weight
    bm25_weight = args.score_fusion_bm25_weight or learned_bm25_weight

    print('[m130_fanout] loading corpus', flush=True)
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, _query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    keep = [index for index, rel in enumerate(relevant) if rel & embed_doc_set]
    query_ids = [query_ids[index] for index in keep]
    query_embeddings = query_embeddings[keep]
    relevant = [relevant[index] & embed_doc_set for index in keep]
    sample_indices = evenly_spaced_indices(len(query_ids), args.max_queries)
    if len(sample_indices) != len(query_ids):
        print(
            '[m130_fanout] sampling queries '
            f'{len(sample_indices)}/{len(query_ids)}',
            flush=True,
        )
        query_ids = [query_ids[index] for index in sample_indices]
        query_embeddings = query_embeddings[sample_indices]
        relevant = [relevant[index] for index in sample_indices]

    print('[m130_fanout] loading retriever', flush=True)
    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    print('[m130_fanout] encoding documents', flush=True)
    doc_vectors = encode_sparse_vectors(
        retriever.query_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    print('[m130_fanout] encoding queries', flush=True)
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    full_df = df_counter(doc_vectors)
    total_docs = len(doc_vectors)
    top_df = [
        {'atom': atom, 'df': count, 'df_ratio': count / max(1, total_docs)}
        for atom, count in full_df.most_common(50)
    ]

    print('[m130_fanout] loading BM25 rankings', flush=True)
    bm25_rankings, bm25_diagnostics = load_bm25_rankings_cache(
        args.bm25_rankings_cache,
        query_ids=query_ids,
    )
    dense_rankings = None
    if args.include_dense:
        print('[m130_fanout] running dense baseline', flush=True)
        dense_rankings = dense_search(
            query_embeddings,
            doc_embeddings,
            doc_ids,
            top_k=args.top_k,
            batch_size=args.query_batch_size,
            device=device,
        )

    rows: list[dict[str, Any]] = []
    for doc_active_k in doc_active_ks:
        print(f'[m130_fanout] building doc index doc_k={doc_active_k}', flush=True)
        clipped_docs = clip_vectors(doc_vectors, active_k=doc_active_k)
        doc_df = df_counter(clipped_docs)
        index = SparseInvertedIndex.from_sparse_vectors(
            clipped_docs,
            scoring=scoring,
            doc_ids=doc_ids,
        )
        for max_df_ratio in max_df_ratios:
            max_df = int(max_df_ratio * total_docs)
            allowed = {
                atom for atom, count in doc_df.items()
                if count <= max_df
            } if max_df_ratio < 1.0 else None
            for query_active_k in query_active_ks:
                label = (
                    f'doc{doc_active_k}_query{query_active_k}'
                    f'_df{max_df_ratio:g}'
                )
                print(f'[m130_fanout] evaluating {label}', flush=True)
                clipped_queries = clip_vectors(
                    query_vectors,
                    active_k=query_active_k,
                    allowed=allowed,
                )
                sae_rankings, sae_diag = run_sparse_search(
                    index=index,
                    query_vectors=clipped_queries,
                    top_k=args.top_k,
                )
                bm25_sae_score = [
                    minmax_score_fusion(
                        sae_ranking,
                        bm25_ranking,
                        weight_a=sae_weight,
                        weight_b=bm25_weight,
                        top_k=args.top_k,
                    )
                    for bm25_ranking, sae_ranking in zip(bm25_rankings, sae_rankings)
                ]
                row = {
                    'bm25_sae_score_fusion': evaluate_rankings(
                        bm25_sae_score,
                        relevant,
                    ),
                    'config': {
                        'doc_active_k': doc_active_k,
                        'max_df': max_df if max_df_ratio < 1.0 else None,
                        'max_df_ratio': max_df_ratio,
                        'query_active_k': query_active_k,
                    },
                    'diagnostics': {'sae': sae_diag},
                    'sae': evaluate_rankings(sae_rankings, relevant),
                }
                rows.append(row)
                write_json(
                    args.output_dir / 'm130_fanout_sweep_partial.json',
                    {
                        'elapsed_seconds': time.perf_counter() - started,
                        'rows': rows,
                    },
                )

    payload = {
        'baselines': {
            'bm25': evaluate_rankings(bm25_rankings, relevant),
            'bm25_diagnostics': bm25_diagnostics,
            'dense': evaluate_rankings(dense_rankings, relevant)
            if dense_rankings is not None else None,
        },
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents_with_embeddings': len(doc_ids),
            'query_sampled': len(sample_indices),
            'queries_with_embedding_and_relevance': len(query_ids),
            'top_k': args.top_k,
        },
        'elapsed_seconds': time.perf_counter() - started,
        'rows': rows,
        'top_doc_df_atoms': top_df,
    }
    write_json(args.output_dir / 'm130_fanout_sweep.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
