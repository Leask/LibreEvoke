#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    average_metrics,
    build_sparse_index,
    clip_sparse_vectors,
    evaluate_rankings,
    idf_weights_from_df,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    resolve_torch_device,
    search_sparse_index,
    sparse_df_counter,
    weight_sparse_vectors,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='SAE-only full-corpus rankings for Qa M7 Stage2 audits.',
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--doc-active-k', type=int, default=0)
    parser.add_argument('--query-active-k', type=int, default=0)
    parser.add_argument('--encode-doc-feature-k', type=int, default=0)
    parser.add_argument('--encode-query-feature-k', type=int, default=0)
    parser.add_argument('--max-df-ratio', type=float, default=1.0)
    parser.add_argument(
        '--sparse-dot-idf-mode',
        choices=['none', 'query', 'symmetric'],
        default='none',
    )
    parser.add_argument('--sparse-dot-idf-gamma', type=float, default=0.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--write-rankings', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[qa_m7_sae_rankings] {message}', flush=True)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_torch_device(str(args.device))

    log(f'loading qrels from {args.corpus_root}')
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    log('reading document rows')
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    log('reading query rows')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')

    log('loading document embeddings')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    log('loading query embeddings')
    query_ids, query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    keep_indices = [
        index for index, rel in enumerate(relevant)
        if rel & embed_doc_set
    ]
    query_ids = [query_ids[index] for index in keep_indices]
    query_texts = [query_texts[index] for index in keep_indices]
    query_embeddings = query_embeddings[keep_indices]
    relevant = [relevant[index] & embed_doc_set for index in keep_indices]

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log(f'loading SAE checkpoint {args.checkpoint}')
    retriever = load_retriever(
        args.checkpoint,
        device=device,
        query_feature_k_override=int(args.encode_query_feature_k) or None,
        doc_feature_k_override=int(args.encode_doc_feature_k) or None,
    )
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    log('encoding document sparse vectors')
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=int(args.doc_batch_size),
        device=device,
    )
    if int(args.doc_active_k) > 0:
        log(f'clipping document sparse vectors k={args.doc_active_k}')
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=int(args.doc_active_k))

    needs_sparse_idf = (
        str(args.sparse_dot_idf_mode) != 'none'
        and float(args.sparse_dot_idf_gamma) != 0.0
    )
    doc_df = sparse_df_counter(doc_vectors) if (
        needs_sparse_idf or float(args.max_df_ratio) < 1.0
    ) else {}

    allowed_query_atoms = None
    if float(args.max_df_ratio) < 1.0:
        max_df = int(float(args.max_df_ratio) * max(1, len(doc_vectors)))
        log(f'building SAE DF allow-list max_df_ratio={args.max_df_ratio:g} max_df={max_df}')
        allowed_query_atoms = {
            atom for atom, count in doc_df.items()
            if count <= max_df
        }

    sparse_idf_weights: dict[int, float] = {}
    if needs_sparse_idf:
        gamma = float(args.sparse_dot_idf_gamma)
        if str(args.sparse_dot_idf_mode) == 'symmetric':
            gamma *= 0.5
        sparse_idf_weights = idf_weights_from_df(
            doc_df,
            doc_count=len(doc_vectors),
            gamma=gamma,
        )
        if str(args.sparse_dot_idf_mode) == 'symmetric':
            log(
                'applying symmetric sparse-dot IDF weights to documents '
                f'gamma={args.sparse_dot_idf_gamma:g}',
            )
            doc_vectors = weight_sparse_vectors(doc_vectors, sparse_idf_weights)

    log('building sparse inverted index')
    sparse_index, sparse_backend_name = build_sparse_index(
        backend=str(args.sparse_index_backend),
        vectors=doc_vectors,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    log(f'using sparse index backend: {sparse_backend_name}')

    log('encoding query sparse vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=int(args.query_batch_size),
        device=device,
    )
    if int(args.query_active_k) > 0:
        log(f'clipping query sparse vectors k={args.query_active_k}')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=int(args.query_active_k),
            allowed=allowed_query_atoms,
        )
    elif allowed_query_atoms is not None:
        log('filtering query sparse vectors by DF allow-list')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=0,
            allowed=allowed_query_atoms,
        )
    if needs_sparse_idf:
        log(
            'applying sparse-dot IDF weights to queries '
            f'mode={args.sparse_dot_idf_mode} gamma={args.sparse_dot_idf_gamma:g}',
        )
        query_vectors = weight_sparse_vectors(query_vectors, sparse_idf_weights)

    log('searching sparse index')
    sae_rankings, sae_stats = search_sparse_index(
        sparse_index=sparse_index,
        backend_name=sparse_backend_name,
        query_vectors=query_vectors,
        top_k=int(args.top_k),
        batch_size=int(args.sparse_search_batch_size),
    )

    payload = {
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents_with_embeddings': len(doc_ids),
            'queries_with_embedding_and_relevance': len(query_ids),
            'top_k': int(args.top_k),
        },
        'diagnostics': {
            'sae': average_metrics(sae_stats),
            'sae_sparse_dot_idf': {
                'gamma': float(args.sparse_dot_idf_gamma),
                'mode': str(args.sparse_dot_idf_mode),
            },
        },
        'elapsed_seconds': time.perf_counter() - started,
        'metrics': {
            'sae': evaluate_rankings(sae_rankings, relevant),
        },
    }
    write_json(args.output_dir / 'm110_full_corpus_index_eval.json', payload)

    if bool(args.write_rankings):
        rankings_path = args.output_dir / 'm110_full_corpus_rankings.jsonl'
        log(f'writing rankings {rankings_path}')
        with rankings_path.open('w', encoding='utf-8') as handle:
            for index, query_id in enumerate(query_ids):
                row = {
                    'query_id': query_id,
                    'query_text': query_texts[index],
                    'relevant': sorted(relevant[index]),
                    'sae': sae_rankings[index],
                }
                handle.write(json.dumps(row, sort_keys=True) + '\n')
        log('rankings written')

    print(
        json.dumps(
            {
                'eval': str(args.output_dir / 'm110_full_corpus_index_eval.json'),
                'rankings': str(args.output_dir / 'm110_full_corpus_rankings.jsonl'),
                'metrics': payload['metrics']['sae'],
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
