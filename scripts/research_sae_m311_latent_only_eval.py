#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    average_metrics,
    clip_sparse_vectors,
    evaluate_rankings,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    resolve_torch_device,
    sparse_df_counter,
)
from research_sae_m311_full_corpus_latent_bm25_eval import (
    build_latent_bm25_index,
    search_latent_bm25,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Latent-only M311 full-corpus SAE latent-BM25 eval.',
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-label', default='')
    parser.add_argument('--dataset', default='')
    parser.add_argument('--profile-name', default='')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=64)
    parser.add_argument('--encode-doc-feature-k', type=int, default=0)
    parser.add_argument('--encode-query-feature-k', type=int, default=0)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--latent-bm25-k1', type=float, default=1.2)
    parser.add_argument('--latent-bm25-b', type=float, default=0.0)
    parser.add_argument('--latent-bm25-idf-gamma', type=float, default=1.0)
    parser.add_argument(
        '--latent-bm25-tf-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='binary',
    )
    parser.add_argument(
        '--latent-bm25-query-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='raw',
    )
    parser.add_argument(
        '--latent-bm25-length-mode',
        choices=['sum', 'l0'],
        default='l0',
    )
    parser.add_argument('--write-rankings', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m311_latent_only] {message}', flush=True)


def vector_active_counts(vectors: Sequence[Any]) -> list[dict[str, float]]:
    return [{'active_atoms': float(len(vector.indices))} for vector in vectors]


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = resolve_torch_device(str(args.device))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = str(args.dataset or args.corpus_root.name)
    checkpoint_label = str(args.checkpoint_label or args.checkpoint.parent.name)
    profile_name = str(
        args.profile_name
        or f'q{int(args.query_active_k)}d{int(args.doc_active_k)}',
    )

    log(f'loading qrels dataset={dataset} root={args.corpus_root}')
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)

    embed_doc_set = set(doc_ids)
    keep_query_indices = [
        index for index, rel in enumerate(relevant)
        if rel & embed_doc_set
    ]
    query_ids = [query_ids[index] for index in keep_query_indices]
    query_texts = [query_texts[index] for index in keep_query_indices]
    query_embeddings = query_embeddings[keep_query_indices]
    relevant = [
        relevant[index] & embed_doc_set
        for index in keep_query_indices
    ]

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log(f'loading SAE checkpoint {args.checkpoint}')
    retriever = load_retriever(
        args.checkpoint,
        device=device,
        query_feature_k_override=int(args.encode_query_feature_k) or None,
        doc_feature_k_override=int(args.encode_doc_feature_k) or None,
    )
    scoring = SparseDotConfig(normalize=False, score_scale=1.0)

    log(f'encoding document latent vectors n={len(doc_ids)}')
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=int(args.doc_batch_size),
        device=device,
    )
    if args.doc_active_k > 0:
        log(f'clipping document latent vectors k={args.doc_active_k}')
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=int(args.doc_active_k))

    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        max_df = int(float(args.max_df_ratio) * max(1, len(doc_vectors)))
        log(f'building latent DF allow-list max_df_ratio={args.max_df_ratio:g} max_df={max_df}')
        doc_df = sparse_df_counter(doc_vectors)
        allowed_query_atoms = {
            atom for atom, count in doc_df.items()
            if count <= max_df
        }

    log('building latent-BM25 index')
    latent_index = build_latent_bm25_index(
        doc_vectors,
        doc_ids=doc_ids,
        tf_transform=str(args.latent_bm25_tf_transform),
        length_mode=str(args.latent_bm25_length_mode),
        k1=float(args.latent_bm25_k1),
        b=float(args.latent_bm25_b),
        idf_gamma=float(args.latent_bm25_idf_gamma),
    )

    log(f'encoding query latent vectors n={len(query_ids)}')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=int(args.query_batch_size),
        device=device,
    )
    if args.query_active_k > 0:
        log(f'clipping query latent vectors k={args.query_active_k}')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=int(args.query_active_k),
            allowed=allowed_query_atoms,
        )
    elif allowed_query_atoms is not None:
        log('filtering query latent vectors by DF allow-list')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=0,
            allowed=allowed_query_atoms,
        )

    log('searching latent-BM25 index')
    latent_rankings, latent_stats = search_latent_bm25(
        latent_index,
        query_vectors,
        top_k=int(args.top_k),
        query_transform=str(args.latent_bm25_query_transform),
    )
    metrics = {'latent_bm25': evaluate_rankings(latent_rankings, relevant)}
    diagnostics = {
        'latent_bm25': average_metrics(latent_stats),
        'latent_index': {
            'avgdl': latent_index.avgdl,
            'atoms': len(latent_index.postings),
            'documents': latent_index.doc_count,
            'max_df': max(latent_index.df.values()) if latent_index.df else 0,
            'mean_doc_len': sum(latent_index.doc_len) / max(1, len(latent_index.doc_len)),
            'postings': sum(len(rows) for rows in latent_index.postings.values()),
        },
        'doc_active_atoms': average_metrics(vector_active_counts(doc_vectors)),
        'query_active_atoms': average_metrics(vector_active_counts(query_vectors)),
    }
    payload = {
        'schema_version': 1,
        'eval_type': 'm311_latent_only_full_corpus',
        'checkpoint_label': checkpoint_label,
        'dataset': dataset,
        'profile_name': profile_name,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents_with_embeddings': len(doc_ids),
            'queries_with_embedding_and_relevance': len(query_ids),
            'top_k': int(args.top_k),
        },
        'diagnostics': diagnostics,
        'elapsed_seconds': time.perf_counter() - started,
        'metrics': metrics,
    }
    eval_path = args.output_dir / 'm311_full_corpus_latent_bm25_eval.json'
    write_json(eval_path, payload)

    if args.write_rankings:
        rankings_path = args.output_dir / 'm311_full_corpus_latent_bm25_rankings.jsonl'
        log(f'writing rankings {rankings_path}')
        with rankings_path.open('w', encoding='utf-8') as handle:
            for index, query_id in enumerate(query_ids):
                row = {
                    'query_id': query_id,
                    'query_text': query_texts[index],
                    'relevant': sorted(relevant[index]),
                    'latent_bm25': latent_rankings[index],
                }
                handle.write(json.dumps(row, sort_keys=True) + '\n')

    summary = {
        'output_json': str(eval_path),
        'checkpoint_label': checkpoint_label,
        'dataset': dataset,
        'profile_name': profile_name,
        'metrics': metrics['latent_bm25'],
        'latent_diagnostics': diagnostics['latent_bm25'],
        'elapsed_seconds': payload['elapsed_seconds'],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
