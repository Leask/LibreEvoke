#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from research_sae_common import (
    bm25_rankings,
    dense_rankings,
    evaluate_rankings,
    latent_density_report,
    load_embedding_records,
    load_latent_records,
    load_qrels,
    qrels_from_queries,
    ranking_overlap,
    render_summary_markdown,
    sparse_rankings,
    write_json,
    write_rankings_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate SAE sparse latent retrieval.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--qrels', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--score-mode',
        choices=('dot', 'idf_dot', 'normalized_dot', 'normalized_idf_dot'),
        default='idf_dot',
    )
    return parser.parse_args()


def ranking_head(
    rankings: dict[str, list[tuple[str, float]]],
    *,
    limit: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for query_id, rows in list(rankings.items())[:limit]:
        output[query_id] = [
            {'id': doc_id, 'score': score}
            for doc_id, score in rows[:limit]
        ]
    return output


def main() -> None:
    args = parse_args()
    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    qrels = load_qrels(args.qrels) or qrels_from_queries(queries)

    sparse = sparse_rankings(
        doc_latents,
        query_latents,
        top_k=args.top_k,
        score_mode=args.score_mode,
    )
    dense = dense_rankings(documents, queries, top_k=args.top_k)
    bm25 = bm25_rankings(documents, queries, top_k=args.top_k)

    metrics = {
        'sparse_latent': evaluate_rankings(
            sparse,
            qrels,
            ks=(20, 100, min(args.top_k, 1000)),
        ),
        'dense': evaluate_rankings(
            dense,
            qrels,
            ks=(20, 100, min(args.top_k, 1000)),
        ),
        'bm25': evaluate_rankings(
            bm25,
            qrels,
            ks=(20, 100, min(args.top_k, 1000)),
        ),
        'overlap': {
            'sparse_dense_at_20': ranking_overlap(sparse, dense, k=20),
            'sparse_bm25_at_20': ranking_overlap(sparse, bm25, k=20),
            'dense_bm25_at_20': ranking_overlap(dense, bm25, k=20),
        },
        'density': {
            'documents': latent_density_report(doc_latents),
            'queries': latent_density_report(query_latents),
        },
        'examples': {
            'sparse': ranking_head(sparse),
            'dense': ranking_head(dense),
            'bm25': ranking_head(bm25),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'retrieval_metrics.json', metrics)
    write_rankings_jsonl(args.output_dir / 'sparse_rankings.jsonl', sparse)
    write_rankings_jsonl(args.output_dir / 'dense_rankings.jsonl', dense)
    write_rankings_jsonl(args.output_dir / 'bm25_rankings.jsonl', bm25)
    render_summary_markdown(
        title='SAE Latent Sparse Retrieval Report',
        metrics=metrics,
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote retrieval report -> {args.output_dir}')


if __name__ == '__main__':
    main()
