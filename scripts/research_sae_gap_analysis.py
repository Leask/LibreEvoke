#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from research_sae_common import (
    bm25_rankings,
    dense_rankings,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    render_summary_markdown,
    sparse_rankings,
    tokenize,
    write_json,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


Rankings = dict[str, list[tuple[str, float]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Analyze dense vs SAE/unified retrieval gaps.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=1.0)
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    parser.add_argument('--examples', type=int, default=12)
    return parser.parse_args()


def ranked_ids(rankings: Rankings, query_id: str, k: int) -> list[str]:
    return [doc_id for doc_id, _ in rankings.get(query_id, [])[:k]]


def reciprocal_rank(ids: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def recall(ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    return len(set(ids) & relevant) / len(relevant)


def text_stats(text: str) -> dict[str, Any]:
    tokens = tokenize(text)
    unique = set(tokens)
    return {
        'chars': len(text),
        'tokens': len(tokens),
        'unique_tokens': len(unique),
    }


def lexical_overlap(query_text: str, document_text: str) -> float:
    query_terms = set(tokenize(query_text))
    if not query_terms:
        return 0.0
    doc_terms = set(tokenize(document_text))
    return len(query_terms & doc_terms) / len(query_terms)


def summarize_source_gaps(
    *,
    qrels: dict[str, set[str]],
    rankings: dict[str, Rankings],
    k: int,
) -> dict[str, Any]:
    names = sorted(rankings)
    pairwise: dict[str, Any] = {}
    for left in names:
        for right in names:
            if left == right:
                continue
            key = f'{left}_over_{right}'
            total = 0
            queries = 0
            for query_id, relevant in qrels.items():
                left_hits = set(ranked_ids(rankings[left], query_id, k))
                right_hits = set(ranked_ids(rankings[right], query_id, k))
                total += len((left_hits - right_hits) & relevant)
                queries += 1
            pairwise[key] = {
                'queries': queries,
                'total_unique_relevant_hits': total,
                'mean_unique_relevant_hits': (
                    total / queries if queries else 0.0
                ),
            }
    return pairwise


def build_examples(
    *,
    documents_by_id: dict[str, str],
    queries_by_id: dict[str, str],
    qrels: dict[str, set[str]],
    rankings: dict[str, Rankings],
    k: int,
    limit: int,
) -> list[dict[str, Any]]:
    examples = []
    for query_id, relevant in qrels.items():
        dense_ids = ranked_ids(rankings['dense'], query_id, k)
        unified_ids = ranked_ids(rankings['unified'], query_id, k)
        dense_recall = recall(dense_ids, relevant)
        unified_recall = recall(unified_ids, relevant)
        dense_rr = reciprocal_rank(dense_ids, relevant)
        unified_rr = reciprocal_rank(unified_ids, relevant)
        gap = (dense_recall - unified_recall, dense_rr - unified_rr)
        if gap <= (0.0, 0.0):
            continue
        dense_only = sorted((set(dense_ids) - set(unified_ids)) & relevant)
        if not dense_only:
            continue
        doc_id = dense_only[0]
        query_text = queries_by_id.get(query_id, '')
        doc_text = documents_by_id.get(doc_id, '')
        examples.append(
            {
                'query_id': query_id,
                'query_text': query_text,
                'dense_recall_at_k': dense_recall,
                'unified_recall_at_k': unified_recall,
                'dense_mrr_at_k': dense_rr,
                'unified_mrr_at_k': unified_rr,
                'dense_only_relevant_doc': doc_id,
                'query_stats': text_stats(query_text),
                'dense_only_doc_stats': text_stats(doc_text),
                'query_doc_lexical_overlap': lexical_overlap(
                    query_text,
                    doc_text,
                ),
                'doc_preview': doc_text[:700],
            }
        )
    examples.sort(
        key=lambda row: (
            -(row['dense_recall_at_k'] - row['unified_recall_at_k']),
            -(
                row['dense_mrr_at_k']
                - row['unified_mrr_at_k']
            ),
            row['query_id'],
        )
    )
    return examples[:limit]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    qrels = qrels_from_queries(queries)

    dense = dense_rankings(documents, queries, top_k=args.top_k)
    bm25 = bm25_rankings(documents, queries, top_k=args.top_k)
    sae = sparse_rankings(
        doc_latents,
        query_latents,
        top_k=args.top_k,
        score_mode=args.score_mode,
    )
    bm25_postings, _ = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, _ = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    unified = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights={'bm25': args.bm25_weight, 'sae': args.sae_weight},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
        title_weight=args.title_weight,
        body_weight=args.body_weight,
    )['bm25+sae']

    rankings = {
        'dense': dense,
        'bm25': bm25,
        'sae': sae,
        'unified': unified,
    }
    metrics = {
        name: evaluate_rankings(rows, qrels, ks=(20, args.top_k))
        for name, rows in rankings.items()
    }
    gap = summarize_source_gaps(qrels=qrels, rankings=rankings, k=20)
    documents_by_id = {record.record_id: record.text for record in documents}
    queries_by_id = {record.record_id: record.text for record in queries}
    examples = build_examples(
        documents_by_id=documents_by_id,
        queries_by_id=queries_by_id,
        qrels=qrels,
        rankings=rankings,
        k=20,
        limit=args.examples,
    )

    report = {
        'config': {
            'top_k': args.top_k,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'title_weight': args.title_weight,
            'body_weight': args.body_weight,
            'weights': {
                'bm25': args.bm25_weight,
                'sae': args.sae_weight,
            },
        },
        'metrics': metrics,
        'unique_relevant_hits_at_20': gap,
        'dense_over_unified_examples': examples,
    }
    write_json(args.output_dir / 'gap_analysis.json', report)
    render_summary_markdown(
        title='Dense vs Unified SAE Gap Analysis',
        metrics={
            'config': report['config'],
            'metrics': metrics,
            'unique_relevant_hits_at_20': gap,
        },
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote SAE gap analysis -> {args.output_dir}')


if __name__ == '__main__':
    main()
