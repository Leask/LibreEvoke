#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    compute_idf,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    render_summary_markdown,
    tokenize,
    write_json,
    write_rankings_jsonl,
)


PostingKey = tuple[str, str]
Postings = dict[PostingKey, list[tuple[int, float]]]
Rankings = dict[str, list[tuple[str, float]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate a single BM25+SAE sparse impact index.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--final-k', type=int, default=100)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=1.0)
    parser.add_argument(
        '--combos',
        default='bm25,sae,bm25+sae',
        help='Comma-separated source combos, for example bm25+sae.',
    )
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    return parser.parse_args()


def parse_combos(value: str) -> list[tuple[str, ...]]:
    combos = []
    for item in value.split(','):
        sources = tuple(
            source.strip()
            for source in item.split('+')
            if source.strip()
        )
        if sources:
            combos.append(sources)
    return combos


def build_bm25_postings(
    documents: Sequence[EmbeddingRecord],
    *,
    k1: float,
    b: float,
) -> tuple[Postings, dict[str, Any]]:
    doc_tokens = [tokenize(record.text) for record in documents]
    doc_count = len(documents)
    avg_len = sum(len(tokens) for tokens in doc_tokens) / max(1, doc_count)
    df: dict[str, int] = defaultdict(int)
    term_freqs: list[dict[str, int]] = []

    for tokens in doc_tokens:
        tf: dict[str, int] = defaultdict(int)
        for token in tokens:
            tf[token] += 1
        term_freqs.append(tf)
        for token in tf:
            df[token] += 1

    postings: Postings = defaultdict(list)
    for doc_index, tf in enumerate(term_freqs):
        doc_len = len(doc_tokens[doc_index])
        for term, freq in tf.items():
            idf = math.log(
                1.0
                + (doc_count - df[term] + 0.5) / (df[term] + 0.5)
            )
            denom = freq + k1 * (1.0 - b + b * (doc_len / avg_len))
            impact = idf * (freq * (k1 + 1.0)) / denom
            if impact > 0.0:
                postings[('bm25', term)].append((doc_index, impact))

    posting_count = sum(len(rows) for rows in postings.values())
    return dict(postings), {
        'dimensions': len(postings),
        'postings': posting_count,
        'avg_document_length': avg_len,
    }


def build_sae_postings(
    doc_latents: Sequence[LatentRecord],
    *,
    score_mode: str,
) -> tuple[Postings, dict[str, Any]]:
    if score_mode not in {
        'dot',
        'idf_dot',
        'normalized_dot',
        'normalized_idf_dot',
    }:
        raise ValueError(f'Unsupported score mode: {score_mode}')

    idf = compute_idf(doc_latents)
    postings: Postings = defaultdict(list)
    for doc_index, latent in enumerate(doc_latents):
        norm = latent.norm or 1.0
        for dim, weight in zip(latent.dimensions, latent.weights):
            impact = weight
            if score_mode in {'normalized_dot', 'normalized_idf_dot'}:
                impact = impact / norm
            if score_mode in {'idf_dot', 'normalized_idf_dot'}:
                impact = impact * idf.get(dim, 1.0)
            if impact > 0.0:
                postings[('sae', str(dim))].append((doc_index, impact))

    posting_count = sum(len(rows) for rows in postings.values())
    return dict(postings), {
        'dimensions': len(postings),
        'postings': posting_count,
        'score_mode': score_mode,
    }


def scan_query(
    *,
    documents: Sequence[EmbeddingRecord],
    query: EmbeddingRecord,
    query_latent: LatentRecord,
    postings: Postings,
    combos: Sequence[tuple[str, ...]],
    weights: dict[str, float],
    final_k: int,
) -> dict[str, list[tuple[str, float]]]:
    doc_ids = [record.record_id for record in documents]
    source_scores: dict[int, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )

    for term in set(tokenize(query.text)):
        for doc_index, impact in postings.get(('bm25', term), []):
            source_scores[doc_index]['bm25'] += impact

    for dim, query_weight in zip(query_latent.dimensions, query_latent.weights):
        for doc_index, impact in postings.get(('sae', str(dim)), []):
            source_scores[doc_index]['sae'] += query_weight * impact

    source_max: dict[str, float] = defaultdict(float)
    for scores in source_scores.values():
        for source, score in scores.items():
            if score > source_max[source]:
                source_max[source] = score

    outputs: dict[str, list[tuple[str, float]]] = {}
    for combo in combos:
        combo_name = '+'.join(combo)
        rows: list[tuple[str, float]] = []
        for doc_index, scores in source_scores.items():
            final_score = 0.0
            for source in combo:
                max_score = source_max.get(source, 0.0)
                if max_score <= 0.0:
                    continue
                final_score += (
                    weights[source] * scores.get(source, 0.0) / max_score
                )
            if final_score > 0.0:
                rows.append((doc_ids[doc_index], final_score))
        rows.sort(key=lambda item: (-item[1], item[0]))
        outputs[combo_name] = rows[:final_k]
    return outputs


def run_unified_sparse(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    postings: Postings,
    combos: Sequence[tuple[str, ...]],
    weights: dict[str, float],
    final_k: int,
) -> dict[str, Rankings]:
    query_latents_by_id = {
        latent.record_id: latent
        for latent in query_latents
    }
    rankings = {
        '+'.join(combo): {}
        for combo in combos
    }
    for query in queries:
        query_latent = query_latents_by_id.get(query.record_id)
        if query_latent is None:
            continue
        query_outputs = scan_query(
            documents=documents,
            query=query,
            query_latent=query_latent,
            postings=postings,
            combos=combos,
            weights=weights,
            final_k=final_k,
        )
        for name, rows in query_outputs.items():
            rankings[name][query.record_id] = rows
    return rankings


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    qrels = qrels_from_queries(queries)
    combos = parse_combos(args.combos)
    weights = {
        'bm25': args.bm25_weight,
        'sae': args.sae_weight,
    }

    bm25_postings, bm25_stats = build_bm25_postings(
        documents,
        k1=args.k1,
        b=args.b,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings: Postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)

    rankings = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=postings,
        combos=combos,
        weights=weights,
        final_k=args.final_k,
    )
    metrics = {
        'config': {
            'final_k': args.final_k,
            'score_mode': args.score_mode,
            'weights': weights,
            'combos': ['+'.join(combo) for combo in combos],
        },
        'index': {
            'documents': len(documents),
            'bm25': bm25_stats,
            'sae': sae_stats,
            'dimensions': len(postings),
            'postings': (
                bm25_stats['postings'] + sae_stats['postings']
            ),
        },
        'rankings': {},
    }
    for name, rows in rankings.items():
        metrics['rankings'][name] = evaluate_rankings(
            rows,
            qrels,
            ks=(20, args.final_k),
        )
        write_rankings_jsonl(
            args.output_dir / f'rankings_{name.replace("+", "_")}.jsonl',
            rows,
        )

    write_json(args.output_dir / 'unified_sparse_metrics.json', metrics)
    render_summary_markdown(
        title='Unified BM25 + SAE Sparse Impact Report',
        metrics=metrics,
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote unified sparse evaluation -> {args.output_dir}')


if __name__ == '__main__':
    main()
