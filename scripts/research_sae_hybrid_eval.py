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
    write_json,
    write_rankings_jsonl,
)


DEFAULT_COMBOS = (
    'dense',
    'bm25',
    'sae',
    'dense+bm25',
    'dense+sae',
    'bm25+sae',
    'dense+bm25+sae',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate dense/BM25/SAE weighted hybrid retrieval.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--final-k', type=int, default=100)
    parser.add_argument(
        '--combos',
        default=','.join(DEFAULT_COMBOS),
        help='Comma-separated source combos, for example dense+bm25+sae.',
    )
    parser.add_argument('--dense-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=1.0)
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


def normalize_rankings(
    rankings: dict[str, list[tuple[str, float]]],
) -> dict[str, dict[str, float]]:
    normalized: dict[str, dict[str, float]] = {}
    for query_id, rows in rankings.items():
        max_score = max((score for _, score in rows), default=0.0)
        if max_score <= 0.0:
            normalized[query_id] = {}
            continue
        normalized[query_id] = {
            doc_id: score / max_score
            for doc_id, score in rows
            if score > 0.0
        }
    return normalized


def fuse_rankings(
    sources: dict[str, dict[str, dict[str, float]]],
    *,
    combo: tuple[str, ...],
    weights: dict[str, float],
    final_k: int,
) -> dict[str, list[tuple[str, float]]]:
    query_ids = sorted({
        query_id
        for source in combo
        for query_id in sources[source]
    })
    fused: dict[str, list[tuple[str, float]]] = {}
    for query_id in query_ids:
        scores: dict[str, float] = {}
        for source in combo:
            source_scores = sources[source].get(query_id, {})
            source_weight = weights[source]
            for doc_id, score in source_scores.items():
                scores[doc_id] = scores.get(doc_id, 0.0) + (
                    source_weight * score
                )
        ordered = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
        fused[query_id] = ordered[:final_k]
    return fused


def unique_relevant_hits(
    *,
    left: dict[str, list[tuple[str, float]]],
    right: dict[str, list[tuple[str, float]]],
    qrels: dict[str, set[str]],
    k: int,
) -> dict[str, Any]:
    unique_counts = []
    for query_id, relevant in qrels.items():
        left_ids = {doc_id for doc_id, _ in left.get(query_id, [])[:k]}
        right_ids = {doc_id for doc_id, _ in right.get(query_id, [])[:k]}
        unique_counts.append(len((left_ids - right_ids) & relevant))
    return {
        'queries': len(unique_counts),
        'mean_unique_relevant_hits': (
            sum(unique_counts) / len(unique_counts)
            if unique_counts
            else 0.0
        ),
        'total_unique_relevant_hits': sum(unique_counts),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    qrels = qrels_from_queries(queries)

    raw_rankings = {
        'dense': dense_rankings(
            documents,
            queries,
            top_k=args.candidate_k,
        ),
        'bm25': bm25_rankings(
            documents,
            queries,
            top_k=args.candidate_k,
        ),
        'sae': sparse_rankings(
            doc_latents,
            query_latents,
            top_k=args.candidate_k,
            score_mode=args.score_mode,
        ),
    }
    normalized_sources = {
        source: normalize_rankings(rankings)
        for source, rankings in raw_rankings.items()
    }
    weights = {
        'dense': args.dense_weight,
        'bm25': args.bm25_weight,
        'sae': args.sae_weight,
    }

    metrics: dict[str, Any] = {
        'config': {
            'candidate_k': args.candidate_k,
            'final_k': args.final_k,
            'score_mode': args.score_mode,
            'weights': weights,
        },
        'single_sources': {},
        'hybrids': {},
        'unique_relevant_hits_at_20': {},
    }
    for source, rankings in raw_rankings.items():
        metrics['single_sources'][source] = evaluate_rankings(
            rankings,
            qrels,
            ks=(20, args.final_k),
        )

    fused_outputs = {}
    for combo in parse_combos(args.combos):
        name = '+'.join(combo)
        fused = fuse_rankings(
            normalized_sources,
            combo=combo,
            weights=weights,
            final_k=args.final_k,
        )
        fused_outputs[name] = fused
        metrics['hybrids'][name] = evaluate_rankings(
            fused,
            qrels,
            ks=(20, args.final_k),
        )

    dense_bm25 = fused_outputs.get('dense+bm25')
    if dense_bm25 is not None:
        for name, rankings in fused_outputs.items():
            if name == 'dense+bm25':
                continue
            metrics['unique_relevant_hits_at_20'][name] = unique_relevant_hits(
                left=rankings,
                right=dense_bm25,
                qrels=qrels,
                k=20,
            )

    write_json(args.output_dir / 'hybrid_metrics.json', metrics)
    for name, rankings in fused_outputs.items():
        safe_name = name.replace('+', '_')
        write_rankings_jsonl(
            args.output_dir / f'rankings_{safe_name}.jsonl',
            rankings,
        )
    render_summary_markdown(
        title='SAE Hybrid Contribution Report',
        metrics=metrics,
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote SAE hybrid evaluation -> {args.output_dir}')


if __name__ == '__main__':
    main()
