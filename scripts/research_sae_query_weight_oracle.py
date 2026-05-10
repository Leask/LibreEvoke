#!/usr/bin/env python3

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Iterable

from research_sae_common import (
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    render_summary_markdown,
    write_json,
    write_rankings_jsonl,
)
from research_sae_unified_sparse_eval import (
    Rankings,
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)
from research_sae_weight_sweep import parse_float_list


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Estimate query-adaptive SAE weight headroom.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument(
        '--sae-weights',
        default='0.5,0.75,1.0,1.25,1.5,2.0,2.5',
    )
    parser.add_argument('--final-k', type=int, default=100)
    parser.add_argument('--metric-k', type=int, default=20)
    parser.add_argument('--train-fraction', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def reciprocal_rank(
    rows: list[tuple[str, float]],
    relevant_ids: set[str],
    *,
    k: int,
) -> float:
    for rank, (doc_id, _) in enumerate(rows[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall(
    rows: list[tuple[str, float]],
    relevant_ids: set[str],
    *,
    k: int,
) -> float:
    if not relevant_ids:
        return 0.0
    hits = {
        doc_id
        for doc_id, _ in rows[:k]
        if doc_id in relevant_ids
    }
    return len(hits) / len(relevant_ids)


def filter_rankings(
    rankings: Rankings,
    query_ids: Iterable[str],
) -> Rankings:
    wanted = set(query_ids)
    return {
        query_id: rows
        for query_id, rows in rankings.items()
        if query_id in wanted
    }


def mean_reciprocal_rank(
    rankings: Rankings,
    qrels: dict[str, set[str]],
    *,
    query_ids: Iterable[str],
    k: int,
) -> float:
    values = []
    for query_id in query_ids:
        values.append(
            reciprocal_rank(
                rankings.get(query_id, []),
                qrels.get(query_id, set()),
                k=k,
            )
        )
    return sum(values) / max(1, len(values))


def build_oracle_rankings(
    *,
    rankings_by_weight: dict[float, Rankings],
    qrels: dict[str, set[str]],
    query_ids: Iterable[str],
    k: int,
) -> tuple[Rankings, dict[str, float]]:
    chosen: Rankings = {}
    weights: dict[str, float] = {}
    for query_id in query_ids:
        relevant = qrels.get(query_id, set())
        best_weight = None
        best_score = (-1.0, -1.0)
        for weight, rankings in rankings_by_weight.items():
            rows = rankings.get(query_id, [])
            score = (
                reciprocal_rank(rows, relevant, k=k),
                recall(rows, relevant, k=k),
            )
            if score > best_score:
                best_score = score
                best_weight = weight
        if best_weight is not None:
            chosen[query_id] = rankings_by_weight[best_weight][query_id]
            weights[query_id] = best_weight
    return chosen, weights


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError('--train-fraction must be between 0 and 1.')

    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    qrels = qrels_from_queries(queries)

    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)

    rankings_by_weight: dict[float, Rankings] = {}
    for sae_weight in parse_float_list(args.sae_weights):
        rankings = run_unified_sparse(
            documents=documents,
            queries=queries,
            query_latents=query_latents,
            postings=postings,
            combos=[('bm25', 'sae')],
            weights={'bm25': args.bm25_weight, 'sae': sae_weight},
            final_k=args.final_k,
            bm25_mode=args.bm25_mode,
            title_weight=args.title_weight,
            body_weight=args.body_weight,
        )
        rankings_by_weight[sae_weight] = rankings['bm25+sae']

    query_ids = [query.record_id for query in queries if query.record_id in qrels]
    rng = random.Random(args.seed)
    rng.shuffle(query_ids)
    train_size = int(len(query_ids) * args.train_fraction)
    train_ids = query_ids[:train_size]
    test_ids = query_ids[train_size:]

    train_scores = {
        weight: mean_reciprocal_rank(
            rankings,
            qrels,
            query_ids=train_ids,
            k=args.metric_k,
        )
        for weight, rankings in rankings_by_weight.items()
    }
    best_fixed_weight = max(train_scores, key=train_scores.get)
    fixed_test = filter_rankings(rankings_by_weight[best_fixed_weight], test_ids)

    oracle_test, oracle_weights = build_oracle_rankings(
        rankings_by_weight=rankings_by_weight,
        qrels=qrels,
        query_ids=test_ids,
        k=args.metric_k,
    )

    metrics = {
        'config': {
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'title_weight': args.title_weight,
            'body_weight': args.body_weight,
            'bm25_weight': args.bm25_weight,
            'sae_weights': parse_float_list(args.sae_weights),
            'final_k': args.final_k,
            'metric_k': args.metric_k,
            'train_fraction': args.train_fraction,
            'seed': args.seed,
        },
        'index': {
            'documents': len(documents),
            'bm25': bm25_stats,
            'sae': sae_stats,
            'dimensions': len(postings),
            'postings': bm25_stats['postings'] + sae_stats['postings'],
        },
        'split': {
            'train_queries': len(train_ids),
            'test_queries': len(test_ids),
        },
        'train_scores': train_scores,
        'best_fixed_weight': best_fixed_weight,
        'fixed_test': evaluate_rankings(
            fixed_test,
            {query_id: qrels[query_id] for query_id in test_ids},
            ks=(args.metric_k, args.final_k),
        ),
        'oracle_test': evaluate_rankings(
            oracle_test,
            {query_id: qrels[query_id] for query_id in test_ids},
            ks=(args.metric_k, args.final_k),
        ),
        'oracle_weight_distribution': dict(Counter(oracle_weights.values())),
    }
    write_json(args.output_dir / 'query_weight_oracle.json', metrics)
    write_rankings_jsonl(
        args.output_dir / 'rankings_fixed_test.jsonl',
        fixed_test,
    )
    write_rankings_jsonl(
        args.output_dir / 'rankings_oracle_test.jsonl',
        oracle_test,
    )
    render_summary_markdown(
        title='Unified BM25 + SAE Query Weight Oracle',
        metrics=metrics,
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote query weight oracle -> {args.output_dir}')


if __name__ == '__main__':
    main()
