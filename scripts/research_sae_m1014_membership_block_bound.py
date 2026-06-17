#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
from math import ceil
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import write_json
from research_sae_m1000_sae_bm25_atoms import (
    average,
    encode_queries,
    load_qrels,
    load_queries,
    resolve_device,
)
from research_sae_m1000_unified_posting_surface import (
    evaluate,
    load_doc_rows,
    load_query_texts,
    top_heap,
)
from research_sae_m1002_block_wand_simulator import query_terms
from research_sae_m1005_per_doc_residual import (
    compare_rankings,
    summarize_cost,
)
from research_sae_m1006_compact_payload import (
    build_or_load_posting_surface,
    load_multipliers,
)
from research_sae_m1011_doc_block_wand import (
    active_terms_for_query,
    build_doc_block_arrays,
)
from research_sae_m1013_oracle_block_max import full_score_with_scores
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


Postings = Sequence[tuple[int, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1014 diagnostic: membership-aware safe block upper bounds. '
            'Instead of summing every active term max for the whole block, '
            'apply each term max only to docs in that term block, equivalent '
            'to a bitmap/bitset upper-bound simulator.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--posting-cache', type=Path, default=None)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--sae-df-max-ratio', type=float, default=0.0)
    parser.add_argument('--sae-scale', type=float, default=2.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--encode-batch-size', type=int, default=512)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--min-token-df', type=int, default=1)
    parser.add_argument('--utility-json', type=Path, default=None)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--doc-block-size', type=int, default=512)
    parser.add_argument('--epsilon', type=float, default=1.0e-9)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1014_membership_block_bound] {message}', flush=True)


def membership_bound_query(
    *,
    scores: Mapping[int, float],
    terms: Sequence[tuple[str, Any, float]],
    lex_blocks: Mapping[str, Any],
    sae_blocks: Mapping[int, Any],
    lex_block_max: Mapping[str, Mapping[int, float]],
    sae_block_max: Mapping[int, Mapping[int, float]],
    doc_ids: Sequence[str],
    top_k: int,
    block_size: int,
    epsilon: float,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    active = active_terms_for_query(
        terms=terms,
        lex_blocks=lex_blocks,
        sae_blocks=sae_blocks,
        lex_block_max=lex_block_max,
        sae_block_max=sae_block_max,
    )

    doc_upper_by_block: dict[int, dict[int, float]] = defaultdict(
        lambda: defaultdict(float),
    )
    block_decoded_postings: dict[int, int] = defaultdict(int)
    active_block_hits = 0
    membership_doc_visits = 0
    membership_word_ops = 0
    words_per_block = ceil(block_size / 64)
    for _source, _term, weight, blocks, maxes in active:
        for block_id, block in blocks.items():
            active_block_hits += 1
            membership_word_ops += words_per_block
            docs, _impacts, _block_max = block
            membership_doc_visits += int(docs.size)
            block_decoded_postings[int(block_id)] += int(docs.size)
            contribution = float(weight) * float(maxes.get(int(block_id), 0.0))
            if contribution <= 0.0:
                continue
            doc_upper = doc_upper_by_block[int(block_id)]
            for doc_index in docs:
                doc_upper[int(doc_index)] += contribution

    exact_block_max: dict[int, float] = defaultdict(float)
    docs_by_block: dict[int, list[int]] = defaultdict(list)
    for doc_index, score in scores.items():
        block_id = int(doc_index) // block_size
        docs_by_block[block_id].append(int(doc_index))
        if float(score) > exact_block_max[block_id]:
            exact_block_max[block_id] = float(score)

    block_upper = {
        block_id: max(values.values()) if values else 0.0
        for block_id, values in doc_upper_by_block.items()
    }
    ranked_blocks = sorted(
        block_upper.items(),
        key=lambda item: (-item[1], item[0]),
    )
    opened_scores: dict[int, float] = {}
    opened_blocks = 0
    skipped_blocks = 0
    opened_decoded_postings = 0
    threshold = float('-inf')
    upper_to_exact_ratios: list[float] = []
    upper_gaps: list[float] = []

    for block_offset, (block_id, upper) in enumerate(ranked_blocks):
        if threshold != float('-inf') and upper < threshold - epsilon:
            skipped_blocks = len(ranked_blocks) - block_offset
            break
        opened_blocks += 1
        opened_decoded_postings += int(block_decoded_postings.get(block_id, 0))
        exact_max = float(exact_block_max.get(block_id, 0.0))
        if exact_max > 0.0:
            upper_to_exact_ratios.append(float(upper) / exact_max)
            upper_gaps.append(float(upper) - exact_max)

        for doc_index in docs_by_block.get(block_id, []):
            opened_scores[int(doc_index)] = float(scores[int(doc_index)])
        if len(opened_scores) >= top_k:
            threshold = top_heap(
                opened_scores,
                doc_ids=doc_ids,
                top_k=top_k,
            )[-1][1]

    ranking = top_heap(opened_scores, doc_ids=doc_ids, top_k=top_k)
    total_blocks = len(ranked_blocks)
    return ranking, {
        'active_terms': float(len(active)),
        'block_upper_candidates': float(total_blocks),
        'active_block_hits': float(active_block_hits),
        'membership_doc_visits': float(membership_doc_visits),
        'membership_word_ops': float(membership_word_ops),
        'opened_blocks': float(opened_blocks),
        'skipped_blocks': float(skipped_blocks),
        'skip_block_ratio': float(skipped_blocks / max(1, total_blocks)),
        'opened_decoded_postings': float(opened_decoded_postings),
        'candidate_docs_scored': float(len(opened_scores)),
        'membership_upper_to_exact_ratio': average(upper_to_exact_ratios),
        'membership_minus_exact_upper': average(upper_gaps),
        'block_threshold': float(threshold),
    }


def main() -> int:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = validate_checkpoint(
        args.checkpoint,
        expected_dim=args.expected_dim,
        expected_features=args.expected_features,
    )
    device = resolve_device(args.device)
    multipliers = load_multipliers(args.utility_json)
    qrels = load_qrels(args.qrels_path, dataset=args.dataset)
    query_ids, query_embeddings = load_queries(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        qrels=qrels,
        expected_dim=args.expected_dim,
    )
    query_texts = load_query_texts(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        query_ids=query_ids,
    )
    if args.max_queries > 0:
        query_ids = query_ids[:args.max_queries]
        query_embeddings = query_embeddings[:args.max_queries]
        query_texts = query_texts[:args.max_queries]

    doc_rows = load_doc_rows(args.dataset_root / 'documents.jsonl')
    retriever = load_retriever(args.checkpoint, device=device)
    surface = build_or_load_posting_surface(
        args=args,
        doc_rows=doc_rows,
        retriever=retriever,
        device=device,
        multipliers=multipliers,
    )
    doc_ids = surface['doc_ids']
    lex_rows = surface['lex_rows']
    sae_rows = surface['sae_rows']
    log(f'build doc-block metadata block_size={args.doc_block_size}')
    lex_blocks, lex_block_max = build_doc_block_arrays(
        lex_rows,
        block_size=args.doc_block_size,
    )
    sae_blocks, sae_block_max = build_doc_block_arrays(
        sae_rows,
        block_size=args.doc_block_size,
    )
    query_vectors = encode_queries(
        retriever=retriever,
        query_embeddings=query_embeddings,
        active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )

    full_rankings: list[list[tuple[str, float]]] = []
    membership_rankings: list[list[tuple[str, float]]] = []
    full_costs: list[dict[str, float]] = []
    membership_costs: list[dict[str, float]] = []
    exact = 0
    for query_text, query_vector in zip(query_texts, query_vectors):
        terms = query_terms(
            query_text=query_text,
            query_vector=query_vector,
            sae_scale=args.sae_scale,
        )
        full_ranking, full_cost, full_scores = full_score_with_scores(
            terms=terms,
            lex_rows=lex_rows,
            sae_rows=sae_rows,
            doc_ids=doc_ids,
            top_k=args.top_k,
        )
        membership_ranking, membership_cost = membership_bound_query(
            scores=full_scores,
            terms=terms,
            lex_blocks=lex_blocks,
            sae_blocks=sae_blocks,
            lex_block_max=lex_block_max,
            sae_block_max=sae_block_max,
            doc_ids=doc_ids,
            top_k=args.top_k,
            block_size=args.doc_block_size,
            epsilon=args.epsilon,
        )
        full_rankings.append(full_ranking)
        membership_rankings.append(membership_ranking)
        full_costs.append(full_cost)
        membership_costs.append(membership_cost)
        if compare_rankings(full_ranking, membership_ranking):
            exact += 1

    full_metrics = evaluate(rankings=full_rankings, query_ids=query_ids, qrels=qrels)
    membership_metrics = evaluate(
        rankings=membership_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    full_cost = summarize_cost(full_costs)
    membership_cost = summarize_cost(membership_costs)
    membership_cost['exact_topk_queries'] = float(exact)
    membership_cost['exact_topk_ratio'] = float(exact / max(1, len(query_ids)))
    membership_cost['opened_decoded_vs_full_postings'] = (
        membership_cost.get('opened_decoded_postings', 0.0)
        / max(1.0, full_cost.get('postings_read', 0.0))
    )
    membership_cost['membership_doc_visits_vs_full_postings'] = (
        membership_cost.get('membership_doc_visits', 0.0)
        / max(1.0, full_cost.get('postings_read', 0.0))
    )
    log(
        f'membership exact={exact}/{len(query_ids)} '
        f"skip={membership_cost.get('skip_block_ratio', 0.0):.3f} "
        f"decoded_ratio={membership_cost['opened_decoded_vs_full_postings']:.3f} "
        f"upper/exact={membership_cost.get('membership_upper_to_exact_ratio', 0.0):.1f}",
    )
    write_json(args.output_json, {
        'config': {
            'dataset': args.dataset,
            'dataset_root': str(args.dataset_root),
            'qrels_path': str(args.qrels_path),
            'checkpoint': str(args.checkpoint),
            'checkpoint_info': checkpoint,
            'doc_active_k': args.doc_active_k,
            'query_active_k': args.query_active_k,
            'sae_df_max_ratio': args.sae_df_max_ratio,
            'sae_scale': args.sae_scale,
            'top_k': args.top_k,
            'max_queries': args.max_queries,
            'doc_block_size': args.doc_block_size,
            'utility_json': str(args.utility_json) if args.utility_json else None,
            'utility_multiplier_count': len(multipliers),
            'posting_cache': (
                str(args.posting_cache) if args.posting_cache else None
            ),
        },
        'doc_count': len(doc_rows),
        'query_count': len(query_ids),
        'full': {
            'metrics': full_metrics,
            'cost': full_cost,
        },
        'membership_block_bound': {
            'metrics': membership_metrics,
            'cost': membership_cost,
        },
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
