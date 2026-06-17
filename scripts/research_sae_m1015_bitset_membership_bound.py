#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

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
from research_sae_m1013_oracle_block_max import full_score_with_scores
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


Postings = Sequence[tuple[int, float]]
TermMasks = dict[int, int]
TermMaxes = dict[int, float]
TermCounts = dict[int, int]
ActiveTerm = tuple[str, Any, float, TermMasks, TermMaxes, TermCounts]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1015 diagnostic: exact membership-aware block bound using '
            '64-bit block masks. This replaces the M1014 per-doc membership '
            'loop with word/vector-lane operations while keeping exact top-k '
            'diagnostics.'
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
    parser.add_argument('--doc-block-size', type=int, default=64)
    parser.add_argument('--epsilon', type=float, default=1.0e-9)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1015_bitset_membership] {message}', flush=True)


def mask_to_bool(mask: int, *, block_size: int) -> np.ndarray:
    shifts = np.arange(block_size, dtype=np.uint64)
    return ((np.uint64(mask) >> shifts) & np.uint64(1)).astype(bool)


def build_bitset_metadata(
    rows_by_term: Mapping[Any, Postings],
    *,
    block_size: int,
) -> tuple[dict[Any, TermMasks], dict[Any, TermMaxes], dict[Any, TermCounts]]:
    if block_size > 64:
        raise ValueError('M1015 bitset canary currently supports block_size <= 64')
    term_masks: dict[Any, TermMasks] = {}
    term_maxes: dict[Any, TermMaxes] = {}
    term_counts: dict[Any, TermCounts] = {}
    for term, rows in rows_by_term.items():
        if not rows:
            continue
        masks: TermMasks = defaultdict(int)
        maxes: TermMaxes = {}
        counts: TermCounts = defaultdict(int)
        for doc_index, impact in rows:
            value = max(0.0, float(impact))
            if value <= 0.0:
                continue
            block_id = int(doc_index) // block_size
            offset = int(doc_index) % block_size
            masks[block_id] |= 1 << offset
            counts[block_id] += 1
            if value > maxes.get(block_id, 0.0):
                maxes[block_id] = value
        if masks:
            term_masks[term] = dict(masks)
            term_maxes[term] = dict(maxes)
            term_counts[term] = dict(counts)
    return term_masks, term_maxes, term_counts


def active_terms_for_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_masks: Mapping[str, TermMasks],
    sae_masks: Mapping[int, TermMasks],
    lex_maxes: Mapping[str, TermMaxes],
    sae_maxes: Mapping[int, TermMaxes],
    lex_counts: Mapping[str, TermCounts],
    sae_counts: Mapping[int, TermCounts],
) -> list[ActiveTerm]:
    active: list[ActiveTerm] = []
    for source, term, weight in terms:
        if weight <= 0.0:
            continue
        if source == 'lex':
            key = str(term)
            masks = lex_masks.get(key, {})
            maxes = lex_maxes.get(key, {})
            counts = lex_counts.get(key, {})
        else:
            key = int(term)
            masks = sae_masks.get(key, {})
            maxes = sae_maxes.get(key, {})
            counts = sae_counts.get(key, {})
        if masks:
            active.append((source, term, float(weight), masks, maxes, counts))
    return active


def bitset_membership_query(
    *,
    scores: Mapping[int, float],
    terms: Sequence[tuple[str, Any, float]],
    lex_masks: Mapping[str, TermMasks],
    sae_masks: Mapping[int, TermMasks],
    lex_maxes: Mapping[str, TermMaxes],
    sae_maxes: Mapping[int, TermMaxes],
    lex_counts: Mapping[str, TermCounts],
    sae_counts: Mapping[int, TermCounts],
    doc_ids: Sequence[str],
    top_k: int,
    block_size: int,
    epsilon: float,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    active = active_terms_for_query(
        terms=terms,
        lex_masks=lex_masks,
        sae_masks=sae_masks,
        lex_maxes=lex_maxes,
        sae_maxes=sae_maxes,
        lex_counts=lex_counts,
        sae_counts=sae_counts,
    )

    upper_arrays: dict[int, np.ndarray] = {}
    block_decoded_postings: dict[int, int] = defaultdict(int)
    active_block_hits = 0
    bitset_word_ops = 0
    bitset_lane_ops = 0
    mask_cache: dict[int, np.ndarray] = {}
    for _source, _term, weight, masks, maxes, counts in active:
        for block_id, mask in masks.items():
            active_block_hits += 1
            bitset_word_ops += 1
            bitset_lane_ops += block_size
            block_decoded_postings[int(block_id)] += int(
                counts.get(int(block_id), 0),
            )
            contribution = float(weight) * float(maxes.get(int(block_id), 0.0))
            if contribution <= 0.0:
                continue
            values = upper_arrays.get(int(block_id))
            if values is None:
                values = np.zeros(block_size, dtype=np.float64)
                upper_arrays[int(block_id)] = values
            bits = mask_cache.get(int(mask))
            if bits is None:
                bits = mask_to_bool(int(mask), block_size=block_size)
                mask_cache[int(mask)] = bits
            values[bits] += contribution

    block_upper = {
        block_id: float(values.max()) if values.size else 0.0
        for block_id, values in upper_arrays.items()
    }
    exact_block_max: dict[int, float] = defaultdict(float)
    docs_by_block: dict[int, list[int]] = defaultdict(list)
    for doc_index, score in scores.items():
        block_id = int(doc_index) // block_size
        docs_by_block[block_id].append(int(doc_index))
        if float(score) > exact_block_max[block_id]:
            exact_block_max[block_id] = float(score)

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
        'bitset_word_ops': float(bitset_word_ops),
        'bitset_lane_ops': float(bitset_lane_ops),
        'opened_blocks': float(opened_blocks),
        'skipped_blocks': float(skipped_blocks),
        'skip_block_ratio': float(skipped_blocks / max(1, total_blocks)),
        'opened_decoded_postings': float(opened_decoded_postings),
        'candidate_docs_scored': float(len(opened_scores)),
        'bitset_upper_to_exact_ratio': average(upper_to_exact_ratios),
        'bitset_minus_exact_upper': average(upper_gaps),
        'mask_cache_entries': float(len(mask_cache)),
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
    log(f'build bitset metadata block_size={args.doc_block_size}')
    lex_masks, lex_maxes, lex_counts = build_bitset_metadata(
        lex_rows,
        block_size=args.doc_block_size,
    )
    sae_masks, sae_maxes, sae_counts = build_bitset_metadata(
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
    bitset_rankings: list[list[tuple[str, float]]] = []
    full_costs: list[dict[str, float]] = []
    bitset_costs: list[dict[str, float]] = []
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
        bitset_ranking, bitset_cost = bitset_membership_query(
            scores=full_scores,
            terms=terms,
            lex_masks=lex_masks,
            sae_masks=sae_masks,
            lex_maxes=lex_maxes,
            sae_maxes=sae_maxes,
            lex_counts=lex_counts,
            sae_counts=sae_counts,
            doc_ids=doc_ids,
            top_k=args.top_k,
            block_size=args.doc_block_size,
            epsilon=args.epsilon,
        )
        full_rankings.append(full_ranking)
        bitset_rankings.append(bitset_ranking)
        full_costs.append(full_cost)
        bitset_costs.append(bitset_cost)
        if compare_rankings(full_ranking, bitset_ranking):
            exact += 1

    full_metrics = evaluate(rankings=full_rankings, query_ids=query_ids, qrels=qrels)
    bitset_metrics = evaluate(
        rankings=bitset_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    full_cost = summarize_cost(full_costs)
    bitset_cost = summarize_cost(bitset_costs)
    bitset_cost['exact_topk_queries'] = float(exact)
    bitset_cost['exact_topk_ratio'] = float(exact / max(1, len(query_ids)))
    bitset_cost['opened_decoded_vs_full_postings'] = (
        bitset_cost.get('opened_decoded_postings', 0.0)
        / max(1.0, full_cost.get('postings_read', 0.0))
    )
    bitset_cost['bitset_word_ops_vs_full_postings'] = (
        bitset_cost.get('bitset_word_ops', 0.0)
        / max(1.0, full_cost.get('postings_read', 0.0))
    )
    log(
        f'bitset exact={exact}/{len(query_ids)} '
        f"skip={bitset_cost.get('skip_block_ratio', 0.0):.3f} "
        f"decoded_ratio={bitset_cost['opened_decoded_vs_full_postings']:.3f} "
        f"word/full={bitset_cost['bitset_word_ops_vs_full_postings']:.3f}",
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
        'bitset_membership_bound': {
            'metrics': bitset_metrics,
            'cost': bitset_cost,
        },
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
