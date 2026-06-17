#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import heapq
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
    allowed_atoms,
    build_lexical_index,
    build_sae_index,
    evaluate,
    load_doc_rows,
    load_query_texts,
    top_heap,
)
from research_sae_m1002_block_wand_simulator import (
    build_impact_ordered,
    build_lookup,
    query_terms,
)
from research_sae_m1003_rich_posting_utility import (
    attach_feature_keys,
    build_lexical_rows,
    build_sae_rows,
    plain_rows,
    quantiles,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1005 canary: per-document residual upper bounds after '
            'accumulator frontier admission. This keeps exact top-k but tests '
            'whether high-fanout finalization can be pruned more tightly.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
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
    parser.add_argument('--check-every', type=int, default=256)
    parser.add_argument('--epsilon', type=float, default=1.0e-9)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1005_per_doc_residual] {message}', flush=True)


def summarize_cost(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {
        key: average([row.get(key, 0.0) for row in rows])
        for key in rows[0]
    }


def load_multipliers(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    import json

    payload = json.loads(path.read_text(encoding='utf-8'))
    return {
        str(key): float(value)
        for key, value in payload.get('multipliers', {}).items()
    }


def full_score_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_rows: Mapping[str, Sequence[tuple[int, float]]],
    sae_rows: Mapping[int, Sequence[tuple[int, float]]],
    doc_ids: Sequence[str],
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    scores: dict[int, float] = defaultdict(float)
    postings_read = 0
    for source, term, weight in terms:
        rows = lex_rows.get(str(term), []) if source == 'lex' else (
            sae_rows.get(int(term), [])
        )
        for doc_index, impact in rows:
            postings_read += 1
            scores[int(doc_index)] += float(weight) * float(impact)
    return top_heap(scores, doc_ids=doc_ids, top_k=top_k), {
        'postings_read': float(postings_read),
        'touched_docs': float(len(scores)),
    }


def kth_accumulator_threshold(
    scores: Mapping[int, float],
    *,
    doc_ids: Sequence[str],
    top_k: int,
) -> float:
    if len(scores) < top_k:
        return float('-inf')
    best = heapq.nlargest(
        top_k,
        scores.items(),
        key=lambda item: (float(item[1]), doc_ids[int(item[0])], int(item[0])),
    )
    return float(best[-1][1])


def exact_score_and_matches(
    *,
    doc_index: int,
    terms: Sequence[tuple[str, Any, float]],
    lex_lookup: Mapping[str, Mapping[int, float]],
    sae_lookup: Mapping[int, Mapping[int, float]],
) -> tuple[float, int]:
    score = 0.0
    matched_terms = 0
    for source, term, weight in terms:
        impact = (
            lex_lookup.get(str(term), {}).get(doc_index, 0.0)
            if source == 'lex'
            else sae_lookup.get(int(term), {}).get(doc_index, 0.0)
        )
        if impact > 0.0:
            matched_terms += 1
            score += float(weight) * float(impact)
    return score, matched_terms


def mask_head_sum(mask: int, heads: Sequence[float]) -> float:
    total = 0.0
    value = int(mask)
    while value:
        lowest = value & -value
        term_index = lowest.bit_length() - 1
        total += float(heads[term_index])
        value ^= lowest
    return total


def score_docs_exact(
    *,
    docs: Sequence[int],
    terms: Sequence[tuple[str, Any, float]],
    lex_lookup: Mapping[str, Mapping[int, float]],
    sae_lookup: Mapping[int, Mapping[int, float]],
    doc_ids: Sequence[str],
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    exact_scores: dict[int, float] = {}
    matched_terms = 0
    for doc_index in docs:
        score, count = exact_score_and_matches(
            doc_index=int(doc_index),
            terms=terms,
            lex_lookup=lex_lookup,
            sae_lookup=sae_lookup,
        )
        matched_terms += count
        if score > 0.0:
            exact_scores[int(doc_index)] = float(score)
    return top_heap(exact_scores, doc_ids=doc_ids, top_k=top_k), {
        'exact_score_terms': float(len(docs) * len(terms)),
        'compact_payload_terms': float(matched_terms),
    }


def accumulator_residual_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_ordered: Mapping[str, Sequence[tuple[int, float]]],
    sae_ordered: Mapping[int, Sequence[tuple[int, float]]],
    lex_lookup: Mapping[str, Mapping[int, float]],
    sae_lookup: Mapping[int, Mapping[int, float]],
    doc_ids: Sequence[str],
    top_k: int,
    check_every: int,
    epsilon: float,
) -> tuple[
    list[tuple[str, float]],
    list[tuple[str, float]],
    dict[str, float],
]:
    active_terms: list[tuple[str, Any, float, Sequence[tuple[int, float]]]] = []
    for source, term, weight in terms:
        postings = (
            lex_ordered.get(str(term), [])
            if source == 'lex'
            else sae_ordered.get(int(term), [])
        )
        if postings and weight > 0.0:
            active_terms.append((source, term, float(weight), postings))

    pointers = [0] * len(active_terms)
    heads = [
        weight * postings[0][1]
        for _source, _term, weight, postings in active_terms
    ]
    frontier = sum(heads)
    queue = [
        (-head, index)
        for index, head in enumerate(heads)
        if head > 0.0
    ]
    heapq.heapify(queue)

    accum: dict[int, float] = defaultdict(float)
    seen_masks: dict[int, int] = defaultdict(int)
    entry_visits = 0
    threshold = float('-inf')
    checks = 0
    while queue:
        if (
            entry_visits > 0
            and entry_visits % max(1, check_every) == 0
        ):
            checks += 1
            threshold = kth_accumulator_threshold(
                accum,
                doc_ids=doc_ids,
                top_k=top_k,
            )
            if frontier < threshold - epsilon:
                break

        neg_head, term_index = heapq.heappop(queue)
        head = -neg_head
        if abs(head - heads[term_index]) > 1.0e-12:
            continue
        _source, _term, weight, postings = active_terms[term_index]
        pointer = pointers[term_index]
        if pointer >= len(postings):
            continue

        doc_index, impact = postings[pointer]
        doc_index = int(doc_index)
        entry_visits += 1
        accum[doc_index] += float(weight) * float(impact)
        seen_masks[doc_index] |= 1 << term_index

        pointers[term_index] = pointer + 1
        next_head = (
            weight * postings[pointer + 1][1]
            if pointer + 1 < len(postings)
            else 0.0
        )
        heads[term_index] = next_head
        frontier += next_head - (weight * impact)
        if next_head > 0.0:
            heapq.heappush(queue, (-next_head, term_index))

    threshold = kth_accumulator_threshold(
        accum,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    global_finalize_docs = [
        doc_index
        for doc_index, score in accum.items()
        if score + frontier >= threshold - epsilon
    ]
    residual_finalize_docs: list[int] = []
    residual_bound_terms = 0
    mask_head_cache: dict[int, float] = {}
    for doc_index, score in accum.items():
        mask = seen_masks[doc_index]
        seen_head_sum = mask_head_cache.get(mask)
        if seen_head_sum is None:
            seen_head_sum = mask_head_sum(mask, heads)
            mask_head_cache[mask] = seen_head_sum
        residual = max(0.0, frontier - seen_head_sum)
        upper = float(score) + residual
        residual_bound_terms += len(active_terms) - int(
            mask.bit_count()
        )
        if upper >= threshold - epsilon:
            residual_finalize_docs.append(int(doc_index))

    global_ranking, global_cost = score_docs_exact(
        docs=global_finalize_docs,
        terms=terms,
        lex_lookup=lex_lookup,
        sae_lookup=sae_lookup,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    residual_ranking, residual_cost = score_docs_exact(
        docs=residual_finalize_docs,
        terms=terms,
        lex_lookup=lex_lookup,
        sae_lookup=sae_lookup,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    cost = {
        'entry_visits': float(entry_visits),
        'seen_docs': float(len(accum)),
        'global_finalize_docs': float(len(global_finalize_docs)),
        'residual_finalize_docs': float(len(residual_finalize_docs)),
        'global_pruned_seen_docs': float(len(accum) - len(global_finalize_docs)),
        'residual_pruned_seen_docs': float(
            len(accum) - len(residual_finalize_docs)
        ),
        'extra_pruned_vs_global': float(
            len(global_finalize_docs) - len(residual_finalize_docs)
        ),
        'global_exact_score_terms': global_cost['exact_score_terms'],
        'residual_exact_score_terms': residual_cost['exact_score_terms'],
        'global_compact_payload_terms': global_cost['compact_payload_terms'],
        'residual_compact_payload_terms': (
            residual_cost['compact_payload_terms']
        ),
        'residual_bound_terms': float(residual_bound_terms),
        'residual_mask_cache_entries': float(len(mask_head_cache)),
        'remaining_frontier': float(frontier),
        'accumulator_threshold': float(threshold),
        'checks': float(checks),
    }
    return global_ranking, residual_ranking, cost


def compare_rankings(
    left: Sequence[tuple[str, float]],
    right: Sequence[tuple[str, float]],
) -> bool:
    return [doc_id for doc_id, _score in left] == [
        doc_id for doc_id, _score in right
    ]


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
    log(f'build lexical index docs={len(doc_rows)}')
    lexical_index = build_lexical_index(doc_rows, min_df=args.min_token_df)
    log(f'build SAE index doc_active_k={args.doc_active_k}')
    sae_index = build_sae_index(
        retriever=retriever,
        doc_rows=doc_rows,
        expected_dim=args.expected_dim,
        active_k=args.doc_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )
    allowed = allowed_atoms(
        sae_index['df'],
        doc_count=len(sae_index['doc_ids']),
        df_max_ratio=args.sae_df_max_ratio,
    )
    raw_lex_rows, lex_impact_values = build_lexical_rows(
        index=lexical_index,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    raw_sae_rows, sae_impact_values = build_sae_rows(
        index=sae_index,
        allowed=allowed,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    lex_q50, lex_q90 = quantiles(lex_impact_values)
    sae_q50, sae_q90 = quantiles(sae_impact_values)
    lex_keyed = attach_feature_keys(
        source='lex',
        rows_by_term=raw_lex_rows,
        q50=lex_q50,
        q90=lex_q90,
    )
    sae_keyed = attach_feature_keys(
        source='sae',
        rows_by_term=raw_sae_rows,
        q50=sae_q50,
        q90=sae_q90,
    )
    lex_rows = plain_rows(lex_keyed, multipliers=multipliers)
    sae_rows = plain_rows(sae_keyed, multipliers=multipliers)
    lex_ordered = build_impact_ordered(lex_rows)
    sae_ordered = build_impact_ordered(sae_rows)
    lex_lookup = build_lookup(lex_rows)
    sae_lookup = build_lookup(sae_rows)
    query_vectors = encode_queries(
        retriever=retriever,
        query_embeddings=query_embeddings,
        active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )

    full_rankings: list[list[tuple[str, float]]] = []
    global_rankings: list[list[tuple[str, float]]] = []
    residual_rankings: list[list[tuple[str, float]]] = []
    full_costs: list[dict[str, float]] = []
    residual_costs: list[dict[str, float]] = []
    global_exact = 0
    residual_exact = 0
    term_counts: list[float] = []
    for query_text, query_vector in zip(query_texts, query_vectors):
        terms = query_terms(
            query_text=query_text,
            query_vector=query_vector,
            sae_scale=args.sae_scale,
        )
        term_counts.append(float(len(terms)))
        full_ranking, full_cost = full_score_query(
            terms=terms,
            lex_rows=lex_rows,
            sae_rows=sae_rows,
            doc_ids=lexical_index['doc_ids'],
            top_k=args.top_k,
        )
        global_ranking, residual_ranking, residual_cost = (
            accumulator_residual_query(
                terms=terms,
                lex_ordered=lex_ordered,
                sae_ordered=sae_ordered,
                lex_lookup=lex_lookup,
                sae_lookup=sae_lookup,
                doc_ids=lexical_index['doc_ids'],
                top_k=args.top_k,
                check_every=args.check_every,
                epsilon=args.epsilon,
            )
        )
        full_rankings.append(full_ranking)
        global_rankings.append(global_ranking)
        residual_rankings.append(residual_ranking)
        full_costs.append(full_cost)
        residual_costs.append(residual_cost)
        if compare_rankings(full_ranking, global_ranking):
            global_exact += 1
        if compare_rankings(full_ranking, residual_ranking):
            residual_exact += 1

    full_metrics = evaluate(
        rankings=full_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    global_metrics = evaluate(
        rankings=global_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    residual_metrics = evaluate(
        rankings=residual_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    full_cost = summarize_cost(full_costs)
    residual_cost = summarize_cost(residual_costs)
    query_count = max(1, len(query_ids))
    avg_terms = average(term_counts)
    residual_cost['global_exact_topk_queries'] = float(global_exact)
    residual_cost['residual_exact_topk_queries'] = float(residual_exact)
    residual_cost['global_exact_topk_ratio'] = float(global_exact / query_count)
    residual_cost['residual_exact_topk_ratio'] = float(
        residual_exact / query_count
    )
    residual_cost['entry_vs_full_postings'] = (
        residual_cost.get('entry_visits', 0.0)
        / max(1.0, full_cost.get('postings_read', 0.0))
    )
    residual_cost['global_terms_vs_seen_all_terms'] = (
        residual_cost.get('global_exact_score_terms', 0.0)
        / max(1.0, residual_cost.get('seen_docs', 0.0) * avg_terms)
    )
    residual_cost['residual_terms_vs_seen_all_terms'] = (
        residual_cost.get('residual_exact_score_terms', 0.0)
        / max(1.0, residual_cost.get('seen_docs', 0.0) * avg_terms)
    )
    residual_cost['residual_terms_vs_global_terms'] = (
        residual_cost.get('residual_exact_score_terms', 0.0)
        / max(1.0, residual_cost.get('global_exact_score_terms', 0.0))
    )
    residual_cost['compact_terms_vs_residual_terms'] = (
        residual_cost.get('residual_compact_payload_terms', 0.0)
        / max(1.0, residual_cost.get('residual_exact_score_terms', 0.0))
    )
    log(
        'residual '
        f"exact={residual_exact}/{len(query_ids)} "
        f"entry_ratio={residual_cost['entry_vs_full_postings']:.3f} "
        f"finalize_docs={residual_cost.get('residual_finalize_docs', 0.0):.1f} "
        f"terms_vs_seen={residual_cost['residual_terms_vs_seen_all_terms']:.3f}",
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
            'check_every': args.check_every,
            'utility_json': str(args.utility_json) if args.utility_json else None,
            'utility_multiplier_count': len(multipliers),
        },
        'doc_count': len(doc_rows),
        'query_count': len(query_ids),
        'full': {
            'metrics': full_metrics,
            'cost': full_cost,
        },
        'global_frontier': {
            'metrics': global_metrics,
        },
        'per_doc_residual': {
            'metrics': residual_metrics,
            'cost': residual_cost,
        },
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
