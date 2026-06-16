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
    evaluate,
    load_doc_rows,
    load_query_texts,
    top_heap,
)
from research_sae_m1002_block_wand_simulator import (
    build_impact_ordered,
    query_terms,
)
from research_sae_m1005_per_doc_residual import (
    compare_rankings,
    full_score_query,
    kth_accumulator_threshold,
    mask_head_sum,
    summarize_cost,
)
from research_sae_m1006_compact_payload import (
    build_or_load_posting_surface,
    load_multipliers,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


Postings = Sequence[tuple[int, float]]
ActiveTerm = tuple[str, Any, float, Postings]
TermKey = tuple[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1007 canary: term-major exact finalization for unified '
            'lexical + SAE postings. This estimates the native lower bound '
            'after M1006 showed doc-local hash probing still pays mostly '
            'negative probes.'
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
    parser.add_argument('--check-every', type=int, default=256)
    parser.add_argument('--epsilon', type=float, default=1.0e-9)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1007_term_major] {message}', flush=True)


def term_id(source: str, term: Any) -> TermKey:
    if source == 'lex':
        return ('lex', str(term))
    return ('sae', int(term))


def term_lookup(
    *,
    source: str,
    term: Any,
    postings: Postings,
    cache: dict[TermKey, dict[int, float]],
) -> dict[int, float]:
    key = term_id(source, term)
    lookup = cache.get(key)
    if lookup is None:
        lookup = {int(doc_index): float(impact) for doc_index, impact in postings}
        cache[key] = lookup
    return lookup


def score_docs_term_major(
    *,
    docs: Sequence[int],
    active_terms: Sequence[ActiveTerm],
    accum: Mapping[int, float],
    seen_masks: Mapping[int, int],
    doc_ids: Sequence[str],
    top_k: int,
    lookup_cache: dict[TermKey, dict[int, float]],
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    finalized_docs = [int(doc_index) for doc_index in docs]
    finalized_set = set(finalized_docs)
    exact_scores = {
        int(doc_index): float(accum.get(int(doc_index), 0.0))
        for doc_index in finalized_docs
    }
    matched_terms = 0
    reused_terms = 0
    native_intersection_ops = 0
    full_scan_entries = 0
    lookup_path_docs = 0
    postings_path_entries = 0

    for term_index, (source, term, weight, postings) in enumerate(active_terms):
        postings_len = len(postings)
        full_scan_entries += postings_len
        native_intersection_ops += min(postings_len, len(finalized_docs))
        bit = 1 << term_index

        if postings_len <= len(finalized_docs):
            postings_path_entries += postings_len
            for doc_index, impact in postings:
                doc_index = int(doc_index)
                if doc_index not in finalized_set:
                    continue
                if int(seen_masks.get(doc_index, 0)) & bit:
                    reused_terms += 1
                    continue
                matched_terms += 1
                exact_scores[doc_index] += float(weight) * float(impact)
        else:
            lookup_path_docs += len(finalized_docs)
            lookup = term_lookup(
                source=source,
                term=term,
                postings=postings,
                cache=lookup_cache,
            )
            for doc_index in finalized_docs:
                if int(seen_masks.get(doc_index, 0)) & bit:
                    reused_terms += 1
                    continue
                impact = lookup.get(doc_index, 0.0)
                if impact > 0.0:
                    matched_terms += 1
                    exact_scores[doc_index] += float(weight) * float(impact)

    return top_heap(exact_scores, doc_ids=doc_ids, top_k=top_k), {
        'term_major_native_intersection_ops': float(native_intersection_ops),
        'term_major_full_scan_entries': float(full_scan_entries),
        'term_major_postings_path_entries': float(postings_path_entries),
        'term_major_lookup_path_docs': float(lookup_path_docs),
        'term_major_matched_terms': float(matched_terms),
        'term_major_reused_terms': float(reused_terms),
        'term_major_lookup_cache_terms': float(len(lookup_cache)),
    }


def accumulator_term_major_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_ordered: Mapping[str, Postings],
    sae_ordered: Mapping[int, Postings],
    doc_ids: Sequence[str],
    top_k: int,
    check_every: int,
    epsilon: float,
    lookup_cache: dict[TermKey, dict[int, float]],
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    active_terms: list[ActiveTerm] = []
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
        residual_bound_terms += len(active_terms) - int(mask.bit_count())
        if upper >= threshold - epsilon:
            residual_finalize_docs.append(int(doc_index))

    ranking, term_major_cost = score_docs_term_major(
        docs=residual_finalize_docs,
        active_terms=active_terms,
        accum=accum,
        seen_masks=seen_masks,
        doc_ids=doc_ids,
        top_k=top_k,
        lookup_cache=lookup_cache,
    )
    cost = {
        'entry_visits': float(entry_visits),
        'seen_docs': float(len(accum)),
        'global_finalize_docs': float(len(global_finalize_docs)),
        'residual_finalize_docs': float(len(residual_finalize_docs)),
        'extra_pruned_vs_global': float(
            len(global_finalize_docs) - len(residual_finalize_docs)
        ),
        'legacy_query_probe_terms': float(
            len(residual_finalize_docs) * len(terms)
        ),
        'active_legacy_query_probe_terms': float(
            len(residual_finalize_docs) * len(active_terms)
        ),
        'residual_bound_terms': float(residual_bound_terms),
        'residual_mask_cache_entries': float(len(mask_head_cache)),
        'remaining_frontier': float(frontier),
        'accumulator_threshold': float(threshold),
        'checks': float(checks),
        **term_major_cost,
    }
    return ranking, cost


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
    lex_ordered = build_impact_ordered(lex_rows)
    sae_ordered = build_impact_ordered(sae_rows)
    query_vectors = encode_queries(
        retriever=retriever,
        query_embeddings=query_embeddings,
        active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )

    full_rankings: list[list[tuple[str, float]]] = []
    term_major_rankings: list[list[tuple[str, float]]] = []
    full_costs: list[dict[str, float]] = []
    term_major_costs: list[dict[str, float]] = []
    exact = 0
    term_counts: list[float] = []
    lookup_cache: dict[TermKey, dict[int, float]] = {}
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
            doc_ids=doc_ids,
            top_k=args.top_k,
        )
        term_ranking, term_cost = accumulator_term_major_query(
            terms=terms,
            lex_ordered=lex_ordered,
            sae_ordered=sae_ordered,
            doc_ids=doc_ids,
            top_k=args.top_k,
            check_every=args.check_every,
            epsilon=args.epsilon,
            lookup_cache=lookup_cache,
        )
        full_rankings.append(full_ranking)
        term_major_rankings.append(term_ranking)
        full_costs.append(full_cost)
        term_major_costs.append(term_cost)
        if compare_rankings(full_ranking, term_ranking):
            exact += 1

    full_metrics = evaluate(
        rankings=full_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    term_major_metrics = evaluate(
        rankings=term_major_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    full_cost = summarize_cost(full_costs)
    term_major_cost = summarize_cost(term_major_costs)
    query_count = max(1, len(query_ids))
    avg_terms = average(term_counts)
    term_major_cost['exact_topk_queries'] = float(exact)
    term_major_cost['exact_topk_ratio'] = float(exact / query_count)
    term_major_cost['entry_vs_full_postings'] = (
        term_major_cost.get('entry_visits', 0.0)
        / max(1.0, full_cost.get('postings_read', 0.0))
    )
    term_major_cost['legacy_terms_vs_seen_all_terms'] = (
        term_major_cost.get('legacy_query_probe_terms', 0.0)
        / max(1.0, term_major_cost.get('seen_docs', 0.0) * avg_terms)
    )
    term_major_cost['native_ops_vs_legacy_terms'] = (
        term_major_cost.get('term_major_native_intersection_ops', 0.0)
        / max(1.0, term_major_cost.get('legacy_query_probe_terms', 0.0))
    )
    term_major_cost['positive_matches_vs_legacy_terms'] = (
        term_major_cost.get('term_major_matched_terms', 0.0)
        / max(1.0, term_major_cost.get('legacy_query_probe_terms', 0.0))
    )
    term_major_cost['positive_matches_vs_native_ops'] = (
        term_major_cost.get('term_major_matched_terms', 0.0)
        / max(
            1.0,
            term_major_cost.get('term_major_native_intersection_ops', 0.0),
        )
    )
    term_major_cost['full_scan_vs_full_postings'] = (
        term_major_cost.get('term_major_full_scan_entries', 0.0)
        / max(1.0, full_cost.get('postings_read', 0.0))
    )
    log(
        'term-major '
        f"exact={exact}/{len(query_ids)} "
        f"entry_ratio={term_major_cost['entry_vs_full_postings']:.3f} "
        f"native_ops_ratio="
        f"{term_major_cost['native_ops_vs_legacy_terms']:.3f}",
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
        'term_major': {
            'metrics': term_major_metrics,
            'cost': term_major_cost,
        },
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
