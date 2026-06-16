#!/usr/bin/env python3

from __future__ import annotations

import argparse
import heapq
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
)
from research_sae_m1002_block_wand_simulator import (
    build_impact_ordered,
    query_terms,
)
from research_sae_m1005_per_doc_residual import (
    compare_rankings,
    full_score_query,
    mask_head_sum,
    summarize_cost,
)
from research_sae_m1006_compact_payload import (
    build_or_load_posting_surface,
    load_multipliers,
)
from research_sae_m1008_numpy_intersection import (
    TermArray,
    build_term_arrays,
)
from research_sae_m1009_batched_accumulator import (
    ActiveTerm,
    ImpactArray,
    build_impact_arrays,
    get_impact_array,
    kth_threshold_array,
    mark_seen,
    mask_to_int,
    score_docs_numpy_intersection_array,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


Postings = Sequence[tuple[int, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1010 canary: exact block-level upper-bound skipping on top of '
            'the M1009 batched accumulator and M1008 sorted-posting finalizer.'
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
    parser.add_argument('--block-entries', type=int, default=64)
    parser.add_argument('--epsilon', type=float, default=1.0e-9)
    parser.add_argument(
        '--skip-full-verify',
        action='store_true',
        help='Skip full exact scoring after exactness is validated.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1010_block_skip] {message}', flush=True)


def block_upper_bound(
    *,
    docs: np.ndarray,
    impacts: np.ndarray,
    weight: float,
    term_index: int,
    current_head: float,
    frontier: float,
    heads: Sequence[float],
    scores: np.ndarray,
    seen_lo: np.ndarray,
    seen_hi: np.ndarray,
) -> float:
    max_upper = float('-inf')
    for doc_index, impact in zip(docs, impacts):
        doc_index_int = int(doc_index)
        mask = mask_to_int(
            doc_index=doc_index_int,
            seen_lo=seen_lo,
            seen_hi=seen_hi,
        )
        # This block provides the current term contribution explicitly.
        # Other unseen terms are bounded by their current heads. Terms already
        # seen by this document cannot contribute again.
        seen_head_sum = mask_head_sum(mask, heads)
        if mask & (1 << term_index):
            seen_head_sum -= float(current_head)
        residual = max(0.0, float(frontier) - float(current_head) - seen_head_sum)
        upper = float(scores[doc_index_int]) + float(weight) * float(impact)
        upper += residual
        if upper > max_upper:
            max_upper = upper
    return max_upper


def accumulator_block_skip_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_ordered: Mapping[str, Postings],
    sae_ordered: Mapping[int, Postings],
    lex_impact_arrays: Mapping[str, ImpactArray],
    sae_impact_arrays: Mapping[int, ImpactArray],
    lex_final_arrays: Mapping[str, TermArray],
    sae_final_arrays: Mapping[int, TermArray],
    doc_ids: Sequence[str],
    top_k: int,
    check_every: int,
    block_entries: int,
    epsilon: float,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    active_terms: list[ActiveTerm] = []
    active_arrays: list[ImpactArray] = []
    for source, term, weight in terms:
        postings = (
            lex_ordered.get(str(term), [])
            if source == 'lex'
            else sae_ordered.get(int(term), [])
        )
        if not postings or weight <= 0.0:
            continue
        active_terms.append((source, term, float(weight), postings))
        active_arrays.append(
            get_impact_array(
                source=source,
                term=term,
                lex_arrays=lex_impact_arrays,
                sae_arrays=sae_impact_arrays,
            )
        )
    if len(active_terms) > 128:
        raise ValueError(
            f'M1010 seen-mask path supports <=128 active terms, '
            f'got {len(active_terms)}',
        )

    pointers = [0] * len(active_terms)
    heads = [
        float(weight) * float(array[1][0])
        for (_source, _term, weight, _postings), array
        in zip(active_terms, active_arrays)
    ]
    frontier = sum(heads)
    queue = [
        (-head, index)
        for index, head in enumerate(heads)
        if head > 0.0
    ]
    heapq.heapify(queue)

    doc_count = len(doc_ids)
    scores = np.zeros(doc_count, dtype=np.float64)
    seen_lo = np.zeros(doc_count, dtype=np.uint64)
    seen_hi = np.zeros(doc_count, dtype=np.uint64)
    touched = np.zeros(doc_count, dtype=bool)
    touched_indices: list[int] = []

    entry_visits = 0
    block_count = 0
    skipped_blocks = 0
    skipped_entries = 0
    block_skip_checks = 0
    checks = 0
    threshold = float('-inf')
    next_check = max(1, check_every)
    block_size = max(1, block_entries)

    while queue:
        if entry_visits >= next_check:
            checks += 1
            threshold = kth_threshold_array(
                scores,
                touched_indices,
                top_k=top_k,
            )
            if frontier < threshold - epsilon:
                break
            next_check = entry_visits + max(1, check_every)

        neg_head, term_index = heapq.heappop(queue)
        head = -neg_head
        if abs(head - heads[term_index]) > 1.0e-12:
            continue

        _source, _term, weight, _postings = active_terms[term_index]
        doc_array, impact_array = active_arrays[term_index]
        pointer = pointers[term_index]
        if pointer >= doc_array.size:
            continue

        end = min(pointer + block_size, int(doc_array.size))
        docs = doc_array[pointer:end]
        impacts = impact_array[pointer:end]
        block_count += 1

        can_skip = False
        if threshold != float('-inf'):
            block_skip_checks += 1
            upper = block_upper_bound(
                docs=docs,
                impacts=impacts,
                weight=float(weight),
                term_index=term_index,
                current_head=float(head),
                frontier=float(frontier),
                heads=heads,
                scores=scores,
                seen_lo=seen_lo,
                seen_hi=seen_hi,
            )
            can_skip = upper < threshold - epsilon

        if can_skip:
            skipped_blocks += 1
            skipped_entries += int(docs.size)
        else:
            entry_visits += int(docs.size)
            scores[docs] += float(weight) * impacts
            new_docs = docs[~touched[docs]]
            if new_docs.size:
                touched[new_docs] = True
                touched_indices.extend(int(doc_index) for doc_index in new_docs)
            mark_seen(
                docs=docs,
                term_index=term_index,
                seen_lo=seen_lo,
                seen_hi=seen_hi,
            )

        pointers[term_index] = end
        next_head = (
            float(weight) * float(impact_array[end])
            if end < impact_array.size
            else 0.0
        )
        old_head = heads[term_index]
        heads[term_index] = next_head
        frontier += next_head - old_head
        if next_head > 0.0:
            heapq.heappush(queue, (-next_head, term_index))

    threshold = kth_threshold_array(scores, touched_indices, top_k=top_k)
    touched_array = np.asarray(touched_indices, dtype=np.int32)
    score_values = scores[touched_array] if touched_array.size else np.asarray([])
    global_mask = score_values + frontier >= threshold - epsilon
    global_finalize_docs = touched_array[global_mask]

    residual_finalize_docs: list[int] = []
    residual_bound_terms = 0
    mask_head_cache: dict[int, float] = {}
    for doc_index in global_finalize_docs:
        doc_index_int = int(doc_index)
        mask = mask_to_int(
            doc_index=doc_index_int,
            seen_lo=seen_lo,
            seen_hi=seen_hi,
        )
        seen_head_sum = mask_head_cache.get(mask)
        if seen_head_sum is None:
            seen_head_sum = mask_head_sum(mask, heads)
            mask_head_cache[mask] = seen_head_sum
        residual = max(0.0, frontier - seen_head_sum)
        upper = float(scores[doc_index_int]) + residual
        residual_bound_terms += len(active_terms) - int(mask.bit_count())
        if upper >= threshold - epsilon:
            residual_finalize_docs.append(doc_index_int)

    ranking, final_cost = score_docs_numpy_intersection_array(
        docs=residual_finalize_docs,
        active_terms=active_terms,
        scores=scores,
        seen_lo=seen_lo,
        seen_hi=seen_hi,
        lex_arrays=lex_final_arrays,
        sae_arrays=sae_final_arrays,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    considered_entries = entry_visits + skipped_entries
    cost = {
        'entry_visits': float(entry_visits),
        'considered_entries': float(considered_entries),
        'block_count': float(block_count),
        'block_skip_checks': float(block_skip_checks),
        'skipped_blocks': float(skipped_blocks),
        'skipped_entries': float(skipped_entries),
        'skip_entry_ratio': float(skipped_entries / max(1, considered_entries)),
        'entries_per_block': float(considered_entries / max(1, block_count)),
        'seen_docs': float(len(touched_indices)),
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
        **final_cost,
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
    log('build sorted finalization arrays')
    lex_final_arrays = build_term_arrays(lex_rows)
    sae_final_arrays = build_term_arrays(sae_rows)
    log('build impact traversal arrays')
    lex_impact_arrays = build_impact_arrays(lex_ordered)
    sae_impact_arrays = build_impact_arrays(sae_ordered)
    query_vectors = encode_queries(
        retriever=retriever,
        query_embeddings=query_embeddings,
        active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )

    full_rankings: list[list[tuple[str, float]]] = []
    block_rankings: list[list[tuple[str, float]]] = []
    full_costs: list[dict[str, float]] = []
    block_costs: list[dict[str, float]] = []
    exact = 0
    term_counts: list[float] = []
    for query_text, query_vector in zip(query_texts, query_vectors):
        terms = query_terms(
            query_text=query_text,
            query_vector=query_vector,
            sae_scale=args.sae_scale,
        )
        term_counts.append(float(len(terms)))
        full_ranking: list[tuple[str, float]] = []
        full_cost: dict[str, float] = {}
        if not args.skip_full_verify:
            full_ranking, full_cost = full_score_query(
                terms=terms,
                lex_rows=lex_rows,
                sae_rows=sae_rows,
                doc_ids=doc_ids,
                top_k=args.top_k,
            )
        block_ranking, block_cost = accumulator_block_skip_query(
            terms=terms,
            lex_ordered=lex_ordered,
            sae_ordered=sae_ordered,
            lex_impact_arrays=lex_impact_arrays,
            sae_impact_arrays=sae_impact_arrays,
            lex_final_arrays=lex_final_arrays,
            sae_final_arrays=sae_final_arrays,
            doc_ids=doc_ids,
            top_k=args.top_k,
            check_every=args.check_every,
            block_entries=args.block_entries,
            epsilon=args.epsilon,
        )
        if not args.skip_full_verify:
            full_rankings.append(full_ranking)
        block_rankings.append(block_ranking)
        if full_cost:
            full_costs.append(full_cost)
        block_costs.append(block_cost)
        if full_ranking and compare_rankings(full_ranking, block_ranking):
            exact += 1

    full_metrics = (
        evaluate(rankings=full_rankings, query_ids=query_ids, qrels=qrels)
        if not args.skip_full_verify
        else {}
    )
    block_metrics = evaluate(
        rankings=block_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    full_cost = summarize_cost(full_costs)
    block_cost = summarize_cost(block_costs)
    query_count = max(1, len(query_ids))
    avg_terms = average(term_counts)
    block_cost['exact_topk_queries'] = (
        float(exact) if not args.skip_full_verify else None
    )
    block_cost['exact_topk_ratio'] = (
        float(exact / query_count) if not args.skip_full_verify else None
    )
    if full_cost:
        block_cost['entry_vs_full_postings'] = (
            block_cost.get('entry_visits', 0.0)
            / max(1.0, full_cost.get('postings_read', 0.0))
        )
    block_cost['legacy_terms_vs_seen_all_terms'] = (
        block_cost.get('legacy_query_probe_terms', 0.0)
        / max(1.0, block_cost.get('seen_docs', 0.0) * avg_terms)
    )
    block_cost['numpy_ops_vs_legacy_terms'] = (
        block_cost.get('numpy_intersection_ops', 0.0)
        / max(1.0, block_cost.get('legacy_query_probe_terms', 0.0))
    )
    block_cost['positive_matches_vs_legacy_terms'] = (
        block_cost.get('numpy_positive_matches', 0.0)
        / max(1.0, block_cost.get('legacy_query_probe_terms', 0.0))
    )
    block_cost['positive_matches_vs_numpy_ops'] = (
        block_cost.get('numpy_positive_matches', 0.0)
        / max(1.0, block_cost.get('numpy_intersection_ops', 0.0))
    )
    log(
        'block-skip '
        f"exact={exact}/{len(query_ids) if not args.skip_full_verify else 'skip'} "
        f"skip_ratio={block_cost['skip_entry_ratio']:.3f} "
        f"numpy_ops_ratio={block_cost['numpy_ops_vs_legacy_terms']:.3f}",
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
            'block_entries': args.block_entries,
            'utility_json': str(args.utility_json) if args.utility_json else None,
            'utility_multiplier_count': len(multipliers),
            'skip_full_verify': bool(args.skip_full_verify),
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
        'block_skip': {
            'metrics': block_metrics,
            'cost': block_cost,
        },
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
