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
    full_score_query,
    summarize_cost,
)
from research_sae_m1006_compact_payload import (
    build_or_load_posting_surface,
    load_multipliers,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


Postings = Sequence[tuple[int, float]]
BlockArray = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]
TermBlocks = dict[int, BlockArray]
ActiveTerm = tuple[str, Any, float, TermBlocks, Mapping[int, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1012 canary: exact block top-r head/tail pruning. Blocks are '
            'still bounded by per-term block max, but opened blocks first '
            'decode only top-r postings per active term. The remaining tail '
            'max scores form an exact residual upper bound before M1008-style '
            'candidate finalization.'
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
    parser.add_argument(
        '--head-per-term',
        type=int,
        action='append',
        default=[],
        help='Per-term top-r postings to decode before tail pruning.',
    )
    parser.add_argument('--epsilon', type=float, default=1.0e-9)
    parser.add_argument(
        '--skip-full-verify',
        action='store_true',
        help='Skip full exact scoring after exactness is validated.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1012_block_head_tail] {message}', flush=True)


def build_block_arrays(
    rows_by_term: Mapping[Any, Postings],
    *,
    block_size: int,
) -> tuple[dict[Any, TermBlocks], dict[Any, dict[int, float]]]:
    term_blocks: dict[Any, TermBlocks] = {}
    term_block_max: dict[Any, dict[int, float]] = {}
    for term, rows in rows_by_term.items():
        if not rows:
            continue
        grouped_docs: dict[int, list[int]] = defaultdict(list)
        grouped_impacts: dict[int, list[float]] = defaultdict(list)
        grouped_max: dict[int, float] = {}
        for doc_index, impact in rows:
            value = max(0.0, float(impact))
            if value <= 0.0:
                continue
            block_id = int(doc_index) // block_size
            grouped_docs[block_id].append(int(doc_index))
            grouped_impacts[block_id].append(value)
            if value > grouped_max.get(block_id, 0.0):
                grouped_max[block_id] = value

        blocks: TermBlocks = {}
        for block_id, docs_list in grouped_docs.items():
            docs = np.asarray(docs_list, dtype=np.int32)
            impacts = np.asarray(grouped_impacts[block_id], dtype=np.float64)
            doc_order = np.argsort(docs, kind='stable')
            impact_order = np.argsort(-impacts, kind='stable')
            blocks[int(block_id)] = (
                docs[doc_order],
                impacts[doc_order],
                docs[impact_order],
                impacts[impact_order],
                float(grouped_max[int(block_id)]),
            )
        if blocks:
            term_blocks[term] = blocks
            term_block_max[term] = dict(grouped_max)
    return term_blocks, term_block_max


def active_terms_for_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_blocks: Mapping[str, TermBlocks],
    sae_blocks: Mapping[int, TermBlocks],
    lex_block_max: Mapping[str, Mapping[int, float]],
    sae_block_max: Mapping[int, Mapping[int, float]],
) -> list[ActiveTerm]:
    active: list[ActiveTerm] = []
    for source, term, weight in terms:
        if weight <= 0.0:
            continue
        if source == 'lex':
            key = str(term)
            blocks = lex_blocks.get(key, {})
            maxes = lex_block_max.get(key, {})
        else:
            key = int(term)
            blocks = sae_blocks.get(key, {})
            maxes = sae_block_max.get(key, {})
        if blocks:
            active.append((source, term, float(weight), blocks, maxes))
    return active


def threshold_from_scores(
    scores: Mapping[int, float],
    *,
    doc_ids: Sequence[str],
    top_k: int,
) -> float:
    if len(scores) < top_k:
        return float('-inf')
    ranking = top_heap(scores, doc_ids=doc_ids, top_k=top_k)
    return float(ranking[-1][1])


def exact_score_candidates(
    *,
    candidates: Sequence[int],
    block_id: int,
    active: Sequence[ActiveTerm],
) -> tuple[dict[int, float], dict[str, float]]:
    if not candidates:
        return {}, {
            'finalization_doc_searches': 0.0,
            'finalization_posting_searches': 0.0,
            'finalization_positive_matches': 0.0,
        }

    candidate_docs = np.asarray(sorted(set(int(doc) for doc in candidates)),
                                dtype=np.int32)
    scores: dict[int, float] = defaultdict(float)
    doc_searches = 0
    posting_searches = 0
    positive_matches = 0

    for _source, _term, weight, blocks, _maxes in active:
        block = blocks.get(block_id)
        if block is None:
            continue
        doc_docs, doc_impacts, _impact_docs, _impact_impacts, _max = block
        if doc_docs.size == 0:
            continue

        if candidate_docs.size <= doc_docs.size:
            doc_searches += int(candidate_docs.size)
            positions = np.searchsorted(doc_docs, candidate_docs)
            valid = positions < doc_docs.size
            if not np.any(valid):
                continue
            valid_positions = positions[valid]
            valid_docs = candidate_docs[valid]
            matched = doc_docs[valid_positions] == valid_docs
            if not np.any(matched):
                continue
            matched_docs = valid_docs[matched]
            matched_impacts = doc_impacts[valid_positions[matched]]
        else:
            posting_searches += int(doc_docs.size)
            positions = np.searchsorted(candidate_docs, doc_docs)
            valid = positions < candidate_docs.size
            if not np.any(valid):
                continue
            valid_positions = positions[valid]
            valid_docs = doc_docs[valid]
            matched = candidate_docs[valid_positions] == valid_docs
            if not np.any(matched):
                continue
            matched_docs = valid_docs[matched]
            matched_impacts = doc_impacts[valid][matched]

        positive_matches += int(matched_docs.size)
        for doc_index, impact in zip(matched_docs, matched_impacts):
            scores[int(doc_index)] += float(weight) * float(impact)

    return dict(scores), {
        'finalization_doc_searches': float(doc_searches),
        'finalization_posting_searches': float(posting_searches),
        'finalization_positive_matches': float(positive_matches),
    }


def all_docs_in_block(
    *,
    block_id: int,
    active: Sequence[ActiveTerm],
) -> set[int]:
    docs: set[int] = set()
    for _source, _term, _weight, blocks, _maxes in active:
        block = blocks.get(block_id)
        if block is None:
            continue
        doc_docs, _doc_impacts, _impact_docs, _impact_impacts, _max = block
        docs.update(int(doc_index) for doc_index in doc_docs)
    return docs


def block_head_tail_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_blocks: Mapping[str, TermBlocks],
    sae_blocks: Mapping[int, TermBlocks],
    lex_block_max: Mapping[str, Mapping[int, float]],
    sae_block_max: Mapping[int, Mapping[int, float]],
    doc_ids: Sequence[str],
    top_k: int,
    head_per_term: int,
    epsilon: float,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    active = active_terms_for_query(
        terms=terms,
        lex_blocks=lex_blocks,
        sae_blocks=sae_blocks,
        lex_block_max=lex_block_max,
        sae_block_max=sae_block_max,
    )

    block_upper: dict[int, float] = defaultdict(float)
    block_max_visits = 0
    for _source, _term, weight, _blocks, maxes in active:
        for block_id, max_impact in maxes.items():
            block_max_visits += 1
            block_upper[int(block_id)] += float(weight) * float(max_impact)

    ranked_blocks = sorted(
        block_upper.items(),
        key=lambda item: (-item[1], item[0]),
    )
    scores: dict[int, float] = {}
    threshold = float('-inf')
    opened_blocks = 0
    skipped_blocks = 0
    head_decoded = 0
    tail_all_doc_blocks = 0
    pruned_head_docs = 0
    head_candidate_docs = 0
    all_candidate_docs = 0
    finalization_costs: list[dict[str, float]] = []

    for block_offset, (block_id, upper) in enumerate(ranked_blocks):
        if threshold != float('-inf') and upper < threshold - epsilon:
            skipped_blocks = len(ranked_blocks) - block_offset
            break

        opened_blocks += 1
        head_scores: dict[int, float] = defaultdict(float)
        tail_frontier = 0.0
        for _source, _term, weight, blocks, _maxes in active:
            block = blocks.get(int(block_id))
            if block is None:
                continue
            _doc_docs, _doc_impacts, impact_docs, impact_impacts, _max = block
            head_end = min(max(0, head_per_term), int(impact_docs.size))
            if head_end:
                head_decoded += head_end
                for doc_index, impact in zip(
                    impact_docs[:head_end],
                    impact_impacts[:head_end],
                ):
                    head_scores[int(doc_index)] += float(weight) * float(impact)
            if head_end < impact_impacts.size:
                tail_frontier += float(weight) * float(impact_impacts[head_end])

        if threshold == float('-inf') or tail_frontier >= threshold - epsilon:
            candidates = all_docs_in_block(block_id=int(block_id), active=active)
            tail_all_doc_blocks += 1
            all_candidate_docs += len(candidates)
        else:
            candidates = {
                doc_index
                for doc_index, score in head_scores.items()
                if float(score) + tail_frontier >= threshold - epsilon
            }
            head_candidate_docs += len(candidates)
            pruned_head_docs += len(head_scores) - len(candidates)

        exact_scores, final_cost = exact_score_candidates(
            candidates=sorted(candidates),
            block_id=int(block_id),
            active=active,
        )
        finalization_costs.append(final_cost)
        scores.update(exact_scores)
        threshold = threshold_from_scores(
            scores,
            doc_ids=doc_ids,
            top_k=top_k,
        )

    ranking = top_heap(scores, doc_ids=doc_ids, top_k=top_k)
    total_blocks = len(ranked_blocks)
    final_cost = summarize_cost(finalization_costs)
    final_doc_searches = sum(
        row.get('finalization_doc_searches', 0.0)
        for row in finalization_costs
    )
    final_posting_searches = sum(
        row.get('finalization_posting_searches', 0.0)
        for row in finalization_costs
    )
    final_positive_matches = sum(
        row.get('finalization_positive_matches', 0.0)
        for row in finalization_costs
    )
    return ranking, {
        'active_terms': float(len(active)),
        'block_upper_candidates': float(total_blocks),
        'block_max_visits': float(block_max_visits),
        'opened_blocks': float(opened_blocks),
        'skipped_blocks': float(skipped_blocks),
        'skip_block_ratio': float(skipped_blocks / max(1, total_blocks)),
        'head_decoded': float(head_decoded),
        'tail_all_doc_blocks': float(tail_all_doc_blocks),
        'head_candidate_docs': float(head_candidate_docs),
        'all_candidate_docs': float(all_candidate_docs),
        'pruned_head_docs': float(pruned_head_docs),
        'candidate_docs_scored': float(len(scores)),
        'finalization_doc_searches': float(final_doc_searches),
        'finalization_posting_searches': float(final_posting_searches),
        'finalization_positive_matches': float(final_positive_matches),
        'finalization_doc_searches_per_block': final_cost.get(
            'finalization_doc_searches',
            0.0,
        ),
        'block_threshold': float(threshold),
    }


def run_head_size(
    *,
    head_per_term: int,
    terms_by_query: Sequence[Sequence[tuple[str, Any, float]]],
    full_rankings: Sequence[list[tuple[str, float]]],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    lex_blocks: Mapping[str, TermBlocks],
    sae_blocks: Mapping[int, TermBlocks],
    lex_block_max: Mapping[str, Mapping[int, float]],
    sae_block_max: Mapping[int, Mapping[int, float]],
    doc_ids: Sequence[str],
    top_k: int,
    skip_full_verify: bool,
    epsilon: float,
) -> dict[str, Any]:
    rankings: list[list[tuple[str, float]]] = []
    costs: list[dict[str, float]] = []
    exact = 0
    for terms, expected in zip(terms_by_query, full_rankings):
        ranking, cost = block_head_tail_query(
            terms=terms,
            lex_blocks=lex_blocks,
            sae_blocks=sae_blocks,
            lex_block_max=lex_block_max,
            sae_block_max=sae_block_max,
            doc_ids=doc_ids,
            top_k=top_k,
            head_per_term=head_per_term,
            epsilon=epsilon,
        )
        rankings.append(ranking)
        costs.append(cost)
        if not skip_full_verify and compare_rankings(expected, ranking):
            exact += 1

    metrics = evaluate(rankings=rankings, query_ids=query_ids, qrels=qrels)
    cost = summarize_cost(costs)
    cost['exact_topk_queries'] = (
        float(exact) if not skip_full_verify else None
    )
    cost['exact_topk_ratio'] = (
        float(exact / max(1, len(query_ids))) if not skip_full_verify else None
    )
    log(
        f'head{head_per_term} '
        f"exact={exact if not skip_full_verify else 'skip'}/{len(query_ids)} "
        f"opened={cost.get('opened_blocks', 0.0):.1f} "
        f"head={cost.get('head_decoded', 0.0):.1f} "
        f"final_docs={cost.get('candidate_docs_scored', 0.0):.1f}",
    )
    return {
        'head_per_term': head_per_term,
        'metrics': metrics,
        'cost': cost,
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
    log(f'build block arrays block_size={args.doc_block_size}')
    lex_blocks, lex_block_max = build_block_arrays(
        lex_rows,
        block_size=args.doc_block_size,
    )
    sae_blocks, sae_block_max = build_block_arrays(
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
    terms_by_query = [
        query_terms(
            query_text=query_text,
            query_vector=query_vector,
            sae_scale=args.sae_scale,
        )
        for query_text, query_vector in zip(query_texts, query_vectors)
    ]

    full_rankings: list[list[tuple[str, float]]] = []
    full_costs: list[dict[str, float]] = []
    if not args.skip_full_verify:
        log('run full exact scorer for verification')
        for terms in terms_by_query:
            ranking, cost = full_score_query(
                terms=terms,
                lex_rows=lex_rows,
                sae_rows=sae_rows,
                doc_ids=doc_ids,
                top_k=args.top_k,
            )
            full_rankings.append(ranking)
            full_costs.append(cost)
    else:
        full_rankings = [[] for _terms in terms_by_query]

    full_metrics = (
        evaluate(rankings=full_rankings, query_ids=query_ids, qrels=qrels)
        if not args.skip_full_verify
        else {}
    )
    full_cost = summarize_cost(full_costs)
    results: dict[str, Any] = {}
    head_sizes = args.head_per_term or [4]
    for head_size in head_sizes:
        result = run_head_size(
            head_per_term=head_size,
            terms_by_query=terms_by_query,
            full_rankings=full_rankings,
            query_ids=query_ids,
            qrels=qrels,
            lex_blocks=lex_blocks,
            sae_blocks=sae_blocks,
            lex_block_max=lex_block_max,
            sae_block_max=sae_block_max,
            doc_ids=doc_ids,
            top_k=args.top_k,
            skip_full_verify=args.skip_full_verify,
            epsilon=args.epsilon,
        )
        cost = result['cost']
        cost['head_plus_final_doc_searches'] = (
            cost.get('head_decoded', 0.0)
            + cost.get('finalization_doc_searches', 0.0)
        )
        cost['head_plus_final_all_searches'] = (
            cost.get('head_decoded', 0.0)
            + cost.get('finalization_doc_searches', 0.0)
            + cost.get('finalization_posting_searches', 0.0)
        )
        if full_cost:
            cost['head_plus_final_all_vs_full_postings'] = (
                cost.get('head_plus_final_all_searches', 0.0)
                / max(1.0, full_cost.get('postings_read', 0.0))
            )
        results[f'head{head_size}'] = result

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
            'head_per_term': head_sizes,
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
        'block_head_tail': results,
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
