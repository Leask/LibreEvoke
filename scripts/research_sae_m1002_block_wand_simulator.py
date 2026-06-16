#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import tokenize, write_json
from research_sae_m1000_sae_bm25_atoms import (
    average,
    bm25_idf,
    bm25_impact,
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
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


TermPostings = dict[int, list[tuple[int, float]]]
BlockMax = dict[int, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1002 canary: exact block upper-bound traversal over unified '
            'lexical BM25 and SAE atom postings.'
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
    parser.add_argument('--block-size', type=int, action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--encode-batch-size', type=int, default=512)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--min-token-df', type=int, default=1)
    parser.add_argument(
        '--utility-json',
        type=Path,
        default=None,
        help=(
            'Optional source/df-bucket multiplier file emitted by the M1002 '
            'posting utility canary.'
        ),
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1002_block_wand] {message}', flush=True)


def df_bucket(ratio: float) -> str:
    if ratio < 0.01:
        return 'rare'
    if ratio < 0.10:
        return 'mid'
    return 'high'


def load_utility(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    import json

    payload = json.loads(path.read_text(encoding='utf-8'))
    return {
        str(key): float(value)
        for key, value in payload.get('multipliers', {}).items()
    }


def source_multiplier(
    *,
    utility: Mapping[str, float],
    source: str,
    df_ratio: float,
) -> float:
    if not utility:
        return 1.0
    bucket = df_bucket(df_ratio)
    return float(utility.get(f'{source}:{bucket}', 1.0))


def push_top(
    heap: list[tuple[float, str, int]],
    *,
    doc_index: int,
    doc_ids: Sequence[str],
    score: float,
    top_k: int,
) -> None:
    item = (float(score), doc_ids[doc_index], int(doc_index))
    if len(heap) < top_k:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def threshold(
    heap: Sequence[tuple[float, str, int]],
    *,
    top_k: int,
) -> float:
    if len(heap) < top_k:
        return float('-inf')
    return float(heap[0][0])


def build_block_postings(
    *,
    postings: Mapping[Any, Sequence[tuple[int, float]]],
    block_size: int,
) -> tuple[dict[Any, TermPostings], dict[Any, BlockMax]]:
    by_block: dict[Any, TermPostings] = {}
    block_max: dict[Any, BlockMax] = {}
    for term, rows in postings.items():
        term_blocks: TermPostings = defaultdict(list)
        term_max: BlockMax = {}
        for doc_index, impact in rows:
            block_id = int(doc_index) // block_size
            value = max(0.0, float(impact))
            term_blocks[block_id].append((int(doc_index), value))
            if value > term_max.get(block_id, 0.0):
                term_max[block_id] = value
        by_block[term] = dict(term_blocks)
        block_max[term] = term_max
    return by_block, block_max


def build_lookup(
    postings: Mapping[Any, Sequence[tuple[int, float]]],
) -> dict[Any, dict[int, float]]:
    return {
        term: {int(doc_index): float(impact) for doc_index, impact in rows}
        for term, rows in postings.items()
    }


def build_impact_ordered(
    postings: Mapping[Any, Sequence[tuple[int, float]]],
) -> dict[Any, list[tuple[int, float]]]:
    return {
        term: sorted(
            [(int(doc_index), float(impact)) for doc_index, impact in rows],
            key=lambda item: (-item[1], item[0]),
        )
        for term, rows in postings.items()
    }


def lexical_doc_impacts(
    *,
    index: Mapping[str, Any],
    k1: float,
    b: float,
    utility: Mapping[str, float],
) -> dict[str, list[tuple[int, float]]]:
    doc_count = len(index['doc_ids'])
    rows_by_term: dict[str, list[tuple[int, float]]] = {}
    for term, postings in index['postings'].items():
        df = int(index['df'].get(term, 0))
        idf = bm25_idf(df, doc_count)
        df_ratio = float(df) / max(1.0, float(doc_count))
        mult = source_multiplier(
            utility=utility,
            source='lex',
            df_ratio=df_ratio,
        )
        rows: list[tuple[int, float]] = []
        for doc_index, tf in postings:
            impact = mult * bm25_impact(
                tf=float(tf),
                doc_len=float(index['doc_lens'][doc_index]),
                avgdl=float(index['avgdl']),
                idf=idf,
                k1=k1,
                b=b,
            )
            if impact > 0.0:
                rows.append((int(doc_index), impact))
        rows_by_term[str(term)] = rows
    return rows_by_term


def sae_doc_impacts(
    *,
    index: Mapping[str, Any],
    allowed: set[int] | None,
    k1: float,
    b: float,
    utility: Mapping[str, float],
) -> dict[int, list[tuple[int, float]]]:
    doc_count = len(index['doc_ids'])
    rows_by_atom: dict[int, list[tuple[int, float]]] = {}
    for atom, postings in index['postings'].items():
        atom = int(atom)
        if allowed is not None and atom not in allowed:
            continue
        df = int(index['df'].get(atom, 0))
        idf = bm25_idf(df, doc_count)
        df_ratio = float(df) / max(1.0, float(doc_count))
        mult = source_multiplier(
            utility=utility,
            source='sae',
            df_ratio=df_ratio,
        )
        rows: list[tuple[int, float]] = []
        for doc_index, tf in postings:
            impact = mult * bm25_impact(
                tf=max(0.0, float(tf)),
                doc_len=max(0.0, float(index['doc_lens'][doc_index])),
                avgdl=float(index['avgdl']),
                idf=idf,
                k1=k1,
                b=b,
            )
            if impact > 0.0:
                rows.append((int(doc_index), impact))
        rows_by_atom[atom] = rows
    return rows_by_atom


def query_terms(
    *,
    query_text: str,
    query_vector: Sequence[tuple[int, float]],
    sae_scale: float,
) -> list[tuple[str, Any, float]]:
    terms: list[tuple[str, Any, float]] = [
        ('lex', term, 1.0)
        for term in sorted(set(tokenize(query_text)))
    ]
    max_q = max((abs(value) for _atom, value in query_vector), default=1.0)
    for atom, value in query_vector:
        weight = sae_scale * abs(float(value)) / max(1.0e-8, max_q)
        if weight > 0.0:
            terms.append(('sae', int(atom), weight))
    return terms


def full_score_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_impacts: Mapping[str, Sequence[tuple[int, float]]],
    sae_impacts: Mapping[int, Sequence[tuple[int, float]]],
    doc_ids: Sequence[str],
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, float], dict[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    postings_read = 0
    for source, term, weight in terms:
        rows = lex_impacts.get(str(term), []) if source == 'lex' else (
            sae_impacts.get(int(term), [])
        )
        for doc_index, impact in rows:
            postings_read += 1
            scores[int(doc_index)] += float(weight) * float(impact)
    return top_heap(scores, doc_ids=doc_ids, top_k=top_k), {
        'postings_read': float(postings_read),
        'touched_docs': float(len(scores)),
    }, dict(scores)


def block_wand_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_blocks: Mapping[str, TermPostings],
    sae_blocks: Mapping[int, TermPostings],
    lex_block_max: Mapping[str, BlockMax],
    sae_block_max: Mapping[int, BlockMax],
    doc_ids: Sequence[str],
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    block_upper: dict[int, float] = defaultdict(float)
    term_refs: list[tuple[str, Any, float]] = []
    block_entry_visits = 0
    for source, term, weight in terms:
        term_max = lex_block_max.get(str(term), {}) if source == 'lex' else (
            sae_block_max.get(int(term), {})
        )
        if not term_max:
            continue
        term_refs.append((source, term, weight))
        for block_id, max_impact in term_max.items():
            block_entry_visits += 1
            block_upper[int(block_id)] += float(weight) * float(max_impact)

    heap: list[tuple[float, str, int]] = []
    opened_blocks = 0
    decoded_postings = 0
    touched_docs: set[int] = set()
    for block_id, upper in sorted(
        block_upper.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        # Use a strict bound. Equality can still change deterministic top-k
        # membership under score ties, so equal-upper blocks must be opened.
        if upper < threshold(heap, top_k=top_k) - 1.0e-9:
            break
        opened_blocks += 1
        block_scores: dict[int, float] = defaultdict(float)
        for source, term, weight in term_refs:
            postings = (
                lex_blocks.get(str(term), {}).get(block_id, [])
                if source == 'lex'
                else sae_blocks.get(int(term), {}).get(block_id, [])
            )
            for doc_index, impact in postings:
                decoded_postings += 1
                block_scores[int(doc_index)] += float(weight) * float(impact)
        for doc_index, score in block_scores.items():
            touched_docs.add(doc_index)
            push_top(
                heap,
                doc_index=doc_index,
                doc_ids=doc_ids,
                score=score,
                top_k=top_k,
            )

    ordered = [
        (doc_id, score)
        for score, doc_id, _doc_index in sorted(heap, reverse=True)
    ]
    return ordered, {
        'block_entry_visits': float(block_entry_visits),
        'opened_blocks': float(opened_blocks),
        'decoded_postings': float(decoded_postings),
        'touched_docs': float(len(touched_docs)),
    }


def exact_doc_score(
    *,
    doc_index: int,
    terms: Sequence[tuple[str, Any, float]],
    lex_lookup: Mapping[str, Mapping[int, float]],
    sae_lookup: Mapping[int, Mapping[int, float]],
) -> float:
    score = 0.0
    for source, term, weight in terms:
        impact = (
            lex_lookup.get(str(term), {}).get(doc_index, 0.0)
            if source == 'lex'
            else sae_lookup.get(int(term), {}).get(doc_index, 0.0)
        )
        score += float(weight) * float(impact)
    return score


def impact_ordered_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_ordered: Mapping[str, Sequence[tuple[int, float]]],
    sae_ordered: Mapping[int, Sequence[tuple[int, float]]],
    lex_lookup: Mapping[str, Mapping[int, float]],
    sae_lookup: Mapping[int, Mapping[int, float]],
    doc_ids: Sequence[str],
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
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

    top: list[tuple[float, str, int]] = []
    seen_docs: set[int] = set()
    entry_visits = 0
    while queue:
        if frontier < threshold(top, top_k=top_k) - 1.0e-9:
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
        entry_visits += 1
        if doc_index not in seen_docs:
            seen_docs.add(doc_index)
            score = exact_doc_score(
                doc_index=doc_index,
                terms=terms,
                lex_lookup=lex_lookup,
                sae_lookup=sae_lookup,
            )
            if score > 0.0:
                push_top(
                    top,
                    doc_index=doc_index,
                    doc_ids=doc_ids,
                    score=score,
                    top_k=top_k,
                )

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

    ordered = [
        (doc_id, score)
        for score, doc_id, _doc_index in sorted(top, reverse=True)
    ]
    doc_bound_visits = 0
    for source, term, _weight in terms:
        doc_bound_visits += len(
            lex_ordered.get(str(term), [])
            if source == 'lex'
            else sae_ordered.get(int(term), [])
        )
    return ordered, {
        'entry_visits': float(entry_visits),
        'unique_docs': float(len(seen_docs)),
        'exact_score_terms': float(len(seen_docs) * len(terms)),
        'doc_bound_visits': float(doc_bound_visits),
    }


def compare_rankings(
    left: Sequence[tuple[str, float]],
    right: Sequence[tuple[str, float]],
) -> bool:
    return [doc_id for doc_id, _score in left] == [
        doc_id for doc_id, _score in right
    ]


def summarize_cost(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {
        key: average([row.get(key, 0.0) for row in rows])
        for key in rows[0]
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
    utility = load_utility(args.utility_json)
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
    log('precompute doc impacts')
    lex_impacts = lexical_doc_impacts(
        index=lexical_index,
        k1=args.bm25_k1,
        b=args.bm25_b,
        utility=utility,
    )
    sae_impacts = sae_doc_impacts(
        index=sae_index,
        allowed=allowed,
        k1=args.bm25_k1,
        b=args.bm25_b,
        utility=utility,
    )
    lex_lookup = build_lookup(lex_impacts)
    sae_lookup = build_lookup(sae_impacts)
    lex_ordered = build_impact_ordered(lex_impacts)
    sae_ordered = build_impact_ordered(sae_impacts)
    query_vectors = encode_queries(
        retriever=retriever,
        query_embeddings=query_embeddings,
        active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )

    block_sizes = args.block_size or [64, 128, 256, 512, 1024]
    full_rankings: list[list[tuple[str, float]]] = []
    full_costs: list[dict[str, float]] = []
    full_scores_by_query: list[dict[int, float]] = []
    terms_by_query = [
        query_terms(
            query_text=query_text,
            query_vector=query_vector,
            sae_scale=args.sae_scale,
        )
        for query_text, query_vector in zip(query_texts, query_vectors)
    ]
    doc_ids = lexical_index['doc_ids']
    for terms in terms_by_query:
        ranking, cost, scores = full_score_query(
            terms=terms,
            lex_impacts=lex_impacts,
            sae_impacts=sae_impacts,
            doc_ids=doc_ids,
            top_k=args.top_k,
        )
        full_rankings.append(ranking)
        full_costs.append(cost)
        full_scores_by_query.append(scores)

    full_metrics = evaluate(
        rankings=full_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    log(
        'full_raw '
        f"recall@100={full_metrics['recall@100']:.6f} "
        f"mrr@20={full_metrics['mrr@20']:.6f} "
        f"ndcg@10={full_metrics['ndcg@10']:.6f}",
    )

    impact_rankings: list[list[tuple[str, float]]] = []
    impact_costs: list[dict[str, float]] = []
    impact_exact = 0
    for terms, expected in zip(terms_by_query, full_rankings):
        ranking, cost = impact_ordered_query(
            terms=terms,
            lex_ordered=lex_ordered,
            sae_ordered=sae_ordered,
            lex_lookup=lex_lookup,
            sae_lookup=sae_lookup,
            doc_ids=doc_ids,
            top_k=args.top_k,
        )
        impact_rankings.append(ranking)
        impact_costs.append(cost)
        if compare_rankings(expected, ranking):
            impact_exact += 1
    impact_metrics = evaluate(
        rankings=impact_rankings,
        query_ids=query_ids,
        qrels=qrels,
    )
    impact_cost = summarize_cost(impact_costs)
    full_cost = summarize_cost(full_costs)
    impact_cost['exact_topk_queries'] = float(impact_exact)
    impact_cost['exact_topk_ratio'] = float(impact_exact / max(1, len(query_ids)))
    impact_cost['entry_vs_full_postings'] = (
        impact_cost.get('entry_visits', 0.0)
        / max(1.0, full_cost.get('postings_read', 0.0))
    )
    log(
        'impact_ordered '
        f"exact={impact_exact}/{len(query_ids)} "
        f"recall@100={impact_metrics['recall@100']:.6f} "
        f"entries={impact_cost.get('entry_visits', 0.0):.1f} "
        f"ratio={impact_cost['entry_vs_full_postings']:.3f}",
    )

    results: dict[str, Any] = {}
    for block_size in block_sizes:
        log(f'build block metadata block_size={block_size}')
        lex_blocks, lex_block_max = build_block_postings(
            postings=lex_impacts,
            block_size=block_size,
        )
        sae_blocks, sae_block_max = build_block_postings(
            postings=sae_impacts,
            block_size=block_size,
        )
        rankings: list[list[tuple[str, float]]] = []
        costs: list[dict[str, float]] = []
        exact = 0
        for terms, expected in zip(terms_by_query, full_rankings):
            ranking, cost = block_wand_query(
                terms=terms,
                lex_blocks=lex_blocks,
                sae_blocks=sae_blocks,
                lex_block_max=lex_block_max,
                sae_block_max=sae_block_max,
                doc_ids=doc_ids,
                top_k=args.top_k,
            )
            rankings.append(ranking)
            costs.append(cost)
            if compare_rankings(expected, ranking):
                exact += 1
        metrics = evaluate(rankings=rankings, query_ids=query_ids, qrels=qrels)
        cost = summarize_cost(costs)
        cost['exact_topk_queries'] = float(exact)
        cost['exact_topk_ratio'] = float(exact / max(1, len(query_ids)))
        full_cost = summarize_cost(full_costs)
        cost['decoded_vs_full_postings'] = (
            cost.get('decoded_postings', 0.0)
            / max(1.0, full_cost.get('postings_read', 0.0))
        )
        key = f'block{block_size}'
        results[key] = {
            'block_size': block_size,
            'metrics': metrics,
            'cost': cost,
        }
        log(
            f'{key} '
            f"exact={exact}/{len(query_ids)} "
            f"recall@100={metrics['recall@100']:.6f} "
            f"decoded={cost.get('decoded_postings', 0.0):.1f} "
            f"ratio={cost['decoded_vs_full_postings']:.3f}",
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
            'utility_json': str(args.utility_json) if args.utility_json else None,
            'utility': utility,
        },
        'doc_count': len(doc_rows),
        'query_count': len(query_ids),
        'full_raw': {
            'metrics': full_metrics,
            'cost': summarize_cost(full_costs),
        },
        'impact_ordered': {
            'metrics': impact_metrics,
            'cost': impact_cost,
        },
        'results': results,
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
