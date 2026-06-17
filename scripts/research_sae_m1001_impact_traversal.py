#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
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
    cap_scores,
    evaluate,
    load_doc_rows,
    load_query_texts,
    normalize_scores,
    top_heap,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1001 canary: simulate impact-ordered bounded traversal for '
            'unified lexical BM25 + SAE atom postings.'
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
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--per-token-limit', type=int, action='append', default=[])
    parser.add_argument('--per-atom-limit', type=int, action='append', default=[])
    parser.add_argument('--source-budget', type=int, action='append', default=[])
    parser.add_argument('--normalize-scores', action='store_true')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--encode-batch-size', type=int, default=512)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--min-token-df', type=int, default=1)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1001_impact_traversal] {message}', flush=True)


def float_label(value: float) -> str:
    return f'{value:g}'.replace('.', 'p').replace('-', 'm')


def token_scores_for_query(
    *,
    query_text: str,
    index: Mapping[str, Any],
    per_token_limit: int,
    k1: float,
    b: float,
) -> tuple[dict[int, float], dict[str, float]]:
    doc_count = len(index['doc_ids'])
    scores: dict[int, float] = defaultdict(float)
    simulated_reads = 0
    scanned = 0
    for term in sorted(set(tokenize(query_text))):
        postings = index['postings'].get(term, [])
        if not postings:
            continue
        idf = bm25_idf(int(index['df'].get(term, 0)), doc_count)
        impacts: list[tuple[float, int]] = []
        for doc_index, tf in postings:
            scanned += 1
            impact = bm25_impact(
                tf=float(tf),
                doc_len=float(index['doc_lens'][doc_index]),
                avgdl=float(index['avgdl']),
                idf=idf,
                k1=k1,
                b=b,
            )
            impacts.append((impact, int(doc_index)))
        if per_token_limit > 0 and len(impacts) > per_token_limit:
            impacts = heapq.nlargest(per_token_limit, impacts)
        simulated_reads += len(impacts)
        for impact, doc_index in impacts:
            scores[doc_index] += impact
    return dict(scores), {
        'lexical_postings_scanned': float(scanned),
        'lexical_postings_read': float(simulated_reads),
        'lexical_touched_docs': float(len(scores)),
    }


def atom_scores_for_query(
    *,
    query_vector: Sequence[tuple[int, float]],
    index: Mapping[str, Any],
    allowed: set[int] | None,
    per_atom_limit: int,
    k1: float,
    b: float,
    weighted_query: bool,
) -> tuple[dict[int, float], dict[str, float]]:
    doc_count = len(index['doc_ids'])
    max_q = max((abs(value) for _atom, value in query_vector), default=1.0)
    scores: dict[int, float] = defaultdict(float)
    simulated_reads = 0
    scanned = 0
    for atom, query_value in query_vector:
        atom = int(atom)
        if allowed is not None and atom not in allowed:
            continue
        postings = index['postings'].get(atom, [])
        if not postings:
            continue
        idf = bm25_idf(int(index['df'].get(atom, 0)), doc_count)
        query_factor = 1.0
        if weighted_query:
            query_factor = abs(float(query_value)) / max(1.0e-8, max_q)
        impacts: list[tuple[float, int]] = []
        for doc_index, tf in postings:
            scanned += 1
            impact = query_factor * bm25_impact(
                tf=max(0.0, float(tf)),
                doc_len=max(0.0, float(index['doc_lens'][doc_index])),
                avgdl=float(index['avgdl']),
                idf=idf,
                k1=k1,
                b=b,
            )
            impacts.append((impact, int(doc_index)))
        if per_atom_limit > 0 and len(impacts) > per_atom_limit:
            impacts = heapq.nlargest(per_atom_limit, impacts)
        simulated_reads += len(impacts)
        for impact, doc_index in impacts:
            scores[doc_index] += impact
    return dict(scores), {
        'sae_postings_scanned': float(scanned),
        'sae_postings_read': float(simulated_reads),
        'sae_touched_docs': float(len(scores)),
    }


def combine_scores(
    *,
    lexical_scores: Mapping[int, float],
    sae_scores: Mapping[int, float],
    source_budget: int,
    sae_scale: float,
    normalize: bool,
) -> dict[int, float]:
    left = normalize_scores(lexical_scores) if normalize else dict(lexical_scores)
    right = normalize_scores(sae_scores) if normalize else dict(sae_scores)
    left = cap_scores(left, cap=source_budget)
    right = cap_scores(right, cap=source_budget)
    combined: dict[int, float] = defaultdict(float)
    for doc_index, score in left.items():
        combined[int(doc_index)] += float(score)
    for doc_index, score in right.items():
        combined[int(doc_index)] += sae_scale * float(score)
    return dict(combined)


def main() -> int:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = validate_checkpoint(
        args.checkpoint,
        expected_dim=args.expected_dim,
        expected_features=args.expected_features,
    )
    device = resolve_device(args.device)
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
    query_vectors = encode_queries(
        retriever=retriever,
        query_embeddings=query_embeddings,
        active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )
    allowed = allowed_atoms(
        sae_index['df'],
        doc_count=len(sae_index['doc_ids']),
        df_max_ratio=args.sae_df_max_ratio,
    )

    per_token_limits = args.per_token_limit or [50, 100, 250]
    per_atom_limits = args.per_atom_limit or [25, 50, 100]
    source_budgets = args.source_budget or [100, 200, 500]
    sae_scales = args.sae_scale or [1.0, 2.0]
    results: dict[str, Any] = {}
    doc_ids = lexical_index['doc_ids']

    for token_limit in per_token_limits:
        for atom_limit in per_atom_limits:
            lexical_maps: list[dict[int, float]] = []
            sae_maps: list[dict[int, float]] = []
            cost_rows: list[dict[str, float]] = []
            for query_text, query_vector in zip(query_texts, query_vectors):
                lexical_scores, lex_cost = token_scores_for_query(
                    query_text=query_text,
                    index=lexical_index,
                    per_token_limit=token_limit,
                    k1=args.bm25_k1,
                    b=args.bm25_b,
                )
                sae_scores, sae_cost = atom_scores_for_query(
                    query_vector=query_vector,
                    index=sae_index,
                    allowed=allowed,
                    per_atom_limit=atom_limit,
                    k1=args.bm25_k1,
                    b=args.bm25_b,
                    weighted_query=True,
                )
                lexical_maps.append(lexical_scores)
                sae_maps.append(sae_scores)
                cost_rows.append({**lex_cost, **sae_cost})

            for source_budget in source_budgets:
                for sae_scale in sae_scales:
                    rankings: list[list[tuple[str, float]]] = []
                    touched_docs: list[int] = []
                    for lexical_scores, sae_scores in zip(lexical_maps, sae_maps):
                        combined = combine_scores(
                            lexical_scores=lexical_scores,
                            sae_scores=sae_scores,
                            source_budget=source_budget,
                            sae_scale=sae_scale,
                            normalize=args.normalize_scores,
                        )
                        rankings.append(
                            top_heap(combined, doc_ids=doc_ids, top_k=args.top_k),
                        )
                        touched_docs.append(len(combined))
                    key = (
                        f'tok{token_limit}_atom{atom_limit}_'
                        f'budget{source_budget}_sae{float_label(sae_scale)}'
                    )
                    metrics = evaluate(
                        rankings=rankings,
                        query_ids=query_ids,
                        qrels=qrels,
                    )
                    cost = {
                        name: average([row[name] for row in cost_rows])
                        for name in cost_rows[0]
                    }
                    cost['avg_combined_touched_docs'] = average(touched_docs)
                    results[key] = {
                        'token_limit': token_limit,
                        'atom_limit': atom_limit,
                        'source_budget': source_budget,
                        'sae_scale': sae_scale,
                        'normalize_scores': bool(args.normalize_scores),
                        'metrics': metrics,
                        'cost': cost,
                    }
                    log(
                        f'{key} '
                        f"recall@100={metrics['recall@100']:.6f} "
                        f"mrr@20={metrics['mrr@20']:.6f} "
                        f"ndcg@10={metrics['ndcg@10']:.6f} "
                        f"map@100={metrics['map@100']:.6f} "
                        f"read={cost['lexical_postings_read']:.1f}/"
                        f"{cost['sae_postings_read']:.1f} "
                        f"touched={cost['avg_combined_touched_docs']:.1f}",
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
            'normalize_scores': bool(args.normalize_scores),
            'top_k': args.top_k,
        },
        'doc_count': len(doc_rows),
        'query_count': len(query_ids),
        'results': results,
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
