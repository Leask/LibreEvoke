#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from research_sae_common import write_json
from research_sae_m1000_sae_bm25_atoms import (
    average,
    bm25_idf,
    bm25_impact,
    encode_queries,
    load_qrels,
    load_queries,
    resolve_device,
)
from research_sae_m1000_segment_pool_bm25 import (
    encode_segment_rows,
    read_jsonl,
)
from research_sae_m1000_unified_posting_surface import evaluate, top_heap
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1001 canary: query-aware segment max/top-sum scoring over '
            'SAE atom postings.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--segment-cache', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--segment-active-k', type=int, default=16)
    parser.add_argument('--query-active-k', type=int, action='append', default=[])
    parser.add_argument('--doc-aggregate-k', type=int, action='append', default=[])
    parser.add_argument('--scorer', action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--segment-encode-batch-size', type=int, default=1024)
    parser.add_argument('--query-batch-size', type=int, default=512)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1001_segment_max] {message}', flush=True)


def load_segment_rows(path: Path) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError(f'empty segment cache: {path}')
    return rows


def build_segment_index(
    *,
    retriever: Any,
    rows: Sequence[dict[str, Any]],
    active_k: int,
    batch_size: int,
    device: Any,
) -> dict[str, Any]:
    doc_ids: list[str] = []
    doc_ord: dict[str, int] = {}
    segment_doc_ord: list[int] = []
    segment_lens: list[float] = []
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    segment_df: Counter[int] = Counter()
    doc_df_sets: dict[int, set[int]] = defaultdict(set)

    def intern_doc(doc_id: str) -> int:
        found = doc_ord.get(doc_id)
        if found is not None:
            return found
        found = len(doc_ids)
        doc_ord[doc_id] = found
        doc_ids.append(doc_id)
        return found

    doc_sae = retriever.doc_sae or retriever.query_sae
    segment_ord = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        vectors = encode_segment_rows(
            sae=doc_sae,
            rows=batch,
            active_k=active_k,
            batch_size=batch_size,
            device=device,
        )
        for row, vector in zip(batch, vectors):
            doc_index = intern_doc(str(row['doc_id']))
            segment_doc_ord.append(doc_index)
            seg_len = sum(max(0.0, value) for _atom, value in vector)
            segment_lens.append(seg_len)
            seen_atoms: set[int] = set()
            for atom, value in vector:
                if value <= 0.0:
                    continue
                atom = int(atom)
                postings[atom].append((segment_ord, float(value)))
                seen_atoms.add(atom)
            segment_df.update(seen_atoms)
            for atom in seen_atoms:
                doc_df_sets[atom].add(doc_index)
            segment_ord += 1
        if segment_ord % 10000 == 0:
            log(f'encoded segments={segment_ord}')

    doc_df = Counter({
        atom: len(doc_indexes)
        for atom, doc_indexes in doc_df_sets.items()
    })
    return {
        'doc_ids': doc_ids,
        'segment_doc_ord': segment_doc_ord,
        'segment_lens': segment_lens,
        'avg_segment_len': average(segment_lens),
        'postings': postings,
        'segment_df': segment_df,
        'doc_df': doc_df,
        'segment_count': len(segment_doc_ord),
    }


def top_doc_score(
    values: list[float],
    *,
    aggregate_k: int,
) -> float:
    if not values:
        return 0.0
    if aggregate_k <= 1:
        return max(values)
    if len(values) <= aggregate_k:
        return sum(values)
    return sum(heapq.nlargest(aggregate_k, values))


def score_query(
    *,
    query_vector: Sequence[tuple[int, float]],
    index: Mapping[str, Any],
    scorer: str,
    aggregate_k: int,
    top_k: int,
    bm25_k1: float,
    bm25_b: float,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    segment_scores: dict[int, float] = defaultdict(float)
    max_q = max((abs(value) for _atom, value in query_vector), default=1.0)
    postings_read = 0
    for atom, query_value in query_vector:
        atom = int(atom)
        postings = index['postings'].get(atom, [])
        if not postings:
            continue
        if scorer == 'dot':
            for segment_ord, doc_value in postings:
                postings_read += 1
                segment_scores[segment_ord] += (
                    float(query_value) * float(doc_value)
                )
            continue
        idf = bm25_idf(int(index['doc_df'].get(atom, 0)), len(index['doc_ids']))
        query_factor = 1.0
        if scorer == 'bm25_weighted':
            query_factor = abs(float(query_value)) / max(1.0e-8, max_q)
        for segment_ord, tf in postings:
            postings_read += 1
            segment_scores[segment_ord] += query_factor * bm25_impact(
                tf=max(0.0, float(tf)),
                doc_len=max(0.0, float(index['segment_lens'][segment_ord])),
                avgdl=max(1.0e-8, float(index['avg_segment_len'])),
                idf=idf,
                k1=bm25_k1,
                b=bm25_b,
            )

    per_doc: dict[int, list[float]] = defaultdict(list)
    for segment_ord, score in segment_scores.items():
        doc_index = int(index['segment_doc_ord'][segment_ord])
        per_doc[doc_index].append(float(score))
    doc_scores = {
        doc_index: top_doc_score(values, aggregate_k=aggregate_k)
        for doc_index, values in per_doc.items()
    }
    return top_heap(doc_scores, doc_ids=index['doc_ids'], top_k=top_k), {
        'postings_read': float(postings_read),
        'segments_touched': float(len(segment_scores)),
        'docs_touched': float(len(doc_scores)),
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
    qrels = load_qrels(args.qrels_path, dataset=args.dataset)
    query_ids, query_embeddings = load_queries(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        qrels=qrels,
        expected_dim=args.expected_dim,
    )
    retriever = load_retriever(args.checkpoint, device=device)
    rows = load_segment_rows(args.segment_cache)
    log(f'loaded segment rows={len(rows)}')
    index = build_segment_index(
        retriever=retriever,
        rows=rows,
        active_k=args.segment_active_k,
        batch_size=args.segment_encode_batch_size,
        device=device,
    )
    log(
        'segment index '
        f"docs={len(index['doc_ids'])} segments={index['segment_count']}",
    )

    query_active_ks = args.query_active_k or [80, 128]
    aggregate_ks = args.doc_aggregate_k or [1, 2, 4]
    scorers = args.scorer or ['dot', 'bm25_binary', 'bm25_weighted']
    results: dict[str, Any] = {}
    for query_active_k in query_active_ks:
        query_vectors = encode_queries(
            retriever=retriever,
            query_embeddings=query_embeddings,
            active_k=query_active_k,
            batch_size=args.query_batch_size,
            device=device,
        )
        for scorer in scorers:
            for aggregate_k in aggregate_ks:
                rankings = []
                costs = []
                for query_vector in query_vectors:
                    ranking, cost = score_query(
                        query_vector=query_vector,
                        index=index,
                        scorer=scorer,
                        aggregate_k=aggregate_k,
                        top_k=args.top_k,
                        bm25_k1=args.bm25_k1,
                        bm25_b=args.bm25_b,
                    )
                    rankings.append(ranking)
                    costs.append(cost)
                key = f'q{query_active_k}_{scorer}_topseg{aggregate_k}'
                metrics = evaluate(
                    rankings=rankings,
                    query_ids=query_ids,
                    qrels=qrels,
                )
                cost_summary = {
                    name: average([row[name] for row in costs])
                    for name in costs[0]
                }
                results[key] = {
                    'query_active_k': query_active_k,
                    'scorer': scorer,
                    'doc_aggregate_k': aggregate_k,
                    'metrics': metrics,
                    'cost': cost_summary,
                }
                log(
                    f'{key} '
                    f"recall@100={metrics['recall@100']:.6f} "
                    f"mrr@20={metrics['mrr@20']:.6f} "
                    f"ndcg@10={metrics['ndcg@10']:.6f} "
                    f"map@100={metrics['map@100']:.6f} "
                    f"docs={cost_summary['docs_touched']:.1f} "
                    f"segments={cost_summary['segments_touched']:.1f}",
                )

    write_json(args.output_json, {
        'config': {
            'dataset': args.dataset,
            'dataset_root': str(args.dataset_root),
            'qrels_path': str(args.qrels_path),
            'checkpoint': str(args.checkpoint),
            'checkpoint_info': checkpoint,
            'segment_cache': str(args.segment_cache),
            'segment_active_k': args.segment_active_k,
            'query_active_k': query_active_ks,
            'doc_aggregate_k': aggregate_ks,
            'top_k': args.top_k,
        },
        'doc_count': len(index['doc_ids']),
        'segment_count': int(index['segment_count']),
        'query_count': len(query_ids),
        'results': results,
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
