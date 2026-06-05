#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

import torch

from research_sae_build_streaming_dense_qrels_rows import (
    load_selected_queries,
    minmax_score_fusion,
    read_jsonl,
    read_qrels,
    score_map,
    select_qrels,
    write_json,
)
from research_sae_m110_full_corpus_index_eval import TOKEN_RE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build qrels-backed Stage-B rows with streaming dense and BM25 '
            'hard negatives. Unlike the B7 dense-only stream, this produces '
            'nonzero BM25 scores and explicit full-corpus BM25 false '
            'positives for final BM25+SAE admission/ranking training.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--materialized-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--qrel-split', action='append', required=True)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--dense-top-k', type=int, default=500)
    parser.add_argument('--bm25-top-k', type=int, default=500)
    parser.add_argument('--source-top-k', type=int, default=500)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--query-batch-size', type=int, default=128)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1608)
    parser.add_argument('--split', default='train')
    parser.add_argument('--source-family', default='m160_b8_streaming_bm25_dense')
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument(
        '--bm25-max-df-ratio',
        type=float,
        default=0.30,
        help=(
            'Ignore selected query terms above this document-frequency ratio '
            'when streaming BM25. This keeps common terms from dominating '
            'runtime while preserving corpus-specific lexical signals.'
        ),
    )
    parser.add_argument('--teacher-dense-weight', type=float, default=1.0)
    parser.add_argument('--teacher-fusion-rank-weight', type=float, default=0.35)
    parser.add_argument('--teacher-bm25-rank-weight', type=float, default=0.0)
    parser.add_argument('--row-weight-default', type=float, default=1.0)
    parser.add_argument('--row-weight-bm25-hit', type=float, default=1.25)
    parser.add_argument('--row-weight-dense-hit', type=float, default=3.0)
    parser.add_argument('--row-weight-bm25-false-positive', type=float, default=5.0)
    parser.add_argument('--row-weight-score-low', type=float, default=2.5)
    parser.add_argument('--row-weight-not-retrieved', type=float, default=3.0)
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def append_unique(target: list[str], value: str, seen: set[str]) -> None:
    if value in seen:
        return
    target.append(value)
    seen.add(value)


def ranking_ids(ranking: Sequence[Sequence[Any]], *, top_k: int) -> list[str]:
    return [str(row[0]) for row in ranking[:top_k]]


def add_rank_scores(
    scores: dict[str, float],
    ranking: Sequence[Sequence[Any]],
    *,
    weight: float,
    top_k: int,
) -> None:
    if weight == 0.0:
        return
    for rank, row in enumerate(ranking[:top_k], start=1):
        doc_id = str(row[0])
        scores[doc_id] = scores.get(doc_id, 0.0) + weight / rank


def rrf_fusion(
    rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    top_k: int,
    rrf_k: float = 60.0,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            scores[str(doc_id)] += 1.0 / (rrf_k + rank)
    return heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])


def two_way_minmax_fusion(
    dense: Sequence[tuple[str, float]],
    bm25: Sequence[tuple[str, float]],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    def normalized(values: Sequence[tuple[str, float]]) -> dict[str, float]:
        if not values:
            return {}
        raw = [score for _doc_id, score in values]
        lo = min(raw)
        hi = max(raw)
        if abs(hi - lo) < 1.0e-8:
            return {doc_id: 1.0 for doc_id, _score in values}
        return {doc_id: (score - lo) / (hi - lo) for doc_id, score in values}

    dense_map = normalized(dense)
    bm25_map = normalized(bm25)
    scores: dict[str, float] = defaultdict(float)
    for doc_id, score in dense_map.items():
        scores[doc_id] += score
    for doc_id, score in bm25_map.items():
        scores[doc_id] += score
    return heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])


def update_heap(
    heap: list[tuple[float, str]],
    *,
    score: float,
    doc_id: str,
    top_k: int,
) -> None:
    item = (float(score), str(doc_id))
    if len(heap) < top_k:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def merge_dense_topk(
    heaps: list[list[tuple[float, str]]],
    scores: torch.Tensor,
    doc_ids: Sequence[str],
    *,
    top_k: int,
) -> None:
    values, indices = scores.topk(k=min(top_k, scores.size(-1)), dim=-1)
    for query_index, (row_values, row_indices) in enumerate(
        zip(values.cpu(), indices.cpu()),
    ):
        heap = heaps[query_index]
        for value, index in zip(row_values.tolist(), row_indices.tolist()):
            update_heap(
                heap,
                score=float(value),
                doc_id=str(doc_ids[int(index)]),
                top_k=top_k,
            )


def collect_bm25_stats(
    *,
    documents_path: Path,
    query_terms: set[str],
) -> tuple[int, float, Counter[str]]:
    doc_count = 0
    total_len = 0
    df: Counter[str] = Counter()
    for row in read_jsonl(documents_path):
        tokens = tokenize(str(row.get('text') or ''))
        doc_count += 1
        total_len += len(tokens)
        df.update(set(tokens) & query_terms)
        if doc_count % 500000 == 0:
            print(f'[m160_b8] bm25 stats docs={doc_count}', flush=True)
    avgdl = total_len / max(1, doc_count)
    return doc_count, avgdl, df


def build_query_term_index(
    query_texts: Sequence[str],
) -> tuple[list[Counter[str]], dict[str, list[tuple[int, int]]]]:
    per_query: list[Counter[str]] = []
    by_term: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for query_index, text in enumerate(query_texts):
        counts = Counter(tokenize(text))
        per_query.append(counts)
        for term, tf in counts.items():
            by_term[term].append((query_index, int(tf)))
    return per_query, by_term


def stream_rankings(
    *,
    documents_path: Path,
    bm25_documents_path: Path | None = None,
    query_embeddings: torch.Tensor,
    query_texts: Sequence[str],
    dense_top_k: int,
    bm25_top_k: int,
    doc_batch_size: int,
    query_batch_size: int,
    device: torch.device,
    bm25_k1: float,
    bm25_b: float,
    bm25_max_df_ratio: float,
) -> tuple[list[list[tuple[str, float]]], list[list[tuple[str, float]]], dict[str, Any]]:
    bm25_source_path = bm25_documents_path or documents_path
    _per_query_terms, term_to_queries = build_query_term_index(query_texts)
    all_query_terms = set(term_to_queries)
    doc_count, avgdl, df = collect_bm25_stats(
        documents_path=bm25_source_path,
        query_terms=all_query_terms,
    )
    max_df = max(1, int(doc_count * bm25_max_df_ratio))
    idf = {
        term: math.log(1.0 + (doc_count - value + 0.5) / (value + 0.5))
        for term, value in df.items()
        if 0 < value <= max_df
    }
    filtered_terms = all_query_terms - set(idf)
    term_to_queries = {
        term: values
        for term, values in term_to_queries.items()
        if term in idf
    }

    query = torch.nn.functional.normalize(query_embeddings, dim=-1).to(device)
    dense_heaps: list[list[tuple[float, str]]] = [[] for _ in range(query.size(0))]
    bm25_heaps: list[list[tuple[float, str]]] = [[] for _ in range(query.size(0))]
    doc_ids: list[str] = []
    vectors: list[torch.Tensor] = []
    docs_seen = 0
    bm25_docs_seen = 0

    def flush_dense() -> None:
        nonlocal doc_ids, vectors
        if not vectors:
            return
        doc = torch.nn.functional.normalize(torch.stack(vectors), dim=-1).to(device)
        for start in range(0, query.size(0), query_batch_size):
            scores = query[start: start + query_batch_size] @ doc.transpose(0, 1)
            merge_dense_topk(
                dense_heaps[start: start + query_batch_size],
                scores,
                doc_ids,
                top_k=dense_top_k,
            )
        doc_ids = []
        vectors = []

    def score_bm25_row(row: dict[str, Any]) -> None:
        row_id = str(row['id'])
        tokens = tokenize(str(row.get('text') or ''))
        doc_len = len(tokens)
        counts = Counter(term for term in tokens if term in term_to_queries)
        if not counts:
            return
        query_scores: dict[int, float] = defaultdict(float)
        for term, tf in counts.items():
            denom = tf + bm25_k1 * (
                1.0 - bm25_b + bm25_b * doc_len / max(1.0e-8, avgdl)
            )
            term_score = idf[term] * (tf * (bm25_k1 + 1.0)) / denom
            for query_index, query_tf in term_to_queries[term]:
                query_scores[query_index] += term_score * query_tf
        for query_index, score in query_scores.items():
            if score > 0.0:
                update_heap(
                    bm25_heaps[query_index],
                    score=score,
                    doc_id=row_id,
                    top_k=bm25_top_k,
                )

    for row in read_jsonl(documents_path):
        row_id = str(row['id'])
        if bm25_source_path == documents_path:
            score_bm25_row(row)
            bm25_docs_seen += 1
        embedding = row.get('embedding')
        if embedding:
            doc_ids.append(row_id)
            vectors.append(torch.tensor(embedding, dtype=torch.float32))
        docs_seen += 1
        if len(vectors) >= doc_batch_size:
            flush_dense()
        if docs_seen % 500000 == 0:
            print(f'[m160_b8] ranking docs={docs_seen}', flush=True)
    flush_dense()
    if bm25_source_path != documents_path:
        for row in read_jsonl(bm25_source_path):
            score_bm25_row(row)
            bm25_docs_seen += 1
            if bm25_docs_seen % 500000 == 0:
                print(
                    f'[m160_b8] bm25 ranking docs={bm25_docs_seen}',
                    flush=True,
                )

    diagnostics = {
        'bm25_avgdl': avgdl,
        'bm25_doc_count': doc_count,
        'bm25_documents_path': str(bm25_source_path),
        'bm25_docs_seen': bm25_docs_seen,
        'bm25_filtered_query_terms': len(filtered_terms),
        'bm25_indexed_query_terms': len(idf),
        'bm25_max_df': max_df,
        'bm25_max_df_ratio': bm25_max_df_ratio,
        'dense_documents_path': str(documents_path),
        'docs_seen': docs_seen,
    }
    dense_rankings = [
        [(doc_id, score) for score, doc_id in sorted(heap, reverse=True)]
        for heap in dense_heaps
    ]
    bm25_rankings = [
        [(doc_id, score) for score, doc_id in sorted(heap, reverse=True)]
        for heap in bm25_heaps
    ]
    return dense_rankings, bm25_rankings, diagnostics


def write_filtered_jsonl_lenient(
    *,
    input_path: Path,
    output_path: Path,
    wanted_ids: set[str],
) -> tuple[int, set[str]]:
    seen: set[str] = set()
    with output_path.open('w', encoding='utf-8') as output:
        for row in read_jsonl(input_path):
            row_id = str(row['id'])
            if row_id not in wanted_ids or row_id in seen:
                continue
            output.write(json.dumps(row, sort_keys=True) + '\n')
            seen.add(row_id)
            if len(seen) >= len(wanted_ids):
                break
    return len(seen), wanted_ids - seen


def drop_rows_with_missing_docs(
    rows: Sequence[dict[str, Any]],
    *,
    missing_docs: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    kept: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for row in rows:
        candidate_docs = {str(doc_id) for doc_id in row['candidate_doc_ids']}
        if candidate_docs & missing_docs:
            dropped[str(row.get('row_category') or 'unknown')] += 1
            continue
        kept.append(row)
    return kept, dropped


def row_category(
    *,
    relevant: set[str],
    dense: Sequence[tuple[str, float]],
    bm25: Sequence[tuple[str, float]],
    bm25_dense: Sequence[tuple[str, float]],
    top_k: int,
) -> str:
    dense_set = {doc_id for doc_id, _score in dense[:top_k]}
    bm25_set = {doc_id for doc_id, _score in bm25[:top_k]}
    fusion_set = {doc_id for doc_id, _score in bm25_dense[:top_k]}
    if relevant & fusion_set:
        return 'bm25_dense_hit'
    if relevant & dense_set and bm25_set - relevant:
        return 'dense_hit_bm25_false_positive'
    if relevant & dense_set:
        return 'dense_miss'
    if relevant & bm25_set:
        return 'bm25_hit_score_low'
    return 'not_retrieved_by_controls'


def category_weight(
    *,
    category: str,
    row_weight_default: float,
    row_weight_bm25_hit: float,
    row_weight_dense_hit: float,
    row_weight_bm25_false_positive: float,
    row_weight_score_low: float,
    row_weight_not_retrieved: float,
) -> float:
    if category == 'bm25_dense_hit':
        return row_weight_bm25_hit
    if category == 'dense_hit_bm25_false_positive':
        return row_weight_bm25_false_positive
    if category == 'dense_miss':
        return row_weight_dense_hit
    if category == 'bm25_hit_score_low':
        return row_weight_score_low
    if category == 'not_retrieved_by_controls':
        return row_weight_not_retrieved
    return row_weight_default


def build_candidate_row(
    *,
    query_id: str,
    relevant: Sequence[str],
    dense: Sequence[tuple[str, float]],
    bm25: Sequence[tuple[str, float]],
    bm25_dense: Sequence[tuple[str, float]],
    bm25_dense_rrf: Sequence[tuple[str, float]],
    candidate_k: int,
    source_top_k: int,
    rng: random.Random,
    split: str,
    source_family: str,
    teacher_dense_weight: float,
    teacher_fusion_rank_weight: float,
    teacher_bm25_rank_weight: float,
    row_weight_default: float,
    row_weight_bm25_hit: float,
    row_weight_dense_hit: float,
    row_weight_bm25_false_positive: float,
    row_weight_score_low: float,
    row_weight_not_retrieved: float,
) -> dict[str, Any]:
    relevant_set = set(relevant)
    category = row_category(
        relevant=relevant_set,
        dense=dense,
        bm25=bm25,
        bm25_dense=bm25_dense,
        top_k=source_top_k,
    )
    row_weight = category_weight(
        category=category,
        row_weight_default=row_weight_default,
        row_weight_bm25_hit=row_weight_bm25_hit,
        row_weight_dense_hit=row_weight_dense_hit,
        row_weight_bm25_false_positive=row_weight_bm25_false_positive,
        row_weight_score_low=row_weight_score_low,
        row_weight_not_retrieved=row_weight_not_retrieved,
    )

    ordered: list[str] = []
    seen: set[str] = set()
    for doc_id in relevant:
        append_unique(ordered, str(doc_id), seen)
    source_lists = [
        ranking_ids(bm25, top_k=source_top_k),
        ranking_ids(dense, top_k=source_top_k),
        ranking_ids(bm25_dense, top_k=source_top_k),
        ranking_ids(bm25_dense_rrf, top_k=source_top_k),
    ]
    for rank in range(source_top_k):
        for values in source_lists:
            if rank < len(values):
                append_unique(ordered, values[rank], seen)
        if len(ordered) >= candidate_k * 6:
            break

    positives = [doc_id for doc_id in ordered if doc_id in relevant_set]
    negatives = [doc_id for doc_id in ordered if doc_id not in relevant_set]
    retained = (positives + negatives)[:candidate_k]
    rng.shuffle(retained)
    if not any(doc_id in relevant_set for doc_id in retained):
        raise ValueError(f'candidate row lost positives: {query_id}')

    dense_raw = score_map(dense)
    bm25_raw = score_map(bm25)
    teacher_scores: dict[str, float] = {}
    for doc_id, score in dense_raw.items():
        teacher_scores[doc_id] = teacher_dense_weight * score
    add_rank_scores(
        teacher_scores,
        bm25_dense,
        weight=teacher_fusion_rank_weight,
        top_k=source_top_k,
    )
    add_rank_scores(
        teacher_scores,
        bm25,
        weight=teacher_bm25_rank_weight,
        top_k=source_top_k,
    )
    return {
        'bm25_scores': [bm25_raw.get(doc_id, 0.0) for doc_id in retained],
        'candidate_doc_ids': retained,
        'dense_scores': [teacher_scores.get(doc_id, 0.0) for doc_id in retained],
        'id': f'm160-b8:{split}:{query_id}',
        'labels': [1.0 if doc_id in relevant_set else 0.0 for doc_id in retained],
        'query_id': query_id,
        'row_category': category,
        'row_weight': row_weight,
        'source_family': source_family,
        'split': split,
    }


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    dataset_root = args.materialized_root / args.dataset
    documents_path = dataset_root / 'documents.jsonl'
    bm25_documents_path = dataset_root / 'documents.input.jsonl'
    if not bm25_documents_path.exists():
        bm25_documents_path = documents_path
    queries_path = dataset_root / 'queries.jsonl'
    if not documents_path.exists():
        raise FileNotFoundError(documents_path)
    if not queries_path.exists():
        raise FileNotFoundError(queries_path)

    qrels = select_qrels(
        read_qrels(
            beir_root=args.beir_root,
            dataset=args.dataset,
            splits=args.qrel_split,
        ),
        max_queries=args.max_queries,
    )
    query_ids, query_texts, query_embeddings = load_selected_queries(
        queries_path,
        set(qrels),
    )
    qrels = {query_id: qrels[query_id] for query_id in query_ids}
    print(
        '[m160_b8] selected '
        f'dataset={args.dataset} queries={len(query_ids)} '
        f'qrels={sum(len(values) for values in qrels.values())}',
        flush=True,
    )
    dense_rankings, bm25_rankings, diagnostics = stream_rankings(
        documents_path=documents_path,
        bm25_documents_path=bm25_documents_path,
        query_embeddings=query_embeddings,
        query_texts=query_texts,
        dense_top_k=args.dense_top_k,
        bm25_top_k=args.bm25_top_k,
        doc_batch_size=args.doc_batch_size,
        query_batch_size=args.query_batch_size,
        device=device,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        bm25_max_df_ratio=args.bm25_max_df_ratio,
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    wanted_docs: set[str] = set()
    categories: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    rankings_path = args.output_root / 'streaming_bm25_dense_rankings.jsonl'
    with rankings_path.open('w', encoding='utf-8') as rankings_output:
        for query_id, dense, bm25 in zip(query_ids, dense_rankings, bm25_rankings):
            relevant = sorted(qrels[query_id])
            bm25_dense = two_way_minmax_fusion(
                dense,
                bm25,
                top_k=args.source_top_k,
            )
            bm25_dense_rrf = rrf_fusion(
                [dense, bm25],
                top_k=args.source_top_k,
            )
            ranking_row = {
                'query_id': query_id,
                'relevant': relevant,
                'bm25': bm25,
                'dense': dense,
                'sae': [],
                'bm25_dense_rrf': bm25_dense_rrf,
                'bm25_dense_score_fusion': bm25_dense,
                'bm25_sae_rrf': [],
                'bm25_sae_score_fusion': [],
            }
            rankings_output.write(json.dumps(ranking_row, sort_keys=True) + '\n')
            row = build_candidate_row(
                query_id=query_id,
                relevant=relevant,
                dense=dense,
                bm25=bm25,
                bm25_dense=bm25_dense,
                bm25_dense_rrf=bm25_dense_rrf,
                candidate_k=args.candidate_k,
                source_top_k=args.source_top_k,
                rng=rng,
                split=args.split,
                source_family=args.source_family,
                teacher_dense_weight=args.teacher_dense_weight,
                teacher_fusion_rank_weight=args.teacher_fusion_rank_weight,
                teacher_bm25_rank_weight=args.teacher_bm25_rank_weight,
                row_weight_default=args.row_weight_default,
                row_weight_bm25_hit=args.row_weight_bm25_hit,
                row_weight_dense_hit=args.row_weight_dense_hit,
                row_weight_bm25_false_positive=(
                    args.row_weight_bm25_false_positive
                ),
                row_weight_score_low=args.row_weight_score_low,
                row_weight_not_retrieved=args.row_weight_not_retrieved,
            )
            rows.append(row)
            categories[str(row['row_category'])] += 1
            wanted_docs.update(str(doc_id) for doc_id in row['candidate_doc_ids'])

    written_docs, missing_docs = write_filtered_jsonl_lenient(
        input_path=documents_path,
        output_path=args.output_root / 'documents.jsonl',
        wanted_ids=wanted_docs,
    )
    dropped_missing_categories: Counter[str] = Counter()
    dropped_missing_docs = 0
    if missing_docs:
        rows, dropped_missing_categories = drop_rows_with_missing_docs(
            rows,
            missing_docs=missing_docs,
        )
        dropped_missing_docs = len(missing_docs)
        categories = Counter(str(row['row_category']) for row in rows)
        wanted_docs = {
            str(doc_id)
            for row in rows
            for doc_id in row['candidate_doc_ids']
        }
        written_docs, second_missing_docs = write_filtered_jsonl_lenient(
            input_path=documents_path,
            output_path=args.output_root / 'documents.jsonl',
            wanted_ids=wanted_docs,
        )
        if second_missing_docs:
            sample = ', '.join(sorted(second_missing_docs)[:5])
            raise ValueError(
                'candidate rows still reference missing materialized docs: '
                f'{sample}',
            )

    kept_query_ids = {str(row['query_id']) for row in rows}
    qrels = {
        query_id: relevant
        for query_id, relevant in qrels.items()
        if query_id in kept_query_ids
    }

    with (args.output_root / 'candidate_rows.jsonl').open(
        'w',
        encoding='utf-8',
    ) as rows_output:
        for row in rows:
            rows_output.write(json.dumps(row, sort_keys=True) + '\n')

    _written_queries, missing_queries = write_filtered_jsonl_lenient(
        input_path=queries_path,
        output_path=args.output_root / 'queries.jsonl',
        wanted_ids=kept_query_ids,
    )
    if missing_queries:
        sample = ', '.join(sorted(missing_queries)[:5])
        raise ValueError(f'missing filtered queries: {sample}')
    write_json(args.output_root / 'quality_qrels.json', qrels)
    bm25_nonzero = sum(
        1
        for row in rows
        for score in row['bm25_scores']
        if abs(float(score)) > 0.0
    )
    summary = {
        **diagnostics,
        'bm25_nonzero_scores': bm25_nonzero,
        'bm25_top_k': args.bm25_top_k,
        'candidate_k': args.candidate_k,
        'dataset': args.dataset,
        'dense_top_k': args.dense_top_k,
        'documents': written_docs,
        'dropped_missing_doc_categories': dict(
            sorted(dropped_missing_categories.items()),
        ),
        'dropped_missing_doc_ids': dropped_missing_docs,
        'dropped_missing_doc_rows': sum(dropped_missing_categories.values()),
        'materialized_root': str(dataset_root),
        'output_root': str(args.output_root),
        'qrel_splits': list(args.qrel_split),
        'qrels': sum(len(values) for values in qrels.values()),
        'queries': len(query_ids),
        'row_category_counts': dict(sorted(categories.items())),
        'rows': len(rows),
        'source_family': args.source_family,
        'source_top_k': args.source_top_k,
        'split': args.split,
        'row_weight_score_low': args.row_weight_score_low,
        'teacher_bm25_rank_weight': args.teacher_bm25_rank_weight,
        'teacher_dense_weight': args.teacher_dense_weight,
        'teacher_fusion_rank_weight': args.teacher_fusion_rank_weight,
    }
    write_json(args.output_root / 'm160_b8_streaming_rows_summary.json', summary)
    write_json(args.output_root / 'm130_candidate_rows_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
