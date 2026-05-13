#!/usr/bin/env python3
"""Explore deeper BM25v engine alternatives before productization."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import statistics
import time
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

import benchmark_bm25v_oracle as oracle


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k',
)
DEFAULT_BEIR_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official',
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-deep-engine-exploration-current.json',
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'
DEFAULT_MODEL = 'snowflake-256'
DEFAULT_DOCS_LIMIT = 1000
DEFAULT_QUERY_LIMIT = 25
DEFAULT_TOP_K = 100
DEFAULT_SEED = 20260513


@dataclass(frozen=True)
class StrategyResult:
    ranked_doc_ids: list[int]
    candidate_count: int
    evaluated_count: int
    elapsed_ms: float


@dataclass
class DatasetContext:
    name: str
    model: str
    fixture_dir: Path
    docs: list[oracle.Document]
    queries: list[oracle.QuerySpec]
    stats: oracle.Bm25Stats
    vectors: np.ndarray
    doc_index_by_id: dict[int, int]
    doc_source_ids: dict[int, str]
    query_source_ids: dict[str, str]
    token_sets: dict[int, set[str]]
    token_lists: dict[int, tuple[str, ...]]
    inverted: dict[str, list[int]]
    title_inverted: dict[str, list[int]]
    idf: dict[str, float]
    qrels: dict[str, dict[str, float]]
    dense_sparse_graph: dict[int, list[int]]
    all_in_one_graph: dict[int, list[int]]
    lsh_buckets: dict[int, list[int]]
    token_bucket_terms: dict[int, list[str]]
    base_doc_ids: set[int]
    fresh_graph: dict[int, list[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run BM25v deep-engine exploration candidates.',
    )
    parser.add_argument('--fixture-root', type=Path, default=DEFAULT_FIXTURE_ROOT)
    parser.add_argument('--beir-dir', type=Path, default=DEFAULT_BEIR_DIR)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--docs-limit', type=int, default=DEFAULT_DOCS_LIMIT)
    parser.add_argument('--query-limit', type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def read_jsonl(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if limit is not None and len(rows) >= limit:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_qrels(path: Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open('r', encoding='utf-8') as handle:
        next(handle, None)
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            query_id, corpus_id, score_text = parts[:3]
            score = float(score_text)
            qrels.setdefault(query_id, {})
            current = qrels[query_id].get(corpus_id)
            if current is None or score > current:
                qrels[query_id][corpus_id] = score
    return qrels


def dcg(relevances: list[float]) -> float:
    return sum(
        ((2.0 ** relevance) - 1.0) / math.log2(rank + 2.0)
        for rank, relevance in enumerate(relevances)
    )


def ndcg_at(ranked_ids: list[str], qrel: dict[str, float], k: int) -> float | None:
    positives = [score for score in qrel.values() if score > 0.0]
    if not positives:
        return None
    observed = [qrel.get(doc_id, 0.0) for doc_id in ranked_ids[:k]]
    ideal = sorted(positives, reverse=True)[:k]
    ideal_score = dcg(ideal)
    if ideal_score <= 0.0:
        return None
    return dcg(observed) / ideal_score


def recall_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def average_or_none(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return statistics.fmean(present)


def token_bucket(token: str, bucket_count: int) -> int:
    value = 1469598103934665603
    for byte in token.encode('utf-8'):
        value ^= byte
        value *= 1099511628211
        value &= (1 << 64) - 1
    return value % bucket_count


def token_hash_vector(token: str, dim: int) -> np.ndarray:
    rng = random.Random(token)
    values = np.array([rng.uniform(-1.0, 1.0) for _ in range(dim)], dtype='f4')
    norm = float(np.linalg.norm(values))
    if norm > 0.0:
        values /= norm
    return values


def normalize_vectors(vectors: list[tuple[float, ...]]) -> np.ndarray:
    matrix = np.array(vectors, dtype='f4')
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def doc_tokens(doc: oracle.Document) -> tuple[str, ...]:
    return tuple(token for token in doc.title_tokens + doc.body_tokens if token)


def source_maps(
    docs_path: Path,
    queries_path: Path,
    docs_limit: int,
    query_limit: int,
) -> tuple[dict[int, str], dict[str, str]]:
    doc_rows = read_jsonl(docs_path, docs_limit)
    query_rows = read_jsonl(queries_path, query_limit)
    doc_source_ids = {
        int(row.get('doc_id') or index): str(row.get('source_doc_id') or index)
        for index, row in enumerate(doc_rows, start=1)
    }
    query_source_ids = {
        str(row.get('name') or row.get('query_id') or f'fixture_query_{index}'):
            str(row.get('source_query_id') or index)
        for index, row in enumerate(query_rows, start=1)
    }
    return doc_source_ids, query_source_ids


def build_inverted(
    docs: list[oracle.Document],
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[int, set[str]]]:
    inverted: dict[str, list[int]] = defaultdict(list)
    title_inverted: dict[str, list[int]] = defaultdict(list)
    token_sets: dict[int, set[str]] = {}
    for doc in docs:
        tokens = set(doc_tokens(doc))
        token_sets[doc.doc_id] = tokens
        for token in tokens:
            inverted[token].append(doc.doc_id)
        for token in set(doc.title_tokens):
            if token:
                title_inverted[token].append(doc.doc_id)
    return dict(inverted), dict(title_inverted), token_sets


def build_idf(
    inverted: dict[str, list[int]],
    doc_count: int,
) -> dict[str, float]:
    return {
        token: oracle.bm25_idf(doc_count, len(doc_ids))
        for token, doc_ids in inverted.items()
    }


def rare_query_tokens(
    context: DatasetContext,
    query: oracle.QuerySpec,
    limit: int,
) -> list[str]:
    tokens = [
        token for token in query.query_tokens
        if token in context.inverted and token != 'empty'
    ]
    return sorted(tokens, key=lambda token: -context.idf.get(token, 0.0))[:limit]


def lexical_seed_docs(
    context: DatasetContext,
    query: oracle.QuerySpec,
    limit: int,
) -> list[int]:
    scores: Counter[int] = Counter()
    for token in rare_query_tokens(context, query, 8):
        weight = context.idf.get(token, 0.0)
        for doc_id in context.inverted.get(token, [])[:256]:
            scores[doc_id] += weight
        for doc_id in context.title_inverted.get(token, [])[:128]:
            scores[doc_id] += 1.5 * weight
    return [doc_id for doc_id, _ in scores.most_common(limit)]


def lsh_signature(vector: np.ndarray, dims: int = 16) -> int:
    signature = 0
    for index, value in enumerate(vector[:dims]):
        if value >= 0.0:
            signature |= 1 << index
    return signature


def build_lsh_buckets(
    docs: list[oracle.Document],
    vectors: np.ndarray,
) -> dict[int, list[int]]:
    buckets: dict[int, list[int]] = defaultdict(list)
    for row, doc in enumerate(docs):
        buckets[lsh_signature(vectors[row])].append(doc.doc_id)
    return dict(buckets)


def lsh_seed_docs(
    context: DatasetContext,
    query: oracle.QuerySpec,
    limit: int,
) -> list[int]:
    query_matrix = normalize_vectors([query.query_vector])
    signature = lsh_signature(query_matrix[0])
    candidates = list(context.lsh_buckets.get(signature, ()))
    if len(candidates) < limit:
        for bit in range(16):
            candidates.extend(context.lsh_buckets.get(signature ^ (1 << bit), ()))
            if len(candidates) >= limit:
                break
    return candidates[:limit]


def lexical_neighbor_candidates(
    doc: oracle.Document,
    inverted: dict[str, list[int]],
    idf: dict[str, float],
    limit: int,
) -> list[int]:
    counts: Counter[int] = Counter()
    for token in sorted(
        set(doc_tokens(doc)),
        key=lambda item: -idf.get(item, 0.0),
    )[:16]:
        for other_id in inverted.get(token, [])[:128]:
            if other_id != doc.doc_id:
                counts[other_id] += idf.get(token, 0.0)
    return [doc_id for doc_id, _ in counts.most_common(limit)]


def build_graph(
    docs: list[oracle.Document],
    vectors: np.ndarray,
    inverted: dict[str, list[int]],
    title_inverted: dict[str, list[int]],
    idf: dict[str, float],
    *,
    dense_neighbors: int,
    lexical_neighbors: int,
    title_neighbors: int,
) -> dict[int, list[int]]:
    doc_ids = [doc.doc_id for doc in docs]
    graph: dict[int, set[int]] = {doc_id: set() for doc_id in doc_ids}
    similarities = vectors @ vectors.T
    for row, doc in enumerate(docs):
        dense_count = min(dense_neighbors + 1, len(doc_ids))
        dense_rows = np.argpartition(-similarities[row], dense_count - 1)
        dense_sorted = sorted(
            (candidate for candidate in dense_rows[:dense_count] if candidate != row),
            key=lambda candidate: -similarities[row, candidate],
        )[:dense_neighbors]
        graph[doc.doc_id].update(doc_ids[candidate] for candidate in dense_sorted)
        graph[doc.doc_id].update(
            lexical_neighbor_candidates(doc, inverted, idf, lexical_neighbors),
        )
        if title_neighbors > 0:
            counts: Counter[int] = Counter()
            for token in sorted(
                set(doc.title_tokens),
                key=lambda item: -idf.get(item, 0.0),
            )[:8]:
                for other_id in title_inverted.get(token, [])[:64]:
                    if other_id != doc.doc_id:
                        counts[other_id] += idf.get(token, 0.0)
            graph[doc.doc_id].update(
                doc_id for doc_id, _ in counts.most_common(title_neighbors)
            )
    return {doc_id: sorted(neighbors) for doc_id, neighbors in graph.items()}


def build_token_bucket_terms(
    idf: dict[str, float],
    bucket_count: int = 128,
    terms_per_bucket: int = 16,
) -> dict[int, list[str]]:
    buckets: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for token, score in idf.items():
        buckets[token_bucket(token, bucket_count)].append((score, token))
    return {
        bucket: [
            token for _, token in sorted(values, reverse=True)[:terms_per_bucket]
        ]
        for bucket, values in buckets.items()
    }


def build_fresh_graph(
    docs: list[oracle.Document],
    base_doc_ids: set[int],
    base_graph: dict[int, list[int]],
    vectors: np.ndarray,
    doc_index_by_id: dict[int, int],
    inverted: dict[str, list[int]],
    idf: dict[str, float],
) -> dict[int, list[int]]:
    graph: dict[int, set[int]] = {
        doc_id: set(neighbors)
        for doc_id, neighbors in base_graph.items()
        if doc_id in base_doc_ids
    }
    base_ids = sorted(base_doc_ids)
    if not base_ids:
        return {doc_id: sorted(neighbors) for doc_id, neighbors in graph.items()}
    base_rows = [doc_index_by_id[doc_id] for doc_id in base_ids]
    base_vectors = vectors[base_rows]
    for doc in docs:
        if doc.doc_id in base_doc_ids:
            continue
        row = doc_index_by_id[doc.doc_id]
        sims = base_vectors @ vectors[row]
        dense_count = min(8, len(base_ids))
        dense_rows = np.argpartition(-sims, dense_count - 1)[:dense_count]
        neighbors = {base_ids[index] for index in dense_rows}
        neighbors.update(
            doc_id for doc_id in lexical_neighbor_candidates(doc, inverted, idf, 8)
            if doc_id in base_doc_ids
        )
        graph.setdefault(doc.doc_id, set()).update(neighbors)
        for neighbor in neighbors:
            graph.setdefault(neighbor, set()).add(doc.doc_id)
    return {doc_id: sorted(neighbors) for doc_id, neighbors in graph.items()}


def load_context(
    fixture_root: Path,
    beir_dir: Path,
    dataset: str,
    model: str,
    docs_limit: int,
    query_limit: int,
    top_k: int,
) -> DatasetContext:
    fixture_dir = fixture_root / f'beir-{dataset}-{model}'
    docs_path = fixture_dir / 'docs.jsonl'
    queries_path = fixture_dir / 'queries.jsonl'
    docs, queries, _ = oracle.load_fixture_jsonl(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
        top_k,
    )
    stats = oracle.build_bm25_stats(docs)
    vectors = normalize_vectors([doc.vector for doc in docs])
    doc_index_by_id = {doc.doc_id: index for index, doc in enumerate(docs)}
    doc_source_ids, query_source_ids = source_maps(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
    )
    inverted, title_inverted, token_sets = build_inverted(docs)
    token_lists = {doc.doc_id: doc_tokens(doc) for doc in docs}
    idf = build_idf(inverted, len(docs))
    qrels = read_qrels(beir_dir / dataset / 'qrels' / 'test.tsv')
    dense_sparse_graph = build_graph(
        docs,
        vectors,
        inverted,
        title_inverted,
        idf,
        dense_neighbors=12,
        lexical_neighbors=8,
        title_neighbors=0,
    )
    all_in_one_graph = build_graph(
        docs,
        vectors,
        inverted,
        title_inverted,
        idf,
        dense_neighbors=16,
        lexical_neighbors=16,
        title_neighbors=8,
    )
    cutoff = int(len(docs) * 0.9)
    base_doc_ids = {doc.doc_id for doc in docs[:cutoff]}
    base_graph = {
        doc_id: [
            neighbor for neighbor in neighbors
            if neighbor in base_doc_ids
        ]
        for doc_id, neighbors in all_in_one_graph.items()
        if doc_id in base_doc_ids
    }
    fresh_graph = build_fresh_graph(
        docs,
        base_doc_ids,
        base_graph,
        vectors,
        doc_index_by_id,
        inverted,
        idf,
    )
    return DatasetContext(
        name=dataset,
        model=model,
        fixture_dir=fixture_dir,
        docs=docs,
        queries=queries,
        stats=stats,
        vectors=vectors,
        doc_index_by_id=doc_index_by_id,
        doc_source_ids=doc_source_ids,
        query_source_ids=query_source_ids,
        token_sets=token_sets,
        token_lists=token_lists,
        inverted=inverted,
        title_inverted=title_inverted,
        idf=idf,
        qrels=qrels,
        dense_sparse_graph=dense_sparse_graph,
        all_in_one_graph=all_in_one_graph,
        lsh_buckets=build_lsh_buckets(docs, vectors),
        token_bucket_terms=build_token_bucket_terms(idf),
        base_doc_ids=base_doc_ids,
        fresh_graph=fresh_graph,
    )


def exact_rank_map(
    context: DatasetContext,
    query: oracle.QuerySpec,
    top_k: int,
) -> tuple[list[int], dict[int, oracle.Hit], float]:
    exact = oracle.exact_oracle(
        context.docs,
        query,
        context.stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    hits_by_doc_id = {hit.doc_id: hit for hit in exact.all_hits}
    return [hit.doc_id for hit in exact.all_hits[:top_k]], hits_by_doc_id, exact.elapsed_ms


def rerank_candidates(
    candidate_ids: set[int],
    hits_by_doc_id: dict[int, oracle.Hit],
    top_k: int,
) -> list[int]:
    ranked = sorted(
        (
            hits_by_doc_id[doc_id]
            for doc_id in candidate_ids
            if doc_id in hits_by_doc_id
        ),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return [hit.doc_id for hit in ranked[:top_k]]


def graph_search(
    context: DatasetContext,
    graph: dict[int, list[int]],
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    entries: list[int],
    *,
    visit_budget: int,
    top_k: int,
) -> StrategyResult:
    started = time.perf_counter()
    visited: set[int] = set()
    queued: set[int] = set()
    heap: list[tuple[float, int]] = []
    for entry in entries:
        if entry not in graph or entry in queued:
            continue
        score = hits_by_doc_id.get(entry)
        if score is None:
            continue
        heapq.heappush(heap, (-score.score, entry))
        queued.add(entry)
    while heap and len(visited) < visit_budget:
        _, doc_id = heapq.heappop(heap)
        if doc_id in visited:
            continue
        visited.add(doc_id)
        for neighbor in graph.get(doc_id, ()):
            if neighbor in queued or neighbor in visited:
                continue
            score = hits_by_doc_id.get(neighbor)
            if score is None:
                continue
            heapq.heappush(heap, (-score.score, neighbor))
            queued.add(neighbor)
    ranked = rerank_candidates(visited, hits_by_doc_id, top_k)
    return StrategyResult(
        ranked_doc_ids=ranked,
        candidate_count=len(visited),
        evaluated_count=len(visited),
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
    )


def dense_sparse_graph_strategy(
    context: DatasetContext,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    top_k: int,
) -> StrategyResult:
    static_entries = [
        context.docs[0].doc_id,
        context.docs[len(context.docs) // 2].doc_id,
        context.docs[-1].doc_id,
    ]
    entries = lexical_seed_docs(context, query, 16) + static_entries
    return graph_search(
        context,
        context.dense_sparse_graph,
        query,
        hits_by_doc_id,
        entries,
        visit_budget=300,
        top_k=top_k,
    )


def all_in_one_graph_strategy(
    context: DatasetContext,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    top_k: int,
) -> StrategyResult:
    entries = (
        lexical_seed_docs(context, query, 32) +
        lsh_seed_docs(context, query, 32) +
        [
            context.docs[0].doc_id,
            context.docs[len(context.docs) // 3].doc_id,
            context.docs[(2 * len(context.docs)) // 3].doc_id,
        ]
    )
    return graph_search(
        context,
        context.all_in_one_graph,
        query,
        hits_by_doc_id,
        entries,
        visit_budget=500,
        top_k=top_k,
    )


def contextual_postings_candidates(
    context: DatasetContext,
    query: oracle.QuerySpec,
    limit: int,
) -> set[int]:
    scores: Counter[int] = Counter()
    for token in rare_query_tokens(context, query, 12):
        exact_weight = context.idf.get(token, 0.0)
        for doc_id in context.inverted.get(token, [])[:512]:
            scores[doc_id] += exact_weight
        bucket = token_bucket(token, 128)
        for expanded in context.token_bucket_terms.get(bucket, [])[:4]:
            if expanded == token:
                continue
            expanded_weight = 0.25 * context.idf.get(expanded, 0.0)
            for doc_id in context.inverted.get(expanded, [])[:128]:
                scores[doc_id] += expanded_weight
    return {doc_id for doc_id, _ in scores.most_common(limit)}


def contextual_postings_strategy(
    context: DatasetContext,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    top_k: int,
) -> StrategyResult:
    started = time.perf_counter()
    candidates = contextual_postings_candidates(context, query, 450)
    ranked = rerank_candidates(candidates, hits_by_doc_id, top_k)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return StrategyResult(ranked, len(candidates), len(candidates), elapsed_ms)


def late_interaction_score(
    doc_tokens_value: tuple[str, ...],
    query_tokens: tuple[str, ...],
    token_vectors: dict[str, np.ndarray],
) -> float:
    if not doc_tokens_value or not query_tokens:
        return 0.0
    doc_vectors = [token_vectors[token] for token in doc_tokens_value[:96]]
    if not doc_vectors:
        return 0.0
    score = 0.0
    for token in query_tokens:
        query_vector = token_vectors[token]
        score += max(float(np.dot(query_vector, doc_vector)) for doc_vector in doc_vectors)
    return score


def late_interaction_strategy(
    context: DatasetContext,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    top_k: int,
) -> StrategyResult:
    started = time.perf_counter()
    candidates = contextual_postings_candidates(context, query, 700)
    token_vectors: dict[str, np.ndarray] = {}
    for token in query.query_tokens:
        token_vectors.setdefault(token, token_hash_vector(token, 32))
    for doc_id in candidates:
        for token in context.token_lists.get(doc_id, ())[:96]:
            token_vectors.setdefault(token, token_hash_vector(token, 32))
    scored = [
        (
            late_interaction_score(
                context.token_lists.get(doc_id, ()),
                query.query_tokens,
                token_vectors,
            ),
            doc_id,
        )
        for doc_id in candidates
    ]
    shortlist = {
        doc_id for _, doc_id in sorted(scored, reverse=True)[:350]
    }
    ranked = rerank_candidates(shortlist, hits_by_doc_id, top_k)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return StrategyResult(ranked, len(shortlist), len(candidates), elapsed_ms)


def fresh_mutable_graph_strategy(
    context: DatasetContext,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    top_k: int,
) -> StrategyResult:
    entries = (
        lexical_seed_docs(context, query, 32) +
        lsh_seed_docs(context, query, 32)
    )
    return graph_search(
        context,
        context.fresh_graph,
        query,
        hits_by_doc_id,
        entries,
        visit_budget=500,
        top_k=top_k,
    )


def adaptive_query(query: oracle.QuerySpec, context: DatasetContext) -> oracle.QuerySpec:
    token_idfs = [
        context.idf.get(token, 0.0)
        for token in query.query_tokens
        if token in context.idf
    ]
    avg_idf = statistics.fmean(token_idfs) if token_idfs else 0.0
    if avg_idf >= 4.0:
        return oracle.replace(query, bm25_weight=1.25, vector_weight=0.85)
    if avg_idf <= 2.0:
        return oracle.replace(query, bm25_weight=0.85, vector_weight=1.25)
    return query


def adaptive_calibration_strategy(
    context: DatasetContext,
    query: oracle.QuerySpec,
    _hits_by_doc_id: dict[int, oracle.Hit],
    top_k: int,
) -> StrategyResult:
    started = time.perf_counter()
    tuned = adaptive_query(query, context)
    exact = oracle.exact_oracle(
        context.docs,
        tuned,
        context.stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    ranked = [hit.doc_id for hit in exact.all_hits[:top_k]]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return StrategyResult(ranked, len(context.docs), len(context.docs), elapsed_ms)


def qrels_metrics(
    context: DatasetContext,
    query: oracle.QuerySpec,
    ranked_doc_ids: list[int],
    top_k: int,
) -> dict[str, float | None]:
    query_source_id = context.query_source_ids.get(query.name)
    if query_source_id is None:
        return {'recall@100': None, 'ndcg@10': None}
    qrel = context.qrels.get(query_source_id)
    if not qrel:
        return {'recall@100': None, 'ndcg@10': None}
    ranked_source_ids = [
        context.doc_source_ids.get(doc_id, str(doc_id))
        for doc_id in ranked_doc_ids
    ]
    return {
        'recall@100': recall_at(ranked_source_ids, qrel, top_k),
        'ndcg@10': ndcg_at(ranked_source_ids, qrel, min(10, top_k)),
    }


def summarize_strategy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'queries': len(rows),
        'topk_overlap_vs_exact': average_or_none(
            [row['topk_overlap_vs_exact'] for row in rows],
        ),
        'qrels_recall@100': average_or_none(
            [row['qrels']['recall@100'] for row in rows],
        ),
        'qrels_ndcg@10': average_or_none(
            [row['qrels']['ndcg@10'] for row in rows],
        ),
        'candidate_count': average_or_none(
            [row['candidate_count'] for row in rows],
        ),
        'evaluated_count': average_or_none(
            [row['evaluated_count'] for row in rows],
        ),
        'elapsed_ms': average_or_none([row['elapsed_ms'] for row in rows]),
    }


def evaluate_dataset(
    context: DatasetContext,
    top_k: int,
) -> dict[str, Any]:
    strategies: dict[str, Callable[
        [DatasetContext, oracle.QuerySpec, dict[int, oracle.Hit], int],
        StrategyResult,
    ]] = {
        'dense_sparse_unified_graph': dense_sparse_graph_strategy,
        'all_in_one_hybrid_graph': all_in_one_graph_strategy,
        'contextual_postings': contextual_postings_strategy,
        'late_interaction_layout': late_interaction_strategy,
        'fresh_mutable_graph': fresh_mutable_graph_strategy,
        'query_adaptive_calibration': adaptive_calibration_strategy,
    }
    rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ['exact_hybrid', *strategies.keys()]
    }
    for query in context.queries:
        exact_ids, hits_by_doc_id, exact_ms = exact_rank_map(context, query, top_k)
        rows['exact_hybrid'].append({
            'query': query.name,
            'candidate_count': len(context.docs),
            'evaluated_count': len(context.docs),
            'elapsed_ms': exact_ms,
            'topk_overlap_vs_exact': 1.0,
            'qrels': qrels_metrics(context, query, exact_ids, top_k),
        })
        exact_set = set(exact_ids)
        for strategy_name, strategy in strategies.items():
            result = strategy(context, query, hits_by_doc_id, top_k)
            overlap = len(set(result.ranked_doc_ids) & exact_set) / float(top_k)
            rows[strategy_name].append({
                'query': query.name,
                'candidate_count': result.candidate_count,
                'evaluated_count': result.evaluated_count,
                'elapsed_ms': result.elapsed_ms,
                'topk_overlap_vs_exact': overlap,
                'qrels': qrels_metrics(
                    context,
                    query,
                    result.ranked_doc_ids,
                    top_k,
                ),
            })
    return {
        'dataset': context.name,
        'model': context.model,
        'documents': len(context.docs),
        'queries': len(context.queries),
        'strategies': {
            name: {
                'summary': summarize_strategy(strategy_rows),
                'queries': strategy_rows,
            }
            for name, strategy_rows in rows.items()
        },
    }


def cross_dataset_summary(results: dict[str, Any]) -> dict[str, Any]:
    strategy_names = next(iter(results.values()))['strategies'].keys()
    summary: dict[str, Any] = {}
    for strategy_name in strategy_names:
        per_dataset = [
            dataset['strategies'][strategy_name]['summary']
            for dataset in results.values()
        ]
        summary[strategy_name] = {
            'topk_overlap_vs_exact': average_or_none(
                [row['topk_overlap_vs_exact'] for row in per_dataset],
            ),
            'qrels_recall@100': average_or_none(
                [row['qrels_recall@100'] for row in per_dataset],
            ),
            'qrels_ndcg@10': average_or_none(
                [row['qrels_ndcg@10'] for row in per_dataset],
            ),
            'candidate_count': average_or_none(
                [row['candidate_count'] for row in per_dataset],
            ),
            'evaluated_count': average_or_none(
                [row['evaluated_count'] for row in per_dataset],
            ),
            'elapsed_ms': average_or_none([row['elapsed_ms'] for row in per_dataset]),
        }
    return summary


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    datasets = split_csv(args.datasets)
    results: dict[str, Any] = {}
    for dataset in datasets:
        context = load_context(
            args.fixture_root,
            args.beir_dir,
            dataset,
            args.model,
            args.docs_limit,
            args.query_limit,
            args.top_k,
        )
        results[dataset] = evaluate_dataset(context, args.top_k)
    output = {
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'fixture_root': str(args.fixture_root),
        'beir_dir': str(args.beir_dir),
        'datasets': datasets,
        'model': args.model,
        'docs_limit': args.docs_limit,
        'query_limit': args.query_limit,
        'top_k': args.top_k,
        'seed': args.seed,
        'summary': cross_dataset_summary(results),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
