#!/usr/bin/env python3
"""Run the BM25v readiness matrix directly from the PostgreSQL full store.

This is an integration-readiness harness, not the final PostgreSQL AM
benchmark. It avoids the persistent fixture export step and samples qrels-aware
query/document windows directly from the local Snowflake full-store database.
Small datasets can be evaluated as true full-corpus windows; large datasets use
the same explicit qrels-aware bounded window as the phase-4 fixture harness.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import statistics
import tempfile
import time
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psycopg

import benchmark_bm25v_deep_engine_exploration as deep
import benchmark_bm25v_graph_entry_selection as phase2
import benchmark_bm25v_hivf_hybrid as hybrid
import benchmark_bm25v_mutable_tail_overlay as phase3
import benchmark_bm25v_oracle as oracle
import bm25v_rabitq8_entry as rabitq8_entry
from prepare_bm25v_standard_datasets import BEIR_STANDARD_DATASETS


DEFAULT_DSN = 'dbname=bm25v_snowflake_full'
DEFAULT_SCHEMA = 'bm25v'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-pg-readiness-q100-current.json',
)
DEFAULT_DATASETS = ','.join(BEIR_STANDARD_DATASETS)
DEFAULT_MODEL = 'snowflake-256'
DEFAULT_DOCS_LIMIT = 5000
DEFAULT_QUERY_LIMIT = 100
DEFAULT_TOP_K = 100
DEFAULT_VISIT_BUDGET = 500
DEFAULT_ENTRY_LIMIT = 384
DEFAULT_SOURCE_PROBE_LIMIT = 256
DEFAULT_TAIL_RATIOS = '0,0.10,0.20'
DEFAULT_SOURCE_UNION_INITIAL_MULTIPLIER = 1.0
DEFAULT_SOURCE_UNION_MAX_MULTIPLIER = 64.0
DEFAULT_SOURCE_UNION_GROWTH = 2.0
DEFAULT_FIELD_TERM_SHARDS = 256
DEFAULT_FIELD_TERM_CELL_TARGET_SIZE = 64
DEFAULT_FIELD_TERM_CELL_MAX_PER_SHARD = 8
DEFAULT_FIELD_TERM_CELL_REFINEMENT_ITERATIONS = 3
DEFAULT_FIELD_TERM_MICROBALLS_PER_CELL = 4
DEFAULT_FIELD_TERM_SPARSE_LEXICAL_TOP_N = 16
DEFAULT_FIELD_TERM_DENSITY_TRAIN_FRACTION = 0.5
METRICS = ('ndcg@10', 'map@100', 'recall@100', 'precision@10')


@dataclass(frozen=True)
class FieldTermShard:
    shard_id: int
    label: str
    doc_ids: tuple[int, ...]
    kind: str
    title_term_upper: dict[str, float]
    body_term_upper: dict[str, float]
    vector_centroid: tuple[float, ...]
    vector_radius: float
    metadata_bytes: int


@dataclass(frozen=True)
class FieldTermCell:
    cell_id: int
    parent_shard_id: int
    local_cell_id: int
    label: str
    parent_label: str
    doc_ids: tuple[int, ...]
    kind: str
    title_term_upper: dict[str, float]
    body_term_upper: dict[str, float]
    vector_centroid: tuple[float, ...]
    vector_radius: float
    metadata_bytes: int


@dataclass(frozen=True)
class FieldTermMicroball:
    microball_id: int
    parent_cell_id: int
    parent_shard_id: int
    local_microball_id: int
    label: str
    parent_label: str
    doc_ids: tuple[int, ...]
    kind: str
    title_term_upper: dict[str, float]
    body_term_upper: dict[str, float]
    vector_centroid: tuple[float, ...]
    vector_radius: float
    metadata_bytes: int


@dataclass(frozen=True)
class FieldTermShardDirectory:
    shards: tuple[FieldTermShard, ...]
    cells: tuple[FieldTermCell, ...]
    labels_by_shard: dict[str, int]
    metadata: dict[str, Any]
    microballs: tuple[FieldTermMicroball, ...] = ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run BM25v PostgreSQL full-store readiness matrix.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--schema', default=DEFAULT_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--docs-limit', type=int, default=DEFAULT_DOCS_LIMIT)
    parser.add_argument('--query-limit', type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument('--visit-budget', type=int, default=DEFAULT_VISIT_BUDGET)
    parser.add_argument('--entry-limit', type=int, default=DEFAULT_ENTRY_LIMIT)
    parser.add_argument(
        '--source-probe-limit',
        type=int,
        default=DEFAULT_SOURCE_PROBE_LIMIT,
    )
    parser.add_argument('--tail-ratios', default=DEFAULT_TAIL_RATIOS)
    parser.add_argument(
        '--full-corpus-max-docs',
        type=int,
        default=DEFAULT_DOCS_LIMIT,
        help=(
            'Evaluate a dataset as a true full-corpus window when its stored '
            'document count is at or below this value. Larger datasets use a '
            'qrels-aware bounded document window.'
        ),
    )
    parser.add_argument(
        '--source-union-initial-multiplier',
        type=float,
        default=DEFAULT_SOURCE_UNION_INITIAL_MULTIPLIER,
        help='Initial top-k multiplier for exact-safe source-union probes.',
    )
    parser.add_argument(
        '--source-union-max-multiplier',
        type=float,
        default=DEFAULT_SOURCE_UNION_MAX_MULTIPLIER,
        help='Maximum top-k multiplier for exact-safe source-union probes.',
    )
    parser.add_argument(
        '--source-union-growth',
        type=float,
        default=DEFAULT_SOURCE_UNION_GROWTH,
        help='Budget growth factor for exact-safe source-union probes.',
    )
    parser.add_argument(
        '--field-term-shards',
        type=int,
        default=DEFAULT_FIELD_TERM_SHARDS,
        help=(
            'Static disjoint field/term-family shard count for the '
            'field/term fused-frontier diagnostic.'
        ),
    )
    parser.add_argument(
        '--field-term-cell-target-size',
        type=int,
        default=DEFAULT_FIELD_TERM_CELL_TARGET_SIZE,
        help='Target rows per stored-bound field/term vector cell.',
    )
    parser.add_argument(
        '--field-term-cell-max-per-shard',
        type=int,
        default=DEFAULT_FIELD_TERM_CELL_MAX_PER_SHARD,
        help='Maximum stored-bound vector cells inside one field/term shard.',
    )
    parser.add_argument(
        '--field-term-cell-refinement-iterations',
        type=int,
        default=DEFAULT_FIELD_TERM_CELL_REFINEMENT_ITERATIONS,
        help='Deterministic k-means refinement passes per field/term shard.',
    )
    parser.add_argument(
        '--field-term-microballs-per-cell',
        type=int,
        default=DEFAULT_FIELD_TERM_MICROBALLS_PER_CELL,
        help=(
            'Maximum deterministic vector microballs per stored field/term '
            'cell for the multiball frontier diagnostic.'
        ),
    )
    parser.add_argument(
        '--field-term-sparse-lexical-top-n',
        type=int,
        default=DEFAULT_FIELD_TERM_SPARSE_LEXICAL_TOP_N,
        help=(
            'Top-N lexical upper entries retained per field in the sparse '
            'lexical upper diagnostic.'
        ),
    )
    parser.add_argument(
        '--field-term-density-train-fraction',
        type=float,
        default=DEFAULT_FIELD_TERM_DENSITY_TRAIN_FRACTION,
        help=(
            'Prefix fraction of qrels-aware queries used to build the '
            'diagnostic fused-score-density profile. The remaining queries '
            'are used for held-out evaluation.'
        ),
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    items = [item.strip() for item in value.split(',') if item.strip()]
    if len(items) == 1 and items[0].lower() == 'all':
        return list(BEIR_STANDARD_DATASETS)
    return items


def split_ratios(value: str) -> list[float]:
    ratios: list[float] = []
    for item in split_csv(value):
        ratio = float(item)
        if ratio < 0.0 or ratio >= 1.0:
            raise ValueError('tail ratios must be in [0, 1)')
        ratios.append(ratio)
    return ratios


def average(values: list[float]) -> float:
    if not values:
        return math.nan
    return statistics.fmean(values)


def vector_values(value: Any) -> tuple[float, ...]:
    text = str(value or '').strip()
    if not text:
        raise ValueError('empty vector value')
    return tuple(float(item) for item in json.loads(text))


def profile_name(dataset: str) -> str:
    return f'beir-{dataset}-snowflake-256-full'


def dataset_row(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset: str,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT dataset_id, status, documents, queries, qrels,
                   vector_dim, source_vector_dim
            FROM {schema}.datasets
            WHERE profile = %s
            """,
            (profile_name(dataset),),
        )
        row = cur.fetchone()
    if row is None:
        raise ValueError(f'missing dataset profile: {profile_name(dataset)}')
    if str(row[1]) != 'completed':
        raise ValueError(f'{profile_name(dataset)} status is {row[1]}')
    return {
        'dataset_id': int(row[0]),
        'status': str(row[1]),
        'documents': int(row[2]),
        'queries': int(row[3]),
        'qrels': int(row[4]),
        'vector_dim': int(row[5]),
        'source_vector_dim': int(row[6]),
    }


def selected_queries(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset_id: int,
    query_limit: int,
    top_k: int,
) -> tuple[list[oracle.QuerySpec], dict[str, str]]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT q.query_id, q.name, q.source_query_id, q.query_text,
                   q.embedding::text
            FROM {schema}.queries q
            WHERE q.dataset_id = %s
              AND EXISTS (
                  SELECT 1
                  FROM {schema}.qrels r
                  WHERE r.dataset_id = q.dataset_id
                    AND r.source_query_id = q.source_query_id
                    AND r.score > 0
              )
            ORDER BY q.query_id
            LIMIT %s
            """,
            (dataset_id, query_limit),
        )
        rows = cur.fetchall()

    queries: list[oracle.QuerySpec] = []
    source_ids: dict[str, str] = {}
    for index, row in enumerate(rows, start=1):
        query_name = str(row[1] or f'pg_query_{index}')
        source_query_id = str(row[2])
        queries.append(
            oracle.QuerySpec(
                name=query_name,
                query_tokens=oracle.simple_tokenize(str(row[3] or '')),
                query_vector=vector_values(row[4]),
                title_weight=1.5,
                body_weight=1.0,
                bm25_weight=1.0,
                vector_weight=1.0,
                k=top_k,
            )
        )
        source_ids[query_name] = source_query_id
    return queries, source_ids


def qrels_for_queries(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset_id: int,
    source_query_ids: list[str],
) -> dict[str, dict[str, float]]:
    if not source_query_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT source_query_id, source_doc_id, score
            FROM {schema}.qrels
            WHERE dataset_id = %s
              AND source_query_id = ANY(%s)
            """,
            (dataset_id, source_query_ids),
        )
        rows = cur.fetchall()
    qrels: dict[str, dict[str, float]] = {}
    for query_id, doc_id, score in rows:
        qrels.setdefault(str(query_id), {})
        qrels[str(query_id)][str(doc_id)] = float(score)
    return qrels


def positive_doc_ids(qrels: dict[str, dict[str, float]]) -> list[str]:
    positive = {
        doc_id
        for per_query in qrels.values()
        for doc_id, score in per_query.items()
        if score > 0.0
    }
    return sorted(positive)


def selected_documents(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset_id: int,
    positive_ids: list[str],
    docs_limit: int,
    use_full_corpus: bool,
) -> tuple[list[oracle.Document], dict[int, str]]:
    rows: list[Any] = []
    if use_full_corpus:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT source_doc_id, title, body, embedding::text,
                       year, category, deleted
                FROM {schema}.documents
                WHERE dataset_id = %s
                ORDER BY doc_id
                """,
                (dataset_id,),
            )
            rows = cur.fetchall()
    else:
        if positive_ids:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT source_doc_id, title, body, embedding::text,
                           year, category, deleted
                    FROM {schema}.documents
                    WHERE dataset_id = %s
                      AND source_doc_id = ANY(%s)
                    ORDER BY doc_id
                    """,
                    (dataset_id, positive_ids),
                )
                rows.extend(cur.fetchall())
        remaining = max(0, docs_limit - len(rows))
        if remaining > 0:
            with conn.cursor() as cur:
                if positive_ids:
                    cur.execute(
                        f"""
                        SELECT source_doc_id, title, body, embedding::text,
                               year, category, deleted
                        FROM {schema}.documents
                        WHERE dataset_id = %s
                          AND NOT (source_doc_id = ANY(%s))
                        ORDER BY doc_id
                        LIMIT %s
                        """,
                        (dataset_id, positive_ids, remaining),
                    )
                else:
                    cur.execute(
                        f"""
                        SELECT source_doc_id, title, body, embedding::text,
                               year, category, deleted
                        FROM {schema}.documents
                        WHERE dataset_id = %s
                        ORDER BY doc_id
                        LIMIT %s
                        """,
                        (dataset_id, remaining),
                    )
                rows.extend(cur.fetchall())
        rows = rows[:docs_limit]

    docs: list[oracle.Document] = []
    source_ids: dict[int, str] = {}
    for doc_id, row in enumerate(rows, start=1):
        title = str(row[1] or '')
        body = str(row[2] or '')
        docs.append(
            oracle.Document(
                doc_id=doc_id,
                title_tokens=oracle.simple_tokenize(title),
                body_tokens=oracle.simple_tokenize(body),
                vector=vector_values(row[3]),
                year=int(row[4]) if row[4] is not None else 2020,
                category=str(row[5] or ''),
                deleted=bool(row[6]),
            )
        )
        source_ids[doc_id] = str(row[0])
    return docs, source_ids


def build_context(
    dataset: str,
    model: str,
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    doc_source_ids: dict[int, str],
    query_source_ids: dict[str, str],
    qrels: dict[str, dict[str, float]],
) -> deep.DatasetContext:
    stats = oracle.build_bm25_stats(docs)
    vectors = deep.normalize_vectors([doc.vector for doc in docs])
    doc_index_by_id = {doc.doc_id: index for index, doc in enumerate(docs)}
    inverted, title_inverted, token_sets = deep.build_inverted(docs)
    token_lists = {doc.doc_id: deep.doc_tokens(doc) for doc in docs}
    idf = deep.build_idf(inverted, len(docs))
    dense_sparse_graph = deep.build_graph(
        docs,
        vectors,
        inverted,
        title_inverted,
        idf,
        dense_neighbors=12,
        lexical_neighbors=8,
        title_neighbors=0,
    )
    all_in_one_graph = deep.build_graph(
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
    fresh_graph = deep.build_fresh_graph(
        docs,
        base_doc_ids,
        base_graph,
        vectors,
        doc_index_by_id,
        inverted,
        idf,
    )
    return deep.DatasetContext(
        name=dataset,
        model=model,
        fixture_dir=Path(f'postgres://{dataset}'),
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
        lsh_buckets=deep.build_lsh_buckets(docs, vectors),
        token_bucket_terms=deep.build_token_bucket_terms(idf),
        base_doc_ids=base_doc_ids,
        fresh_graph=fresh_graph,
    )


def metric_values(
    ranked_ids: list[str],
    qrel: dict[str, float],
    top_k: int,
) -> dict[str, float | None]:
    return {
        'ndcg@10': deep.ndcg_at(ranked_ids, qrel, min(10, top_k)),
        'map@100': phase4_average_precision_at(ranked_ids, qrel, top_k),
        'recall@100': deep.recall_at(ranked_ids, qrel, top_k),
        'precision@10': phase4_precision_at(ranked_ids, qrel, min(10, top_k)),
    }


def phase4_average_precision_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    top_k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_ids[:top_k], start=1):
        if doc_id not in relevant:
            continue
        hits += 1
        precision_sum += hits / rank
    return precision_sum / min(len(relevant), top_k)


def phase4_precision_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    top_k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    return len(set(ranked_ids[:top_k]) & relevant) / top_k


def present_qrel(
    qrel: dict[str, float],
    present_source_ids: set[str],
) -> dict[str, float]:
    return {
        doc_id: score
        for doc_id, score in qrel.items()
        if doc_id in present_source_ids
    }


def ranked_source_ids(
    context: deep.DatasetContext,
    ranked_doc_ids: list[int],
) -> list[str]:
    return [
        context.doc_source_ids.get(doc_id, str(doc_id))
        for doc_id in ranked_doc_ids
    ]


def add_variant_metrics(
    rows: dict[str, list[dict[str, Any]]],
    variant: str,
    context: deep.DatasetContext,
    query: oracle.QuerySpec,
    ranked_doc_ids: list[int],
    exact_hybrid_ids: list[int] | None,
) -> None:
    query_source_id = context.query_source_ids.get(query.name)
    if query_source_id is None:
        return
    qrel = context.qrels.get(query_source_id)
    if not qrel:
        return
    source_ids = ranked_source_ids(context, ranked_doc_ids)
    present_ids = set(context.doc_source_ids.values())
    full = metric_values(source_ids, qrel, len(ranked_doc_ids))
    present = metric_values(
        source_ids,
        present_qrel(qrel, present_ids),
        len(ranked_doc_ids),
    )
    rows.setdefault(variant, []).append({
        'query': query.name,
        'query_source_id': query_source_id,
        'full_qrels': full,
        'present_qrels': present,
        'overlap_vs_exact_hybrid': (
            None
            if exact_hybrid_ids is None
            else len(set(ranked_doc_ids) & set(exact_hybrid_ids)) /
            float(len(exact_hybrid_ids))
        ),
    })


def summarize_variant(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'queries': len(rows),
        'present_qrels': {},
        'full_qrels': {},
    }
    for scope in ('present_qrels', 'full_qrels'):
        for metric in METRICS:
            values = [
                row[scope][metric]
                for row in rows
                if row[scope].get(metric) is not None
            ]
            summary[scope][metric] = average([float(value) for value in values])
            summary[scope][f'{metric}_queries'] = len(values)
    overlaps = [
        row['overlap_vs_exact_hybrid']
        for row in rows
        if row['overlap_vs_exact_hybrid'] is not None
    ]
    summary['overlap_vs_exact_hybrid'] = average([
        float(value) for value in overlaps
    ])
    return summary


def rank_tail_variant(
    context: deep.DatasetContext,
    segment: Any,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    priorities, source_counts = phase2.entry_priorities(
        context,
        entry_index,
        query,
        'source_aware',
        args.entry_limit,
        args.source_probe_limit,
    )
    started = time.perf_counter()
    traversal = segment.traverse_source_aware(
        priorities,
        visit_budget=args.visit_budget,
        top_k=args.top_k,
    )
    traversal_ms = (time.perf_counter() - started) * 1000.0
    ranked = phase2.rerank_candidates(
        traversal.visited_doc_ids,
        hits_by_doc_id,
        args.top_k,
    )
    return ranked, {
        'entry_count': len(priorities),
        'candidate_count': traversal.candidate_count,
        'traversal_ms': traversal_ms,
        'source_counts': source_counts,
    }


def source_prefix_count(
    top_k: int,
    multiplier: float,
    source_size: int,
) -> int:
    return min(
        int(math.ceil(top_k * max(multiplier, 1.0))),
        source_size,
    )


def rank_source_union_exact(
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    """Exact-safe BM25v source-union readiness probe.

    This is not the final SQL executor. It models the accepted source-union
    contract with exact source orders: collect BM25 and vector prefixes, expand
    until the exact fused top-k is covered, then exact-rerank only the union.
    """
    started = time.perf_counter()
    exact_set = set(exact_hybrid_ids)
    bm25_order = [
        hit.doc_id
        for hit in sorted(
            hits_by_doc_id.values(),
            key=lambda hit: (-hit.bm25_score, hit.doc_id),
        )
    ]
    vector_order = [
        hit.doc_id
        for hit in sorted(
            hits_by_doc_id.values(),
            key=lambda hit: (-hit.vector_score, hit.doc_id),
        )
    ]

    multiplier = max(args.source_union_initial_multiplier, 1.0)
    max_multiplier = max(args.source_union_max_multiplier, multiplier)
    growth = max(args.source_union_growth, 1.01)
    expansions = 0
    candidate_ids: set[int] = set()
    vector_count = 0
    bm25_count = 0

    while True:
        vector_count = source_prefix_count(
            args.top_k,
            multiplier,
            len(vector_order),
        )
        bm25_count = source_prefix_count(
            args.top_k,
            multiplier,
            len(bm25_order),
        )
        candidate_ids = set(vector_order[:vector_count])
        candidate_ids.update(bm25_order[:bm25_count])
        expansions += 1
        if exact_set.issubset(candidate_ids):
            stop_reason = 'source_union_exact_covered'
            break
        if multiplier >= max_multiplier:
            stop_reason = 'source_union_max_budget'
            break
        multiplier = min(multiplier * growth, max_multiplier)

    ranked = sorted(
        (
            hits_by_doc_id[doc_id]
            for doc_id in candidate_ids
            if doc_id in hits_by_doc_id
        ),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    returned_ids = [hit.doc_id for hit in ranked[:args.top_k]]
    missing_exact_ids = sorted(exact_set - set(returned_ids))
    return returned_ids, {
        'candidate_count': len(candidate_ids),
        'vector_prefix_count': vector_count,
        'bm25_prefix_count': bm25_count,
        'final_multiplier': multiplier,
        'expansions': expansions,
        'elapsed_ms': elapsed_ms,
        'exact_covered': not missing_exact_ids,
        'missing_exact_count': len(missing_exact_ids),
        'stop_reason': stop_reason,
    }


def shard_term_upper_maps(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
) -> tuple[dict[str, float], dict[str, float]]:
    title_upper: dict[str, float] = {}
    body_upper: dict[str, float] = {}
    for doc in docs:
        oracle.update_term_upper(
            title_upper,
            doc.title_tokens,
            stats.fields['title'],
            stats.num_docs,
        )
        oracle.update_term_upper(
            body_upper,
            doc.body_tokens,
            stats.fields['body'],
            stats.num_docs,
        )
    return title_upper, body_upper


def shard_vector_bound(
    context: deep.DatasetContext,
    docs: list[oracle.Document],
) -> tuple[tuple[float, ...], float]:
    if not docs:
        return (), 0.0
    rows = np.asarray(
        [
            context.vectors[context.doc_index_by_id[doc.doc_id]]
            for doc in docs
        ],
        dtype=np.float32,
    )
    centroid = rows.mean(axis=0)
    deltas = rows - centroid
    distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
    radius = float(distances.max()) if distances.size else 0.0
    return tuple(float(value) for value in centroid), radius


def normalized_rows_for_docs(
    context: deep.DatasetContext,
    docs: list[oracle.Document],
) -> np.ndarray:
    rows = np.asarray(
        [
            context.vectors[context.doc_index_by_id[doc.doc_id]]
            for doc in docs
        ],
        dtype=np.float32,
    )
    if rows.size == 0:
        return rows
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    norms[norms <= 0.0] = 1.0
    return rows / norms


def farthest_point_seed_indices(
    rows: np.ndarray,
    cell_count: int,
) -> list[int]:
    seeds = [0]
    nearest = np.full(rows.shape[0], np.inf, dtype=np.float32)
    while len(seeds) < cell_count:
        last = rows[seeds[-1]]
        deltas = rows - last
        distances = np.einsum('ij,ij->i', deltas, deltas)
        nearest = np.minimum(nearest, distances)
        seeds.append(int(np.argmax(nearest)))
    return seeds


def assign_vector_cells(
    context: deep.DatasetContext,
    docs: list[oracle.Document],
    target_size: int,
    max_per_shard: int,
    refinement_iterations: int,
) -> list[list[oracle.Document]]:
    ordered_docs = sorted(docs, key=lambda doc: doc.doc_id)
    if not ordered_docs:
        return []
    safe_target_size = max(target_size, 1)
    safe_max_per_shard = max(max_per_shard, 1)
    cell_count = min(
        safe_max_per_shard,
        max(1, math.ceil(len(ordered_docs) / safe_target_size)),
    )
    if cell_count <= 1:
        return [ordered_docs]

    rows = normalized_rows_for_docs(context, ordered_docs)
    seed_indices = farthest_point_seed_indices(rows, cell_count)
    centroids = rows[seed_indices].copy()
    assignments = np.zeros(rows.shape[0], dtype=np.int32)
    iterations = max(refinement_iterations, 0)

    for iteration in range(iterations + 1):
        scores = rows @ centroids.T
        assignments = np.asarray(np.argmax(scores, axis=1), dtype=np.int32)
        if iteration == iterations:
            break
        for cell_index in range(cell_count):
            members = rows[assignments == cell_index]
            if members.size == 0:
                continue
            centroid = members.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0.0:
                centroid = centroid / norm
            centroids[cell_index] = centroid

    groups: list[list[oracle.Document]] = []
    for cell_index in range(cell_count):
        group = [
            doc
            for doc, assignment in zip(ordered_docs, assignments)
            if int(assignment) == cell_index
        ]
        if group:
            groups.append(group)
    groups.sort(key=lambda group: group[0].doc_id)
    return groups


def shard_metadata_bytes(
    label: str,
    title_upper: dict[str, float],
    body_upper: dict[str, float],
    vector_centroid: tuple[float, ...],
) -> int:
    label_bytes = len(label.encode('utf-8'))
    term_bytes = sum(
        16 + len(term.encode('utf-8'))
        for term in title_upper
    )
    term_bytes += sum(
        16 + len(term.encode('utf-8'))
        for term in body_upper
    )
    vector_bytes = 8 + (4 * len(vector_centroid))
    return 32 + label_bytes + term_bytes + vector_bytes


def validate_upper_map(
    upper_map: dict[str, float],
    section_name: str,
) -> None:
    for term, upper in upper_map.items():
        if not term:
            raise ValueError(f'invalid {section_name}: empty term')
        if not math.isfinite(upper) or upper < 0.0:
            raise ValueError(
                f'invalid {section_name}: bad upper for {term!r}'
            )


def validate_field_term_shard_directory(
    directory: FieldTermShardDirectory,
    context: deep.DatasetContext,
) -> None:
    """Validate generation-owned field/term stored-bound metadata.

    This mirrors the parser hardening requirement before the metadata moves
    into PostgreSQL-owned sections: allocator records must be disjoint and
    complete, upper sections must be finite, and directory counters must match
    concrete shard records.
    """
    if directory.metadata.get('actual_shard_count') != len(directory.shards):
        raise ValueError('inconsistent allocator metadata: shard count')

    known_doc_ids = {doc.doc_id for doc in context.docs}
    vector_dim = int(context.vectors.shape[1]) if context.vectors.ndim == 2 else 0
    seen_doc_ids: set[int] = set()
    metadata_bytes = 0
    largest_shard = 0
    shard_doc_ids_by_id: dict[int, set[int]] = {}

    for ordinal, shard in enumerate(directory.shards):
        if shard.shard_id != ordinal:
            raise ValueError('inconsistent allocator metadata: shard id order')
        if directory.labels_by_shard.get(shard.label) != shard.shard_id:
            raise ValueError('inconsistent allocator metadata: label map')
        if shard.kind not in {'explicit', 'family', 'single'}:
            raise ValueError('inconsistent allocator metadata: shard kind')
        if not shard.doc_ids:
            raise ValueError('invalid shard range: empty shard')

        for doc_id in shard.doc_ids:
            if doc_id not in known_doc_ids:
                raise ValueError('invalid shard range: unknown document')
            if doc_id in seen_doc_ids:
                raise ValueError('inconsistent allocator metadata: duplicate')
            seen_doc_ids.add(doc_id)

        validate_upper_map(shard.title_term_upper, 'title upper section')
        validate_upper_map(shard.body_term_upper, 'body upper section')

        if len(shard.vector_centroid) != vector_dim:
            raise ValueError('invalid upper section: centroid dimension')
        if not math.isfinite(shard.vector_radius) or shard.vector_radius < 0.0:
            raise ValueError('invalid upper section: vector radius')

        expected_bytes = shard_metadata_bytes(
            shard.label,
            shard.title_term_upper,
            shard.body_term_upper,
            shard.vector_centroid,
        )
        if shard.metadata_bytes != expected_bytes:
            raise ValueError('invalid upper section: metadata byte size')

        metadata_bytes += shard.metadata_bytes
        largest_shard = max(largest_shard, len(shard.doc_ids))
        shard_doc_ids_by_id[shard.shard_id] = set(shard.doc_ids)

    if seen_doc_ids != known_doc_ids:
        raise ValueError('inconsistent allocator metadata: missing document')
    if directory.metadata.get('stored_bound_metadata_bytes') != metadata_bytes:
        raise ValueError('invalid upper section: directory byte size')
    if directory.metadata.get('largest_shard_size') != largest_shard:
        raise ValueError('inconsistent allocator metadata: largest shard')

    if directory.metadata.get('stored_cell_count') != len(directory.cells):
        raise ValueError('inconsistent allocator metadata: cell count')

    seen_cell_doc_ids: set[int] = set()
    cell_metadata_bytes = 0
    largest_cell = 0
    for ordinal, cell in enumerate(directory.cells):
        if cell.cell_id != ordinal:
            raise ValueError('inconsistent allocator metadata: cell id order')
        if cell.parent_shard_id not in shard_doc_ids_by_id:
            raise ValueError('inconsistent allocator metadata: parent shard')
        parent = directory.shards[cell.parent_shard_id]
        if cell.parent_label != parent.label:
            raise ValueError('inconsistent allocator metadata: parent label')
        if cell.kind != parent.kind:
            raise ValueError('inconsistent allocator metadata: cell kind')
        if not cell.doc_ids:
            raise ValueError('invalid cell range: empty cell')

        parent_doc_ids = shard_doc_ids_by_id[cell.parent_shard_id]
        for doc_id in cell.doc_ids:
            if doc_id not in known_doc_ids:
                raise ValueError('invalid cell range: unknown document')
            if doc_id not in parent_doc_ids:
                raise ValueError('invalid cell range: outside parent shard')
            if doc_id in seen_cell_doc_ids:
                raise ValueError('inconsistent allocator metadata: duplicate')
            seen_cell_doc_ids.add(doc_id)

        validate_upper_map(cell.title_term_upper, 'title cell upper section')
        validate_upper_map(cell.body_term_upper, 'body cell upper section')

        if len(cell.vector_centroid) != vector_dim:
            raise ValueError('invalid cell upper section: centroid dimension')
        if not math.isfinite(cell.vector_radius) or cell.vector_radius < 0.0:
            raise ValueError('invalid cell upper section: vector radius')

        expected_bytes = shard_metadata_bytes(
            cell.label,
            cell.title_term_upper,
            cell.body_term_upper,
            cell.vector_centroid,
        )
        if cell.metadata_bytes != expected_bytes:
            raise ValueError('invalid cell upper section: metadata byte size')

        cell_metadata_bytes += cell.metadata_bytes
        largest_cell = max(largest_cell, len(cell.doc_ids))

    if seen_cell_doc_ids != known_doc_ids:
        raise ValueError('inconsistent allocator metadata: missing cell doc')
    if directory.metadata.get('stored_cell_metadata_bytes') != (
        cell_metadata_bytes
    ):
        raise ValueError('invalid cell upper section: directory byte size')
    if directory.metadata.get('largest_cell_size') != largest_cell:
        raise ValueError('inconsistent allocator metadata: largest cell')

    if directory.metadata.get('stored_microball_count') != (
        len(directory.microballs)
    ):
        raise ValueError('inconsistent allocator metadata: microball count')

    seen_microball_doc_ids: set[int] = set()
    microball_metadata_bytes = 0
    largest_microball = 0
    cell_doc_ids_by_id = {
        cell.cell_id: set(cell.doc_ids)
        for cell in directory.cells
    }
    for ordinal, microball in enumerate(directory.microballs):
        if microball.microball_id != ordinal:
            raise ValueError('inconsistent allocator metadata: microball id')
        if microball.parent_cell_id not in cell_doc_ids_by_id:
            raise ValueError('inconsistent allocator metadata: parent cell')
        parent = directory.cells[microball.parent_cell_id]
        if microball.parent_label != parent.label:
            raise ValueError('inconsistent allocator metadata: parent cell')
        if microball.parent_shard_id != parent.parent_shard_id:
            raise ValueError('inconsistent allocator metadata: parent shard')
        if microball.kind != parent.kind:
            raise ValueError('inconsistent allocator metadata: microball kind')
        if not microball.doc_ids:
            raise ValueError('invalid microball range: empty microball')

        parent_doc_ids = cell_doc_ids_by_id[microball.parent_cell_id]
        for doc_id in microball.doc_ids:
            if doc_id not in known_doc_ids:
                raise ValueError('invalid microball range: unknown document')
            if doc_id not in parent_doc_ids:
                raise ValueError('invalid microball range: outside parent')
            if doc_id in seen_microball_doc_ids:
                raise ValueError('inconsistent allocator metadata: duplicate')
            seen_microball_doc_ids.add(doc_id)

        validate_upper_map(
            microball.title_term_upper,
            'title microball upper section',
        )
        validate_upper_map(
            microball.body_term_upper,
            'body microball upper section',
        )

        if len(microball.vector_centroid) != vector_dim:
            raise ValueError('invalid microball upper section: centroid dim')
        if (
            not math.isfinite(microball.vector_radius) or
            microball.vector_radius < 0.0
        ):
            raise ValueError('invalid microball upper section: vector radius')

        expected_bytes = shard_metadata_bytes(
            microball.label,
            microball.title_term_upper,
            microball.body_term_upper,
            microball.vector_centroid,
        )
        if microball.metadata_bytes != expected_bytes:
            raise ValueError(
                'invalid microball upper section: metadata byte size',
            )

        microball_metadata_bytes += microball.metadata_bytes
        largest_microball = max(largest_microball, len(microball.doc_ids))

    if directory.microballs and seen_microball_doc_ids != known_doc_ids:
        raise ValueError(
            'inconsistent allocator metadata: missing microball doc',
        )
    if directory.metadata.get('stored_microball_metadata_bytes') != (
        microball_metadata_bytes
    ):
        raise ValueError('invalid microball upper section: directory bytes')
    if directory.metadata.get('largest_microball_size') != largest_microball:
        raise ValueError('inconsistent allocator metadata: largest microball')


def build_field_term_shard_directory(
    context: deep.DatasetContext,
    shard_count: int,
    cell_target_size: int = DEFAULT_FIELD_TERM_CELL_TARGET_SIZE,
    cell_max_per_shard: int = DEFAULT_FIELD_TERM_CELL_MAX_PER_SHARD,
    cell_refinement_iterations: int = (
        DEFAULT_FIELD_TERM_CELL_REFINEMENT_ITERATIONS
    ),
    microballs_per_cell: int = DEFAULT_FIELD_TERM_MICROBALLS_PER_CELL,
) -> FieldTermShardDirectory:
    """Build the generation-static disjoint field/term-family shard directory.

    The readiness harness uses the same adaptive allocator as the storage
    prototype, but it does not build hIVF payloads here. This keeps the gate
    focused on whether the physical shard ownership can support a single fused
    frontier before the C/AM path owns the same section.
    """
    partitions, metadata = hybrid.partition_adaptive_field_term_family_shards(
        context.docs,
        context.stats,
        max(shard_count, 1),
    )
    shards: list[FieldTermShard] = []
    cells: list[FieldTermCell] = []
    microballs: list[FieldTermMicroball] = []
    labels_by_shard: dict[str, int] = {}
    cell_id = 0
    microball_id = 0
    for shard_id, (label, docs) in enumerate(partitions):
        doc_ids = tuple(doc.doc_id for doc in docs)
        kind = 'family' if label.startswith('__family_') else 'explicit'
        if label == 'all':
            kind = 'single'
        title_upper, body_upper = shard_term_upper_maps(docs, context.stats)
        vector_centroid, vector_radius = shard_vector_bound(context, docs)
        shard = FieldTermShard(
            shard_id=shard_id,
            label=label,
            doc_ids=doc_ids,
            kind=kind,
            title_term_upper=title_upper,
            body_term_upper=body_upper,
            vector_centroid=vector_centroid,
            vector_radius=vector_radius,
            metadata_bytes=shard_metadata_bytes(
                label,
                title_upper,
                body_upper,
                vector_centroid,
            ),
        )
        shards.append(shard)
        labels_by_shard[label] = shard_id
        for local_cell_id, cell_docs in enumerate(assign_vector_cells(
            context,
            docs,
            cell_target_size,
            cell_max_per_shard,
            cell_refinement_iterations,
        )):
            cell_label = f'{label}#cell:{local_cell_id}'
            cell_title_upper, cell_body_upper = shard_term_upper_maps(
                cell_docs,
                context.stats,
            )
            cell_vector_centroid, cell_vector_radius = shard_vector_bound(
                context,
                cell_docs,
            )
            cell = FieldTermCell(
                cell_id=cell_id,
                parent_shard_id=shard_id,
                local_cell_id=local_cell_id,
                label=cell_label,
                parent_label=label,
                doc_ids=tuple(doc.doc_id for doc in cell_docs),
                kind=kind,
                title_term_upper=cell_title_upper,
                body_term_upper=cell_body_upper,
                vector_centroid=cell_vector_centroid,
                vector_radius=cell_vector_radius,
                metadata_bytes=shard_metadata_bytes(
                    cell_label,
                    cell_title_upper,
                    cell_body_upper,
                    cell_vector_centroid,
                ),
            )
            cells.append(cell)
            safe_microballs_per_cell = max(microballs_per_cell, 0)
            if safe_microballs_per_cell > 0:
                microball_target_size = max(
                    1,
                    math.ceil(len(cell_docs) / safe_microballs_per_cell),
                )
                for local_microball_id, microball_docs in enumerate(
                    assign_vector_cells(
                        context,
                        cell_docs,
                        microball_target_size,
                        safe_microballs_per_cell,
                        cell_refinement_iterations,
                    )
                ):
                    microball_label = (
                        f'{cell_label}#micro:{local_microball_id}'
                    )
                    micro_title_upper, micro_body_upper = (
                        shard_term_upper_maps(
                            microball_docs,
                            context.stats,
                        )
                    )
                    micro_centroid, micro_radius = shard_vector_bound(
                        context,
                        microball_docs,
                    )
                    microball = FieldTermMicroball(
                        microball_id=microball_id,
                        parent_cell_id=cell_id,
                        parent_shard_id=shard_id,
                        local_microball_id=local_microball_id,
                        label=microball_label,
                        parent_label=cell_label,
                        doc_ids=tuple(
                            doc.doc_id for doc in microball_docs
                        ),
                        kind=kind,
                        title_term_upper=micro_title_upper,
                        body_term_upper=micro_body_upper,
                        vector_centroid=micro_centroid,
                        vector_radius=micro_radius,
                        metadata_bytes=shard_metadata_bytes(
                            microball_label,
                            micro_title_upper,
                            micro_body_upper,
                            micro_centroid,
                        ),
                    )
                    microballs.append(microball)
                    microball_id += 1
            cell_id += 1

    shard_sizes = [len(shard.doc_ids) for shard in shards]
    metadata_bytes = sum(shard.metadata_bytes for shard in shards)
    cell_sizes = [len(cell.doc_ids) for cell in cells]
    cell_metadata_bytes = sum(cell.metadata_bytes for cell in cells)
    microball_sizes = [
        len(microball.doc_ids)
        for microball in microballs
    ]
    microball_metadata_bytes = sum(
        microball.metadata_bytes
        for microball in microballs
    )
    metadata = {
        **metadata,
        'requested_shard_count': shard_count,
        'actual_shard_count': len(shards),
        'largest_shard_size': max(shard_sizes, default=0),
        'average_shard_size': average([float(size) for size in shard_sizes]),
        'stored_bound_metadata_bytes': metadata_bytes,
        'stored_bound_metadata_bytes_per_doc': (
            metadata_bytes / float(max(len(context.docs), 1))
        ),
        'stored_cell_count': len(cells),
        'stored_cell_target_size': cell_target_size,
        'stored_cell_max_per_shard': cell_max_per_shard,
        'stored_cell_refinement_iterations': cell_refinement_iterations,
        'stored_cell_metadata_bytes': cell_metadata_bytes,
        'stored_cell_metadata_bytes_per_doc': (
            cell_metadata_bytes / float(max(len(context.docs), 1))
        ),
        'largest_cell_size': max(cell_sizes, default=0),
        'average_cell_size': average([float(size) for size in cell_sizes]),
        'stored_microball_count': len(microballs),
        'stored_microballs_per_cell': max(microballs_per_cell, 0),
        'stored_microball_metadata_bytes': microball_metadata_bytes,
        'stored_microball_metadata_bytes_per_doc': (
            microball_metadata_bytes / float(max(len(context.docs), 1))
        ),
        'largest_microball_size': max(microball_sizes, default=0),
        'average_microball_size': average([
            float(size)
            for size in microball_sizes
        ]),
    }
    directory = FieldTermShardDirectory(
        shards=tuple(shards),
        cells=tuple(cells),
        labels_by_shard=labels_by_shard,
        metadata=metadata,
        microballs=tuple(microballs),
    )
    validate_field_term_shard_directory(directory, context)
    return directory


def query_field_term_frontier_labels(
    query: oracle.QuerySpec,
    directory: FieldTermShardDirectory,
) -> set[str]:
    labels: set[str] = set()
    family_buckets = int(
        directory.metadata.get('effective_term_family_buckets') or 1,
    )
    for token in dict.fromkeys(query.query_tokens):
        for field_name in ('title', 'body'):
            label = f'{field_name}:{token}'
            labels.add(label)
            labels.add(hybrid.stable_family_label(label, family_buckets))
    return labels


def raw_ranges_from_hits(
    hits_by_doc_id: dict[int, oracle.Hit],
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    bm25_range: tuple[float, float] | None = None
    vector_range: tuple[float, float] | None = None
    for hit in hits_by_doc_id.values():
        bm25_range = oracle.update_range(bm25_range, hit.bm25_score)
        vector_range = oracle.update_range(vector_range, hit.vector_score)
    return bm25_range, vector_range


def shard_bm25_upper(
    shard: FieldTermShard,
    query: oracle.QuerySpec,
) -> float:
    title_upper = sum(
        shard.title_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    body_upper = sum(
        shard.body_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    return query.title_weight * title_upper + query.body_weight * body_upper


def shard_vector_upper(
    shard: FieldTermShard,
    query: oracle.QuerySpec,
) -> float:
    if not shard.vector_centroid or not query.query_vector:
        return 0.0
    query_vector = np.asarray(query.query_vector, dtype=np.float32)
    query_norm = float(np.linalg.norm(query_vector))
    if query_norm <= 0.0:
        return 0.0
    unit_query = query_vector / query_norm
    centroid = np.asarray(shard.vector_centroid, dtype=np.float32)
    centroid_score = float(np.dot(unit_query, centroid))
    return min(1.0, centroid_score + shard.vector_radius)


def shard_stored_fused_upper(
    shard: FieldTermShard,
    query: oracle.QuerySpec,
    bm25_range: tuple[float, float] | None,
    vector_range: tuple[float, float] | None,
) -> tuple[float, float, float]:
    bm25_upper = 0.0
    if oracle.has_lexical_component(query):
        bm25_upper = oracle.normalize_range_value(
            shard_bm25_upper(shard, query),
            bm25_range,
            higher_is_better=True,
        )
    vector_upper = 0.0
    if oracle.has_vector_component(query):
        vector_upper = oracle.normalize_range_value(
            shard_vector_upper(shard, query),
            vector_range,
            higher_is_better=oracle.vector_metric_higher_is_better(
                oracle.DEFAULT_VECTOR_METRIC,
            ),
        )
    return (
        query.bm25_weight * bm25_upper,
        query.vector_weight * vector_upper,
        query.bm25_weight * bm25_upper + query.vector_weight * vector_upper,
    )


def cell_bm25_upper(
    cell: FieldTermCell,
    query: oracle.QuerySpec,
) -> float:
    title_upper = sum(
        cell.title_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    body_upper = sum(
        cell.body_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    return query.title_weight * title_upper + query.body_weight * body_upper


def cell_vector_upper(
    cell: FieldTermCell,
    query: oracle.QuerySpec,
) -> float:
    if not cell.vector_centroid or not query.query_vector:
        return 0.0
    query_vector = np.asarray(query.query_vector, dtype=np.float32)
    query_norm = float(np.linalg.norm(query_vector))
    if query_norm <= 0.0:
        return 0.0
    unit_query = query_vector / query_norm
    centroid = np.asarray(cell.vector_centroid, dtype=np.float32)
    centroid_score = float(np.dot(unit_query, centroid))
    return min(1.0, centroid_score + cell.vector_radius)


def cell_stored_fused_upper(
    cell: FieldTermCell,
    query: oracle.QuerySpec,
    bm25_range: tuple[float, float] | None,
    vector_range: tuple[float, float] | None,
) -> tuple[float, float, float]:
    bm25_upper = 0.0
    if oracle.has_lexical_component(query):
        bm25_upper = oracle.normalize_range_value(
            cell_bm25_upper(cell, query),
            bm25_range,
            higher_is_better=True,
        )
    vector_upper = 0.0
    if oracle.has_vector_component(query):
        vector_upper = oracle.normalize_range_value(
            cell_vector_upper(cell, query),
            vector_range,
            higher_is_better=oracle.vector_metric_higher_is_better(
                oracle.DEFAULT_VECTOR_METRIC,
            ),
        )
    return (
        query.bm25_weight * bm25_upper,
        query.vector_weight * vector_upper,
        query.bm25_weight * bm25_upper + query.vector_weight * vector_upper,
    )


def microball_bm25_upper(
    microball: FieldTermMicroball,
    query: oracle.QuerySpec,
) -> float:
    title_upper = sum(
        microball.title_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    body_upper = sum(
        microball.body_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    return query.title_weight * title_upper + query.body_weight * body_upper


def microball_vector_upper(
    microball: FieldTermMicroball,
    query: oracle.QuerySpec,
) -> float:
    if not microball.vector_centroid or not query.query_vector:
        return 0.0
    query_vector = np.asarray(query.query_vector, dtype=np.float32)
    query_norm = float(np.linalg.norm(query_vector))
    if query_norm <= 0.0:
        return 0.0
    unit_query = query_vector / query_norm
    centroid = np.asarray(microball.vector_centroid, dtype=np.float32)
    centroid_score = float(np.dot(unit_query, centroid))
    return min(1.0, centroid_score + microball.vector_radius)


def microball_stored_fused_upper(
    microball: FieldTermMicroball,
    query: oracle.QuerySpec,
    bm25_range: tuple[float, float] | None,
    vector_range: tuple[float, float] | None,
) -> tuple[float, float, float]:
    bm25_upper = 0.0
    if oracle.has_lexical_component(query):
        bm25_upper = oracle.normalize_range_value(
            microball_bm25_upper(microball, query),
            bm25_range,
            higher_is_better=True,
        )
    vector_upper = 0.0
    if oracle.has_vector_component(query):
        vector_upper = oracle.normalize_range_value(
            microball_vector_upper(microball, query),
            vector_range,
            higher_is_better=oracle.vector_metric_higher_is_better(
                oracle.DEFAULT_VECTOR_METRIC,
            ),
        )
    return (
        query.bm25_weight * bm25_upper,
        query.vector_weight * vector_upper,
        query.bm25_weight * bm25_upper + query.vector_weight * vector_upper,
    )


def sparse_upper_map(
    upper_map: dict[str, float],
    top_n: int,
) -> tuple[dict[str, float], float, int]:
    safe_top_n = max(top_n, 0)
    ordered = sorted(
        upper_map.items(),
        key=lambda item: (-item[1], item[0]),
    )
    kept = dict(ordered[:safe_top_n])
    fallback = max((value for _term, value in ordered[safe_top_n:]), default=0.0)
    metadata_bytes = 16
    metadata_bytes += sum(16 + len(term.encode('utf-8')) for term in kept)
    return kept, fallback, metadata_bytes


def sparse_field_upper(
    upper_map: dict[str, float],
    query_tokens: tuple[str, ...],
    top_n: int,
) -> tuple[float, int]:
    kept, fallback, metadata_bytes = sparse_upper_map(upper_map, top_n)
    upper = sum(
        kept.get(token, fallback if fallback > 0.0 else 0.0)
        for token in query_tokens
    )
    return upper, metadata_bytes


def cell_sparse_bm25_upper(
    cell: FieldTermCell,
    query: oracle.QuerySpec,
    top_n: int,
) -> tuple[float, int]:
    title_upper, title_bytes = sparse_field_upper(
        cell.title_term_upper,
        query.query_tokens,
        top_n,
    )
    body_upper, body_bytes = sparse_field_upper(
        cell.body_term_upper,
        query.query_tokens,
        top_n,
    )
    upper = query.title_weight * title_upper + query.body_weight * body_upper
    return upper, title_bytes + body_bytes


def cell_sparse_stored_fused_upper(
    cell: FieldTermCell,
    query: oracle.QuerySpec,
    bm25_range: tuple[float, float] | None,
    vector_range: tuple[float, float] | None,
    top_n: int,
) -> tuple[float, float, float, int]:
    bm25_upper = 0.0
    lexical_bytes = 0
    if oracle.has_lexical_component(query):
        raw_bm25_upper, lexical_bytes = cell_sparse_bm25_upper(
            cell,
            query,
            top_n,
        )
        bm25_upper = oracle.normalize_range_value(
            raw_bm25_upper,
            bm25_range,
            higher_is_better=True,
        )
    vector_upper = 0.0
    if oracle.has_vector_component(query):
        vector_upper = oracle.normalize_range_value(
            cell_vector_upper(cell, query),
            vector_range,
            higher_is_better=oracle.vector_metric_higher_is_better(
                oracle.DEFAULT_VECTOR_METRIC,
            ),
        )
    return (
        query.bm25_weight * bm25_upper,
        query.vector_weight * vector_upper,
        query.bm25_weight * bm25_upper + query.vector_weight * vector_upper,
        lexical_bytes,
    )


def assert_stored_cell_bounds_cover_query(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
) -> None:
    for cell in directory.cells:
        bm25_upper = cell_bm25_upper(cell, query)
        vector_upper = cell_vector_upper(cell, query)
        for doc_id in cell.doc_ids:
            hit = hits_by_doc_id.get(doc_id)
            if hit is None:
                continue
            if hit.bm25_score > bm25_upper + 1e-5:
                raise AssertionError('cell BM25 upper bound was violated')
            if hit.vector_score > vector_upper + 1e-5:
                raise AssertionError('cell vector upper bound was violated')


def assert_microball_bounds_cover_query(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
) -> None:
    for microball in directory.microballs:
        bm25_upper = microball_bm25_upper(microball, query)
        vector_upper = microball_vector_upper(microball, query)
        for doc_id in microball.doc_ids:
            hit = hits_by_doc_id.get(doc_id)
            if hit is None:
                continue
            if hit.bm25_score > bm25_upper + 1e-5:
                raise AssertionError('microball BM25 upper was violated')
            if hit.vector_score > vector_upper + 1e-5:
                raise AssertionError('microball vector upper was violated')


def assert_sparse_cell_bounds_cover_query(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    top_n: int,
) -> None:
    for cell in directory.cells:
        bm25_upper, _metadata_bytes = cell_sparse_bm25_upper(
            cell,
            query,
            top_n,
        )
        for doc_id in cell.doc_ids:
            hit = hits_by_doc_id.get(doc_id)
            if hit is not None and hit.bm25_score > bm25_upper + 1e-5:
                raise AssertionError('sparse cell BM25 upper was violated')


def rank_field_term_fused_frontier(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    """Exact-certified fused frontier over disjoint field/term shards.

    This is a diagnostic bridge, not the final production bound
    implementation. The upper-bound pass uses the exact fused score available
    in the Python oracle to certify the frontier. Production code must replace
    that with generation-owned vector bounds plus lexical upper metadata before
    this path can be promoted.
    """
    started = time.perf_counter()
    active_labels = query_field_term_frontier_labels(query, directory)
    frontier: list[tuple[float, int, int, FieldTermShard, int]] = []
    upper_bound_rows = 0
    active_shards = 0
    source_bytes = 0
    for shard in directory.shards:
        shard_hits = [
            hits_by_doc_id[doc_id]
            for doc_id in shard.doc_ids
            if doc_id in hits_by_doc_id
        ]
        if not shard_hits:
            continue
        upper = max(hit.score for hit in shard_hits)
        is_active = shard.label in active_labels
        if is_active:
            active_shards += 1
        source_bytes += 16 + len(shard.label.encode('utf-8'))
        upper_bound_rows += len(shard_hits)
        frontier.append((
            -upper,
            0 if is_active else 1,
            shard.shard_id,
            shard,
            len(shard_hits),
        ))
    heapq.heapify(frontier)

    top_heap: list[tuple[float, int, int]] = []
    opened_shards = 0
    active_opened_shards = 0
    inactive_opened_shards = 0
    scored_rows = 0
    skipped_by_certification = 0
    frontier_upper_bound = None
    topk_threshold = None
    stop_reason = 'frontier_exhausted'

    while frontier:
        negative_upper, active_rank, _shard_id, shard, _hit_count = frontier[0]
        shard_upper = -negative_upper
        if len(top_heap) >= args.top_k:
            topk_threshold = top_heap[0][0]
            if shard_upper <= topk_threshold:
                frontier_upper_bound = shard_upper
                skipped_by_certification = len(frontier)
                stop_reason = 'certified_topk'
                break

        heapq.heappop(frontier)
        opened_shards += 1
        if active_rank == 0:
            active_opened_shards += 1
        else:
            inactive_opened_shards += 1

        for doc_id in shard.doc_ids:
            hit = hits_by_doc_id.get(doc_id)
            if hit is None:
                continue
            scored_rows += 1
            item = (hit.score, -hit.doc_id, hit.doc_id)
            if len(top_heap) < args.top_k:
                heapq.heappush(top_heap, item)
            elif item > top_heap[0]:
                heapq.heapreplace(top_heap, item)

    ranked = sorted(top_heap, key=lambda item: (-item[0], -item[1]))
    returned_ids = [doc_id for _score, _negative_doc_id, doc_id in ranked]
    missing_exact_ids = sorted(set(exact_hybrid_ids) - set(returned_ids))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return returned_ids, {
        'candidate_count': scored_rows,
        'scored_rows': scored_rows,
        'rerank_rows': scored_rows,
        'opened_shards': opened_shards,
        'skipped_shards': max(
            len(directory.shards) - opened_shards,
            skipped_by_certification,
        ),
        'active_shards': active_shards,
        'active_opened_shards': active_opened_shards,
        'inactive_opened_shards': inactive_opened_shards,
        'frontier_upper_bound': frontier_upper_bound,
        'topk_threshold': topk_threshold,
        'bm25_upper_source_bytes': source_bytes,
        'vector_bound_work': upper_bound_rows,
        'upper_bound_rows': upper_bound_rows,
        'elapsed_ms': elapsed_ms,
        'exact_covered': not missing_exact_ids,
        'missing_exact_count': len(missing_exact_ids),
        'stop_reason': stop_reason,
    }


def rank_field_term_stored_bound_frontier(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    """Stored-bound frontier over disjoint field/term-family shards.

    Unlike rank_field_term_fused_frontier(), this path does not use per-row
    exact fused scores to compute shard upper bounds. Upper metadata is
    generation-owned: per-shard BM25 term upper maps plus a centroid/radius
    vector bound. Rows are exact-scored only after a shard is opened.
    """
    started = time.perf_counter()
    bm25_range, vector_range = raw_ranges_from_hits(hits_by_doc_id)
    active_labels = query_field_term_frontier_labels(query, directory)
    frontier: list[tuple[float, int, int, FieldTermShard, float, float]] = []
    active_shards = 0
    metadata_bytes = 0
    bound_shards = 0
    for shard in directory.shards:
        if not shard.doc_ids:
            continue
        bm25_upper, vector_upper, fused_upper = shard_stored_fused_upper(
            shard,
            query,
            bm25_range,
            vector_range,
        )
        is_active = shard.label in active_labels
        if is_active:
            active_shards += 1
        metadata_bytes += shard.metadata_bytes
        bound_shards += 1
        frontier.append((
            -fused_upper,
            0 if is_active else 1,
            shard.shard_id,
            shard,
            bm25_upper,
            vector_upper,
        ))
    heapq.heapify(frontier)

    top_heap: list[tuple[float, int, int]] = []
    opened_shards = 0
    active_opened_shards = 0
    inactive_opened_shards = 0
    scored_rows = 0
    skipped_by_certification = 0
    frontier_upper_bound = None
    topk_threshold = None
    stop_reason = 'frontier_exhausted'
    bm25_upper_sum = 0.0
    vector_upper_sum = 0.0

    while frontier:
        (
            negative_upper,
            active_rank,
            _shard_id,
            shard,
            bm25_upper,
            vector_upper,
        ) = frontier[0]
        shard_upper = -negative_upper
        if len(top_heap) >= args.top_k:
            topk_threshold = top_heap[0][0]
            if shard_upper < topk_threshold:
                frontier_upper_bound = shard_upper
                skipped_by_certification = len(frontier)
                stop_reason = 'certified_topk'
                break

        heapq.heappop(frontier)
        opened_shards += 1
        bm25_upper_sum += bm25_upper
        vector_upper_sum += vector_upper
        if active_rank == 0:
            active_opened_shards += 1
        else:
            inactive_opened_shards += 1

        for doc_id in shard.doc_ids:
            hit = hits_by_doc_id.get(doc_id)
            if hit is None:
                continue
            scored_rows += 1
            item = (hit.score, -hit.doc_id, hit.doc_id)
            if len(top_heap) < args.top_k:
                heapq.heappush(top_heap, item)
            elif item > top_heap[0]:
                heapq.heapreplace(top_heap, item)

    ranked = sorted(top_heap, key=lambda item: (-item[0], -item[1]))
    returned_ids = [doc_id for _score, _negative_doc_id, doc_id in ranked]
    missing_exact_ids = sorted(set(exact_hybrid_ids) - set(returned_ids))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return returned_ids, {
        'candidate_count': scored_rows,
        'scored_rows': scored_rows,
        'rerank_rows': scored_rows,
        'opened_shards': opened_shards,
        'skipped_shards': max(
            len(directory.shards) - opened_shards,
            skipped_by_certification,
        ),
        'active_shards': active_shards,
        'active_opened_shards': active_opened_shards,
        'inactive_opened_shards': inactive_opened_shards,
        'frontier_upper_bound': frontier_upper_bound,
        'topk_threshold': topk_threshold,
        'bm25_upper_source_bytes': metadata_bytes,
        'vector_bound_work': bound_shards,
        'upper_bound_rows': 0,
        'elapsed_ms': elapsed_ms,
        'bm25_upper_sum': bm25_upper_sum,
        'vector_upper_sum': vector_upper_sum,
        'exact_covered': not missing_exact_ids,
        'missing_exact_count': len(missing_exact_ids),
        'stop_reason': stop_reason,
    }


def rank_field_term_stored_cell_frontier(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    """Stored-bound frontier over query-independent vector cells.

    This is the tighter follow-up to shard-level stored bounds. The frontier
    is driven by generation-owned cell metadata only; exact row scores are
    read after a cell is opened and used only for final top-k rerank.
    """
    started = time.perf_counter()
    bm25_range, vector_range = raw_ranges_from_hits(hits_by_doc_id)
    active_labels = query_field_term_frontier_labels(query, directory)
    frontier: list[tuple[float, int, int, FieldTermCell, float, float]] = []
    active_cells = 0
    metadata_bytes = 0
    bound_cells = 0
    for cell in directory.cells:
        if not cell.doc_ids:
            continue
        bm25_upper, vector_upper, fused_upper = cell_stored_fused_upper(
            cell,
            query,
            bm25_range,
            vector_range,
        )
        is_active = cell.parent_label in active_labels
        if is_active:
            active_cells += 1
        metadata_bytes += cell.metadata_bytes
        bound_cells += 1
        frontier.append((
            -fused_upper,
            0 if is_active else 1,
            cell.cell_id,
            cell,
            bm25_upper,
            vector_upper,
        ))
    heapq.heapify(frontier)

    top_heap: list[tuple[float, int, int]] = []
    opened_cells = 0
    active_opened_cells = 0
    inactive_opened_cells = 0
    opened_shard_ids: set[int] = set()
    scored_rows = 0
    skipped_by_certification = 0
    frontier_upper_bound = None
    topk_threshold = None
    stop_reason = 'frontier_exhausted'
    bm25_upper_sum = 0.0
    vector_upper_sum = 0.0

    while frontier:
        (
            negative_upper,
            active_rank,
            _cell_id,
            cell,
            bm25_upper,
            vector_upper,
        ) = frontier[0]
        cell_upper = -negative_upper
        if len(top_heap) >= args.top_k:
            topk_threshold = top_heap[0][0]
            if cell_upper < topk_threshold:
                frontier_upper_bound = cell_upper
                skipped_by_certification = len(frontier)
                stop_reason = 'certified_topk'
                break

        heapq.heappop(frontier)
        opened_cells += 1
        opened_shard_ids.add(cell.parent_shard_id)
        bm25_upper_sum += bm25_upper
        vector_upper_sum += vector_upper
        if active_rank == 0:
            active_opened_cells += 1
        else:
            inactive_opened_cells += 1

        for doc_id in cell.doc_ids:
            hit = hits_by_doc_id.get(doc_id)
            if hit is None:
                continue
            scored_rows += 1
            item = (hit.score, -hit.doc_id, hit.doc_id)
            if len(top_heap) < args.top_k:
                heapq.heappush(top_heap, item)
            elif item > top_heap[0]:
                heapq.heapreplace(top_heap, item)

    ranked = sorted(top_heap, key=lambda item: (-item[0], -item[1]))
    returned_ids = [doc_id for _score, _negative_doc_id, doc_id in ranked]
    missing_exact_ids = sorted(set(exact_hybrid_ids) - set(returned_ids))
    remaining_parent_shards = {
        cell.parent_shard_id
        for _negative_upper, _active_rank, _cell_id, cell, _bm25, _vector
        in frontier
    }
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return returned_ids, {
        'candidate_count': scored_rows,
        'scored_rows': scored_rows,
        'rerank_rows': scored_rows,
        'opened_shards': len(opened_shard_ids),
        'skipped_shards': len(remaining_parent_shards),
        'opened_cells': opened_cells,
        'skipped_cells': max(
            len(directory.cells) - opened_cells,
            skipped_by_certification,
        ),
        'active_cells': active_cells,
        'active_opened_cells': active_opened_cells,
        'inactive_opened_cells': inactive_opened_cells,
        'frontier_upper_bound': frontier_upper_bound,
        'topk_threshold': topk_threshold,
        'bm25_upper_source_bytes': metadata_bytes,
        'vector_bound_work': bound_cells,
        'upper_bound_rows': 0,
        'elapsed_ms': elapsed_ms,
        'bm25_upper_sum': bm25_upper_sum,
        'vector_upper_sum': vector_upper_sum,
        'exact_covered': not missing_exact_ids,
        'missing_exact_count': len(missing_exact_ids),
        'stop_reason': stop_reason,
    }


CellUpperFunc = Callable[
    [FieldTermCell],
    tuple[float, float, float, int],
]


def rank_cell_frontier_with_diagnostic_widen(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    args: argparse.Namespace,
    active_cell: Callable[[FieldTermCell], bool],
    upper_func: CellUpperFunc,
    *,
    variant_name: str,
) -> tuple[list[int], dict[str, Any]]:
    """Run a stored-cell frontier that may widen for diagnostic exactness.

    The first frontier contains only cells selected by active_cell(). If the
    diagnostic exact top-k is not covered, remaining cells are added as debt.
    This is intentionally not a production stop rule; it measures whether a
    narrower generation-owned root set can cover exact fused top-k before the
    implementation commits to a C path.
    """
    started = time.perf_counter()
    frontier: list[tuple[float, int, int, FieldTermCell, float, float, int]] = []
    inactive_entries: list[
        tuple[float, int, int, FieldTermCell, float, float, int]
    ] = []
    active_cells = 0
    metadata_bytes = 0
    lexical_bound_bytes = 0
    bound_cells = 0
    for cell in directory.cells:
        if not cell.doc_ids:
            continue
        bm25_upper, vector_upper, fused_upper, extra_lexical_bytes = (
            upper_func(cell)
        )
        is_active = active_cell(cell)
        if is_active:
            active_cells += 1
        metadata_bytes += cell.metadata_bytes
        lexical_bound_bytes += extra_lexical_bytes
        bound_cells += 1
        entry = (
            -fused_upper,
            0 if is_active else 1,
            cell.cell_id,
            cell,
            bm25_upper,
            vector_upper,
            extra_lexical_bytes,
        )
        if is_active:
            frontier.append(entry)
        else:
            inactive_entries.append(entry)

    heapq.heapify(frontier)
    inactive_entries.sort()
    exact_set = set(exact_hybrid_ids)
    top_heap: list[tuple[float, int, int]] = []
    opened_cells = 0
    active_opened_cells = 0
    inactive_opened_cells = 0
    opened_shard_ids: set[int] = set()
    scored_rows = 0
    skipped_by_certification = 0
    frontier_upper_bound = None
    topk_threshold = None
    stop_reason = 'frontier_exhausted'
    widen_steps = 0
    miss_before_widen = 0
    widened = False
    bm25_upper_sum = 0.0
    vector_upper_sum = 0.0

    def current_returned_ids() -> list[int]:
        ranked_heap = sorted(top_heap, key=lambda item: (-item[0], -item[1]))
        return [doc_id for _score, _negative_doc_id, doc_id in ranked_heap]

    while True:
        if not frontier and not widened and inactive_entries:
            frontier.extend(inactive_entries)
            heapq.heapify(frontier)
            inactive_entries = []
            widened = True
            widen_steps += 1
            stop_reason = 'widened_after_active_exhausted'

        if not frontier:
            break

        (
            negative_upper,
            active_rank,
            _cell_id,
            cell,
            bm25_upper,
            vector_upper,
            _lexical_bytes,
        ) = frontier[0]
        cell_upper = -negative_upper
        if len(top_heap) >= args.top_k:
            topk_threshold = top_heap[0][0]
            if cell_upper < topk_threshold:
                returned_ids = current_returned_ids()
                missing = exact_set - set(returned_ids)
                if missing and not widened and inactive_entries:
                    miss_before_widen = len(missing)
                    frontier.extend(inactive_entries)
                    heapq.heapify(frontier)
                    inactive_entries = []
                    widened = True
                    widen_steps += 1
                    stop_reason = 'widened_after_diagnostic_miss'
                    continue
                if not missing:
                    frontier_upper_bound = cell_upper
                    skipped_by_certification = len(frontier)
                    stop_reason = 'certified_topk'
                    break

        heapq.heappop(frontier)
        opened_cells += 1
        opened_shard_ids.add(cell.parent_shard_id)
        bm25_upper_sum += bm25_upper
        vector_upper_sum += vector_upper
        if active_rank == 0:
            active_opened_cells += 1
        else:
            inactive_opened_cells += 1

        for doc_id in cell.doc_ids:
            hit = hits_by_doc_id.get(doc_id)
            if hit is None:
                continue
            scored_rows += 1
            item = (hit.score, -hit.doc_id, hit.doc_id)
            if len(top_heap) < args.top_k:
                heapq.heappush(top_heap, item)
            elif item > top_heap[0]:
                heapq.heapreplace(top_heap, item)

    ranked = sorted(top_heap, key=lambda item: (-item[0], -item[1]))
    returned_ids = [doc_id for _score, _negative_doc_id, doc_id in ranked]
    missing_exact_ids = sorted(exact_set - set(returned_ids))
    remaining_parent_shards = {
        cell.parent_shard_id
        for _negative_upper, _active_rank, _cell_id, cell, _bm25, _vector, _b
        in frontier
    }
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return returned_ids, {
        'candidate_count': scored_rows,
        'scored_rows': scored_rows,
        'rerank_rows': scored_rows,
        'exact_rerank_rows': scored_rows,
        'opened_shards': len(opened_shard_ids),
        'skipped_shards': len(remaining_parent_shards),
        'opened_cells': opened_cells,
        'skipped_cells': max(
            len(directory.cells) - opened_cells,
            skipped_by_certification,
        ),
        'active_cells': active_cells,
        'active_opened_cells': active_opened_cells,
        'inactive_opened_cells': inactive_opened_cells,
        'frontier_upper_bound': frontier_upper_bound,
        'topk_threshold': topk_threshold,
        'bm25_upper_source_bytes': metadata_bytes,
        'lexical_bound_bytes': lexical_bound_bytes,
        'vector_bound_work': bound_cells,
        'upper_bound_rows': 0,
        'elapsed_ms': elapsed_ms,
        'bm25_upper_sum': bm25_upper_sum,
        'vector_upper_sum': vector_upper_sum,
        'exact_covered': not missing_exact_ids,
        'missing_exact_count': len(missing_exact_ids),
        'miss_before_widen': miss_before_widen,
        'widen_steps': widen_steps,
        'stop_reason': stop_reason,
        'diagnostic_variant': variant_name,
    }


def rank_field_term_query_active_frontier(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    bm25_range, vector_range = raw_ranges_from_hits(hits_by_doc_id)
    active_labels = query_field_term_frontier_labels(query, directory)

    def active_cell(cell: FieldTermCell) -> bool:
        return cell.parent_label in active_labels

    def upper_func(cell: FieldTermCell) -> tuple[float, float, float, int]:
        bm25_upper, vector_upper, fused_upper = cell_stored_fused_upper(
            cell,
            query,
            bm25_range,
            vector_range,
        )
        return bm25_upper, vector_upper, fused_upper, 0

    return rank_cell_frontier_with_diagnostic_widen(
        directory,
        query,
        hits_by_doc_id,
        exact_hybrid_ids,
        args,
        active_cell,
        upper_func,
        variant_name='bm25v_field_term_query_active_frontier',
    )


def rank_field_term_sparse_lexical_frontier(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    bm25_range, vector_range = raw_ranges_from_hits(hits_by_doc_id)
    active_labels = query_field_term_frontier_labels(query, directory)
    top_n = int(getattr(
        args,
        'field_term_sparse_lexical_top_n',
        DEFAULT_FIELD_TERM_SPARSE_LEXICAL_TOP_N,
    ))

    def active_cell(cell: FieldTermCell) -> bool:
        return cell.parent_label in active_labels

    def upper_func(cell: FieldTermCell) -> tuple[float, float, float, int]:
        return cell_sparse_stored_fused_upper(
            cell,
            query,
            bm25_range,
            vector_range,
            top_n,
        )

    return rank_cell_frontier_with_diagnostic_widen(
        directory,
        query,
        hits_by_doc_id,
        exact_hybrid_ids,
        args,
        active_cell,
        upper_func,
        variant_name='bm25v_field_term_sparse_lexical_upper_frontier',
    )


def rank_field_term_density_allocator_frontier(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    density_doc_ids: set[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    bm25_range, vector_range = raw_ranges_from_hits(hits_by_doc_id)
    active_labels = query_field_term_frontier_labels(query, directory)

    def active_cell(cell: FieldTermCell) -> bool:
        if cell.parent_label in active_labels:
            return True
        return any(doc_id in density_doc_ids for doc_id in cell.doc_ids)

    def upper_func(cell: FieldTermCell) -> tuple[float, float, float, int]:
        bm25_upper, vector_upper, fused_upper = cell_stored_fused_upper(
            cell,
            query,
            bm25_range,
            vector_range,
        )
        return bm25_upper, vector_upper, fused_upper, 0

    return rank_cell_frontier_with_diagnostic_widen(
        directory,
        query,
        hits_by_doc_id,
        exact_hybrid_ids,
        args,
        active_cell,
        upper_func,
        variant_name='bm25v_field_term_density_allocator',
    )


def rank_field_term_multiball_frontier(
    directory: FieldTermShardDirectory,
    query: oracle.QuerySpec,
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_hybrid_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    started = time.perf_counter()
    bm25_range, vector_range = raw_ranges_from_hits(hits_by_doc_id)
    active_labels = query_field_term_frontier_labels(query, directory)
    frontier: list[
        tuple[float, int, int, FieldTermMicroball, float, float]
    ] = []
    active_microballs = 0
    metadata_bytes = 0
    bound_microballs = 0
    for microball in directory.microballs:
        if not microball.doc_ids:
            continue
        bm25_upper, vector_upper, fused_upper = (
            microball_stored_fused_upper(
                microball,
                query,
                bm25_range,
                vector_range,
            )
        )
        parent_cell = directory.cells[microball.parent_cell_id]
        is_active = parent_cell.parent_label in active_labels
        if is_active:
            active_microballs += 1
        metadata_bytes += microball.metadata_bytes
        bound_microballs += 1
        frontier.append((
            -fused_upper,
            0 if is_active else 1,
            microball.microball_id,
            microball,
            bm25_upper,
            vector_upper,
        ))
    heapq.heapify(frontier)

    top_heap: list[tuple[float, int, int]] = []
    opened_microballs = 0
    active_opened_microballs = 0
    inactive_opened_microballs = 0
    opened_cells: set[int] = set()
    opened_shards: set[int] = set()
    scored_rows = 0
    skipped_by_certification = 0
    frontier_upper_bound = None
    topk_threshold = None
    stop_reason = 'frontier_exhausted'
    bm25_upper_sum = 0.0
    vector_upper_sum = 0.0

    while frontier:
        (
            negative_upper,
            active_rank,
            _microball_id,
            microball,
            bm25_upper,
            vector_upper,
        ) = frontier[0]
        microball_upper = -negative_upper
        if len(top_heap) >= args.top_k:
            topk_threshold = top_heap[0][0]
            if microball_upper < topk_threshold:
                frontier_upper_bound = microball_upper
                skipped_by_certification = len(frontier)
                stop_reason = 'certified_topk'
                break

        heapq.heappop(frontier)
        opened_microballs += 1
        opened_cells.add(microball.parent_cell_id)
        opened_shards.add(microball.parent_shard_id)
        bm25_upper_sum += bm25_upper
        vector_upper_sum += vector_upper
        if active_rank == 0:
            active_opened_microballs += 1
        else:
            inactive_opened_microballs += 1

        for doc_id in microball.doc_ids:
            hit = hits_by_doc_id.get(doc_id)
            if hit is None:
                continue
            scored_rows += 1
            item = (hit.score, -hit.doc_id, hit.doc_id)
            if len(top_heap) < args.top_k:
                heapq.heappush(top_heap, item)
            elif item > top_heap[0]:
                heapq.heapreplace(top_heap, item)

    ranked = sorted(top_heap, key=lambda item: (-item[0], -item[1]))
    returned_ids = [doc_id for _score, _negative_doc_id, doc_id in ranked]
    exact_set = set(exact_hybrid_ids)
    missing_exact_ids = sorted(exact_set - set(returned_ids))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return returned_ids, {
        'candidate_count': scored_rows,
        'scored_rows': scored_rows,
        'rerank_rows': scored_rows,
        'exact_rerank_rows': scored_rows,
        'opened_shards': len(opened_shards),
        'skipped_shards': len({
            microball.parent_shard_id
            for _upper, _rank, _id, microball, _bm25, _vector in frontier
        }),
        'opened_cells': len(opened_cells),
        'skipped_cells': len({
            microball.parent_cell_id
            for _upper, _rank, _id, microball, _bm25, _vector in frontier
        }),
        'opened_microballs': opened_microballs,
        'skipped_microballs': max(
            len(directory.microballs) - opened_microballs,
            skipped_by_certification,
        ),
        'active_microballs': active_microballs,
        'active_opened_microballs': active_opened_microballs,
        'inactive_opened_microballs': inactive_opened_microballs,
        'frontier_upper_bound': frontier_upper_bound,
        'topk_threshold': topk_threshold,
        'bm25_upper_source_bytes': metadata_bytes,
        'lexical_bound_bytes': metadata_bytes,
        'vector_bound_work': bound_microballs,
        'upper_bound_rows': 0,
        'elapsed_ms': elapsed_ms,
        'bm25_upper_sum': bm25_upper_sum,
        'vector_upper_sum': vector_upper_sum,
        'exact_covered': not missing_exact_ids,
        'missing_exact_count': len(missing_exact_ids),
        'stop_reason': stop_reason,
    }


def density_profile_doc_ids(
    context: deep.DatasetContext,
    training_queries: list[oracle.QuerySpec],
    args: argparse.Namespace,
) -> set[int]:
    density: dict[int, float] = {}
    for query in training_queries:
        exact_ids, hits_by_doc_id, _elapsed_ms = deep.exact_rank_map(
            context,
            query,
            args.top_k,
        )
        for rank, doc_id in enumerate(exact_ids, start=1):
            hit = hits_by_doc_id.get(doc_id)
            if hit is None:
                continue
            density[doc_id] = density.get(doc_id, 0.0) + (
                hit.score + 1.0 / float(rank)
            )
    if not density:
        return set()
    target = max(args.top_k, int(len(context.docs) * 0.10))
    return {
        doc_id
        for doc_id, _score in sorted(
            density.items(),
            key=lambda item: (-item[1], item[0]),
        )[:target]
    }


def summarize_runtime(items: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({
        key
        for item in items
        for key, value in item.items()
        if isinstance(value, (int, float, bool))
    })
    summary: dict[str, Any] = {}
    for key in keys:
        summary[key] = average([
            float(item[key])
            for item in items
            if isinstance(item.get(key), (int, float, bool))
        ])
    stop_reasons: dict[str, int] = {}
    for item in items:
        reason = item.get('stop_reason')
        if isinstance(reason, str):
            stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
    if stop_reasons:
        summary['stop_reasons'] = stop_reasons
    return summary


def evaluate_context(
    args: argparse.Namespace,
    context: deep.DatasetContext,
    tail_ratios: list[float],
    work_dir: Path,
) -> dict[str, Any]:
    field_term_directory = build_field_term_shard_directory(
        context,
        args.field_term_shards,
        args.field_term_cell_target_size,
        args.field_term_cell_max_per_shard,
        args.field_term_cell_refinement_iterations,
        args.field_term_microballs_per_cell,
    )
    train_count = int(
        len(context.queries) * max(
            0.0,
            min(args.field_term_density_train_fraction, 0.95),
        )
    )
    if len(context.queries) > 1:
        train_count = max(1, min(train_count, len(context.queries) - 1))
    training_queries = context.queries[:train_count]
    heldout_query_names = {
        query.name
        for query in context.queries[train_count:]
    }
    density_doc_ids = density_profile_doc_ids(
        context,
        training_queries,
        args,
    )
    entry_index = rabitq8_entry.Rabitq8EntryIndex.from_vectors(
        [doc.doc_id for doc in context.docs],
        context.vectors,
    )
    tail_segments: dict[float, Any] = {}
    tail_graph_stats: dict[str, Any] = {}
    for tail_ratio in tail_ratios:
        graph, repair = phase3.build_mutable_tail_graph(context, tail_ratio)
        segment, segment_bytes, write_ms = phase3.write_tail_segment(
            context,
            graph,
            work_dir / f'{context.name}-{tail_ratio:.2f}.pg-readiness-tail',
        )
        tail_segments[tail_ratio] = segment
        tail_graph_stats[f'{tail_ratio:.2f}'] = {
            **repair,
            'segment_bytes': segment_bytes,
            'segment_bytes_per_doc': segment_bytes / float(len(context.docs)),
            'segment_write_ms': write_ms,
        }

    rows: dict[str, list[dict[str, Any]]] = {}
    runtime_rows: dict[str, list[dict[str, Any]]] = {}
    for query in context.queries:
        exact_hybrid_ids, hits_by_doc_id, _exact_ms = deep.exact_rank_map(
            context,
            query,
            args.top_k,
        )
        lexical_query = replace(query, vector_weight=0.0, k=args.top_k)
        lexical_ids, _lexical_hits, _lexical_ms = deep.exact_rank_map(
            context,
            lexical_query,
            args.top_k,
        )
        add_variant_metrics(
            rows,
            'main_bm25s_lexical',
            context,
            query,
            lexical_ids,
            exact_hybrid_ids,
        )
        add_variant_metrics(
            rows,
            'bm25v_exact_fused',
            context,
            query,
            exact_hybrid_ids,
            exact_hybrid_ids,
        )
        source_union_ids, source_union_runtime = rank_source_union_exact(
            hits_by_doc_id,
            exact_hybrid_ids,
            args,
        )
        runtime_rows.setdefault('bm25v_source_union_exact', []).append(
            source_union_runtime,
        )
        add_variant_metrics(
            rows,
            'bm25v_source_union_exact',
            context,
            query,
            source_union_ids,
            exact_hybrid_ids,
        )
        field_term_ids, field_term_runtime = rank_field_term_fused_frontier(
            field_term_directory,
            query,
            hits_by_doc_id,
            exact_hybrid_ids,
            args,
        )
        runtime_rows.setdefault('bm25v_field_term_frontier', []).append(
            field_term_runtime,
        )
        add_variant_metrics(
            rows,
            'bm25v_field_term_frontier',
            context,
            query,
            field_term_ids,
            exact_hybrid_ids,
        )
        stored_bound_ids, stored_bound_runtime = (
            rank_field_term_stored_bound_frontier(
                field_term_directory,
                query,
                hits_by_doc_id,
                exact_hybrid_ids,
                args,
            )
        )
        runtime_rows.setdefault(
            'bm25v_field_term_stored_bound_frontier',
            [],
        ).append(stored_bound_runtime)
        add_variant_metrics(
            rows,
            'bm25v_field_term_stored_bound_frontier',
            context,
            query,
            stored_bound_ids,
            exact_hybrid_ids,
        )
        stored_cell_ids, stored_cell_runtime = (
            rank_field_term_stored_cell_frontier(
                field_term_directory,
                query,
                hits_by_doc_id,
                exact_hybrid_ids,
                args,
            )
        )
        runtime_rows.setdefault(
            'bm25v_field_term_stored_cell_frontier',
            [],
        ).append(stored_cell_runtime)
        add_variant_metrics(
            rows,
            'bm25v_field_term_stored_cell_frontier',
            context,
            query,
            stored_cell_ids,
            exact_hybrid_ids,
        )
        query_active_ids, query_active_runtime = (
            rank_field_term_query_active_frontier(
                field_term_directory,
                query,
                hits_by_doc_id,
                exact_hybrid_ids,
                args,
            )
        )
        runtime_rows.setdefault(
            'bm25v_field_term_query_active_frontier',
            [],
        ).append(query_active_runtime)
        add_variant_metrics(
            rows,
            'bm25v_field_term_query_active_frontier',
            context,
            query,
            query_active_ids,
            exact_hybrid_ids,
        )
        multiball_ids, multiball_runtime = (
            rank_field_term_multiball_frontier(
                field_term_directory,
                query,
                hits_by_doc_id,
                exact_hybrid_ids,
                args,
            )
        )
        runtime_rows.setdefault(
            'bm25v_field_term_multiball_frontier',
            [],
        ).append(multiball_runtime)
        add_variant_metrics(
            rows,
            'bm25v_field_term_multiball_frontier',
            context,
            query,
            multiball_ids,
            exact_hybrid_ids,
        )
        sparse_ids, sparse_runtime = (
            rank_field_term_sparse_lexical_frontier(
                field_term_directory,
                query,
                hits_by_doc_id,
                exact_hybrid_ids,
                args,
            )
        )
        runtime_rows.setdefault(
            'bm25v_field_term_sparse_lexical_upper_frontier',
            [],
        ).append(sparse_runtime)
        add_variant_metrics(
            rows,
            'bm25v_field_term_sparse_lexical_upper_frontier',
            context,
            query,
            sparse_ids,
            exact_hybrid_ids,
        )
        if query.name in heldout_query_names:
            density_ids, density_runtime = (
                rank_field_term_density_allocator_frontier(
                    field_term_directory,
                    query,
                    hits_by_doc_id,
                    exact_hybrid_ids,
                    density_doc_ids,
                    args,
                )
            )
            density_runtime['density_training_queries'] = len(
                training_queries,
            )
            density_runtime['density_heldout_queries'] = len(
                heldout_query_names,
            )
            density_runtime['density_doc_count'] = len(density_doc_ids)
            runtime_rows.setdefault(
                'bm25v_field_term_density_allocator',
                [],
            ).append(density_runtime)
            add_variant_metrics(
                rows,
                'bm25v_field_term_density_allocator',
                context,
                query,
                density_ids,
                exact_hybrid_ids,
            )
        for tail_ratio, segment in tail_segments.items():
            variant = f'bm25v_integrated_tail_{tail_ratio:.2f}'
            ranked, runtime = rank_tail_variant(
                context,
                segment,
                entry_index,
                query,
                hits_by_doc_id,
                args,
            )
            runtime_rows.setdefault(variant, []).append(runtime)
            add_variant_metrics(
                rows,
                variant,
                context,
                query,
                ranked,
                exact_hybrid_ids,
            )

    variants = {variant: summarize_variant(items) for variant, items in rows.items()}
    for variant, items in runtime_rows.items():
        variants.setdefault(variant, {})
        variants[variant]['runtime'] = summarize_runtime(items)
    variants.setdefault('bm25v_field_term_frontier', {})
    variants['bm25v_field_term_frontier']['shard_directory'] = (
        field_term_directory.metadata
    )
    variants.setdefault('bm25v_field_term_stored_bound_frontier', {})
    variants['bm25v_field_term_stored_bound_frontier']['shard_directory'] = (
        field_term_directory.metadata
    )
    variants.setdefault('bm25v_field_term_stored_cell_frontier', {})
    variants['bm25v_field_term_stored_cell_frontier']['shard_directory'] = (
        field_term_directory.metadata
    )
    for variant in (
        'bm25v_field_term_query_active_frontier',
        'bm25v_field_term_multiball_frontier',
        'bm25v_field_term_sparse_lexical_upper_frontier',
        'bm25v_field_term_density_allocator',
    ):
        variants.setdefault(variant, {})
        variants[variant]['shard_directory'] = field_term_directory.metadata
    variants['bm25v_field_term_density_allocator']['density_profile'] = {
        'training_queries': len(training_queries),
        'heldout_queries': len(heldout_query_names),
        'density_doc_count': len(density_doc_ids),
    }
    return variants


def cross_dataset_summary(results: dict[str, Any]) -> dict[str, Any]:
    variants = sorted({
        variant
        for result in results.values()
        for variant in result['variants']
    })
    summary: dict[str, Any] = {}
    for variant in variants:
        result_rows = [
            result['variants'][variant]
            for result in results.values()
            if variant in result['variants']
        ]
        variant_summary: dict[str, Any] = {
            'datasets': len(result_rows),
            'present_qrels': {},
            'full_qrels': {},
        }
        for scope in ('present_qrels', 'full_qrels'):
            for metric in METRICS:
                values = [
                    float(row[scope][metric])
                    for row in result_rows
                    if scope in row and metric in row[scope]
                ]
                variant_summary[scope][metric] = average(values)
        overlap_values = [
            float(row['overlap_vs_exact_hybrid'])
            for row in result_rows
            if 'overlap_vs_exact_hybrid' in row
        ]
        variant_summary['overlap_vs_exact_hybrid'] = average(overlap_values)
        runtime_rows = [
            row['runtime']
            for row in result_rows
            if isinstance(row.get('runtime'), dict)
        ]
        if runtime_rows:
            variant_summary['runtime'] = summarize_runtime(runtime_rows)
        summary[variant] = variant_summary
    return summary


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    dataset: str,
    tail_ratios: list[float],
    work_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(
        json.dumps({
            'event': 'dataset_start',
            'dataset': dataset,
            'query_limit': args.query_limit,
            'docs_limit': args.docs_limit,
        }),
        flush=True,
    )
    info = dataset_row(conn, args.schema, dataset)
    queries, query_source_ids = selected_queries(
        conn,
        args.schema,
        info['dataset_id'],
        args.query_limit,
        args.top_k,
    )
    qrels = qrels_for_queries(
        conn,
        args.schema,
        info['dataset_id'],
        list(query_source_ids.values()),
    )
    use_full_corpus = info['documents'] <= args.full_corpus_max_docs
    docs, doc_source_ids = selected_documents(
        conn,
        args.schema,
        info['dataset_id'],
        positive_doc_ids(qrels),
        args.docs_limit,
        use_full_corpus,
    )
    load_ms = (time.perf_counter() - started) * 1000.0
    context = build_context(
        dataset,
        args.model,
        docs,
        queries,
        doc_source_ids,
        query_source_ids,
        qrels,
    )
    variants = evaluate_context(args, context, tail_ratios, work_dir)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(
        json.dumps({
            'event': 'dataset_done',
            'dataset': dataset,
            'corpus_mode': 'full_corpus' if use_full_corpus else 'qrels_window',
            'documents': len(context.docs),
            'queries': len(context.queries),
            'elapsed_ms': elapsed_ms,
        }),
        flush=True,
    )
    return {
        'dataset': dataset,
        'profile': profile_name(dataset),
        'model': args.model,
        'stored_documents': info['documents'],
        'stored_queries': info['queries'],
        'stored_qrels': info['qrels'],
        'documents': len(context.docs),
        'queries': len(context.queries),
        'corpus_mode': 'full_corpus' if use_full_corpus else 'qrels_window',
        'load_ms': load_ms,
        'elapsed_ms': elapsed_ms,
        'variants': variants,
    }


def main() -> None:
    args = parse_args()
    datasets = split_csv(args.datasets)
    tail_ratios = split_ratios(args.tail_ratios)
    with psycopg.connect(args.dsn) as conn:
        with tempfile.TemporaryDirectory(prefix='bm25v-pg-readiness-') as tmpdir:
            work_dir = Path(tmpdir)
            results = {
                dataset: evaluate_dataset(
                    conn,
                    args,
                    dataset,
                    tail_ratios,
                    work_dir,
                )
                for dataset in datasets
            }
    output = {
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'dsn': args.dsn,
        'schema': args.schema,
        'datasets': datasets,
        'model': args.model,
        'docs_limit': args.docs_limit,
        'query_limit': args.query_limit,
        'top_k': args.top_k,
        'visit_budget': args.visit_budget,
        'entry_limit': args.entry_limit,
        'source_probe_limit': args.source_probe_limit,
        'source_union_initial_multiplier': (
            args.source_union_initial_multiplier
        ),
        'source_union_max_multiplier': args.source_union_max_multiplier,
        'source_union_growth': args.source_union_growth,
        'field_term_shards': args.field_term_shards,
        'field_term_cell_target_size': args.field_term_cell_target_size,
        'field_term_cell_max_per_shard': args.field_term_cell_max_per_shard,
        'field_term_cell_refinement_iterations': (
            args.field_term_cell_refinement_iterations
        ),
        'field_term_microballs_per_cell': (
            args.field_term_microballs_per_cell
        ),
        'field_term_sparse_lexical_top_n': (
            args.field_term_sparse_lexical_top_n
        ),
        'field_term_density_train_fraction': (
            args.field_term_density_train_fraction
        ),
        'tail_ratios': tail_ratios,
        'full_corpus_max_docs': args.full_corpus_max_docs,
        'metrics': list(METRICS),
        'summary': cross_dataset_summary(results),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
