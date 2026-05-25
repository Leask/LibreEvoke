#!/usr/bin/env python3
"""Build and benchmark product-profile BM25v indexes on BEIR windows."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

import benchmark_bm25v_oracle as oracle
from prepare_bm25v_standard_datasets import BEIR_STANDARD_DATASETS


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER = REPO_ROOT / 'scripts' / 'bm25v_build_index_from_table.py'
DEFAULT_DSN = 'dbname=bm25v_snowflake_full user=leask'
DEFAULT_SOURCE_SCHEMA = 'bm25v'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-beir15-product-index-q100-current.json'
)
DEFAULT_DATASETS = ','.join(BEIR_STANDARD_DATASETS)
DEFAULT_TARGET_SCHEMA = 'bm25v_product_eval'
DEFAULT_DOCS_LIMIT = 5000
DEFAULT_QUERY_LIMIT = 100
DEFAULT_TOP_K = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build/query BM25v product indexes on BEIR document windows.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--source-schema', default=DEFAULT_SOURCE_SCHEMA)
    parser.add_argument('--target-schema', default=DEFAULT_TARGET_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--docs-limit', type=int, default=DEFAULT_DOCS_LIMIT)
    parser.add_argument('--query-limit', type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        '--query-surface',
        choices=('wrapper', 'source-union'),
        default='source-union',
    )
    parser.add_argument('--initial-multiplier', type=float, default=1.0)
    parser.add_argument('--max-multiplier', type=float, default=64.0)
    parser.add_argument('--growth', type=float, default=2.0)
    parser.add_argument('--scheduler', default='source_aware_verify')
    parser.add_argument('--title-weight', type=float, default=1.5)
    parser.add_argument('--body-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--vector-weight', type=float, default=1.0)
    parser.add_argument(
        '--bm25-pivot',
        type=float,
        default=oracle.DEFAULT_BM25_FIXED_PIVOT,
    )
    parser.add_argument('--pq-subvectors', type=int, default=16)
    parser.add_argument('--pq-centroids', type=int, default=64)
    parser.add_argument('--pq-iterations', type=int, default=2)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--query-only', action='store_true')
    parser.add_argument(
        '--python-oracle',
        action='store_true',
        help=(
            'Also compute fixed-L2 Python exact/source-union oracle results '
            'on the same product window tables.'
        ),
    )
    parser.add_argument('--continue-on-failure', action='store_true')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def safe_name(value: str) -> str:
    chars = [
        char.lower() if char.isalnum() else '_'
        for char in value
    ]
    name = ''.join(chars).strip('_')
    while '__' in name:
        name = name.replace('__', '_')
    if not name:
        raise ValueError(f'empty safe name for {value!r}')
    if name[0].isdigit():
        name = f'ds_{name}'
    return name


def vector_values(text: str) -> list[float]:
    value = text.strip()
    if value.startswith('[') and value.endswith(']'):
        value = value[1:-1]
    if not value:
        return []
    return [float(part) for part in value.split(',')]


def f32(value: float) -> float:
    return struct.unpack('f', struct.pack('f', float(value)))[0]


def c_float_hit(
    hit: oracle.Hit,
    query: oracle.QuerySpec,
    bm25_pivot: float,
) -> oracle.Hit:
    bm25_score = f32(hit.bm25_score)
    vector_score = f32(hit.vector_score)
    bm25_norm = f32(
        oracle.fixed_bm25_norm(
            bm25_score,
            bm25_pivot,
        )
    )
    vector_norm = f32(oracle.fixed_vector_norm(vector_score, 'l2'))
    score = f32(
        f32(query.bm25_weight) * bm25_norm +
        f32(query.vector_weight) * vector_norm
    )
    return dataclasses.replace(
        hit,
        score=score,
        bm25_score=bm25_score,
        vector_score=vector_score,
        bm25_norm=bm25_norm,
        vector_norm=vector_norm,
        title_score=f32(hit.title_score),
        body_score=f32(hit.body_score),
    )


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[int(rank)]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def ndcg_at(ranked_ids: list[str], qrel: dict[str, float], top_k: int) -> float | None:
    positive = [score for score in qrel.values() if score > 0.0]
    if not positive:
        return None

    def dcg(scores: list[float]) -> float:
        total = 0.0
        for index, score in enumerate(scores, start=1):
            total += (2.0 ** score - 1.0) / math.log2(index + 1.0)
        return total

    actual = [qrel.get(doc_id, 0.0) for doc_id in ranked_ids[:top_k]]
    ideal = sorted(positive, reverse=True)[:top_k]
    ideal_dcg = dcg(ideal)
    if ideal_dcg <= 0.0:
        return None
    return dcg(actual) / ideal_dcg


def recall_at(ranked_ids: list[str], qrel: dict[str, float], top_k: int) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    return len(set(ranked_ids[:top_k]) & relevant) / len(relevant)


def precision_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    top_k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    return len(set(ranked_ids[:top_k]) & relevant) / top_k


def average_precision_at(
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


def metric_values(
    ranked_ids: list[str],
    qrel: dict[str, float],
    top_k: int,
) -> dict[str, float | None]:
    return {
        'ndcg@10': ndcg_at(ranked_ids, qrel, min(10, top_k)),
        'map@100': average_precision_at(ranked_ids, qrel, top_k),
        'recall@100': recall_at(ranked_ids, qrel, top_k),
        'precision@10': precision_at(ranked_ids, qrel, min(10, top_k)),
    }


def topk_overlap_ratio(
    left: list[str],
    right: list[str],
    top_k: int,
) -> float | None:
    if top_k <= 0:
        return None
    left_set = set(left[:top_k])
    right_set = set(right[:top_k])
    return len(left_set & right_set) / top_k


def dataset_rows(
    conn: psycopg.Connection[Any],
    schema: str,
    datasets: list[str],
) -> dict[str, dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            sql.SQL(
                """
                SELECT dataset_id, beir_dataset, documents, queries, qrels
                FROM {}.datasets
                WHERE beir_dataset = ANY(%s)
                """
            ).format(sql.Identifier(schema)),
            (datasets,),
        )
        return {str(row['beir_dataset']): dict(row) for row in cur.fetchall()}


def load_queries(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset_id: int,
    query_limit: int,
) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            sql.SQL(
                """
                SELECT q.query_id, q.source_query_id, q.query_text,
                       q.embedding::text AS embedding
                FROM {}.queries q
                WHERE q.dataset_id = %s
                  AND EXISTS (
                      SELECT 1
                      FROM {}.qrels r
                      WHERE r.dataset_id = q.dataset_id
                        AND r.source_query_id = q.source_query_id
                        AND r.score > 0
                  )
                ORDER BY q.query_id
                LIMIT %s
                """
            ).format(sql.Identifier(schema), sql.Identifier(schema)),
            (dataset_id, query_limit),
        )
        return [dict(row) for row in cur.fetchall()]


def load_qrels(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset_id: int,
    source_query_ids: list[str],
) -> dict[str, dict[str, float]]:
    if not source_query_ids:
        return {}
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            sql.SQL(
                """
                SELECT source_query_id, source_doc_id, score
                FROM {}.qrels
                WHERE dataset_id = %s
                  AND source_query_id = ANY(%s)
                """
            ).format(sql.Identifier(schema)),
            (dataset_id, source_query_ids),
        )
        qrels: dict[str, dict[str, float]] = {}
        for row in cur.fetchall():
            qrels.setdefault(str(row['source_query_id']), {})
            qrels[str(row['source_query_id'])][str(row['source_doc_id'])] = (
                float(row['score'])
            )
        return qrels


def positive_doc_ids(qrels: dict[str, dict[str, float]]) -> list[str]:
    return sorted({
        doc_id
        for per_query in qrels.values()
        for doc_id, score in per_query.items()
        if score > 0.0
    })


def ensure_schema(conn: psycopg.Connection[Any], schema: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
                sql.Identifier(schema)
            )
        )
    conn.commit()


def build_window_table(
    conn: psycopg.Connection[Any],
    source_schema: str,
    target_schema: str,
    table_name: str,
    dataset_id: int,
    positive_ids: list[str],
    docs_limit: int,
    rebuild: bool,
) -> dict[str, Any]:
    table_ident = sql.Identifier(target_schema, table_name)
    with conn.cursor() as cur:
        if rebuild:
            cur.execute(sql.SQL('DROP TABLE IF EXISTS {}').format(table_ident))
        cur.execute(
            """
            SELECT to_regclass(%s)
            """,
            (f'{target_schema}.{table_name}',),
        )
        exists = cur.fetchone()[0] is not None
        if exists:
            cur.execute(
                sql.SQL('SELECT count(*) FROM {}').format(table_ident)
            )
            count = int(cur.fetchone()[0])
            cur.execute(
                sql.SQL(
                    'SELECT count(*) FROM {} WHERE source_doc_id = ANY(%s)'
                ).format(table_ident),
                (positive_ids,),
            )
            positives = int(cur.fetchone()[0])
            return {
                'created': False,
                'documents': count,
                'positive_docs_in_window': positives,
            }

        if len(positive_ids) >= docs_limit:
            create_sql = sql.SQL(
                """
                CREATE TABLE {} AS
                SELECT
                    row_number() OVER (ORDER BY d.doc_id)::bigint
                        AS bm25v_doc_id,
                    d.source_doc_id,
                    d.title,
                    d.body,
                    d.embedding
                FROM {}.documents d
                WHERE d.dataset_id = %s
                  AND d.source_doc_id = ANY(%s::text[])
                ORDER BY d.doc_id
                LIMIT %s
                """
            ).format(table_ident, sql.Identifier(source_schema))
            create_params = (dataset_id, positive_ids, docs_limit)
        else:
            create_sql = sql.SQL(
                """
                CREATE TABLE {} AS
                WITH positive AS (
                    SELECT DISTINCT source_doc_id
                    FROM unnest(%s::text[]) AS source_doc_id
                ),
                positive_rows AS (
                    SELECT d.source_doc_id, d.title, d.body, d.embedding,
                           d.doc_id AS source_order, 0 AS priority
                    FROM positive p
                    CROSS JOIN LATERAL (
                        SELECT d.source_doc_id, d.title, d.body, d.embedding,
                               d.doc_id
                        FROM {}.documents d
                        WHERE d.dataset_id = %s
                          AND d.source_doc_id = p.source_doc_id
                        ORDER BY d.doc_id
                        LIMIT 1
                    ) d
                ),
                filler_rows AS (
                    SELECT d.source_doc_id, d.title, d.body, d.embedding,
                           d.doc_id AS source_order, 1 AS priority
                    FROM {}.documents d
                    WHERE d.dataset_id = %s
                    ORDER BY d.doc_id
                    LIMIT %s + (SELECT count(*) FROM positive_rows)
                ),
                union_rows AS (
                    SELECT * FROM positive_rows
                    UNION ALL
                    SELECT * FROM filler_rows
                ),
                selected AS (
                    SELECT DISTINCT ON (source_doc_id)
                           source_doc_id, title, body, embedding,
                           source_order, priority
                    FROM union_rows
                    ORDER BY source_doc_id, priority, source_order
                )
                SELECT
                    row_number() OVER (ORDER BY priority, source_order)::bigint
                        AS bm25v_doc_id,
                    source_doc_id,
                    title,
                    body,
                    embedding
                FROM selected
                ORDER BY priority, source_order
                LIMIT %s
                """
            ).format(
                table_ident,
                sql.Identifier(source_schema),
                sql.Identifier(source_schema),
            )
            create_params = (
                positive_ids,
                dataset_id,
                dataset_id,
                docs_limit,
                docs_limit,
            )
        cur.execute(create_sql, create_params)
        cur.execute(sql.SQL('ALTER TABLE {} ADD PRIMARY KEY (bm25v_doc_id)').format(
            table_ident
        ))
        cur.execute(
            sql.SQL('CREATE INDEX ON {} (source_doc_id)').format(table_ident)
        )
        cur.execute(sql.SQL('SELECT count(*) FROM {}').format(table_ident))
        count = int(cur.fetchone()[0])
        cur.execute(
            sql.SQL(
                'SELECT count(*) FROM {} WHERE source_doc_id = ANY(%s)'
            ).format(table_ident),
            (positive_ids,),
        )
        positives = int(cur.fetchone()[0])
    conn.commit()
    return {
        'created': True,
        'documents': count,
        'positive_docs_in_window': positives,
    }


def build_summary_path(args: argparse.Namespace, table_name: str) -> Path:
    return (
        args.output.parent /
        f'bm25v-product-index-build-{table_name}.json'
    )


def run_builder(args: argparse.Namespace, table_name: str) -> dict[str, Any]:
    index_name = f'{args.target_schema}.{table_name}_idx'
    storage_table = f'{args.target_schema}.{table_name}_storage'
    summary_path = build_summary_path(args, table_name)
    command = [
        sys.executable,
        str(BUILDER),
        '--dsn',
        args.dsn,
        '--source-table',
        f'{args.target_schema}.{table_name}',
        '--storage-table',
        storage_table,
        '--index-name',
        index_name,
        '--doc-id-column',
        'bm25v_doc_id',
        '--text-field',
        'title',
        '--text-field',
        'body',
        '--vector-field',
        'embedding',
        '--dimensions',
        '256',
        '--pq-subvectors',
        str(args.pq_subvectors),
        '--pq-centroids',
        str(args.pq_centroids),
        '--pq-iterations',
        str(args.pq_iterations),
        '--order-by',
        'bm25v_doc_id',
        '--segment-profile',
        'product',
        '--summary-output',
        str(summary_path),
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        raise RuntimeError(
            'BM25v product builder failed\n'
            f'command: {command!r}\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    return {
        'summary_path': str(summary_path),
        'elapsed_ms': elapsed_ms,
        'summary': json.loads(summary_path.read_text('utf-8')),
    }


def index_exists(
    conn: psycopg.Connection[Any],
    target_schema: str,
    table_name: str,
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            'SELECT to_regclass(%s)',
            (f'{target_schema}.{table_name}_idx',),
        )
        return cur.fetchone()[0] is not None


def load_doc_source_map(
    conn: psycopg.Connection[Any],
    target_schema: str,
    table_name: str,
) -> dict[int, str]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            sql.SQL(
                'SELECT bm25v_doc_id, source_doc_id FROM {} ORDER BY bm25v_doc_id'
            ).format(sql.Identifier(target_schema, table_name))
        )
        return {
            int(row['bm25v_doc_id']): str(row['source_doc_id'])
            for row in cur.fetchall()
        }


def load_oracle_documents(
    conn: psycopg.Connection[Any],
    target_schema: str,
    table_name: str,
) -> list[oracle.Document]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            sql.SQL(
                """
                SELECT bm25v_doc_id, title, body, embedding::text AS embedding
                FROM {}
                ORDER BY bm25v_doc_id
                """
            ).format(sql.Identifier(target_schema, table_name))
        )
        documents: list[oracle.Document] = []
        for row in cur.fetchall():
            documents.append(
                oracle.Document(
                    doc_id=int(row['bm25v_doc_id']),
                    title_tokens=oracle.tokenize_text(
                        str(row['title'] or ''),
                        allow_empty=True,
                    ),
                    body_tokens=oracle.tokenize_text(
                        str(row['body'] or ''),
                        allow_empty=True,
                    ),
                    vector=tuple(vector_values(str(row['embedding']))),
                    year=2020,
                    category='product-window',
                )
            )
        return documents


def query_spec(
    query: dict[str, Any],
    args: argparse.Namespace,
) -> oracle.QuerySpec:
    return oracle.QuerySpec(
        name=str(query['source_query_id']),
        query_tokens=oracle.simple_tokenize(str(query['query_text'] or '')),
        query_vector=tuple(vector_values(str(query['embedding']))),
        title_weight=args.title_weight,
        body_weight=args.body_weight,
        bm25_weight=args.bm25_weight,
        vector_weight=args.vector_weight,
        k=args.top_k,
    )


def source_prefix_count(
    top_k: int,
    multiplier: float,
    source_size: int,
) -> int:
    return min(
        int(math.ceil(top_k * max(multiplier, 1.0))),
        source_size,
    )


def rank_python_source_union(
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_doc_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    exact_set = set(exact_doc_ids)
    bm25_order = [
        hit.doc_id
        for hit in sorted(
            hits_by_doc_id.values(),
            key=lambda hit: (-hit.bm25_score, hit.doc_id),
        )
        if hit.bm25_score > 0.0
    ]
    vector_order = [
        hit.doc_id
        for hit in sorted(
            hits_by_doc_id.values(),
            key=lambda hit: (hit.vector_score, hit.doc_id),
        )
    ]

    multiplier = max(args.initial_multiplier, 1.0)
    max_multiplier = max(args.max_multiplier, multiplier)
    growth = max(args.growth, 1.01)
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
    doc_ids = [hit.doc_id for hit in ranked[:args.top_k]]
    return doc_ids, {
        'candidate_count': len(candidate_ids),
        'vector_prefix_count': vector_count,
        'bm25_prefix_count': bm25_count,
        'final_multiplier': multiplier,
        'expansions': expansions,
        'stop_reason': stop_reason,
        'exact_covered': exact_set.issubset(candidate_ids),
    }


def run_python_oracle(
    documents: list[oracle.Document],
    stats: oracle.Bm25Stats,
    query: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[int], list[int], list[int], dict[str, Any]]:
    spec = query_spec(query, args)
    started = time.perf_counter()
    exact = oracle.fixed_oracle(
        documents,
        spec,
        stats,
        'l2',
        args.bm25_pivot,
    )
    c_float_hits = sorted(
        (c_float_hit(hit, spec, args.bm25_pivot) for hit in exact.all_hits),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    exact_doc_ids = [hit.doc_id for hit in c_float_hits[:args.top_k]]
    hits_by_doc_id = {hit.doc_id: hit for hit in c_float_hits}
    source_union_ids, source_summary = rank_python_source_union(
        hits_by_doc_id,
        exact_doc_ids,
        args,
    )
    legacy_exact = oracle.exact_oracle(
        documents,
        spec,
        stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    legacy_exact_doc_ids = [
        hit.doc_id
        for hit in legacy_exact.hits[:args.top_k]
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return exact_doc_ids, source_union_ids, legacy_exact_doc_ids, {
        'fixed_exact_ms': exact.elapsed_ms,
        'legacy_minmax_cosine_exact_ms': legacy_exact.elapsed_ms,
        'total_ms': elapsed_ms,
        'source_union': source_summary,
    }


def run_query(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    index_name: str,
    query_vector: list[float],
    query_terms: list[str],
    top_k: int,
) -> tuple[list[int], dict[str, Any], float]:
    fields = ['title', 'body']
    field_weights = [args.title_weight, args.body_weight]
    started = time.perf_counter()
    with conn.cursor(row_factory=dict_row) as cur:
        if args.query_surface == 'wrapper':
            cur.execute(
                """
                SELECT doc_id, rank, score, bm25_score, vector_score
                FROM psql_bm25s_bm25v_query(
                    %s::regclass,
                    %s::real[],
                    %s::text[],
                    %s::text[],
                    %s::real[],
                    %s::real,
                    %s::real,
                    %s
                )
                ORDER BY rank
                """,
                (
                    index_name,
                    query_vector,
                    query_terms,
                    fields,
                    field_weights,
                    args.bm25_weight,
                    args.vector_weight,
                    top_k,
                ),
            )
        else:
            cur.execute(
                """
                SELECT doc_id, rank, score, bm25_score, vector_score
                FROM psql_bm25s_bm25v_index_query_source_union(
                    %s::regclass,
                    %s::real[],
                    %s::text[],
                    %s::text[],
                    %s::real[],
                    %s::real,
                    %s::real,
                    %s::real,
                    %s::int4,
                    %s::real,
                    %s::real,
                    %s::real,
                    %s::text,
                    0::int8
                )
                ORDER BY rank
                """,
                (
                    index_name,
                    query_vector,
                    query_terms,
                    fields,
                    field_weights,
                    args.bm25_weight,
                    args.vector_weight,
                    args.bm25_pivot,
                    top_k,
                    args.initial_multiplier,
                    args.max_multiplier,
                    args.growth,
                    args.scheduler,
                ),
            )
        rows = cur.fetchall()
        if args.query_surface == 'wrapper':
            cur.execute(
                """
                SELECT psql_bm25s_bm25v_explain(
                    %s::regclass,
                    %s::real[],
                    %s::text[],
                    %s::text[],
                    %s::real[],
                    %s::real,
                    %s::real,
                    %s
                ) AS explain
                """,
                (
                    index_name,
                    query_vector,
                    query_terms,
                    fields,
                    field_weights,
                    args.bm25_weight,
                    args.vector_weight,
                    top_k,
                ),
            )
            explain = cur.fetchone()['explain']
        else:
            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_index_query_source_union_explain(
                    %s::regclass,
                    %s::real[],
                    %s::text[],
                    %s::text[],
                    %s::real[],
                    %s::real,
                    %s::real,
                    %s::real,
                    %s::int4,
                    %s::real,
                    %s::real,
                    %s::real,
                    %s::text,
                    0::int8
                )
                """,
                (
                    index_name,
                    query_vector,
                    query_terms,
                    fields,
                    field_weights,
                    args.bm25_weight,
                    args.vector_weight,
                    args.bm25_pivot,
                    top_k,
                    args.initial_multiplier,
                    args.max_multiplier,
                    args.growth,
                    args.scheduler,
                ),
            )
            explain = dict(cur.fetchone())
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return [int(row['doc_id']) for row in rows], dict(explain), elapsed_ms


def normalize_explain(explain: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in explain.items():
        if value is None:
            normalized[key] = None
        elif isinstance(value, bool):
            normalized[key] = value
        elif isinstance(value, int):
            normalized[key] = int(value)
        elif isinstance(value, float):
            normalized[key] = float(value)
        elif isinstance(value, str):
            normalized[key] = value
        else:
            normalized[key] = value
    return normalized


def summarize_explain_key(
    query_results: list[dict[str, Any]],
    key: str,
) -> float | None:
    values = [
        float(result['explain'][key])
        for result in query_results
        if isinstance(result['explain'].get(key), (int, float))
    ]
    return mean_or_none(values)


def summarize_metric_key(
    query_results: list[dict[str, Any]],
    key: str,
) -> dict[str, float | None]:
    metric_names = ('ndcg@10', 'map@100', 'recall@100', 'precision@10')
    return {
        name: mean_or_none([
            float(result[key][name])
            for result in query_results
            if result[key].get(name) is not None
        ])
        for name in metric_names
    }


def summarize_queries(query_results: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [float(result['query_ms']) for result in query_results]
    summary = {
        'queries': len(query_results),
        'metrics': summarize_metric_key(query_results, 'metrics'),
        'present_qrels_metrics': summarize_metric_key(
            query_results,
            'present_qrels_metrics',
        ),
        'full_qrels_metrics': summarize_metric_key(
            query_results,
            'full_qrels_metrics',
        ),
        'query_ms_mean': mean_or_none(latencies),
        'query_ms_p50': percentile(latencies, 0.50),
        'query_ms_p95': percentile(latencies, 0.95),
    }
    for key in (
        'exact_rerank_count',
        'exact_score_evaluations',
        'vector_probe_score_evaluations',
        'bm25_probe_score_evaluations',
        'bm25_bound_skippable_probes',
        'bm25_bound_skippable_score_evaluations',
        'expansions',
        'vector_source_count',
        'bm25_source_count',
        'vector_order_count',
        'bm25_order_count',
        'vector_scanned_rows',
        'vector_scan_ranges',
        'vector_label_matched_ranges',
        'bm25_touched_rows',
        'vector_candidate_count',
        'bm25_candidate_count',
        'union_candidate_count',
        'payload_page_count',
        'payload_pages',
        'vector_source_ms',
        'bm25_source_ms',
        'score_source_setup_ms',
        'score_source_vector_setup_ms',
        'score_source_lexical_metadata_ms',
        'score_source_lexical_lookup_ms',
        'score_source_lexical_decode_ms',
        'score_source_lexical_dense_build_ms',
        'adaptive_ms',
        'source_union_probe_bound_ms',
    ):
        value = summarize_explain_key(query_results, key)
        if value is not None:
            summary[f'{key}_mean'] = value
    return summary


def summarize_python_oracle(
    query_results: list[dict[str, Any]],
) -> dict[str, Any] | None:
    oracle_results = [
        result['python_oracle']
        for result in query_results
        if result.get('python_oracle') is not None
    ]
    if not oracle_results:
        return None

    def nested_metrics(name: str) -> dict[str, float | None]:
        return {
            metric: mean_or_none([
                float(result[f'{name}_metrics'][metric])
                for result in oracle_results
                if result[f'{name}_metrics'].get(metric) is not None
            ])
            for metric in ('ndcg@10', 'map@100', 'recall@100', 'precision@10')
        }

    source_summaries = [
        result['runtime']['source_union']
        for result in oracle_results
    ]
    return {
        'queries': len(oracle_results),
        'fixed_exact_metrics': nested_metrics('fixed_exact'),
        'source_union_metrics': nested_metrics('source_union'),
        'legacy_minmax_cosine_exact_metrics': nested_metrics(
            'legacy_minmax_cosine_exact',
        ),
        'product_overlap_with_fixed_exact_mean': mean_or_none([
            float(result['product_overlap_with_fixed_exact'])
            for result in oracle_results
        ]),
        'product_overlap_with_source_union_mean': mean_or_none([
            float(result['product_overlap_with_source_union'])
            for result in oracle_results
        ]),
        'source_union_overlap_with_fixed_exact_mean': mean_or_none([
            float(result['source_union_overlap_with_fixed_exact'])
            for result in oracle_results
        ]),
        'product_overlap_with_legacy_minmax_cosine_exact_mean': mean_or_none([
            float(result['product_overlap_with_legacy_minmax_cosine_exact'])
            for result in oracle_results
        ]),
        'fixed_exact_overlap_with_legacy_minmax_cosine_exact_mean': (
            mean_or_none([
                float(
                    result[
                        'fixed_exact_overlap_with_legacy_minmax_cosine_exact'
                    ]
                )
                for result in oracle_results
            ])
        ),
        'fixed_exact_ms_mean': mean_or_none([
            float(result['runtime']['fixed_exact_ms'])
            for result in oracle_results
        ]),
        'legacy_minmax_cosine_exact_ms_mean': mean_or_none([
            float(result['runtime']['legacy_minmax_cosine_exact_ms'])
            for result in oracle_results
        ]),
        'total_ms_mean': mean_or_none([
            float(result['runtime']['total_ms'])
            for result in oracle_results
        ]),
        'source_union_candidate_count_mean': mean_or_none([
            float(summary['candidate_count'])
            for summary in source_summaries
        ]),
        'source_union_final_multiplier_mean': mean_or_none([
            float(summary['final_multiplier'])
            for summary in source_summaries
        ]),
    }


def benchmark_dataset(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    dataset: str,
    info: dict[str, Any],
) -> dict[str, Any]:
    dataset_id = int(info['dataset_id'])
    table_name = f'{safe_name(dataset)}_q{args.query_limit}_d{args.docs_limit}'
    queries = load_queries(
        conn,
        args.source_schema,
        dataset_id,
        args.query_limit,
    )
    source_query_ids = [str(query['source_query_id']) for query in queries]
    qrels = load_qrels(
        conn,
        args.source_schema,
        dataset_id,
        source_query_ids,
    )
    ensure_schema(conn, args.target_schema)
    window = build_window_table(
        conn,
        args.source_schema,
        args.target_schema,
        table_name,
        dataset_id,
        positive_doc_ids(qrels),
        args.docs_limit,
        args.rebuild,
    )
    build = None
    if not args.query_only and (args.build or args.rebuild or not index_exists(
        conn,
        args.target_schema,
        table_name,
    )):
        build = run_builder(args, table_name)
    if build is None:
        summary_path = build_summary_path(args, table_name)
        if summary_path.exists():
            build = {
                'summary_path': str(summary_path),
                'elapsed_ms': None,
                'reused': True,
                'summary': json.loads(summary_path.read_text('utf-8')),
            }

    doc_source_by_id = load_doc_source_map(conn, args.target_schema, table_name)
    present_source_ids = set(doc_source_by_id.values())
    oracle_documents: list[oracle.Document] | None = None
    oracle_stats: oracle.Bm25Stats | None = None
    if args.python_oracle:
        oracle_documents = load_oracle_documents(
            conn,
            args.target_schema,
            table_name,
        )
        oracle_stats = oracle.build_bm25_stats(oracle_documents)
    index_name = f'{args.target_schema}.{table_name}_idx'
    query_results: list[dict[str, Any]] = []
    for query in queries:
        query_terms = list(oracle.simple_tokenize(str(query['query_text'] or '')))
        doc_ids, explain, elapsed_ms = run_query(
            conn,
            args,
            index_name,
            vector_values(str(query['embedding'])),
            query_terms,
            args.top_k,
        )
        ranked_source_ids = [
            doc_source_by_id[doc_id]
            for doc_id in doc_ids
            if doc_id in doc_source_by_id
        ]
        qrel = qrels.get(str(query['source_query_id']), {})
        present_qrel = {
            doc_id: score
            for doc_id, score in qrel.items()
            if doc_id in present_source_ids
        }
        python_oracle = None
        if oracle_documents is not None and oracle_stats is not None:
            (
                exact_doc_ids,
                source_union_doc_ids,
                legacy_exact_doc_ids,
                runtime,
            ) = run_python_oracle(
                oracle_documents,
                oracle_stats,
                query,
                args,
            )
            exact_source_ids = [
                doc_source_by_id[doc_id]
                for doc_id in exact_doc_ids
                if doc_id in doc_source_by_id
            ]
            source_union_source_ids = [
                doc_source_by_id[doc_id]
                for doc_id in source_union_doc_ids
                if doc_id in doc_source_by_id
            ]
            legacy_exact_source_ids = [
                doc_source_by_id[doc_id]
                for doc_id in legacy_exact_doc_ids
                if doc_id in doc_source_by_id
            ]
            python_oracle = {
                'fixed_exact_result_count': len(exact_doc_ids),
                'source_union_result_count': len(source_union_doc_ids),
                'legacy_minmax_cosine_exact_result_count': (
                    len(legacy_exact_doc_ids)
                ),
                'fixed_exact_metrics': metric_values(
                    exact_source_ids,
                    present_qrel,
                    args.top_k,
                ),
                'source_union_metrics': metric_values(
                    source_union_source_ids,
                    present_qrel,
                    args.top_k,
                ),
                'legacy_minmax_cosine_exact_metrics': metric_values(
                    legacy_exact_source_ids,
                    present_qrel,
                    args.top_k,
                ),
                'fixed_exact_full_qrels_metrics': metric_values(
                    exact_source_ids,
                    qrel,
                    args.top_k,
                ),
                'source_union_full_qrels_metrics': metric_values(
                    source_union_source_ids,
                    qrel,
                    args.top_k,
                ),
                'legacy_minmax_cosine_exact_full_qrels_metrics': metric_values(
                    legacy_exact_source_ids,
                    qrel,
                    args.top_k,
                ),
                'product_overlap_with_fixed_exact': topk_overlap_ratio(
                    ranked_source_ids,
                    exact_source_ids,
                    args.top_k,
                ),
                'product_overlap_with_source_union': topk_overlap_ratio(
                    ranked_source_ids,
                    source_union_source_ids,
                    args.top_k,
                ),
                'source_union_overlap_with_fixed_exact': topk_overlap_ratio(
                    source_union_source_ids,
                    exact_source_ids,
                    args.top_k,
                ),
                'product_overlap_with_legacy_minmax_cosine_exact': (
                    topk_overlap_ratio(
                        ranked_source_ids,
                        legacy_exact_source_ids,
                        args.top_k,
                    )
                ),
                'fixed_exact_overlap_with_legacy_minmax_cosine_exact': (
                    topk_overlap_ratio(
                        exact_source_ids,
                        legacy_exact_source_ids,
                        args.top_k,
                    )
                ),
                'runtime': runtime,
            }
        query_results.append({
            'query_id': int(query['query_id']),
            'source_query_id': str(query['source_query_id']),
            'result_count': len(doc_ids),
            'query_ms': elapsed_ms,
            'metrics': metric_values(ranked_source_ids, present_qrel, args.top_k),
            'present_qrels_metrics': metric_values(
                ranked_source_ids,
                present_qrel,
                args.top_k,
            ),
            'full_qrels_metrics': metric_values(
                ranked_source_ids,
                qrel,
                args.top_k,
            ),
            'present_qrels_relevant': sum(
                1 for score in present_qrel.values() if score > 0.0
            ),
            'full_qrels_relevant': sum(
                1 for score in qrel.values() if score > 0.0
            ),
            'explain': normalize_explain(explain),
            'python_oracle': python_oracle,
        })

    summary = summarize_queries(query_results)
    summary['python_oracle'] = summarize_python_oracle(query_results)
    return {
        'dataset': dataset,
        'dataset_id': dataset_id,
        'source_documents': int(info['documents']),
        'queries_available': int(info['queries']),
        'qrels_available': int(info['qrels']),
        'window': window,
        'index_name': index_name,
        'storage_table': f'{args.target_schema}.{table_name}_storage',
        'build': build,
        'summary': summary,
        'queries': query_results,
    }


def main() -> int:
    args = parse_args()
    datasets = [
        dataset.strip()
        for dataset in args.datasets.split(',')
        if dataset.strip()
    ]
    payload: dict[str, Any] = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'parameters': {
            'dsn': args.dsn,
            'source_schema': args.source_schema,
            'target_schema': args.target_schema,
            'datasets': datasets,
            'docs_limit': args.docs_limit,
            'query_limit': args.query_limit,
            'top_k': args.top_k,
            'query_surface': args.query_surface,
            'initial_multiplier': args.initial_multiplier,
            'max_multiplier': args.max_multiplier,
            'growth': args.growth,
            'scheduler': args.scheduler,
            'effective_scheduler': (
                'source_aware_verify_scalar_bound'
                if args.query_surface == 'wrapper'
                else args.scheduler
            ),
            'title_weight': args.title_weight,
            'body_weight': args.body_weight,
            'bm25_weight': args.bm25_weight,
            'vector_weight': args.vector_weight,
            'bm25_pivot': args.bm25_pivot,
            'segment_profile': 'product',
            'pq_subvectors': args.pq_subvectors,
            'pq_centroids': args.pq_centroids,
            'pq_iterations': args.pq_iterations,
            'python_oracle': args.python_oracle,
        },
        'datasets': [],
        'failures': [],
    }
    with psycopg.connect(args.dsn) as conn:
        rows = dataset_rows(conn, args.source_schema, datasets)
        for dataset in datasets:
            if dataset not in rows:
                failure = {'dataset': dataset, 'error': 'dataset not found'}
                payload['failures'].append(failure)
                if not args.continue_on_failure:
                    raise RuntimeError(str(failure))
                continue
            try:
                started = time.perf_counter()
                result = benchmark_dataset(conn, args, dataset, rows[dataset])
                result['elapsed_ms'] = (time.perf_counter() - started) * 1000.0
                payload['datasets'].append(result)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + '\n',
                    encoding='utf-8',
                )
            except Exception as exc:
                conn.rollback()
                failure = {'dataset': dataset, 'error': str(exc)}
                payload['failures'].append(failure)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + '\n',
                    encoding='utf-8',
                )
                if not args.continue_on_failure:
                    raise
    payload['completed_at'] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'output': str(args.output),
        'datasets': len(payload['datasets']),
        'failures': len(payload['failures']),
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
