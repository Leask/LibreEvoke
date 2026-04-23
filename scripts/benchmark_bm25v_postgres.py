#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import bm25v_vector_sources as vector_sources
import psycopg
from psycopg import conninfo
from psycopg import sql


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/bm25v-postgres-current.json'
)
DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_bench'
DEFAULT_CANDIDATE_KS = '10,50,100'
DEFAULT_REPEATS = 5
DEFAULT_DOCS = 5000
DEFAULT_TOP_K = 10
LOAD_METHOD_COPY = 'copy'
LOAD_METHOD_EXECUTEMANY = 'executemany'
VALID_LOAD_METHODS = (LOAD_METHOD_COPY, LOAD_METHOD_EXECUTEMANY)
VECTOR_SOURCE_SQL_ARRAY = 'sql-array'
VECTOR_SOURCE_PGVECTOR_EXACT = 'pgvector-exact'
VECTOR_SOURCE_VECTORCHORD_RQ = 'vectorchord-rq'
VECTOR_OPCLASSES = {
    'cosine': 'vector_cosine_ops',
    'l2': 'vector_l2_ops',
    'ip': 'vector_ip_ops',
}
VECTOR_DIRECTIONS = {
    'cosine': 'higher_is_better',
    'l2': 'lower_is_better',
    'ip': 'higher_is_better',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare current PostgreSQL hybrid paths with BM25v oracle.'
    )
    parser.add_argument(
        '--admin-dsn',
        default=DEFAULT_ADMIN_DSN,
        help='PostgreSQL DSN used to create the isolated benchmark database.',
    )
    parser.add_argument(
        '--database',
        default=DEFAULT_DATABASE,
        help='Isolated benchmark database name. It is dropped and recreated.',
    )
    parser.add_argument(
        '--dataset-mode',
        default='synthetic',
        choices=[
            'synthetic',
            'beir',
            'sql-slice',
            'fixture-jsonl',
            'vector-source',
        ],
        help='Use synthetic, BEIR, SQL, JSONL, or direct vector source data.',
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'docs.jsonl',
        help='Document fixture JSONL used when --dataset-mode=fixture-jsonl.',
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'queries.jsonl',
        help='Query fixture JSONL used when --dataset-mode=fixture-jsonl.',
    )
    parser.add_argument(
        '--source-name',
        default='',
        help='Dataset name for --dataset-mode=vector-source.',
    )
    parser.add_argument(
        '--base-file',
        type=Path,
        help='Base/document vector source for --dataset-mode=vector-source.',
    )
    parser.add_argument(
        '--query-file',
        type=Path,
        help='Query vector source for --dataset-mode=vector-source.',
    )
    parser.add_argument(
        '--base-format',
        default=vector_sources.AUTO_FILE_FORMAT,
        choices=vector_sources.VALID_FILE_FORMATS,
        help='Input format for --base-file.',
    )
    parser.add_argument(
        '--query-format',
        default=vector_sources.AUTO_FILE_FORMAT,
        choices=vector_sources.VALID_FILE_FORMATS,
        help='Input format for --query-file.',
    )
    parser.add_argument(
        '--hdf5-base-key',
        default=vector_sources.HDF5_BASE_KEY,
        help='Dataset key inside HDF5 used for document vectors.',
    )
    parser.add_argument(
        '--hdf5-query-key',
        default=vector_sources.HDF5_QUERY_KEY,
        help='Dataset key inside HDF5 used for query vectors.',
    )
    parser.add_argument(
        '--beir-dir',
        type=Path,
        default=oracle.DEFAULT_BEIR_DIR,
        help='Directory containing BEIR dataset subdirectories.',
    )
    parser.add_argument(
        '--beir-dataset',
        default=oracle.DEFAULT_BEIR_DATASET,
        help='BEIR dataset name used when --dataset-mode=beir.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=oracle.DEFAULT_QUERY_LIMIT,
        help='Maximum BEIR queries or SQL-slice sampled queries to load.',
    )
    parser.add_argument(
        '--sql-dsn',
        default=oracle.DEFAULT_SQL_DSN,
        help='Source PostgreSQL DSN used when --dataset-mode=sql-slice.',
    )
    parser.add_argument(
        '--sql-query',
        default='',
        help=(
            'Source SQL for sql-slice mode. It must return doc_id or id, '
            'title, body or abstract, and vector columns. year and category '
            'are optional.'
        ),
    )
    parser.add_argument(
        '--vector-metric',
        default=oracle.AUTO_VECTOR_METRIC,
        choices=[oracle.AUTO_VECTOR_METRIC, *sorted(oracle.VALID_VECTOR_METRICS)],
        help='Vector metric for fusion and exact ranking. fixture-jsonl can auto-detect it from metadata.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=DEFAULT_DOCS,
        help='Synthetic document count or BEIR document limit.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=DEFAULT_TOP_K,
        help='Top-k for all generated queries.',
    )
    parser.add_argument(
        '--candidate-ks',
        default=DEFAULT_CANDIDATE_KS,
        help='Comma-separated candidate window sizes to test.',
    )
    parser.add_argument(
        '--repeats',
        type=int,
        default=DEFAULT_REPEATS,
        help='Repeated timing runs per query and candidate count.',
    )
    parser.add_argument(
        '--vector-source',
        default=VECTOR_SOURCE_SQL_ARRAY,
        choices=[
            VECTOR_SOURCE_SQL_ARRAY,
            VECTOR_SOURCE_PGVECTOR_EXACT,
            VECTOR_SOURCE_VECTORCHORD_RQ,
        ],
        help='Vector candidate source used by the hybrid comparison path.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=oracle.DEFAULT_SEED,
        help='Seed for deterministic generated rows.',
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the isolated benchmark database in place after the run.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    parser.add_argument(
        '--output-detail',
        default=oracle.DEFAULT_OUTPUT_DETAIL,
        choices=oracle.VALID_OUTPUT_DETAILS,
        help='Use summary to omit per-query hits/ids from the JSON output.',
    )
    parser.add_argument(
        '--skip-oracle-candidates',
        action='store_true',
        help=(
            'Skip Python candidate-window oracle timings and only compute '
            'the exact oracle needed for PostgreSQL quality checks.'
        ),
    )
    parser.add_argument(
        '--load-method',
        default=LOAD_METHOD_COPY,
        choices=VALID_LOAD_METHODS,
        help='Document load method used for the isolated benchmark database.',
    )
    return parser.parse_args()


def target_dsn(admin_dsn: str, database: str) -> str:
    params = conninfo.conninfo_to_dict(admin_dsn)
    params['dbname'] = database
    return conninfo.make_conninfo('', **params)


def quote_database_name(database: str) -> sql.Composed:
    return sql.SQL('{}').format(sql.Identifier(database))


def drop_database(cur: psycopg.Cursor[Any], database: str) -> None:
    cur.execute(
        """
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = %s
          AND pid <> pg_backend_pid()
        """,
        (database,),
    )
    cur.execute(
        sql.SQL('DROP DATABASE IF EXISTS {}').format(
            quote_database_name(database),
        )
    )


def recreate_database(admin_dsn: str, database: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            drop_database(cur, database)
            cur.execute(
                sql.SQL('CREATE DATABASE {}').format(
                    quote_database_name(database),
                )
            )


def vector_opclass(vector_metric: str) -> sql.SQL:
    metric = oracle.validate_vector_metric(vector_metric)
    return sql.SQL(VECTOR_OPCLASSES[metric])


def vector_direction(vector_metric: str) -> str:
    return VECTOR_DIRECTIONS[oracle.validate_vector_metric(vector_metric)]


def document_insert_row(
    doc: oracle.Document,
    has_embedding: bool,
) -> tuple[Any, ...]:
    base_row: tuple[Any, ...] = (
        doc.doc_id,
        list(doc.title_tokens),
        list(doc.body_tokens),
        list(doc.vector),
    )
    if has_embedding:
        return (
            *base_row,
            vector_literal(doc.vector),
            doc.year,
            doc.category,
        )
    return (
        *base_row,
        doc.year,
        doc.category,
    )


def copy_documents(
    cur: psycopg.Cursor[Any],
    active_docs: list[oracle.Document],
    has_embedding: bool,
) -> None:
    if has_embedding:
        copy_sql = """
            COPY bench.docs (
                id,
                title_tokens,
                body_tokens,
                vector,
                embedding,
                year,
                category
            )
            FROM STDIN
            """
    else:
        copy_sql = """
            COPY bench.docs (
                id,
                title_tokens,
                body_tokens,
                vector,
                year,
                category
            )
            FROM STDIN
            """
    with cur.copy(copy_sql) as copy:
        for doc in active_docs:
            copy.write_row(document_insert_row(doc, has_embedding))


def executemany_documents(
    cur: psycopg.Cursor[Any],
    active_docs: list[oracle.Document],
    has_embedding: bool,
) -> None:
    if has_embedding:
        cur.executemany(
            """
            INSERT INTO bench.docs (
                id,
                title_tokens,
                body_tokens,
                vector,
                embedding,
                year,
                category
            )
            VALUES (%s, %s, %s, %s, %s::vector, %s, %s)
            """,
            [
                document_insert_row(doc, has_embedding)
                for doc in active_docs
            ],
        )
    else:
        cur.executemany(
            """
            INSERT INTO bench.docs (
                id,
                title_tokens,
                body_tokens,
                vector,
                year,
                category
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            [
                document_insert_row(doc, has_embedding)
                for doc in active_docs
            ],
        )


def load_documents(
    cur: psycopg.Cursor[Any],
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    vector_source: str,
    vector_metric: str,
    load_method: str,
) -> dict[str, Any]:
    cur.execute('CREATE EXTENSION psql_bm25s')
    lexical_enabled = any(
        oracle.has_lexical_component(query)
        for query in queries
    )
    vector_enabled = any(
        oracle.has_vector_component(query)
        for query in queries
    )
    if vector_enabled and vector_source == VECTOR_SOURCE_PGVECTOR_EXACT:
        cur.execute('CREATE EXTENSION IF NOT EXISTS vector')
    if vector_enabled and vector_source == VECTOR_SOURCE_VECTORCHORD_RQ:
        cur.execute('CREATE EXTENSION IF NOT EXISTS vchord CASCADE')
    cur.execute('CREATE SCHEMA bench')
    active_docs = oracle.active_documents(docs)
    vector_dim = len(active_docs[0].vector) if active_docs else 0
    has_embedding = vector_enabled and vector_source in (
        VECTOR_SOURCE_PGVECTOR_EXACT,
        VECTOR_SOURCE_VECTORCHORD_RQ,
    )
    if has_embedding:
        cur.execute(
            sql.SQL(
                """
                CREATE TABLE bench.docs (
                    id integer PRIMARY KEY,
                    title_tokens text[] NOT NULL,
                    body_tokens text[] NOT NULL,
                    vector real[] NOT NULL,
                    embedding vector({vector_dim}) NOT NULL,
                    year integer NOT NULL,
                    category text NOT NULL
                )
                """
            ).format(vector_dim=sql.Literal(vector_dim))
        )
    else:
        cur.execute(
            """
            CREATE TABLE bench.docs (
                id integer PRIMARY KEY,
                title_tokens text[] NOT NULL,
                body_tokens text[] NOT NULL,
                vector real[] NOT NULL,
                year integer NOT NULL,
                category text NOT NULL
            )
            """
        )
    started = time.perf_counter()
    if load_method == LOAD_METHOD_COPY:
        copy_documents(cur, active_docs, has_embedding)
    elif load_method == LOAD_METHOD_EXECUTEMANY:
        executemany_documents(cur, active_docs, has_embedding)
    else:
        raise ValueError(
            f'unsupported load method: {load_method}; '
            f'expected one of {VALID_LOAD_METHODS}'
        )
    load_ms = (time.perf_counter() - started) * 1000.0

    title_bytes = None
    body_bytes = None
    if lexical_enabled:
        started = time.perf_counter()
        cur.execute(
            """
            CREATE INDEX title_tokens_bm25_idx
            ON bench.docs USING psql_bm25s (title_tokens)
            WITH (
                method = 'lucene',
                idf_method = 'lucene',
                consistency = 'manual',
                create_empty_token = true
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX body_tokens_bm25_idx
            ON bench.docs USING psql_bm25s (body_tokens)
            WITH (
                method = 'lucene',
                idf_method = 'lucene',
                consistency = 'manual',
                create_empty_token = true
            )
            """
        )
        index_build_ms = (time.perf_counter() - started) * 1000.0
    else:
        index_build_ms = 0.0
    cur.execute('ANALYZE bench.docs')
    vector_index_build_ms = None
    vector_index_bytes = None
    if vector_enabled and vector_source == VECTOR_SOURCE_VECTORCHORD_RQ:
        started = time.perf_counter()
        cur.execute(
            sql.SQL(
                """
                CREATE INDEX embedding_vchordrq_idx
                ON bench.docs USING vchordrq (embedding {opclass})
                """
            ).format(opclass=vector_opclass(vector_metric))
        )
        vector_index_build_ms = (time.perf_counter() - started) * 1000.0
        cur.execute(
            """
            SELECT pg_relation_size('bench.embedding_vchordrq_idx'::regclass)
            """
        )
        vector_index_bytes = cur.fetchone()[0]
    if lexical_enabled:
        cur.execute(
            """
            SELECT
                pg_relation_size('bench.title_tokens_bm25_idx'::regclass),
                pg_relation_size('bench.body_tokens_bm25_idx'::regclass)
            """
        )
        title_bytes, body_bytes = cur.fetchone()
    return {
        'load_ms': load_ms,
        'index_build_ms': index_build_ms,
        'title_index_bytes': title_bytes,
        'body_index_bytes': body_bytes,
        'indexed_documents': len(active_docs),
        'vector_source': vector_source,
        'vector_index_build_ms': vector_index_build_ms,
        'vector_index_bytes': vector_index_bytes,
        'bm25_indexes_enabled': lexical_enabled,
        'vector_enabled': vector_enabled,
        'vector_metric': vector_metric,
        'load_method': load_method,
    }


def vector_literal(values: tuple[float, ...]) -> str:
    return '[' + ','.join(f'{value:.9g}' for value in values) + ']'


def query_text(query: oracle.QuerySpec) -> str:
    return ' '.join(query.query_tokens)


def query_params(query: oracle.QuerySpec) -> dict[str, Any]:
    return {
        'query_text': query_text(query),
        'query_vector': list(query.query_vector),
        'query_embedding': vector_literal(query.query_vector),
        'title_weight': query.title_weight,
        'body_weight': query.body_weight,
        'bm25_weight': query.bm25_weight,
        'vector_weight': query.vector_weight,
        'year_start': query.year_start,
        'year_end': query.year_end,
        'category': query.category,
    }


def filter_sql(alias: str = 'd') -> sql.SQL:
    return sql.SQL(
        """
        (%(year_start)s::integer IS NULL OR {alias}.year >= %(year_start)s)
        AND (%(year_end)s::integer IS NULL OR {alias}.year < %(year_end)s)
        AND (%(category)s::text IS NULL OR {alias}.category = %(category)s)
        """
    ).format(alias=sql.Identifier(alias))


def bm25_fusion_sql(candidate_k: int) -> sql.Composed:
    return sql.SQL(
        """
        WITH hits AS (
            SELECT *
            FROM public.psql_bm25s_fusion_query(
                ARRAY[
                    'bench.title_tokens_bm25_idx'::regclass,
                    'bench.body_tokens_bm25_idx'::regclass
                ],
                %(query_text)s,
                ARRAY[
                    (%(title_weight)s::real * %(bm25_weight)s::real),
                    (%(body_weight)s::real * %(bm25_weight)s::real)
                ]::real[],
                %(k)s::int4,
                {candidate_k}::int4,
                NULL::real[]
            )
        )
        SELECT
            d.id,
            h.score
        FROM hits AS h
        JOIN bench.docs AS d ON d.ctid = h.ctid
        WHERE {filter_clause}
        ORDER BY h.score DESC, d.id
        LIMIT %(k)s
        """
    ).format(
        candidate_k=sql.Literal(candidate_k),
        filter_clause=filter_sql('d'),
    )


def sql_array_raw_value_expr(vector_metric: str) -> sql.SQL:
    metric = oracle.validate_vector_metric(vector_metric)
    if metric == 'cosine':
        return sql.SQL(
            """
            COALESCE(
                (
                    SELECT
                        SUM(
                            d.vector[i]::float8 *
                            q.query_vector[i]::float8
                        ) /
                        NULLIF(
                            SQRT(
                                SUM(
                                    d.vector[i]::float8 *
                                    d.vector[i]::float8
                                )
                            ) *
                            SQRT(
                                SUM(
                                    q.query_vector[i]::float8 *
                                    q.query_vector[i]::float8
                                )
                            ),
                            0.0
                        )
                    FROM generate_subscripts(d.vector, 1) AS s(i)
                ),
                0.0
            )::real
            """
        )
    if metric == 'ip':
        return sql.SQL(
            """
            COALESCE(
                (
                    SELECT SUM(
                        d.vector[i]::float8 *
                        q.query_vector[i]::float8
                    )
                    FROM generate_subscripts(d.vector, 1) AS s(i)
                ),
                0.0
            )::real
            """
        )
    return sql.SQL(
        """
        SQRT(
            COALESCE(
                (
                    SELECT SUM(
                        POWER(
                            d.vector[i]::float8 -
                            q.query_vector[i]::float8,
                            2
                        )
                    )
                    FROM generate_subscripts(d.vector, 1) AS s(i)
                ),
                0.0
            )
        )::real
        """
    )


def pgvector_raw_value_expr(vector_metric: str) -> sql.SQL:
    metric = oracle.validate_vector_metric(vector_metric)
    if metric == 'cosine':
        return sql.SQL(
            '((1.0 - (d.embedding <=> %(query_embedding)s::vector))::real)'
        )
    if metric == 'ip':
        return sql.SQL(
            '(((d.embedding <#> %(query_embedding)s::vector) * -1.0)::real)'
        )
    return sql.SQL('((d.embedding <-> %(query_embedding)s::vector)::real)')


def pgvector_order_expr(vector_metric: str) -> sql.SQL:
    metric = oracle.validate_vector_metric(vector_metric)
    if metric == 'cosine':
        return sql.SQL('(d.embedding <=> %(query_embedding)s::vector)')
    if metric == 'ip':
        return sql.SQL('(d.embedding <#> %(query_embedding)s::vector)')
    return sql.SQL('(d.embedding <-> %(query_embedding)s::vector)')


def vector_window_order(vector_metric: str) -> sql.SQL:
    if vector_direction(vector_metric) == 'higher_is_better':
        return sql.SQL('scored.raw_value DESC, scored.id')
    return sql.SQL('scored.raw_value ASC, scored.id')


def vector_candidate_expr(vector_metric: str) -> sql.Composed:
    return sql.SQL(
        """
        public.psql_bm25s_hybrid_candidate(
            'vector',
            scored.ctid,
            scored.raw_value,
            row_number() OVER (
                ORDER BY {window_order}
            )::int4,
            %(vector_weight)s::real,
            'minmax',
            {direction}
        )
        """
    ).format(
        window_order=vector_window_order(vector_metric),
        direction=sql.Literal(vector_direction(vector_metric)),
    )


def vector_candidates_sql(
    candidate_k: int,
    vector_metric: str,
) -> sql.Composed:
    return sql.SQL(
        """
        SELECT {candidate_expr} AS c
        FROM (
            SELECT
                d.ctid,
                d.id,
                {raw_value_expr} AS raw_value
            FROM bench.docs AS d
            CROSS JOIN (
                SELECT %(query_vector)s::real[] AS query_vector
            ) AS q
            WHERE {filter_clause}
        ) AS scored
        ORDER BY {window_order}
        LIMIT {candidate_k}
        """
    ).format(
        candidate_expr=vector_candidate_expr(vector_metric),
        raw_value_expr=sql_array_raw_value_expr(vector_metric),
        filter_clause=filter_sql('d'),
        window_order=vector_window_order(vector_metric),
        candidate_k=sql.Literal(candidate_k),
    )


def pgvector_candidates_sql(
    candidate_k: int,
    vector_metric: str,
) -> sql.Composed:
    return sql.SQL(
        """
        SELECT {candidate_expr} AS c
        FROM (
            SELECT
                d.ctid,
                d.id,
                {raw_value_expr} AS raw_value,
                {order_expr} AS order_value
            FROM bench.docs AS d
            WHERE {filter_clause}
        ) AS scored
        ORDER BY {index_order}
        LIMIT {candidate_k}
        """
    ).format(
        candidate_expr=vector_candidate_expr(vector_metric),
        raw_value_expr=pgvector_raw_value_expr(vector_metric),
        order_expr=pgvector_order_expr(vector_metric),
        filter_clause=filter_sql('d'),
        index_order=sql.SQL('scored.order_value ASC, scored.id'),
        candidate_k=sql.Literal(candidate_k),
    )


def vector_fusion_sql(
    candidate_k: int,
    vector_source: str,
    vector_metric: str,
) -> sql.Composed:
    vector_candidates = (
        pgvector_candidates_sql(candidate_k, vector_metric)
        if vector_source in (
            VECTOR_SOURCE_PGVECTOR_EXACT,
            VECTOR_SOURCE_VECTORCHORD_RQ,
        )
        else vector_candidates_sql(candidate_k, vector_metric)
    )
    return sql.SQL(
        """
        WITH vector_candidates AS (
            {vector_candidates}
        ),
        hits AS (
            SELECT *
            FROM public.psql_bm25s_hybrid_fuse_candidates(
                ARRAY(SELECT c FROM vector_candidates),
                %(k)s::int4,
                'score'
            )
        )
        SELECT
            d.id,
            h.score
        FROM hits AS h
        JOIN bench.docs AS d ON d.ctid = h.ctid
        ORDER BY h.score DESC, d.id
        LIMIT %(k)s
        """
    ).format(vector_candidates=vector_candidates)


def hybrid_score_sql(
    candidate_k: int,
    vector_source: str,
    vector_metric: str,
) -> sql.Composed:
    vector_candidates = (
        pgvector_candidates_sql(candidate_k, vector_metric)
        if vector_source in (
            VECTOR_SOURCE_PGVECTOR_EXACT,
            VECTOR_SOURCE_VECTORCHORD_RQ,
        )
        else vector_candidates_sql(candidate_k, vector_metric)
    )
    return sql.SQL(
        """
        WITH title_candidates AS (
            SELECT c
            FROM public.psql_bm25s_hybrid_bm25_candidates(
                'title',
                'bench.title_tokens_bm25_idx'::regclass,
                %(query_text)s,
                (%(title_weight)s::real * %(bm25_weight)s::real),
                {candidate_k}::int4,
                'minmax'
            ) AS c
            JOIN bench.docs AS d ON d.ctid = (c).ctid
            WHERE {filter_clause}
        ),
        body_candidates AS (
            SELECT c
            FROM public.psql_bm25s_hybrid_bm25_candidates(
                'body',
                'bench.body_tokens_bm25_idx'::regclass,
                %(query_text)s,
                (%(body_weight)s::real * %(bm25_weight)s::real),
                {candidate_k}::int4,
                'minmax'
            ) AS c
            JOIN bench.docs AS d ON d.ctid = (c).ctid
            WHERE {filter_clause}
        ),
        vector_candidates AS (
            {vector_candidates}
        ),
        hits AS (
            SELECT *
            FROM public.psql_bm25s_hybrid_fuse_candidates(
                ARRAY(
                    SELECT c FROM title_candidates
                    UNION ALL
                    SELECT c FROM body_candidates
                    UNION ALL
                    SELECT c FROM vector_candidates
                ),
                %(k)s::int4,
                'score'
            )
        )
        SELECT
            d.id,
            h.score
        FROM hits AS h
        JOIN bench.docs AS d ON d.ctid = h.ctid
        ORDER BY h.score DESC, d.id
        LIMIT %(k)s
        """
    ).format(
        candidate_k=sql.Literal(candidate_k),
        filter_clause=filter_sql('d'),
        vector_candidates=vector_candidates,
    )


def weighted_variant_sql(
    query: oracle.QuerySpec,
    candidate_k: int,
    vector_source: str,
    vector_metric: str,
) -> sql.Composed:
    lexical_enabled = oracle.has_lexical_component(query)
    vector_enabled = oracle.has_vector_component(query)
    if lexical_enabled and vector_enabled:
        return hybrid_score_sql(candidate_k, vector_source, vector_metric)
    if lexical_enabled:
        return bm25_fusion_sql(candidate_k)
    if vector_enabled:
        return vector_fusion_sql(candidate_k, vector_source, vector_metric)
    return sql.SQL(
        """
        SELECT d.id, 0.0::real AS score
        FROM bench.docs AS d
        WHERE false
        """
    )


def summarize_latencies(values: list[float]) -> dict[str, float | int]:
    return oracle.summarize_latencies(values)


def fetch_ids(
    cur: psycopg.Cursor[Any],
    query_sql: sql.Composed,
    query: oracle.QuerySpec,
) -> tuple[list[int], list[float]]:
    params = {
        **query_params(query),
        'k': query.k,
    }
    cur.execute(query_sql, params)
    rows = cur.fetchall()
    return [int(row[0]) for row in rows], [float(row[1]) for row in rows]


def quality_for_ids(
    exact: oracle.QueryResult,
    ids: list[int],
) -> dict[str, Any]:
    by_id = {hit.doc_id: hit for hit in exact.all_hits}
    hits = [by_id[doc_id] for doc_id in ids if doc_id in by_id]
    candidate = oracle.CandidateWindowResult(
        query_name=exact.query_name,
        candidate_k=len(ids),
        k=exact.k,
        hits=hits,
        candidate_ids=ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=0.0,
    )
    return oracle.quality_metrics(exact, candidate)


def aggregate_quality(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    return oracle.aggregate_quality(metrics)


def run_variant(
    cur: psycopg.Cursor[Any],
    variant_sql_factory: Callable[[oracle.QuerySpec], sql.Composed],
    queries: list[oracle.QuerySpec],
    exact_results: dict[str, oracle.QueryResult],
    repeats: int,
) -> dict[str, Any]:
    latencies: list[float] = []
    per_query: dict[str, Any] = {}
    metrics: list[dict[str, Any]] = []
    for query in queries:
        variant_sql = variant_sql_factory(query)
        first_ids: list[int] | None = None
        first_scores: list[float] | None = None
        for attempt in range(repeats):
            started = time.perf_counter()
            ids, scores = fetch_ids(cur, variant_sql, query)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies.append(elapsed_ms)
            if attempt == 0:
                first_ids = ids
                first_scores = scores
        assert first_ids is not None
        assert first_scores is not None
        quality = quality_for_ids(exact_results[query.name], first_ids)
        metrics.append(quality)
        per_query[query.name] = {
            'quality': quality,
            'ids': first_ids,
            'scores': [round(value, 8) for value in first_scores],
        }
    return {
        'query': summarize_latencies(latencies),
        'quality': aggregate_quality(metrics),
        'queries': per_query,
    }


def run_postgres_benchmark(
    conn: psycopg.Connection[Any],
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    exact_results: dict[str, oracle.QueryResult],
    candidate_ks: list[int],
    repeats: int,
    vector_source: str,
    vector_metric: str,
    load_method: str,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        setup = load_documents(
            cur,
            docs,
            queries,
            vector_source,
            vector_metric,
            load_method,
        )
        cur.execute(
            """
            SELECT extversion
            FROM pg_extension
            WHERE extname = 'psql_bm25s'
            """
        )
        extension_version = cur.fetchone()[0]
        variants: dict[str, Any] = {}
        bm25_variant_enabled = all(
            oracle.has_lexical_component(query)
            for query in queries
        )
        for candidate_k in candidate_ks:
            per_window: dict[str, Any] = {}
            if setup['bm25_indexes_enabled'] and bm25_variant_enabled:
                per_window['bm25_fusion'] = run_variant(
                    cur,
                    lambda _query, ck=candidate_k: bm25_fusion_sql(ck),
                    queries,
                    exact_results,
                    repeats,
                )
            per_window['hybrid_score_minmax'] = run_variant(
                cur,
                lambda query, ck=candidate_k: weighted_variant_sql(
                    query,
                    ck,
                    vector_source,
                    vector_metric,
                ),
                queries,
                exact_results,
                repeats,
            )
            variants[str(candidate_k)] = per_window
    return {
        'extension_version': extension_version,
        'setup': setup,
        'candidate_windows': variants,
    }


def load_dataset(args: argparse.Namespace) -> tuple[
    list[oracle.Document],
    list[oracle.QuerySpec],
    str,
    str,
]:
    return oracle.load_dataset_from_args(args)


def trim_postgres_detail(payload: dict[str, Any]) -> dict[str, Any]:
    oracle_section = payload.get('oracle')
    if isinstance(oracle_section, dict):
        oracle.trim_benchmark_detail(oracle_section)

    postgres = payload.get('postgres')
    if not isinstance(postgres, dict):
        return payload

    windows = postgres.get('candidate_windows')
    if not isinstance(windows, dict):
        return payload

    for window in windows.values():
        if not isinstance(window, dict):
            continue
        for variant in window.values():
            if isinstance(variant, dict):
                variant.pop('queries', None)
    return payload


def exact_results_payload(
    exact_results: dict[str, oracle.QueryResult],
    latencies_ms: list[float],
    include_queries: bool,
) -> dict[str, Any]:
    oracle_section: dict[str, Any] = {
        'query': oracle.summarize_latencies(latencies_ms),
    }
    if include_queries:
        oracle_section['queries'] = {
            query_name: {
                'hits': [oracle.hit_to_dict(hit) for hit in result.hits],
                'all_hit_count': len(result.all_hits),
            }
            for query_name, result in exact_results.items()
        }
    return {
        'build': {
            'oracle_prepare_ms': 0.0,
            'index_bytes': None,
        },
        'oracle': oracle_section,
        'candidate_windows': {},
    }


def compute_exact_results(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    vector_metric: str,
) -> tuple[dict[str, oracle.QueryResult], list[float]]:
    stats = oracle.build_bm25_stats(docs)
    exact_results: dict[str, oracle.QueryResult] = {}
    latencies_ms: list[float] = []
    for query in queries:
        result = oracle.exact_oracle(docs, query, stats, vector_metric)
        exact_results[query.name] = result
        latencies_ms.append(result.elapsed_ms)
    return exact_results, latencies_ms


def main() -> None:
    args = parse_args()
    candidate_ks = oracle.parse_candidate_ks(args.candidate_ks)
    docs, queries, dataset_name, vector_metric = load_dataset(args)

    if args.skip_oracle_candidates:
        exact_results, exact_latencies = compute_exact_results(
            docs,
            queries,
            vector_metric,
        )
        oracle_payload = exact_results_payload(
            exact_results,
            exact_latencies,
            include_queries=args.output_detail == 'full',
        )
    else:
        oracle_payload = oracle.run_benchmark(
            docs,
            queries,
            candidate_ks,
            repeats=args.repeats,
            vector_metric=vector_metric,
        )
        exact_results, _ = compute_exact_results(docs, queries, vector_metric)

    recreate_database(args.admin_dsn, args.database)
    benchmark_dsn = target_dsn(args.admin_dsn, args.database)
    try:
        with psycopg.connect(benchmark_dsn, autocommit=True) as conn:
            postgres_payload = run_postgres_benchmark(
                conn,
                docs,
                queries,
                exact_results,
                candidate_ks,
                repeats=args.repeats,
                vector_source=args.vector_source,
                vector_metric=vector_metric,
                load_method=args.load_method,
            )
    finally:
        if not args.keep_database:
            with psycopg.connect(args.admin_dsn, autocommit=True) as conn:
                with conn.cursor() as cur:
                    drop_database(cur, args.database)

    payload = {
        'run_id': str(uuid.uuid4()),
        'git_commit': oracle.run_git(['rev-parse', 'HEAD']),
        'branch': oracle.run_git(['branch', '--show-current']),
        'started_at': oracle.datetime.now(oracle.timezone.utc).isoformat(),
        'host': platform.node(),
        'platform': platform.platform(),
        'python': platform.python_version(),
        'dataset': oracle.dataset_payload(
            docs,
            queries,
            dataset_name,
            vector_metric,
        ),
        'engine': {
            'name': 'bm25v_postgres_comparison',
            'version': 'phase0',
            'parameters': {
                'candidate_ks': candidate_ks,
                'repeats': args.repeats,
                'seed': args.seed,
                'database': args.database,
                'vector_source': args.vector_source,
                'vector_metric': vector_metric,
                'output_detail': args.output_detail,
                'skip_oracle_candidates': args.skip_oracle_candidates,
                'load_method': args.load_method,
            },
        },
        'oracle': oracle_payload,
        'postgres': postgres_payload,
    }
    if args.output_detail == 'summary':
        payload = trim_postgres_detail(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + '\n', 'utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
