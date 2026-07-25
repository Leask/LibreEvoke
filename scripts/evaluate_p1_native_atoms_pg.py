#!/usr/bin/env python3
"""Evaluate a P1 atom surface through native II-42 SQL.

The default path evaluates a published model-backed generation.  The table
backend evaluates the same atom arrays directly from a PostgreSQL atom table,
which keeps large official surfaces out of the single-generation bytea
lifecycle while still using native database query execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ii42_plain_query import plain_text_to_raw_terms  # noqa: E402
from load_p1_atom_jsonl_to_pg import normalize_atom_row  # noqa: E402


DEFAULT_DSN = 'dbname=postgres'
DEFAULT_BASE_SCHEMA = 'ii42_beir15'
DEFAULT_P1_SCHEMA = 'ii42_p1'


@dataclass(frozen=True)
class QueryAtoms:
    query_id: str
    text: str
    atom_ids: list[int]
    atom_impacts: list[float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate P1 atom queries against a native II-42 index.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--index-regclass', default='')
    parser.add_argument('--doc-atom-table', required=True)
    parser.add_argument('--query-atoms-jsonl', type=Path, required=True)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument(
        '--semantic-backend',
        choices=(
            'model',
            'table',
            'postings',
            'postings_head',
            'generation_shards',
        ),
        default='model',
    )
    parser.add_argument('--ensure-atom-gin-index', action='store_true')
    parser.add_argument('--ensure-atom-postings-table', action='store_true')
    parser.add_argument('--ensure-atom-postings-head-table', action='store_true')
    parser.add_argument('--atom-index-tablespace', default='')
    parser.add_argument('--atom-postings-table', default='')
    parser.add_argument('--atom-postings-head-table', default='')
    parser.add_argument('--postings-head-size', type=int, default=128)
    parser.add_argument('--postings-head-atom-batch-size', type=int, default=512)
    parser.add_argument('--generation-table', default='ii42_p1.generations')
    parser.add_argument('--generation-ids', default='')
    parser.add_argument('--generation-id-file', type=Path)
    parser.add_argument('--query-mode', choices=('atom', 'hybrid'), default='atom')
    parser.add_argument('--bm25-index-regclass', default='')
    parser.add_argument('--docs-table', default='')
    parser.add_argument('--bm25-weight', type=float, default=0.10)
    parser.add_argument('--semantic-weight', type=float, default=0.90)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--fusion', default='score')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--query-id-field', default='id')
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--query-ids-file', type=Path)
    parser.add_argument('--dense-ranking-jsonl', type=Path)
    parser.add_argument('--relevance-trace-output-jsonl', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(value, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield value


def parse_query_atoms(
    path: Path,
    *,
    id_field: str,
) -> list[QueryAtoms]:
    queries: list[QueryAtoms] = []
    for row in read_jsonl(path):
        normalized = normalize_atom_row(
            row,
            allow_negative_impacts=True,
            id_field=id_field,
            default_source=1,
        )
        queries.append(
            QueryAtoms(
                query_id=normalized.doc_id,
                text=str(row.get('text') or ''),
                atom_ids=normalized.atom_ids,
                atom_impacts=normalized.atom_impacts,
            ),
        )
    return queries


def parse_doc_ids(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    doc_ids: list[str] = []
    for item in value:
        if isinstance(item, str):
            doc_ids.append(item)
        elif isinstance(item, dict):
            doc_id = item.get('doc_id') or item.get('id')
            if isinstance(doc_id, str):
                doc_ids.append(doc_id)
    return doc_ids


def read_query_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    query_ids = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            query_ids.add(stripped)
    return query_ids


def filter_query_atoms(
    queries: list[QueryAtoms],
    *,
    query_ids: set[str],
) -> list[QueryAtoms]:
    if not query_ids:
        return queries
    return [
        query
        for query in queries
        if query.query_id in query_ids
    ]


def load_dense_rankings(path: Path | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    rankings: dict[str, list[str]] = {}
    for row in read_jsonl(path):
        query_id = row.get('query_id') or row.get('id') or row.get('_id')
        if not isinstance(query_id, str):
            raise ValueError(f'{path}: dense ranking row missing query id')
        doc_ids = parse_doc_ids(row.get('doc_ids'))
        if not doc_ids:
            doc_ids = parse_doc_ids(row.get('ranking'))
        if not doc_ids:
            raise ValueError(f'{path}: dense ranking row has no doc ids')
        rankings[query_id] = doc_ids
    return rankings


def parse_generation_ids(
    *,
    generation_id_file: Path | None,
    generation_ids: str,
) -> list[str]:
    ids: list[str] = []
    if generation_ids:
        ids.extend(
            value.strip()
            for value in generation_ids.split(',')
            if value.strip()
        )
    if generation_id_file is not None:
        for line in generation_id_file.read_text(encoding='utf-8').splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith('#'):
                ids.append(stripped)
    seen: set[str] = set()
    unique_ids: list[str] = []
    for generation_id in ids:
        if generation_id in seen:
            continue
        seen.add(generation_id)
        unique_ids.append(generation_id)
    return unique_ids


def qident(*names: str) -> sql.Identifier:
    return sql.Identifier(*names)


def parse_relation(name: str) -> tuple[str, str]:
    parts = name.split('.')
    if len(parts) != 2 or not all(parts):
        raise ValueError(f'relation must be schema.table: {name}')
    return parts[0], parts[1]


def default_postings_relation(relation: str) -> str:
    schema, table = parse_relation(relation)
    suffix = f'{table[:46]}_postings'
    return f'{schema}.{suffix}'


def default_postings_doc_relation(postings_relation: str) -> str:
    schema, table = parse_relation(postings_relation)
    suffix = f'{table[:43]}_docs'
    return f'{schema}.{suffix}'


def default_postings_head_relation(postings_relation: str) -> str:
    schema, table = parse_relation(postings_relation)
    suffix = f'{table[:43]}_head'
    return f'{schema}.{suffix}'


def load_doc_ord_map(
    conn: psycopg.Connection[Any],
    relation: str,
) -> list[str]:
    schema, table = parse_relation(relation)
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_id
            FROM {}.{}
            ORDER BY doc_id
        """).format(qident(schema), qident(table)),
    ).fetchall()
    return [str(row[0]) for row in rows]


def load_qrels(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    dataset: str,
) -> dict[str, dict[str, float]]:
    rows = conn.execute(
        sql.SQL("""
            SELECT query_id, doc_id, score
            FROM {}.qrels
            WHERE dataset = %s
              AND score > 0
        """).format(qident(schema)),
        (dataset,),
    ).fetchall()
    qrels: dict[str, dict[str, float]] = {}
    for query_id, doc_id, score in rows:
        qrels.setdefault(str(query_id), {})[str(doc_id)] = float(score)
    return qrels


def query_native_index(
    conn: psycopg.Connection[Any],
    *,
    index_regclass: str,
    query: QueryAtoms,
    k: int,
) -> list[tuple[int, float]]:
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_ord, score
            FROM ii42_index_semantic_query_internal(
                {}::regclass,
                %s::int4[],
                %s::real[],
                %s
            )
            ORDER BY rank
        """).format(sql.Literal(index_regclass)),
        (query.atom_ids, query.atom_impacts, k),
    ).fetchall()
    return [(int(row[0]), float(row[1])) for row in rows]


def ensure_atom_gin_index(
    conn: psycopg.Connection[Any],
    *,
    index_tablespace: str,
    relation: str,
) -> str:
    schema, table = parse_relation(relation)
    index_name = f'{table[:46]}_atom_ids_gin_idx'
    tablespace_sql = (
        sql.SQL(' TABLESPACE {}').format(qident(index_tablespace))
        if index_tablespace else sql.SQL('')
    )
    conn.execute(
        sql.SQL(
            'CREATE INDEX IF NOT EXISTS {} ON {}.{} '
            'USING gin (atom_ids){}'
        ).format(
            qident(index_name),
            qident(schema),
            qident(table),
            tablespace_sql,
        ),
    )
    conn.execute(
        sql.SQL('ANALYZE {}.{}').format(qident(schema), qident(table)),
    )
    conn.commit()
    return f'{schema}.{index_name}'


def query_table_index(
    conn: psycopg.Connection[Any],
    *,
    relation: str,
    query: QueryAtoms,
    k: int,
) -> list[tuple[str, float]]:
    atom_schema, atom_table = parse_relation(relation)
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            candidate_docs AS MATERIALIZED (
                SELECT doc_id, atom_ids, atom_impacts
                FROM {}.{}
                WHERE atom_ids && %s::int4[]
            ),
            scored AS (
                SELECT
                    c.doc_id,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM candidate_docs c
                JOIN LATERAL unnest(c.atom_ids, c.atom_impacts)
                     AS p(atom_id, impact) ON true
                JOIN query_atoms q ON q.atom_id = p.atom_id
                GROUP BY c.doc_id
            )
            SELECT doc_id, score
            FROM scored
            ORDER BY score DESC, doc_id
            LIMIT %s
        """).format(qident(atom_schema), qident(atom_table)),
        (
            query.atom_ids,
            query.atom_impacts,
            query.atom_ids,
            k,
        ),
    ).fetchall()
    return [(str(row[0]), float(row[1])) for row in rows]


def query_table_hybrid(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
) -> list[str]:
    if not args.bm25_index_regclass:
        raise ValueError('--bm25-index-regclass is required in hybrid mode')
    if not args.docs_table:
        raise ValueError('--docs-table is required in hybrid mode')
    if not query.text:
        raise ValueError(f'query has no text for hybrid mode: {query.query_id}')
    if args.bm25_candidate_k <= 0 or args.semantic_candidate_k <= 0:
        raise ValueError('hybrid candidate k values must be positive')

    atom_schema, atom_table = parse_relation(args.doc_atom_table)
    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            candidate_docs AS MATERIALIZED (
                SELECT doc_id, atom_ids, atom_impacts
                FROM {}.{}
                WHERE atom_ids && %s::int4[]
            ),
            semantic_scored AS (
                SELECT
                    c.doc_id,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM candidate_docs c
                JOIN LATERAL unnest(c.atom_ids, c.atom_impacts)
                     AS p(atom_id, impact) ON true
                JOIN query_atoms q ON q.atom_id = p.atom_id
                GROUP BY c.doc_id
            ),
            semantic_ranked AS (
                SELECT
                    doc_id,
                    score,
                    row_number() OVER (
                        ORDER BY score DESC, doc_id
                    )::int4 AS rank
                FROM semantic_scored
                ORDER BY score DESC, doc_id
                LIMIT %s
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    d.ctid,
                    sr.score::real,
                    sr.rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM semantic_ranked sr
                JOIN {}.{} d ON d.doc_id = sr.doc_id
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            fused AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            )
            SELECT d.doc_id
            FROM fused f
            JOIN {}.{} d ON d.ctid = f.ctid
            ORDER BY f.score DESC, d.doc_id
        """).format(
            qident(atom_schema),
            qident(atom_table),
            qident(docs_schema),
            qident(docs_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            query.atom_ids,
            args.semantic_candidate_k,
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()
    return [str(row[0]) for row in rows]


def ensure_atom_postings_table(
    conn: psycopg.Connection[Any],
    *,
    atom_relation: str,
    postings_relation: str,
    tablespace: str,
) -> str:
    atom_schema, atom_table = parse_relation(atom_relation)
    postings_schema, postings_table = parse_relation(postings_relation)
    postings_doc_relation = default_postings_doc_relation(postings_relation)
    postings_doc_schema, postings_doc_table = parse_relation(
        postings_doc_relation,
    )
    exists = conn.execute(
        'SELECT to_regclass(%s) IS NOT NULL AND to_regclass(%s) IS NOT NULL',
        (postings_relation, postings_doc_relation),
    ).fetchone()
    conn.commit()
    if exists is not None and bool(exists[0]):
        return postings_relation

    table_space_sql = (
        sql.SQL(' TABLESPACE {}').format(qident(tablespace))
        if tablespace else sql.SQL('')
    )
    index_space_sql = (
        sql.SQL(' TABLESPACE {}').format(qident(tablespace))
        if tablespace else sql.SQL('')
    )
    index_name = f'{postings_table[:46]}_atom_id_idx'
    doc_ord_index_name = f'{postings_doc_table[:43]}_doc_ord_idx'
    with conn.transaction():
        conn.execute(
            sql.SQL('DROP TABLE IF EXISTS {}.{}').format(
                qident(postings_schema),
                qident(postings_table),
            ),
        )
        conn.execute(
            sql.SQL('DROP TABLE IF EXISTS {}.{}').format(
                qident(postings_doc_schema),
                qident(postings_doc_table),
            ),
        )
        conn.execute(
            sql.SQL("""
                CREATE UNLOGGED TABLE {}.{}{}
                AS
                SELECT
                    row_number() OVER (ORDER BY doc_id)::int4 - 1 AS doc_ord,
                    doc_id::text AS doc_id
                FROM {}.{}
                ORDER BY doc_id
            """).format(
                qident(postings_doc_schema),
                qident(postings_doc_table),
                table_space_sql,
                qident(atom_schema),
                qident(atom_table),
            ),
        )
        conn.execute(
            sql.SQL('CREATE UNIQUE INDEX {} ON {}.{} (doc_ord){}').format(
                qident(doc_ord_index_name),
                qident(postings_doc_schema),
                qident(postings_doc_table),
                index_space_sql,
            ),
        )
        conn.execute(
            sql.SQL("""
                CREATE UNLOGGED TABLE {}.{}{}
                AS
                SELECT
                    p.atom_id::int4 AS atom_id,
                    a.doc_ord::int4 AS doc_ord,
                    p.impact::real AS impact
                FROM (
                    SELECT
                        row_number() OVER (
                            ORDER BY doc_id
                        )::int4 - 1 AS doc_ord,
                        atom_ids,
                        atom_impacts
                    FROM {}.{}
                ) a
                CROSS JOIN LATERAL unnest(a.atom_ids, a.atom_impacts)
                     AS p(atom_id, impact)
                WHERE p.atom_id IS NOT NULL
            """).format(
                qident(postings_schema),
                qident(postings_table),
                table_space_sql,
                qident(atom_schema),
                qident(atom_table),
            ),
        )
        conn.execute(
            sql.SQL(
                'CREATE INDEX {} ON {}.{} (atom_id, doc_ord) '
                'INCLUDE (impact){}'
            ).format(
                qident(index_name),
                qident(postings_schema),
                qident(postings_table),
                index_space_sql,
            ),
        )
        conn.execute(
            sql.SQL('ANALYZE {}.{}').format(
                qident(postings_schema),
                qident(postings_table),
            ),
        )
        conn.execute(
            sql.SQL('ANALYZE {}.{}').format(
                qident(postings_doc_schema),
                qident(postings_doc_table),
            ),
        )
    return postings_relation


def query_postings_index(
    conn: psycopg.Connection[Any],
    *,
    postings_relation: str,
    query: QueryAtoms,
    k: int,
) -> list[tuple[str, float]]:
    postings_schema, postings_table = parse_relation(postings_relation)
    docs_schema, docs_table = parse_relation(
        default_postings_doc_relation(postings_relation),
    )
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            scored AS (
                SELECT
                    p.doc_ord,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM {}.{} p
                JOIN query_atoms q ON q.atom_id = p.atom_id
                GROUP BY p.doc_ord
            ),
            ranked AS (
                SELECT doc_ord, score
                FROM scored
                ORDER BY score DESC, doc_ord
                LIMIT %s
            )
            SELECT d.doc_id, r.score
            FROM ranked r
            JOIN {}.{} d ON d.doc_ord = r.doc_ord
            ORDER BY r.score DESC, d.doc_id
        """).format(
            qident(postings_schema),
            qident(postings_table),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            k,
        ),
    ).fetchall()
    return [(str(row[0]), float(row[1])) for row in rows]


def query_postings_hybrid(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    postings_relation: str,
    query: QueryAtoms,
) -> list[str]:
    if not args.bm25_index_regclass:
        raise ValueError('--bm25-index-regclass is required in hybrid mode')
    if not args.docs_table:
        raise ValueError('--docs-table is required in hybrid mode')
    if not query.text:
        raise ValueError(f'query has no text for hybrid mode: {query.query_id}')
    if args.bm25_candidate_k <= 0 or args.semantic_candidate_k <= 0:
        raise ValueError('hybrid candidate k values must be positive')

    postings_schema, postings_table = parse_relation(postings_relation)
    postings_doc_schema, postings_doc_table = parse_relation(
        default_postings_doc_relation(postings_relation),
    )
    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            semantic_scored AS (
                SELECT
                    p.doc_ord,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM {}.{} p
                JOIN query_atoms q ON q.atom_id = p.atom_id
                GROUP BY p.doc_ord
            ),
            semantic_ranked AS (
                SELECT
                    doc_ord,
                    score,
                    row_number() OVER (
                        ORDER BY score DESC, doc_ord
                    )::int4 AS rank
                FROM semantic_scored
                ORDER BY score DESC, doc_ord
                LIMIT %s
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    d.ctid,
                    sr.score::real,
                    sr.rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM semantic_ranked sr
                JOIN {}.{} m ON m.doc_ord = sr.doc_ord
                JOIN {}.{} d ON d.doc_id = m.doc_id
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            fused AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            )
            SELECT d.doc_id
            FROM fused f
            JOIN {}.{} d ON d.ctid = f.ctid
            ORDER BY f.score DESC, d.doc_id
        """).format(
            qident(postings_schema),
            qident(postings_table),
            qident(postings_doc_schema),
            qident(postings_doc_table),
            qident(docs_schema),
            qident(docs_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            args.semantic_candidate_k,
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()
    return [str(row[0]) for row in rows]


def ensure_atom_postings_head_table(
    conn: psycopg.Connection[Any],
    *,
    atom_batch_size: int,
    head_relation: str,
    head_size: int,
    postings_relation: str,
    tablespace: str,
) -> str:
    if head_size <= 0:
        raise ValueError('--postings-head-size must be positive')
    if atom_batch_size <= 0:
        raise ValueError('--postings-head-atom-batch-size must be positive')
    postings_schema, postings_table = parse_relation(postings_relation)
    head_schema, head_table = parse_relation(head_relation)
    expected_metadata = {'head_size': head_size, 'source': postings_relation}
    metadata_sql = json.dumps(expected_metadata, sort_keys=True)
    existing = conn.execute(
        """
        SELECT
            to_regclass(%s) IS NOT NULL,
            CASE
                WHEN to_regclass(%s) IS NULL THEN NULL
                ELSE obj_description(to_regclass(%s), 'pg_class')
            END
        """,
        (head_relation, head_relation, head_relation),
    ).fetchone()
    conn.commit()
    if (
        existing is not None
        and bool(existing[0])
        and existing[1] == metadata_sql
    ):
        return head_relation

    max_atom_row = conn.execute(
        sql.SQL('SELECT COALESCE(max(atom_id), -1) FROM {}.{}').format(
            qident(postings_schema),
            qident(postings_table),
        ),
    ).fetchone()
    max_atom_id = int(max_atom_row[0]) if max_atom_row is not None else -1
    conn.commit()
    if max_atom_id < 0:
        raise ValueError(f'postings table has no atoms: {postings_relation}')

    table_space_sql = (
        sql.SQL(' TABLESPACE {}').format(qident(tablespace))
        if tablespace else sql.SQL('')
    )
    index_space_sql = (
        sql.SQL(' TABLESPACE {}').format(qident(tablespace))
        if tablespace else sql.SQL('')
    )
    index_name = f'{head_table[:48]}_atom_idx'
    with conn.transaction():
        conn.execute(
            sql.SQL('DROP TABLE IF EXISTS {}.{}').format(
                qident(head_schema),
                qident(head_table),
            ),
        )
        conn.execute(
            sql.SQL("""
                CREATE UNLOGGED TABLE {}.{} (
                    atom_id int4 NOT NULL,
                    doc_ord int4 NOT NULL,
                    impact real NOT NULL
                ){}
            """).format(
                qident(head_schema),
                qident(head_table),
                table_space_sql,
            ),
        )

    for batch_start in range(0, max_atom_id + 1, atom_batch_size):
        batch_end = min(batch_start + atom_batch_size, max_atom_id + 1)
        with conn.transaction():
            conn.execute(
                sql.SQL("""
                    INSERT INTO {}.{} (atom_id, doc_ord, impact)
                    SELECT atom_id, doc_ord, impact
                    FROM (
                        SELECT
                            atom_id,
                            doc_ord,
                            impact,
                            row_number() OVER (
                                PARTITION BY atom_id
                                ORDER BY impact DESC, doc_ord
                            ) AS rn
                        FROM {}.{}
                        WHERE atom_id >= %s
                          AND atom_id < %s
                    ) ranked
                    WHERE rn <= %s
                """).format(
                    qident(head_schema),
                    qident(head_table),
                    qident(postings_schema),
                    qident(postings_table),
                ),
                (batch_start, batch_end, head_size),
            )
        print(json.dumps({
            'batch_end': batch_end,
            'batch_start': batch_start,
            'head_relation': head_relation,
            'max_atom_id': max_atom_id,
            'stage': 'postings_head_batch',
        }, sort_keys=True), flush=True)

    with conn.transaction():
        conn.execute(
            sql.SQL(
                'CREATE INDEX {} ON {}.{} (atom_id, doc_ord) '
                'INCLUDE (impact){}'
            ).format(
                qident(index_name),
                qident(head_schema),
                qident(head_table),
                index_space_sql,
            ),
        )
        conn.execute(
            sql.SQL('COMMENT ON TABLE {}.{} IS {}').format(
                qident(head_schema),
                qident(head_table),
                sql.Literal(metadata_sql),
            ),
        )
        conn.execute(
            sql.SQL('ANALYZE {}.{}').format(
                qident(head_schema),
                qident(head_table),
            ),
        )
    return head_relation


def query_postings_head_index(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    head_relation: str,
    postings_relation: str,
    query: QueryAtoms,
) -> list[tuple[str, float]]:
    atom_schema, atom_table = parse_relation(args.doc_atom_table)
    head_schema, head_table = parse_relation(head_relation)
    docs_schema, docs_table = parse_relation(
        default_postings_doc_relation(postings_relation),
    )
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            candidate_docs AS MATERIALIZED (
                SELECT
                    h.doc_ord,
                    sum(q.query_weight * h.impact)::float8 AS head_score
                FROM {}.{} h
                JOIN query_atoms q ON q.atom_id = h.atom_id
                GROUP BY h.doc_ord
                ORDER BY head_score DESC, h.doc_ord
                LIMIT %s
            ),
            candidate_doc_ids AS MATERIALIZED (
                SELECT c.doc_ord, d.doc_id
                FROM candidate_docs c
                JOIN {}.{} d ON d.doc_ord = c.doc_ord
            ),
            semantic_scored AS (
                SELECT
                    c.doc_id,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM candidate_doc_ids c
                JOIN {}.{} a ON a.doc_id = c.doc_id
                JOIN LATERAL unnest(a.atom_ids, a.atom_impacts)
                     AS p(atom_id, impact) ON true
                JOIN query_atoms q ON q.atom_id = p.atom_id
                GROUP BY c.doc_id
            )
            SELECT doc_id, score
            FROM semantic_scored
            ORDER BY score DESC, doc_id
            LIMIT %s
        """).format(
            qident(head_schema),
            qident(head_table),
            qident(docs_schema),
            qident(docs_table),
            qident(atom_schema),
            qident(atom_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            args.semantic_candidate_k,
            args.k,
        ),
    ).fetchall()
    return [(str(row[0]), float(row[1])) for row in rows]


def query_postings_head_hybrid(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    head_relation: str,
    postings_relation: str,
    query: QueryAtoms,
) -> list[str]:
    if not args.bm25_index_regclass:
        raise ValueError('--bm25-index-regclass is required in hybrid mode')
    if not args.docs_table:
        raise ValueError('--docs-table is required in hybrid mode')
    if not query.text:
        raise ValueError(f'query has no text for hybrid mode: {query.query_id}')
    if args.bm25_candidate_k <= 0 or args.semantic_candidate_k <= 0:
        raise ValueError('hybrid candidate k values must be positive')

    atom_schema, atom_table = parse_relation(args.doc_atom_table)
    head_schema, head_table = parse_relation(head_relation)
    map_schema, map_table = parse_relation(
        default_postings_doc_relation(postings_relation),
    )
    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            candidate_docs AS MATERIALIZED (
                SELECT
                    h.doc_ord,
                    sum(q.query_weight * h.impact)::float8 AS head_score
                FROM {}.{} h
                JOIN query_atoms q ON q.atom_id = h.atom_id
                GROUP BY h.doc_ord
                ORDER BY head_score DESC, h.doc_ord
                LIMIT %s
            ),
            candidate_doc_ids AS MATERIALIZED (
                SELECT c.doc_ord, m.doc_id
                FROM candidate_docs c
                JOIN {}.{} m ON m.doc_ord = c.doc_ord
            ),
            semantic_scored AS (
                SELECT
                    c.doc_id,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM candidate_doc_ids c
                JOIN {}.{} a ON a.doc_id = c.doc_id
                JOIN LATERAL unnest(a.atom_ids, a.atom_impacts)
                     AS p(atom_id, impact) ON true
                JOIN query_atoms q ON q.atom_id = p.atom_id
                GROUP BY c.doc_id
            ),
            semantic_ranked AS (
                SELECT
                    doc_id,
                    score,
                    row_number() OVER (
                        ORDER BY score DESC, doc_id
                    )::int4 AS rank
                FROM semantic_scored
                ORDER BY score DESC, doc_id
                LIMIT %s
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    d.ctid,
                    sr.score::real,
                    sr.rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM semantic_ranked sr
                JOIN {}.{} d ON d.doc_id = sr.doc_id
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            fused AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            )
            SELECT d.doc_id
            FROM fused f
            JOIN {}.{} d ON d.ctid = f.ctid
            ORDER BY f.score DESC, d.doc_id
        """).format(
            qident(head_schema),
            qident(head_table),
            qident(map_schema),
            qident(map_table),
            qident(atom_schema),
            qident(atom_table),
            qident(docs_schema),
            qident(docs_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            args.semantic_candidate_k,
            args.semantic_candidate_k,
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()
    return [str(row[0]) for row in rows]


def query_generation_shards_index(
    conn: psycopg.Connection[Any],
    *,
    generation_ids: list[str],
    generation_table: str,
    k: int,
    query: QueryAtoms,
) -> list[tuple[str, float]]:
    if not generation_ids:
        raise ValueError('generation_shards backend requires generation ids')
    if k <= 0:
        raise ValueError('generation shard k must be positive')

    best_scores: dict[str, float] = {}
    for generation_id in generation_ids:
        rows = conn.execute(
            sql.SQL("""
                SELECT doc_id, score
                FROM ii42_evidence_atom_query_by_id_with_ids(
                    {}::regclass,
                    %s,
                    %s::int4[],
                    %s::real[],
                    %s
                )
                WHERE doc_id IS NOT NULL
            """).format(sql.Literal(generation_table)),
            (
                generation_id,
                query.atom_ids,
                query.atom_impacts,
                k,
            ),
        ).fetchall()
        for doc_id, score in rows:
            doc_key = str(doc_id)
            score_value = float(score)
            previous = best_scores.get(doc_key)
            if previous is None or score_value > previous:
                best_scores[doc_key] = score_value

    return sorted(
        best_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )[:k]


def ensure_temp_semantic_hits(conn: psycopg.Connection[Any]) -> None:
    conn.execute("""
        CREATE TEMP TABLE IF NOT EXISTS m603_semantic_hits (
            doc_id text PRIMARY KEY,
            score real NOT NULL,
            rank int4 NOT NULL
        ) ON COMMIT PRESERVE ROWS
    """)


def load_temp_semantic_hits(
    conn: psycopg.Connection[Any],
    rows: list[tuple[str, float]],
) -> None:
    conn.execute('TRUNCATE m603_semantic_hits')
    with conn.cursor() as cur:
        with cur.copy(
            'COPY m603_semantic_hits (doc_id, score, rank) FROM STDIN',
        ) as copy:
            for rank, (doc_id, score) in enumerate(rows, start=1):
                copy.write_row((doc_id, float(score), rank))


def fuse_temp_semantic_with_bm25(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
) -> list[str]:
    if not args.bm25_index_regclass:
        raise ValueError('--bm25-index-regclass is required in hybrid mode')
    if not args.docs_table:
        raise ValueError('--docs-table is required in hybrid mode')
    if not query.text:
        raise ValueError(f'query has no text for hybrid mode: {query.query_id}')
    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    d.ctid,
                    s.score,
                    s.rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM m603_semantic_hits s
                JOIN {}.{} d ON d.doc_id = s.doc_id
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            fused AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            )
            SELECT d.doc_id
            FROM fused f
            JOIN {}.{} d ON d.ctid = f.ctid
            ORDER BY f.score DESC, d.doc_id
        """).format(
            qident(docs_schema),
            qident(docs_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()
    return [str(row[0]) for row in rows]


def query_generation_shards_hybrid(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    generation_ids: list[str],
    generation_table: str,
    query: QueryAtoms,
) -> list[str]:
    semantic_rows = query_generation_shards_index(
        conn,
        generation_ids=generation_ids,
        generation_table=generation_table,
        k=args.semantic_candidate_k,
        query=query,
    )
    load_temp_semantic_hits(conn, semantic_rows)
    return fuse_temp_semantic_with_bm25(conn, args=args, query=query)


def query_native_hybrid(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
    doc_ord_map_table: str,
) -> list[str]:
    if not args.bm25_index_regclass:
        raise ValueError('--bm25-index-regclass is required in hybrid mode')
    if not args.docs_table:
        raise ValueError('--docs-table is required in hybrid mode')
    if not query.text:
        raise ValueError(f'query has no text for hybrid mode: {query.query_id}')
    if args.bm25_candidate_k <= 0 or args.semantic_candidate_k <= 0:
        raise ValueError('hybrid candidate k values must be positive')

    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH semantic_hits AS (
                SELECT q.rank, q.score, d.doc_ctid
                FROM ii42_index_semantic_query_internal(
                    {}::regclass,
                    %s::int4[],
                    %s::real[],
                    %s
                ) AS q
                JOIN {} d ON d.doc_ord = q.doc_ord
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    sh.doc_ctid,
                    sh.score::real,
                    sh.rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM semantic_hits sh
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            fused AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            )
            SELECT d.doc_id
            FROM fused f
            JOIN {}.{} d ON d.ctid = f.ctid
            ORDER BY f.score DESC, d.doc_id
        """).format(
            sql.Literal(args.index_regclass),
            qident('pg_temp', doc_ord_map_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            args.semantic_candidate_k,
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()
    return [str(row[0]) for row in rows]


def prepare_hybrid_doc_ord_map(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
) -> str:
    if not args.docs_table:
        raise ValueError('--docs-table is required in hybrid mode')
    docs_schema, docs_table = parse_relation(args.docs_table)
    atom_schema, atom_table = parse_relation(args.doc_atom_table)
    temp_table = f'ii42_doc_ord_{safe_temp_suffix(args.dataset)}'
    conn.execute(
        sql.SQL('DROP TABLE IF EXISTS {}').format(
            qident('pg_temp', temp_table),
        ),
    )
    conn.execute(
        sql.SQL("""
            CREATE TEMP TABLE {} ON COMMIT DROP AS
            SELECT
                row_number() OVER (ORDER BY a.doc_id)::int4 - 1 AS doc_ord,
                d.ctid AS doc_ctid
            FROM {}.{} a
            JOIN {}.{} d ON d.doc_id = a.doc_id
            ORDER BY a.doc_id
        """).format(
            qident('pg_temp', temp_table),
            qident(atom_schema),
            qident(atom_table),
            qident(docs_schema),
            qident(docs_table),
        ),
    )
    conn.execute(
        sql.SQL('CREATE INDEX ON {} (doc_ord)').format(
            qident('pg_temp', temp_table),
        ),
    )
    conn.execute(
        sql.SQL('ANALYZE {}').format(qident('pg_temp', temp_table)),
    )
    return temp_table


def safe_temp_suffix(value: str) -> str:
    chars = [
        char.lower() if char.isalnum() else '_'
        for char in value
    ]
    suffix = ''.join(chars).strip('_')
    return suffix[:48] or 'dataset'


def dcg(relevance: list[float]) -> float:
    total = 0.0
    for offset, rel in enumerate(relevance, start=2):
        total += (math.pow(2.0, rel) - 1.0) / math.log2(offset)
    return total


def metrics_for_query(
    ranked_docs: list[str],
    qrels: dict[str, float],
    *,
    candidate_k: int,
) -> dict[str, float]:
    if not qrels:
        return {
            'candidate_upper_bound': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        }

    rel_count = len(qrels)
    top10_rels = [qrels.get(doc_id, 0.0) for doc_id in ranked_docs[:10]]
    ideal_rels = sorted(qrels.values(), reverse=True)[:10]
    ideal = dcg(ideal_rels)
    ndcg = dcg(top10_rels) / ideal if ideal > 0.0 else 0.0

    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_docs[:100], start=1):
        if doc_id in qrels:
            hits += 1
            precision_sum += hits / rank
    average_precision = precision_sum / rel_count if rel_count else 0.0

    recall = hits / rel_count if rel_count else 0.0
    reciprocal = 0.0
    for rank, doc_id in enumerate(ranked_docs[:20], start=1):
        if doc_id in qrels:
            reciprocal = 1.0 / rank
            break

    candidate_hits = sum(1 for doc_id in ranked_docs[:candidate_k] if doc_id in qrels)
    candidate_upper_bound = candidate_hits / rel_count if rel_count else 0.0
    return {
        'candidate_upper_bound': candidate_upper_bound,
        'map_at_100': average_precision,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': ndcg,
        'recall_at_100': recall,
    }


def overlap_at_100(
    ranked_docs: list[str],
    dense_rankings: dict[str, list[str]],
    query_id: str,
) -> float | None:
    dense_docs = dense_rankings.get(query_id)
    if not dense_docs:
        return None
    left = set(ranked_docs[:100])
    right = set(dense_docs[:100])
    return len(left & right) / 100.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError('percentile requires at least one value')
    if not 0.0 <= quantile <= 1.0:
        raise ValueError('quantile must be in [0, 1]')
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(
        ordered[lower] * (1.0 - fraction)
        + ordered[upper] * fraction
    )


def latency_summary_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            'mean': 0.0,
            'p50': 0.0,
            'p95': 0.0,
            'p99': 0.0,
            'minimum': 0.0,
            'maximum': 0.0,
        }
    return {
        'mean': mean(values),
        'p50': percentile(values, 0.50),
        'p95': percentile(values, 0.95),
        'p99': percentile(values, 0.99),
        'minimum': min(values),
        'maximum': max(values),
    }


def relation_storage(
    conn: psycopg.Connection[Any],
    relation: str,
) -> dict[str, int]:
    row = conn.execute(
        """
        SELECT
            pg_relation_size(%s::regclass),
            pg_indexes_size(%s::regclass),
            pg_total_relation_size(%s::regclass)
        """,
        (relation, relation, relation),
    ).fetchone()
    if row is None:
        raise ValueError(f'missing relation storage row: {relation}')
    return {
        'heap_bytes': int(row[0]),
        'index_bytes': int(row[1]),
        'total_bytes': int(row[2]),
    }


def query_set_identity(query_rows: list[dict[str, Any]]) -> dict[str, Any]:
    query_ids = sorted(str(row['query_id']) for row in query_rows)
    digest = hashlib.sha256()
    for query_id in query_ids:
        digest.update(query_id.encode('utf-8'))
        digest.update(b'\0')
    return {
        'query_count': len(query_ids),
        'query_ids_sha256': digest.hexdigest(),
    }


def relevance_trace_row(
    *,
    query_id: str,
    ranked_docs: list[str],
    qrels: dict[str, float],
) -> dict[str, Any]:
    ranks = {
        doc_id: rank
        for rank, doc_id in enumerate(ranked_docs, start=1)
        if doc_id in qrels
    }
    return {
        'candidate_count': len(ranked_docs),
        'query_id': query_id,
        'relevant_docs': [
            {
                'doc_id': doc_id,
                'grade': float(grade),
                'rank': ranks.get(doc_id),
            }
            for doc_id, grade in sorted(qrels.items())
        ],
    }


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    temporary.replace(path)


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# P1 Native Atom Evaluation',
        '',
        f"- Dataset: `{payload['dataset']}`",
        f"- Index: `{payload['index_regclass']}`",
        f"- Query mode: `{payload.get('query_mode', 'atom')}`",
        f"- Query count: `{summary['query_count']}`",
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key in (
        'ndcg_at_10',
        'map_at_100',
        'recall_at_100',
        'mrr_at_20',
        'dense_overlap_at_100',
        'candidate_upper_bound',
    ):
        value = summary.get(key)
        if value is None:
            lines.append(f'| `{key}` | - |')
        else:
            lines.append(f'| `{key}` | {float(value):.6f} |')
    latency = summary.get('query_latency_ms')
    if isinstance(latency, dict):
        lines.extend([
            '',
            '## Indexed Query Latency',
            '',
            f"- Mean: `{float(latency['mean']):.3f} ms`",
            f"- p50: `{float(latency['p50']):.3f} ms`",
            f"- p95: `{float(latency['p95']):.3f} ms`",
            f"- p99: `{float(latency['p99']):.3f} ms`",
        ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.k <= 0:
        raise ValueError('--k must be positive')
    if args.semantic_backend == 'model' and not args.index_regclass:
        raise ValueError('--index-regclass is required for model backend')
    if args.query_mode == 'hybrid':
        if args.bm25_weight < 0.0 or args.semantic_weight < 0.0:
            raise ValueError('hybrid weights must be nonnegative')
    started = time.monotonic()
    queries = parse_query_atoms(
        args.query_atoms_jsonl,
        id_field=args.query_id_field,
    )
    queries = filter_query_atoms(
        queries,
        query_ids=read_query_ids(args.query_ids_file),
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]
    dense_rankings = load_dense_rankings(args.dense_ranking_jsonl)
    generation_ids = parse_generation_ids(
        generation_id_file=args.generation_id_file,
        generation_ids=args.generation_ids,
    )
    postings_relation = (
        args.atom_postings_table
        or default_postings_relation(args.doc_atom_table)
    )
    postings_head_relation = (
        args.atom_postings_head_table
        or default_postings_head_relation(postings_relation)
    )

    query_rows: list[dict[str, Any]] = []
    relevance_trace_rows: list[dict[str, Any]] = []
    query_latencies_ms: list[float] = []
    native_storage: dict[str, Any] | None = None
    with psycopg.connect(args.dsn) as conn:
        if args.semantic_backend == 'generation_shards':
            if not generation_ids:
                raise ValueError(
                    'generation_shards backend requires --generation-ids '
                    'or --generation-id-file'
                )
            generation_schema, generation_table_name = parse_relation(
                args.generation_table,
            )
            missing_ids = conn.execute(
                sql.SQL("""
                    SELECT wanted.generation_id
                    FROM unnest(%s::text[]) AS wanted(generation_id)
                    LEFT JOIN {}.{} g USING (generation_id)
                    WHERE g.generation_id IS NULL
                    ORDER BY wanted.generation_id
                """).format(
                    qident(generation_schema),
                    qident(generation_table_name),
                ),
                (generation_ids,),
            ).fetchall()
            if missing_ids:
                missing = ', '.join(str(row[0]) for row in missing_ids)
                raise ValueError(f'missing generation shards: {missing}')
            if args.query_mode == 'hybrid':
                ensure_temp_semantic_hits(conn)
        if args.semantic_backend == 'table' and args.ensure_atom_gin_index:
            ensure_atom_gin_index(
                conn,
                index_tablespace=args.atom_index_tablespace,
                relation=args.doc_atom_table,
            )
        if args.semantic_backend == 'postings':
            if args.ensure_atom_postings_table:
                ensure_atom_postings_table(
                    conn,
                    atom_relation=args.doc_atom_table,
                    postings_relation=postings_relation,
                    tablespace=args.atom_index_tablespace,
                )
            elif conn.execute(
                'SELECT to_regclass(%s) IS NOT NULL',
                (postings_relation,),
            ).fetchone()[0] is not True:
                raise ValueError(
                    'postings backend requires --ensure-atom-postings-table '
                    f'or an existing postings table: {postings_relation}'
                )
        if args.semantic_backend == 'postings_head':
            if (
                args.ensure_atom_postings_table
                or args.ensure_atom_postings_head_table
            ):
                ensure_atom_postings_table(
                    conn,
                    atom_relation=args.doc_atom_table,
                    postings_relation=postings_relation,
                    tablespace=args.atom_index_tablespace,
                )
            if args.ensure_atom_postings_head_table:
                ensure_atom_postings_head_table(
                    conn,
                    atom_batch_size=args.postings_head_atom_batch_size,
                    head_relation=postings_head_relation,
                    head_size=args.postings_head_size,
                    postings_relation=postings_relation,
                    tablespace=args.atom_index_tablespace,
                )
            elif conn.execute(
                'SELECT to_regclass(%s) IS NOT NULL',
                (postings_head_relation,),
            ).fetchone()[0] is not True:
                raise ValueError(
                    'postings_head backend requires '
                    '--ensure-atom-postings-head-table or an existing head '
                    f'table: {postings_head_relation}'
                )
        if args.semantic_backend in {'postings', 'postings_head'}:
            docs_relation = default_postings_doc_relation(postings_relation)
            postings_storage = relation_storage(conn, postings_relation)
            docs_storage = relation_storage(conn, docs_relation)
            native_storage = {
                'documents': docs_storage,
                'postings': postings_storage,
                'total_bytes': (
                    docs_storage['total_bytes']
                    + postings_storage['total_bytes']
                ),
            }
        hybrid_doc_ord_map = (
            prepare_hybrid_doc_ord_map(conn, args=args)
            if (
                args.semantic_backend == 'model'
                and args.query_mode == 'hybrid'
            ) else ''
        )
        doc_ord_map = (
            load_doc_ord_map(conn, args.doc_atom_table)
            if (
                args.semantic_backend == 'model'
                and args.query_mode == 'atom'
            ) else []
        )
        qrels = load_qrels(
            conn,
            schema=args.base_schema,
            dataset=args.dataset,
        )
        for query in queries:
            if query.query_id not in qrels:
                continue
            query_started_ns = time.perf_counter_ns()
            if (
                args.semantic_backend == 'generation_shards'
                and args.query_mode == 'hybrid'
            ):
                ranked_docs = query_generation_shards_hybrid(
                    conn,
                    args=args,
                    generation_ids=generation_ids,
                    generation_table=args.generation_table,
                    query=query,
                )
            elif args.semantic_backend == 'generation_shards':
                generation_rows = query_generation_shards_index(
                    conn,
                    generation_ids=generation_ids,
                    generation_table=args.generation_table,
                    k=args.k,
                    query=query,
                )
                ranked_docs = [doc_id for doc_id, _score in generation_rows]
            elif (
                args.semantic_backend == 'postings_head'
                and args.query_mode == 'hybrid'
            ):
                ranked_docs = query_postings_head_hybrid(
                    conn,
                    args=args,
                    head_relation=postings_head_relation,
                    postings_relation=postings_relation,
                    query=query,
                )
            elif args.semantic_backend == 'postings_head':
                head_rows = query_postings_head_index(
                    conn,
                    args=args,
                    head_relation=postings_head_relation,
                    postings_relation=postings_relation,
                    query=query,
                )
                ranked_docs = [doc_id for doc_id, _score in head_rows]
            elif args.semantic_backend == 'postings' and args.query_mode == 'hybrid':
                ranked_docs = query_postings_hybrid(
                    conn,
                    args=args,
                    postings_relation=postings_relation,
                    query=query,
                )
            elif args.semantic_backend == 'postings':
                postings_rows = query_postings_index(
                    conn,
                    postings_relation=postings_relation,
                    query=query,
                    k=args.k,
                )
                ranked_docs = [doc_id for doc_id, _score in postings_rows]
            elif args.semantic_backend == 'table' and args.query_mode == 'hybrid':
                ranked_docs = query_table_hybrid(
                    conn,
                    args=args,
                    query=query,
                )
            elif args.semantic_backend == 'table':
                table_rows = query_table_index(
                    conn,
                    relation=args.doc_atom_table,
                    query=query,
                    k=args.k,
                )
                ranked_docs = [doc_id for doc_id, _score in table_rows]
            elif args.query_mode == 'hybrid':
                ranked_docs = query_native_hybrid(
                    conn,
                    args=args,
                    query=query,
                    doc_ord_map_table=hybrid_doc_ord_map,
                )
            else:
                native_rows = query_native_index(
                    conn,
                    index_regclass=args.index_regclass,
                    query=query,
                    k=args.k,
                )
                ranked_docs = [
                    doc_ord_map[doc_ord]
                    for doc_ord, _score in native_rows
                    if 0 <= doc_ord < len(doc_ord_map)
                ]
            query_elapsed_ms = (
                time.perf_counter_ns() - query_started_ns
            ) / 1.0e6
            query_latencies_ms.append(query_elapsed_ms)
            metrics = metrics_for_query(
                ranked_docs,
                qrels[query.query_id],
                candidate_k=args.k,
            )
            dense_overlap = overlap_at_100(
                ranked_docs,
                dense_rankings,
                query.query_id,
            )
            metrics['dense_overlap_at_100'] = dense_overlap
            if args.relevance_trace_output_jsonl is not None:
                relevance_trace_rows.append(
                    relevance_trace_row(
                        query_id=query.query_id,
                        ranked_docs=ranked_docs,
                        qrels=qrels[query.query_id],
                    ),
                )
            query_rows.append({
                'candidate_count': len(ranked_docs),
                'metrics': metrics,
                'query_latency_ms': query_elapsed_ms,
                'query_id': query.query_id,
            })

    metric_names = [
        'candidate_upper_bound',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    ]
    summary = {
        key: mean([
            float(row['metrics'][key])
            for row in query_rows
        ])
        for key in metric_names
    }
    overlap_values = [
        row['metrics']['dense_overlap_at_100']
        for row in query_rows
        if row['metrics']['dense_overlap_at_100'] is not None
    ]
    summary['dense_overlap_at_100'] = (
        mean([float(value) for value in overlap_values])
        if overlap_values else None
    )
    summary['query_latency_ms'] = latency_summary_ms(query_latencies_ms)
    summary['elapsed_s'] = time.monotonic() - started
    summary['query_count'] = len(query_rows)
    summary['query_ids_sha256'] = query_set_identity(
        query_rows,
    )['query_ids_sha256']
    if args.relevance_trace_output_jsonl is not None:
        write_jsonl_atomic(
            args.relevance_trace_output_jsonl,
            relevance_trace_rows,
        )

    return {
        'base_schema': args.base_schema,
        'atom_index_tablespace': args.atom_index_tablespace or None,
        'atom_postings_table': (
            postings_relation if args.semantic_backend == 'postings' else None
        ),
        'atom_postings_doc_table': (
            default_postings_doc_relation(postings_relation)
            if args.semantic_backend in {'postings', 'postings_head'} else None
        ),
        'atom_postings_head_table': (
            postings_head_relation
            if args.semantic_backend == 'postings_head' else None
        ),
        'bm25_index_regclass': args.bm25_index_regclass or None,
        'bm25_weight': args.bm25_weight,
        'dataset': args.dataset,
        'doc_atom_table': args.doc_atom_table,
        'docs_table': args.docs_table or None,
        'index_regclass': args.index_regclass,
        'k': args.k,
        'query_mode': args.query_mode,
        'query_atoms_jsonl': str(args.query_atoms_jsonl),
        'query_ids_file': (
            str(args.query_ids_file) if args.query_ids_file else None
        ),
        'relevance_trace_output_jsonl': (
            str(args.relevance_trace_output_jsonl)
            if args.relevance_trace_output_jsonl else None
        ),
        'query_set': query_set_identity(query_rows),
        'query_rows': query_rows,
        'semantic_backend': args.semantic_backend,
        'semantic_weight': args.semantic_weight,
        'generation_table': (
            args.generation_table
            if args.semantic_backend == 'generation_shards' else None
        ),
        'generation_ids': (
            generation_ids
            if args.semantic_backend == 'generation_shards' else None
        ),
        'postings_head_size': (
            args.postings_head_size
            if args.semantic_backend == 'postings_head' else None
        ),
        'native_storage': native_storage,
        'summary': summary,
    }


def main() -> int:
    args = parse_args()
    payload = evaluate(args)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    if args.output_md is not None:
        render_markdown(args.output_md, payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
