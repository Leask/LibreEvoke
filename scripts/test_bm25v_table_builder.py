#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

import test_bm25v_postgres_diagnostic as pgdiag


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER = REPO_ROOT / 'scripts' / 'bm25v_build_index_from_table.py'
DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_table_builder'
VECTOR_DIMENSIONS = 8

DOCUMENTS = [
    (
        101,
        'alpha neural retrieval',
        'dense vector search with alpha lexical signals',
        [0.00, 0.10, 0.20, 0.30, 0.10, 0.00, 0.20, 0.40],
    ),
    (
        102,
        'alpha database index',
        'postgres bm25 vector source union alpha',
        [0.05, 0.10, 0.25, 0.25, 0.15, 0.05, 0.20, 0.35],
    ),
    (
        103,
        'gamma physics',
        'particles and detector calibration',
        [0.70, 0.10, 0.05, 0.00, 0.20, 0.10, 0.05, 0.00],
    ),
    (
        104,
        'retrieval augmented generation',
        'alpha rag systems combine lexical and vector evidence',
        [0.02, 0.11, 0.23, 0.29, 0.11, 0.02, 0.19, 0.38],
    ),
    (
        105,
        'medical trial',
        'patient cohort study and outcome statistics',
        [0.50, 0.45, 0.10, 0.05, 0.05, 0.05, 0.00, 0.00],
    ),
    (
        106,
        'alpha source union',
        'bm25v exact fused rerank over internal sources',
        [0.04, 0.12, 0.24, 0.28, 0.12, 0.04, 0.18, 0.36],
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Integration-test BM25v table builder and ctid join flow.',
    )
    parser.add_argument(
        '--admin-dsn',
        default=DEFAULT_ADMIN_DSN,
        help='PostgreSQL DSN used to create the isolated test database.',
    )
    parser.add_argument(
        '--database',
        default=DEFAULT_DATABASE,
        help='Temporary database name. It is dropped and recreated.',
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the isolated database in place after the run.',
    )
    return parser.parse_args()


def create_fixture(conn: psycopg.Connection[Any]) -> dict[int, str]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute('CREATE EXTENSION psql_bm25s')
        cur.execute(
            """
            CREATE TABLE documents (
                id bigint PRIMARY KEY,
                title text NOT NULL,
                body text NOT NULL,
                embedding real[] NOT NULL
            )
            """
        )
        for doc_id, title, body, embedding in DOCUMENTS:
            cur.execute(
                """
                INSERT INTO documents (id, title, body, embedding)
                VALUES (%s, %s, %s, %s::real[])
                """,
                (doc_id, title, body, embedding),
            )
        cur.execute('SELECT id, ctid::text AS ctid FROM documents')
        ctid_by_doc_id = {
            int(row['id']): str(row['ctid'])
            for row in cur.fetchall()
        }
    conn.commit()
    return ctid_by_doc_id


def run_builder(target_dsn: str, temp_dir: Path) -> dict[str, Any]:
    summary_path = temp_dir / 'table-builder-summary.json'
    command = [
        sys.executable,
        str(BUILDER),
        '--dsn',
        target_dsn,
        '--source-table',
        'public.documents',
        '--index-name',
        'public.documents_bm25v_idx',
        '--storage-table',
        'public.documents_bm25v_storage',
        '--doc-id-column',
        'id',
        '--text-field',
        'title',
        '--text-field',
        'body',
        '--vector-field',
        'embedding',
        '--dimensions',
        str(VECTOR_DIMENSIONS),
        '--pq-subvectors',
        '4',
        '--pq-centroids',
        '2',
        '--pq-iterations',
        '1',
        '--shard-iterations',
        '1',
        '--summary-output',
        str(summary_path),
    ]
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            'BM25v table builder failed\n'
            f'command: {command!r}\n'
            f'stdout:\n{result.stdout}\n'
            f'stderr:\n{result.stderr}'
        )
    return json.loads(summary_path.read_text('utf-8'))


def assert_summary(summary: dict[str, Any]) -> None:
    if summary['documents'] != len(DOCUMENTS):
        raise AssertionError(f'unexpected document count: {summary!r}')
    if summary['heap_tid_map_records'] != len(DOCUMENTS):
        raise AssertionError(f'unexpected heap TID count: {summary!r}')
    if summary['dimensions'] != VECTOR_DIMENSIONS:
        raise AssertionError(f'unexpected vector dimensions: {summary!r}')
    if not summary['published']:
        raise AssertionError(f'builder did not publish generation: {summary!r}')
    layout = (
        summary['segment_summary']
        .get('shard_forest_metadata', {})
        .get('layout_metadata', {})
    )
    if int(layout.get('heap_tid_map_metadata_bytes', 0)) <= 0:
        raise AssertionError(f'missing heap TID map metadata: {summary!r}')


def query_vector() -> list[float]:
    return [0.03, 0.11, 0.23, 0.29, 0.12, 0.03, 0.19, 0.37]


def assert_query_flow(
    conn: psycopg.Connection[Any],
    ctid_by_doc_id: dict[int, str],
) -> None:
    terms = ['alpha', 'retrieval']
    fields = ['title', 'body']
    weights = [2.0, 1.0]
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT
                q.doc_id,
                q.ctid::text AS query_ctid,
                q.rank,
                q.score,
                q.bm25_score,
                q.vector_score,
                q.generation_id,
                d.id AS joined_id,
                d.title
            FROM psql_bm25s_bm25v_query(
                'public.documents_bm25v_idx'::regclass,
                %s::real[],
                %s::text[],
                %s::text[],
                %s::real[],
                1.0,
                1.0,
                5
            ) AS q
            JOIN documents AS d ON d.ctid = q.ctid
            ORDER BY q.rank
            """,
            (query_vector(), terms, fields, weights),
        )
        rows = cur.fetchall()
        if len(rows) != 5:
            raise AssertionError(f'unexpected BM25v row count: {rows!r}')
        ranks = [int(row['rank']) for row in rows]
        if ranks != [1, 2, 3, 4, 5]:
            raise AssertionError(f'unexpected BM25v ranks: {rows!r}')
        for row in rows:
            doc_id = int(row['doc_id'])
            if int(row['joined_id']) != doc_id:
                raise AssertionError(f'ctid join returned wrong row: {row!r}')
            if str(row['query_ctid']) != ctid_by_doc_id[doc_id]:
                raise AssertionError(f'BM25v ctid mismatch: {row!r}')
            score = float(row['score'])
            bm25_score = float(row['bm25_score'])
            vector_score = float(row['vector_score'])
            if abs(score - (bm25_score + vector_score)) > 1e-5:
                raise AssertionError(f'component score mismatch: {row!r}')
            if int(row['generation_id']) <= 0:
                raise AssertionError(f'invalid generation id: {row!r}')

        cur.execute(
            """
            SELECT psql_bm25s_bm25v_explain(
                'public.documents_bm25v_idx'::regclass,
                %s::real[],
                %s::text[],
                %s::text[],
                %s::real[],
                1.0,
                1.0,
                5
            ) AS explain
            """,
            (query_vector(), terms, fields, weights),
        )
        explain = cur.fetchone()['explain']
        if int(explain['result_count']) != 5:
            raise AssertionError(f'unexpected explain result count: {explain!r}')
        if int(explain['exact_rerank_count']) < 5:
            raise AssertionError(f'explain rerank count too small: {explain!r}')
        if int(explain['generation_id']) <= 0:
            raise AssertionError(f'explain missing generation id: {explain!r}')


def main() -> int:
    args = parse_args()
    target = pgdiag.target_dsn(args.admin_dsn, args.database)
    pgdiag.create_database(args.admin_dsn, args.database)
    try:
        with psycopg.connect(target) as conn:
            ctid_by_doc_id = create_fixture(conn)
        with tempfile.TemporaryDirectory() as temp_dir_name:
            summary = run_builder(target, Path(temp_dir_name))
        assert_summary(summary)
        with psycopg.connect(target) as conn:
            assert_query_flow(conn, ctid_by_doc_id)
        print('BM25v table builder integration smoke passed')
        return 0
    finally:
        if not args.keep_database:
            pgdiag.cleanup_database(args.admin_dsn, args.database)


if __name__ == '__main__':
    raise SystemExit(main())
