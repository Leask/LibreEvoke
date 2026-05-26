#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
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

SEED_DOCUMENTS = [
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


def generated_document(index: int) -> tuple[int, str, str, list[float]]:
    doc_id = 1000 + index
    group = index % 17
    alpha = ' alpha retrieval' if index % 5 == 0 else ''
    title = f'document group {group}{alpha}'
    body = (
        f'synthetic bm25v row {index} group {group} source union '
        f'vector lexical payload{alpha}'
    )
    vector = [
        float((math.sin(index * 0.17 + dim * 0.31) + 1.0) * 0.5)
        for dim in range(VECTOR_DIMENSIONS)
    ]
    return doc_id, title, body, vector


def fixture_documents(doc_count: int) -> list[tuple[int, str, str, list[float]]]:
    if doc_count < len(SEED_DOCUMENTS):
        raise ValueError(f'--docs must be at least {len(SEED_DOCUMENTS)}')
    documents = list(SEED_DOCUMENTS)
    for index in range(doc_count - len(SEED_DOCUMENTS)):
        documents.append(generated_document(index))
    return documents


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
        '--docs',
        type=int,
        default=len(SEED_DOCUMENTS),
        help='Synthetic document count for the integration fixture.',
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Top-k query size used by the integration fixture.',
    )
    parser.add_argument(
        '--rebuild-check',
        action='store_true',
        help='Publish a second generation after a source-row update.',
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the isolated database in place after the run.',
    )
    return parser.parse_args()


def load_ctids(conn: psycopg.Connection[Any]) -> dict[int, str]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute('SELECT id, ctid::text AS ctid FROM documents')
        return {
            int(row['id']): str(row['ctid'])
            for row in cur.fetchall()
        }


def create_fixture(
    conn: psycopg.Connection[Any],
    documents: list[tuple[int, str, str, list[float]]],
) -> dict[int, str]:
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
        for doc_id, title, body, embedding in documents:
            cur.execute(
                """
                INSERT INTO documents (id, title, body, embedding)
                VALUES (%s, %s, %s, %s::real[])
                """,
                (doc_id, title, body, embedding),
            )
    conn.commit()
    return load_ctids(conn)


def update_fixture_for_rebuild(conn: psycopg.Connection[Any]) -> dict[int, str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE documents
            SET
                title = 'omega alpha target',
                body = 'omega target row after rebuild publish',
                embedding = %s::real[]
            WHERE id = 103
            """,
            ([0.03, 0.11, 0.23, 0.29, 0.12, 0.03, 0.19, 0.37],),
        )
    conn.commit()
    return load_ctids(conn)


def pq_centroids_for_docs(doc_count: int) -> int:
    if doc_count < 16:
        return 2
    return 16


def run_builder(
    target_dsn: str,
    temp_dir: Path,
    doc_count: int,
) -> dict[str, Any]:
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
        str(pq_centroids_for_docs(doc_count)),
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


def assert_summary(summary: dict[str, Any], doc_count: int) -> None:
    if summary['documents'] != doc_count:
        raise AssertionError(f'unexpected document count: {summary!r}')
    if summary.get('segment_profile') != 'product':
        raise AssertionError(f'table builder did not use product profile: {summary!r}')
    if summary['heap_tid_map_records'] != doc_count:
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
    if layout.get('source_union_metadata_profile') != 'product':
        raise AssertionError(f'missing product metadata profile: {summary!r}')
    sections = (
        summary['segment_summary']
        .get('shard_forest_metadata', {})
        .get('section_directory', {})
        .get('sections', [])
    )
    tags = {str(section.get('tag')) for section in sections}
    required_tags = {
        'BM25RW1',
        'BM25VI1',
        'BM25VP1',
        'BM25VP2',
        'BM25VR2',
        'BM25VV1',
    }
    missing_tags = required_tags - tags
    if missing_tags:
        raise AssertionError(
            f'product profile missing required sections: {missing_tags!r}'
        )
    forbidden_tags = {
        'BM25VB1',
        'BM25VC1',
        'BM25VT1',
        'BM25VL1',
        'BM25VU1',
        'BM25VU2',
        'BM25VU3',
        'BM25VU4',
        'BM25VU5',
        'BM25VS1',
    }
    unexpected_tags = forbidden_tags & tags
    if unexpected_tags:
        raise AssertionError(
            f'product profile emitted diagnostic sections: {unexpected_tags!r}'
        )
    inspect = summary.get('publish_inspect')
    if not inspect or not inspect.get('has_visible_generation'):
        raise AssertionError(f'missing publish inspect summary: {summary!r}')
    if int(inspect.get('visible_generation_id', 0)) <= 0:
        raise AssertionError(f'invalid visible generation id: {summary!r}')
    if int(inspect.get('base_records', 0)) != doc_count:
        raise AssertionError(f'publish inspect base_records mismatch: {summary!r}')


def query_vector() -> list[float]:
    return [0.03, 0.11, 0.23, 0.29, 0.12, 0.03, 0.19, 0.37]


def assert_query_flow(
    conn: psycopg.Connection[Any],
    ctid_by_doc_id: dict[int, str],
    top_k: int,
    terms: list[str] | None = None,
) -> int:
    terms = terms or ['alpha', 'retrieval']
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
                %s
            ) AS q
            JOIN documents AS d ON d.ctid = q.ctid
            ORDER BY q.rank
            """,
            (query_vector(), terms, fields, weights, top_k),
        )
        rows = cur.fetchall()
        if len(rows) != top_k:
            raise AssertionError(f'unexpected BM25v row count: {rows!r}')
        ranks = [int(row['rank']) for row in rows]
        if ranks != list(range(1, top_k + 1)):
            raise AssertionError(f'unexpected BM25v ranks: {rows!r}')
        generation_ids = {int(row['generation_id']) for row in rows}
        if len(generation_ids) != 1:
            raise AssertionError(f'mixed generation ids: {rows!r}')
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
                %s
            ) AS explain
            """,
            (query_vector(), terms, fields, weights, top_k),
        )
        explain = cur.fetchone()['explain']
        if int(explain['result_count']) != top_k:
            raise AssertionError(f'unexpected explain result count: {explain!r}')
        if int(explain['exact_rerank_count']) < top_k:
            raise AssertionError(f'explain rerank count too small: {explain!r}')
        generation_id = int(explain['generation_id'])
        if generation_id <= 0:
            raise AssertionError(f'explain missing generation id: {explain!r}')
        return generation_id


def assert_rebuild_flow(
    conn: psycopg.Connection[Any],
    target_dsn: str,
    temp_dir: Path,
    doc_count: int,
    old_generation_id: int,
) -> None:
    ctid_by_doc_id = update_fixture_for_rebuild(conn)
    summary = run_builder(target_dsn, temp_dir, doc_count)
    assert_summary(summary, doc_count)
    generation_id = assert_query_flow(
        conn,
        ctid_by_doc_id,
        5,
        terms=['omega'],
    )
    if generation_id <= old_generation_id:
        raise AssertionError(
            'rebuild did not publish a newer visible generation: '
            f'{generation_id} <= {old_generation_id}'
        )
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT q.rank, q.ctid::text AS query_ctid
            FROM psql_bm25s_bm25v_query(
                'public.documents_bm25v_idx'::regclass,
                %s::real[],
                ARRAY['omega']::text[],
                ARRAY['title', 'body']::text[],
                ARRAY[2.0, 1.0]::real[],
                1.0,
                1.0,
                5
            ) AS q
            WHERE q.doc_id = 103
            """,
            (query_vector(),),
        )
        row = cur.fetchone()
        if row is None:
            raise AssertionError('rebuilt generation did not return doc 103')
        if str(row['query_ctid']) != ctid_by_doc_id[103]:
            raise AssertionError(f'rebuilt ctid mismatch: {row!r}')


def main() -> int:
    args = parse_args()
    documents = fixture_documents(args.docs)
    if args.top_k <= 0 or args.top_k > args.docs:
        raise ValueError('--top-k must be positive and no larger than --docs')
    target = pgdiag.target_dsn(args.admin_dsn, args.database)
    pgdiag.create_database(args.admin_dsn, args.database)
    try:
        with psycopg.connect(target) as conn:
            ctid_by_doc_id = create_fixture(conn, documents)
        with tempfile.TemporaryDirectory() as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            summary = run_builder(target, temp_dir, args.docs)
            assert_summary(summary, args.docs)
            with psycopg.connect(target) as conn:
                generation_id = assert_query_flow(
                    conn,
                    ctid_by_doc_id,
                    args.top_k,
                )
                if args.rebuild_check:
                    assert_rebuild_flow(
                        conn,
                        target,
                        temp_dir,
                        args.docs,
                        generation_id,
                    )
        print('BM25v table builder integration smoke passed')
        return 0
    finally:
        if not args.keep_database:
            pgdiag.cleanup_database(args.admin_dsn, args.database)


if __name__ == '__main__':
    raise SystemExit(main())
