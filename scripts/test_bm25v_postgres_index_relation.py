#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

import psycopg

import test_bm25v_postgres_diagnostic as pgdiag
import test_bm25v_postgres_generation_mvcc as mvcc


DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_index_relation'
DEFAULT_DOCS = 128
DEFAULT_K = 10
DEFAULT_SEED = 20260424


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Smoke-test BM25v index-relation generation storage.',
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
        default=DEFAULT_DOCS,
        help='Synthetic document count.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=DEFAULT_K,
        help='Top-k gate target.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help='Synthetic fixture seed.',
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the isolated database in place after the run.',
    )
    return parser.parse_args()


def create_index_storage(cur: psycopg.Cursor[Any]) -> None:
    cur.execute('CREATE EXTENSION psql_bm25s')
    cur.execute(
        """
        CREATE TABLE bm25v_index_storage (
            segment bytea
        )
        """
    )
    cur.execute(
        """
        CREATE INDEX bm25v_index_storage_idx
        ON bm25v_index_storage USING bm25v(segment)
        """
    )


def publish_generation(
    cur: psycopg.Cursor[Any],
    generation_id: int,
    segment: bytes,
) -> None:
    cur.execute(
        """
        SELECT psql_bm25s_bm25v_index_publish(
            'bm25v_index_storage_idx'::regclass,
            %s
        )
        """,
        (segment,),
    )
    message = cur.fetchone()
    if message is None or 'published BM25v generation' not in message[0]:
        raise AssertionError(f'unexpected publish message: {message!r}')

    cur.execute(
        """
        SELECT visible_generation_id
        FROM psql_bm25s_bm25v_index_inspect(
            'bm25v_index_storage_idx'::regclass
        )
        """
    )
    visible_generation_id = cur.fetchone()[0]
    if int(visible_generation_id) != generation_id:
        raise AssertionError(
            f'expected current transaction to see generation {generation_id}, '
            f'got {visible_generation_id}'
        )


def index_generation(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
) -> tuple[int, int]:
    cur.execute(
        """
        SELECT generation_id, count(*)::int
        FROM psql_bm25s_bm25v_index_query_l2(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s
        )
        GROUP BY generation_id
        """,
        (list(query), k),
    )
    rows = cur.fetchall()
    if len(rows) != 1:
        raise AssertionError(f'expected one index generation, got {rows!r}')
    generation_id, candidates = rows[0]
    return int(generation_id), int(candidates)


def assert_index_generation(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
    expected_generation_id: int,
) -> None:
    generation_id, candidates = index_generation(cur, query, k)
    if generation_id != expected_generation_id:
        raise AssertionError(
            f'expected generation {expected_generation_id}, '
            f'got {generation_id}'
        )
    if candidates <= 0:
        raise AssertionError('BM25v index query returned no candidates')


def assert_index_matches_segment_bytes(
    cur: psycopg.Cursor[Any],
    segment: bytes,
    query: tuple[float, ...],
    k: int,
) -> None:
    cur.execute(
        """
        SELECT doc_id, rank, lower_bound, gate, generation_id
        FROM psql_bm25s_bm25v_index_query_l2(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    index_rows = cur.fetchall()
    cur.execute(
        """
        SELECT doc_id, rank, lower_bound, gate, generation_id
        FROM psql_bm25s_bm25v_segment_query_l2_bytes(
            %s,
            %s::real[],
            %s
        )
        ORDER BY rank
        """,
        (segment, list(query), k),
    )
    byte_rows = cur.fetchall()
    if index_rows != byte_rows:
        raise AssertionError('index-relation query differs from bytea query')


def run_index_relation_check(
    target: str,
    generation_segments: dict[int, bytes],
    query: tuple[float, ...],
    k: int,
) -> None:
    with psycopg.connect(target) as setup:
        with setup.cursor() as cur:
            create_index_storage(cur)
        setup.commit()

    with psycopg.connect(target) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT has_visible_generation
                FROM psql_bm25s_bm25v_index_inspect(
                    'bm25v_index_storage_idx'::regclass
                )
                """
            )
            if cur.fetchone() != (False,):
                raise AssertionError('empty BM25v index has a generation')
            publish_generation(cur, 1, generation_segments[1])
        conn.commit()

    with psycopg.connect(target) as observer:
        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 1)
            assert_index_matches_segment_bytes(
                cur,
                generation_segments[1],
                query,
                k,
            )

    writer = psycopg.connect(target)
    observer = psycopg.connect(target)
    try:
        with writer.cursor() as cur:
            publish_generation(cur, 2, generation_segments[2])
            assert_index_generation(cur, query, k, 2)

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 1)

        writer.rollback()

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 1)

        with writer.cursor() as cur:
            publish_generation(cur, 2, generation_segments[2])
        writer.commit()

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 2)
            assert_index_matches_segment_bytes(
                cur,
                generation_segments[2],
                query,
                k,
            )

        dropped = psycopg.connect(target)
        with dropped.cursor() as cur:
            publish_generation(cur, 3, generation_segments[3])
        dropped.close()

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 2)
    finally:
        writer.close()
        observer.close()


def main() -> int:
    args = parse_args()
    target = pgdiag.target_dsn(args.admin_dsn, args.database)
    pgdiag.create_database(args.admin_dsn, args.database)
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            generation_segments = {
                generation_id: mvcc.build_segment_bytes(
                    root,
                    generation_id,
                    args.docs,
                    args.seed,
                )
                for generation_id in (1, 2, 3)
            }
            run_index_relation_check(
                target,
                generation_segments,
                mvcc.make_query(args.k),
                args.k,
            )
    finally:
        if not args.keep_database:
            pgdiag.cleanup_database(args.admin_dsn, args.database)

    print('BM25v PostgreSQL index-relation smoke passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
