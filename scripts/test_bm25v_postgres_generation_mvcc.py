#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import bm25v_segment_format as segment_format
import psycopg
import test_bm25v_postgres_diagnostic as pgdiag


DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_generation_mvcc'
DEFAULT_DOCS = 128
DEFAULT_K = 10
DEFAULT_SEED = 20260424


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Smoke-test BM25v PostgreSQL generation MVCC publishing.',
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


def build_segment_bytes(
    root: Path,
    generation_id: int,
    docs: int,
    seed: int,
) -> bytes:
    documents = oracle.make_fixture(docs, seed)
    generation = oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        generation_id=generation_id,
    )
    segment_path = root / f'generation-{generation_id}.bm25vseg'
    segment_format.write_generation_segment(generation, segment_path)
    return segment_path.read_bytes()


def make_query(k: int) -> tuple[float, ...]:
    return oracle.make_queries(k)[0].query_vector


def create_generation_table(cur: psycopg.Cursor[Any]) -> None:
    cur.execute('CREATE EXTENSION psql_bm25s')
    cur.execute(
        """
        CREATE TABLE bm25v_generation_catalog (
            generation_id bigint PRIMARY KEY,
            active boolean NOT NULL,
            segment bytea NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    cur.execute(
        """
        CREATE UNIQUE INDEX bm25v_generation_one_active
        ON bm25v_generation_catalog ((active))
        WHERE active
        """
    )


def publish_generation(
    cur: psycopg.Cursor[Any],
    generation_id: int,
    segment: bytes,
) -> None:
    cur.execute(
        """
        UPDATE bm25v_generation_catalog
        SET active = false
        WHERE active
        """
    )
    cur.execute(
        """
        INSERT INTO bm25v_generation_catalog
            (generation_id, active, segment)
        VALUES (%s, true, %s)
        """,
        (generation_id, segment),
    )


def active_generation(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
) -> tuple[int, int, int]:
    cur.execute(
        """
        SELECT
            g.generation_id,
            q.generation_id AS scanned_generation_id,
            count(*)::int
        FROM bm25v_generation_catalog AS g
        CROSS JOIN LATERAL psql_bm25s_bm25v_segment_query_l2_bytes(
            g.segment,
            %s::real[],
            %s
        ) AS q
        WHERE g.active
        GROUP BY g.generation_id, q.generation_id
        """,
        (list(query), k),
    )
    rows = cur.fetchall()
    if len(rows) != 1:
        raise AssertionError(f'expected one active generation, got {rows!r}')
    generation_id, scanned_generation_id, candidates = rows[0]
    return int(generation_id), int(scanned_generation_id), int(candidates)


def assert_active_generation(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
    expected_generation_id: int,
) -> None:
    generation_id, scanned_generation_id, candidates = active_generation(
        cur,
        query,
        k,
    )
    if generation_id != expected_generation_id:
        raise AssertionError(
            f'expected active generation {expected_generation_id}, '
            f'got {generation_id}'
        )
    if scanned_generation_id != expected_generation_id:
        raise AssertionError(
            f'segment generation mismatch: table={generation_id}, '
            f'segment={scanned_generation_id}'
        )
    if candidates <= 0:
        raise AssertionError('active generation query returned no candidates')


def run_mvcc_check(
    target: str,
    generation_segments: dict[int, bytes],
    query: tuple[float, ...],
    k: int,
) -> None:
    with psycopg.connect(target) as setup:
        with setup.cursor() as cur:
            create_generation_table(cur)
            publish_generation(cur, 1, generation_segments[1])
        setup.commit()

    with psycopg.connect(target) as observer:
        with observer.cursor() as cur:
            assert_active_generation(cur, query, k, 1)

    reader = psycopg.connect(target)
    writer = psycopg.connect(target)
    observer = psycopg.connect(target)
    try:
        with reader.cursor() as cur:
            cur.execute('BEGIN ISOLATION LEVEL REPEATABLE READ')
            assert_active_generation(cur, query, k, 1)

        with writer.cursor() as cur:
            publish_generation(cur, 2, generation_segments[2])

        with observer.cursor() as cur:
            assert_active_generation(cur, query, k, 1)

        writer.commit()

        with reader.cursor() as cur:
            assert_active_generation(cur, query, k, 1)
            cur.execute('COMMIT')

        with observer.cursor() as cur:
            assert_active_generation(cur, query, k, 2)

        with writer.cursor() as cur:
            publish_generation(cur, 3, generation_segments[3])
            writer.rollback()

        with observer.cursor() as cur:
            assert_active_generation(cur, query, k, 2)

        dropped = psycopg.connect(target)
        with dropped.cursor() as cur:
            publish_generation(cur, 4, generation_segments[4])
        dropped.close()

        with observer.cursor() as cur:
            assert_active_generation(cur, query, k, 2)
    finally:
        reader.close()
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
                generation_id: build_segment_bytes(
                    root,
                    generation_id,
                    args.docs,
                    args.seed,
                )
                for generation_id in (1, 2, 3, 4)
            }
            run_mvcc_check(
                target,
                generation_segments,
                make_query(args.k),
                args.k,
            )
    finally:
        if not args.keep_database:
            pgdiag.cleanup_database(args.admin_dsn, args.database)

    print('BM25v PostgreSQL generation MVCC smoke passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
