#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import bm25v_segment_format as segment_format
import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_oracle as oracle
import psycopg
from psycopg import conninfo
from psycopg import sql


DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_diag'
DEFAULT_DOCS = 64
DEFAULT_K = 10
DEFAULT_SEED = 20260424


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Smoke-test BM25v external segment SQL diagnostics.',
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


def quote_database_name(database: str) -> sql.Composed:
    return sql.SQL('{}').format(sql.Identifier(database))


def target_dsn(admin_dsn: str, database: str) -> str:
    params = conninfo.conninfo_to_dict(admin_dsn)
    params['dbname'] = database
    return conninfo.make_conninfo('', **params)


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


def create_database(admin_dsn: str, database: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            drop_database(cur, database)
            cur.execute(
                sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(
                    quote_database_name(database),
                )
            )


def cleanup_database(admin_dsn: str, database: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            drop_database(cur, database)


def unpack_float32s(data: bytes, offset: int, count: int) -> tuple[float, ...]:
    return struct.unpack_from(f'<{count}f', data, offset)


def unpack_doc_ids(data: bytes, offset: int, count: int) -> tuple[int, ...]:
    return struct.unpack_from(f'<{count}Q', data, offset)


def l2_code(
    code: bytes,
    mins: tuple[float, ...],
    steps: tuple[float, ...],
    query: tuple[float, ...],
) -> float:
    squared = 0.0
    for token, lower, step, query_value in zip(
        code,
        mins,
        steps,
        query,
        strict=True,
    ):
        rebuilt = lower + token * step
        delta = rebuilt - query_value
        squared += delta * delta
    return math.sqrt(squared)


def expected_candidates(
    segment_path: Path,
    query: tuple[float, ...],
    k: int,
) -> tuple[list[tuple[int, float]], float]:
    header = segment_format.read_segment_header(segment_path)
    data = segment_path.read_bytes()
    records = header.base_records
    stride = header.code_bytes_per_record
    mins = unpack_float32s(data, header.mins_offset, header.dimensions)
    steps = unpack_float32s(data, header.steps_offset, header.dimensions)
    errors = unpack_float32s(data, header.errors_offset, records)
    doc_ids = unpack_doc_ids(data, header.doc_ids_offset, records)
    uppers: list[float] = []
    lowers: list[tuple[int, float]] = []

    for pos in range(records):
        code_offset = header.codes_offset + (pos * stride)
        code = data[code_offset:code_offset + stride]
        approx = l2_code(code, mins, steps, query)
        error = errors[pos]
        uppers.append(approx + error)
        lowers.append((doc_ids[pos], max(0.0, approx - error)))

    gate = max(sorted(uppers)[:min(k, len(uppers))])
    candidates = [
        (doc_id, lower)
        for doc_id, lower in lowers
        if lower <= gate
    ]
    candidates.sort(key=lambda item: (item[1], item[0]))
    return candidates, gate


def build_segment(
    root: Path,
    docs: int,
    seed: int,
    k: int,
) -> tuple[Path, Path, tuple[float, ...]]:
    documents = oracle.make_fixture(docs, seed)
    query = oracle.make_queries(k)[0]
    generation = oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        generation_id=1,
    )
    segment_path = root / 'generation.bm25vseg'
    segment_format.write_generation_segment(generation, segment_path)
    shard_segment_path = root / 'generation_shard_forest.bm25vseg'
    segment_format.write_generation_segment(
        generation,
        shard_segment_path,
        record_order=list(range(docs)),
        shard_forest_metadata=build_shard_forest_metadata(generation),
    )
    return segment_path, shard_segment_path, query.query_vector


def build_shard_forest_metadata(
    generation: oracle.QuantizedVectorGeneration,
) -> bytes:
    records = generation.base_index.records
    docs = [record.doc for record in records]
    dimensions = generation.base_index.dimensions
    midpoint = len(docs) // 2
    config = hivf.HivfConfig(
        branch_factor=2,
        max_depth=1,
        leaf_size=max(1, len(docs)),
    )
    left = hivf.build_hivf_index(docs[:midpoint], config, iterations=1)
    right = hivf.build_hivf_index(docs[midpoint:], config, iterations=1)
    left_blob = segment_format.pack_hivf_metadata(
        left,
        dimensions,
        len(docs),
        row_map={pos: pos for pos in range(midpoint)},
        leaf_contiguous=True,
    )
    right_blob = segment_format.pack_hivf_metadata(
        right,
        dimensions,
        len(docs),
        row_map={
            pos: midpoint + pos
            for pos in range(len(docs) - midpoint)
        },
        leaf_contiguous=True,
    )
    lexical_upper_metadata = segment_format.pack_lexical_upper_metadata({
        'body:beta': [(1, 0.25)],
        'title:alpha': [(0, 1.0), (1, 0.5)],
    })
    return segment_format.pack_shard_forest_metadata(
        [
            {
                'label': '__family_000',
                'row_start': 0,
                'row_count': midpoint,
                'hivf_metadata': left_blob,
                'node_count': left.root.subtree_node_count,
                'leaf_count': left.root.leaf_count,
                'dimensions': dimensions,
            },
            {
                'label': '__family_001',
                'row_start': midpoint,
                'row_count': len(docs) - midpoint,
                'hivf_metadata': right_blob,
                'node_count': right.root.subtree_node_count,
                'leaf_count': right.root.leaf_count,
                'dimensions': dimensions,
            },
        ],
        len(docs),
        layout_metadata={
            'allocator_kind': 'sql_diagnostic_test',
            'selection_reason': 'sql_diagnostic_test',
            'active_documents': len(docs),
        },
        lexical_upper_metadata=lexical_upper_metadata,
    )


def corrupt_block_count(segment_bytes: bytes) -> bytes:
    payload = bytearray(segment_bytes)
    struct.pack_into('<Q', payload, 112, 2)
    return bytes(payload)


def run_sql_check(
    target: str,
    segment_path: Path,
    shard_segment_path: Path,
    query: tuple[float, ...],
    docs: int,
    k: int,
) -> None:
    expected, expected_gate = expected_candidates(segment_path, query, k)
    segment_bytes = segment_path.read_bytes()
    shard_segment_bytes = shard_segment_path.read_bytes()

    with psycopg.connect(target) as conn:
        with conn.cursor() as cur:
            cur.execute('CREATE EXTENSION psql_bm25s')
            cur.execute(
                """
                CREATE TABLE bm25v_generations (
                    generation_id bigint PRIMARY KEY,
                    active boolean NOT NULL,
                    segment bytea NOT NULL,
                    created_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                """
                INSERT INTO bm25v_generations
                    (generation_id, active, segment)
                VALUES (%s, true, %s)
                """,
                (1, segment_bytes),
            )
            conn.commit()

            cur.execute(
                """
                INSERT INTO bm25v_generations
                    (generation_id, active, segment)
                VALUES (%s, true, %s)
                """,
                (2, segment_bytes),
            )
            conn.rollback()

            cur.execute(
                """
                SELECT count(*)
                FROM bm25v_generations
                WHERE generation_id = 2
                """
            )
            if cur.fetchone() != (0,):
                raise AssertionError('rolled-back generation became visible')

            cur.execute(
                """
                SELECT generation_id, base_records, dimensions, levels
                FROM psql_bm25s_bm25v_segment_inspect(%s)
                """,
                (str(segment_path),),
            )
            inspect = cur.fetchone()
            if inspect != (1, docs, 3, 256):
                raise AssertionError(f'unexpected inspect row: {inspect!r}')

            cur.execute(
                """
                SELECT s.generation_id, s.base_records, s.dimensions, s.levels
                FROM bm25v_generations AS g
                CROSS JOIN LATERAL
                    psql_bm25s_bm25v_segment_inspect_bytes(g.segment) AS s
                WHERE g.active
                """,
            )
            inspect_bytes = cur.fetchone()
            if inspect_bytes != inspect:
                raise AssertionError(
                    f'unexpected bytea inspect row: {inspect_bytes!r}'
                )

            cur.execute(
                """
                SELECT flags
                FROM psql_bm25s_bm25v_segment_inspect(%s)
                """,
                (str(shard_segment_path),),
            )
            shard_flags = cur.fetchone()
            if shard_flags != (5,):
                raise AssertionError(
                    f'unexpected shard segment flags: {shard_flags!r}'
                )

            cur.execute(
                """
                SELECT
                    has_shard_forest_metadata,
                    shard_count,
                    base_records,
                    lexical_upper_metadata_offset > 0,
                    lexical_upper_metadata_bytes > 0,
                    lexical_upper_field_term_count,
                    lexical_upper_posting_count,
                    layout_metadata::jsonb ->> 'selection_reason'
                FROM psql_bm25s_bm25v_segment_layout_inspect(%s)
                """,
                (str(shard_segment_path),),
            )
            layout = cur.fetchone()
            expected_layout = (
                True,
                2,
                docs,
                True,
                True,
                2,
                3,
                'sql_diagnostic_test',
            )
            if layout != expected_layout:
                raise AssertionError(f'unexpected layout row: {layout!r}')

            cur.execute(
                """
                SELECT
                    has_shard_forest_metadata,
                    shard_count,
                    base_records,
                    lexical_upper_metadata_offset > 0,
                    lexical_upper_metadata_bytes > 0,
                    lexical_upper_field_term_count,
                    lexical_upper_posting_count,
                    layout_metadata::jsonb ->> 'selection_reason'
                FROM psql_bm25s_bm25v_segment_layout_inspect_bytes(%s)
                """,
                (shard_segment_bytes,),
            )
            layout_bytes = cur.fetchone()
            if layout_bytes != layout:
                raise AssertionError(
                    f'unexpected bytea layout row: {layout_bytes!r}'
                )

            cur.execute(
                """
                SELECT doc_id, rank, lower_bound, gate, generation_id
                FROM psql_bm25s_bm25v_segment_query_l2(%s, %s::real[], %s)
                """,
                (str(segment_path), list(query), k),
            )
            rows = cur.fetchall()
            observed_doc_ids = [row[0] for row in rows]
            expected_doc_ids = [doc_id for doc_id, _ in expected]
            if observed_doc_ids != expected_doc_ids:
                raise AssertionError(
                    'SQL BM25v candidate doc_ids differ from Python oracle'
                )
            if rows and abs(float(rows[0][3]) - expected_gate) > 1e-5:
                raise AssertionError('SQL BM25v gate differs from oracle')

            cur.execute(
                """
                SELECT q.doc_id, q.rank, q.lower_bound, q.gate, q.generation_id
                FROM bm25v_generations AS g
                CROSS JOIN LATERAL psql_bm25s_bm25v_segment_query_l2_bytes(
                    g.segment,
                    %s::real[],
                    %s
                ) AS q
                WHERE g.active
                """,
                (list(query), k),
            )
            byte_rows = cur.fetchall()
            if byte_rows != rows:
                raise AssertionError('bytea BM25v query differs from file path')

            cur.execute(
                """
                SELECT
                    scanned_records,
                    candidate_records,
                    stop_reason,
                    blocks_total,
                    block_size
                FROM psql_bm25s_bm25v_segment_query_l2_explain(
                    %s,
                    %s::real[],
                    %s
                )
                """,
                (str(segment_path), list(query), k),
            )
            explain = cur.fetchone()
            if explain != (
                docs,
                len(expected),
                'full-segment-scan',
                0,
                0,
            ):
                raise AssertionError(f'unexpected explain row: {explain!r}')

            cur.execute(
                """
                SELECT
                    scanned_records,
                    candidate_records,
                    stop_reason,
                    blocks_total,
                    block_size
                FROM bm25v_generations AS g
                CROSS JOIN LATERAL
                    psql_bm25s_bm25v_segment_query_l2_explain_bytes(
                        g.segment,
                        %s::real[],
                        %s
                    )
                WHERE g.active
                """,
                (list(query), k),
            )
            byte_explain = cur.fetchone()
            if byte_explain != explain:
                raise AssertionError(
                    f'unexpected bytea explain row: {byte_explain!r}'
                )

            try:
                cur.execute(
                    """
                    SELECT *
                    FROM psql_bm25s_bm25v_segment_inspect_bytes(%s)
                    """,
                    (corrupt_block_count(segment_bytes),),
                )
            except psycopg.Error as exc:
                if 'block metadata' not in str(exc):
                    raise AssertionError(
                        f'unexpected corrupt metadata error: {exc}'
                    ) from exc
                conn.rollback()
            else:
                raise AssertionError('corrupt block metadata was accepted')


def main() -> int:
    args = parse_args()
    target = target_dsn(args.admin_dsn, args.database)
    create_database(args.admin_dsn, args.database)
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            segment_path, shard_segment_path, query = build_segment(
                Path(temp_dir),
                args.docs,
                args.seed,
                args.k,
            )
            run_sql_check(
                target,
                segment_path,
                shard_segment_path,
                query,
                args.docs,
                args.k,
            )
    finally:
        if not args.keep_database:
            cleanup_database(args.admin_dsn, args.database)

    print('BM25v PostgreSQL diagnostic smoke passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
