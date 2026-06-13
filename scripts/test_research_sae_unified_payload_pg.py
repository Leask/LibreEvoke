#!/usr/bin/env python3

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import BinaryIO

import psycopg
from psycopg import sql

from test_research_sae_block_max_pg_readonly import TempPostgres
from test_research_sae_block_max_sql_sidecar import make_records


MAGIC = b'UBMXM001'
VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a PostgreSQL unified BM25+SAE payload smoke.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--keep-output', action='store_true')
    parser.add_argument('--schema', default='sae_research_unified_pg_smoke')
    parser.add_argument('--library', type=Path)
    parser.add_argument(
        '--temp-postgres',
        action='store_true',
        help='Start an isolated PostgreSQL server without shared preload.',
    )
    parser.add_argument(
        '--shared-preload',
        action='store_true',
        help='Load ii42 in shared_preload_libraries for holder-path checks.',
    )
    return parser.parse_args()


def read_u8(handle: BinaryIO) -> int:
    return struct.unpack('<B', handle.read(1))[0]


def read_u32(handle: BinaryIO) -> int:
    return struct.unpack('<I', handle.read(4))[0]


def read_f32(handle: BinaryIO) -> float:
    return struct.unpack('<f', handle.read(4))[0]


def read_string(handle: BinaryIO) -> str:
    length = read_u32(handle)
    return handle.read(length).decode('utf-8')


def read_payload_expectations(
    payload_path: Path,
) -> tuple[int, dict[str, list[int]]]:
    with payload_path.open('rb') as handle:
        magic = handle.read(len(MAGIC))
        if magic != MAGIC:
            raise ValueError('unexpected unified payload magic')
        version = read_u32(handle)
        if version != VERSION:
            raise ValueError(f'unexpected unified payload version: {version}')

        top_k = read_u32(handle)
        doc_count = read_u32(handle)
        query_count = read_u32(handle)
        max_global_dim_id = read_u32(handle)
        doc_vector_pair_count = read_u32(handle)
        impact_head_pair_count = read_u32(handle)
        _query_dim_count = read_u32(handle)
        _expected_count = read_u32(handle)
        _sae_active_dims = read_u32(handle)
        _sae_postings_per_dim = read_u32(handle)
        _bm25_active_terms = read_u32(handle)
        _bm25_postings_per_term = read_u32(handle)
        _bm25_candidate_k = read_u32(handle)
        _bm25_weight = read_f32(handle)
        _sae_weight = read_f32(handle)

        for _ in range(doc_count):
            _doc_ord = read_u32(handle)
            _tie_ord = read_u32(handle)
        for _ in range(max_global_dim_id + 1):
            _source = read_u8(handle)
        for _ in range(doc_count + 1):
            _start = read_u32(handle)
        for _ in range(doc_vector_pair_count):
            _global_dim_id = read_u32(handle)
            _impact = read_f32(handle)
        for _ in range(max_global_dim_id + 2):
            _start = read_u32(handle)
        for _ in range(impact_head_pair_count):
            _doc_ord = read_u32(handle)
            _impact = read_f32(handle)

        expected_by_query: dict[str, list[int]] = {}
        for _ in range(query_count):
            query_id = read_string(handle)
            dim_count = read_u32(handle)
            expected_count = read_u32(handle)
            for _ in range(dim_count):
                _global_dim_id = read_u32(handle)
                _query_weight = read_f32(handle)
            expected: list[int] = []
            for _ in range(expected_count):
                expected.append(read_u32(handle))
                _score = read_f32(handle)
            expected_by_query[query_id] = expected[:top_k]

        trailing = handle.read(1)
        if trailing:
            raise ValueError('unexpected trailing payload bytes')
    return doc_count, expected_by_query


def register_functions(
    conn: psycopg.Connection,
    schema: str,
    library: Path,
) -> None:
    conn.execute(sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
        sql.Identifier(schema),
    ))
    conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_unified_payload_query(
                payload bytea,
                query_filter text DEFAULT NULL,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                query_id text,
                rank int4,
                ctid tid,
                doc_ord int4,
                score float8,
                selected_sae_terms int4,
                bm25_terms int4,
                sae_candidate_docs int4,
                bm25_candidate_docs int4,
                candidate_overlap_docs int4,
                candidate_docs int4,
                scored_docs int4,
                sae_postings int8,
                bm25_postings int8,
                bm25_docs_touched int8,
                rerank_doc_terms int8,
                rerank_score_terms int8,
                memory_bytes int8
            )
            AS {}, 'ii42_unified_payload_query'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_unified_payload_query_by_id(
                generation_table regclass,
                generation_id text,
                query_filter text DEFAULT NULL,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                query_id text,
                rank int4,
                ctid tid,
                doc_ord int4,
                score float8,
                selected_sae_terms int4,
                bm25_terms int4,
                sae_candidate_docs int4,
                bm25_candidate_docs int4,
                candidate_overlap_docs int4,
                candidate_docs int4,
                scored_docs int4,
                sae_postings int8,
                bm25_postings int8,
                bm25_docs_touched int8,
                rerank_doc_terms int8,
                rerank_score_terms int8,
                memory_bytes int8
            )
            AS {}, 'ii42_unified_payload_query_by_id'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_sae_generation_publish_shared(
                generation_table regclass,
                generation_id text,
                payload_kind text
            )
            RETURNS boolean
            AS {}, 'ii42_sae_generation_publish_shared'
            LANGUAGE C VOLATILE PARALLEL UNSAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_sae_generation_shared_resident(
                generation_table regclass,
                generation_id text,
                payload_kind text
            )
            RETURNS boolean
            AS {}, 'ii42_sae_generation_shared_resident'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_sae_shared_resident_available()
            RETURNS boolean
            AS {}, 'ii42_sae_shared_resident_available'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )


def fetch_direct_rankings(
    conn: psycopg.Connection,
    schema: str,
    payload: bytes,
    query_filter: str | None = None,
) -> dict[str, list[int]]:
    rows = conn.execute(
        sql.SQL(
            """
            SELECT query_id, doc_ord
            FROM {}.ii42_unified_payload_query(%s, %s, NULL)
            ORDER BY query_id, rank
            """
        ).format(sql.Identifier(schema)),
        (payload, query_filter),
    ).fetchall()
    rankings: dict[str, list[int]] = {}
    for query_id, doc_ord in rows:
        rankings.setdefault(str(query_id), []).append(int(doc_ord))
    return rankings


def fetch_by_id_rankings(
    conn: psycopg.Connection,
    function_schema: str,
    generation_table: str,
    generation_id: str,
    query_filter: str | None = None,
) -> dict[str, list[int]]:
    rows = conn.execute(
        sql.SQL(
            """
            SELECT query_id, doc_ord
            FROM {}.ii42_unified_payload_query_by_id(
                %s::regclass,
                %s,
                %s,
                NULL
            )
            ORDER BY query_id, rank
            """
        ).format(sql.Identifier(function_schema)),
        (generation_table, generation_id, query_filter),
    ).fetchall()
    rankings: dict[str, list[int]] = {}
    for query_id, doc_ord in rows:
        rankings.setdefault(str(query_id), []).append(int(doc_ord))
    return rankings


def assert_tid_mapping(
    conn: psycopg.Connection,
    schema: str,
    payload: bytes,
    doc_count: int,
) -> None:
    conn.execute('DROP TABLE IF EXISTS sae_unified_docs')
    conn.execute(
        'CREATE TEMP TABLE sae_unified_docs AS '
        'SELECT generate_series(0, %s)::int AS doc_ord',
        (doc_count - 1,),
    )
    rows = conn.execute(
        sql.SQL(
            """
            WITH doc_tids AS (
                SELECT array_agg(ctid ORDER BY doc_ord) AS tids
                FROM sae_unified_docs
            )
            SELECT r.rank, r.ctid::text, r.doc_ord, r.candidate_docs
            FROM doc_tids,
                 {}.ii42_unified_payload_query(
                     %s,
                     'query-alpha',
                     doc_tids.tids
                 ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (payload,),
    ).fetchall()
    if not rows:
        raise AssertionError('expected TID-mapped unified rows')
    if any(row[1] is None for row in rows):
        raise AssertionError(f'expected non-null TIDs: {rows}')
    if any(row[3] <= 0 for row in rows):
        raise AssertionError(f'expected populated diagnostics: {rows}')


def run_smoke(
    base: Path,
    repo_root: Path,
    args: argparse.Namespace,
    dsn: str,
) -> None:
    (
        documents_path,
        queries_path,
        doc_latents_path,
        query_latents_path,
        output_dir,
    ) = make_records(base)
    payload_path = output_dir / 'unified_payload.ubmx'
    summary_path = output_dir / 'unified_payload_summary.json'
    output_dir.mkdir(parents=True, exist_ok=True)
    exporter = repo_root / 'scripts' / 'research_sae_unified_payload_export.py'
    subprocess.run(
        [
            sys.executable,
            str(exporter),
            '--documents',
            str(documents_path),
            '--queries',
            str(queries_path),
            '--doc-latents',
            str(doc_latents_path),
            '--query-latents',
            str(query_latents_path),
            '--payload',
            str(payload_path),
            '--summary',
            str(summary_path),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            '3',
            '--sae-active-dims',
            '8',
            '--sae-postings-per-dim',
            '8',
            '--bm25-postings-per-term',
            '8',
            '--bm25-candidate-k',
            '8',
        ],
        check=True,
    )

    library = args.library or repo_root / 'ii42.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')
    payload = payload_path.read_bytes()
    doc_count, expected = read_payload_expectations(payload_path)

    with psycopg.connect(dsn, autocommit=True) as conn:
        if args.shared_preload:
            conn.execute('CREATE EXTENSION IF NOT EXISTS ii42')
            conn.execute(sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
                sql.Identifier(args.schema),
            ))
            conn.execute(
                sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(args.schema))
            )
            function_schema = 'public'
        else:
            register_functions(conn, args.schema, library.resolve())
            function_schema = args.schema
        generation_table = f'{args.schema}.unified_generations'

        actual = fetch_direct_rankings(conn, function_schema, payload)
        if actual != expected:
            raise AssertionError(
                f'direct unified rankings diverged:\n'
                f'expected={expected}\nactual={actual}'
            )

        conn.execute(
            sql.SQL(
                """
                CREATE TABLE {}.unified_generations(
                    generation_id text PRIMARY KEY,
                    generation bytea NOT NULL
                )
                """
            ).format(sql.Identifier(args.schema))
        )
        conn.execute(
            sql.SQL(
                'INSERT INTO {}.unified_generations VALUES (%s, %s)'
            ).format(sql.Identifier(args.schema)),
            ('smoke', payload),
        )
        conn.execute(
            sql.SQL(
                'INSERT INTO {}.unified_generations VALUES (%s, %s)'
            ).format(sql.Identifier(args.schema)),
            ('autoload', payload),
        )
        conn.execute(
            sql.SQL(
                'INSERT INTO {}.unified_generations VALUES (%s, %s)'
            ).format(sql.Identifier(args.schema)),
            ('corrupt', b'not-a-valid-generation'),
        )
        published = conn.execute(
            sql.SQL(
                """
                SELECT {}.ii42_sae_generation_publish_shared(
                    %s::regclass,
                    'smoke',
                    'block_max'
                )
                """
            ).format(sql.Identifier(function_schema)),
            (generation_table,),
        ).fetchone()[0]
        if bool(published):
            resident = conn.execute(
                sql.SQL(
                    """
                    SELECT {}.ii42_sae_generation_shared_resident(
                        %s::regclass,
                        'smoke',
                        'block_max'
                    )
                    """
                ).format(sql.Identifier(function_schema)),
                (generation_table,),
            ).fetchone()[0]
            if not bool(resident):
                raise AssertionError('expected shared resident UBMX probe')
        by_id = fetch_by_id_rankings(
            conn,
            function_schema,
            generation_table,
            'smoke',
        )
        if by_id != expected:
            raise AssertionError(
                f'by-id unified rankings diverged:\n'
                f'expected={expected}\nactual={by_id}'
            )
        if conn.execute(
            sql.SQL(
                """
                SELECT {}.ii42_sae_generation_shared_resident(
                    %s::regclass,
                    'autoload',
                    'block_max'
                )
                """
            ).format(sql.Identifier(function_schema)),
            (generation_table,),
        ).fetchone()[0]:
            raise AssertionError('autoload UBMX generation was resident early')
        autoload = fetch_by_id_rankings(
            conn,
            function_schema,
            generation_table,
            'autoload',
        )
        if autoload != expected:
            raise AssertionError(
                f'autoload unified rankings diverged:\n'
                f'expected={expected}\nactual={autoload}'
            )
        holder_available = conn.execute(
            sql.SQL('SELECT {}.ii42_sae_shared_resident_available()').format(
                sql.Identifier(function_schema),
            )
        ).fetchone()[0]
        if args.shared_preload and not holder_available:
            raise AssertionError('shared-preload smoke did not initialize holder')
        if holder_available:
            corrupt_published = conn.execute(
                sql.SQL(
                    """
                    SELECT {}.ii42_sae_generation_publish_shared(
                        %s::regclass,
                        'corrupt',
                        'block_max'
                    )
                    """
                ).format(sql.Identifier(function_schema)),
                (generation_table,),
            ).fetchone()[0]
            if corrupt_published:
                raise AssertionError('corrupt UBMX generation published')
            corrupt_resident = conn.execute(
                sql.SQL(
                    """
                    SELECT {}.ii42_sae_generation_shared_resident(
                        %s::regclass,
                        'corrupt',
                        'block_max'
                    )
                    """
                ).format(sql.Identifier(function_schema)),
                (generation_table,),
            ).fetchone()[0]
            if corrupt_resident:
                raise AssertionError('corrupt UBMX generation is resident')
            autoload_resident = conn.execute(
                sql.SQL(
                    """
                    SELECT {}.ii42_sae_generation_shared_resident(
                        %s::regclass,
                        'autoload',
                        'block_max'
                    )
                    """
                ).format(sql.Identifier(function_schema)),
                (generation_table,),
            ).fetchone()[0]
            if not autoload_resident:
                raise AssertionError(
                    'UBMX fallback load did not publish shared resident'
                )

        filtered = fetch_direct_rankings(
            conn,
            function_schema,
            payload,
            query_filter='query-beta',
        )
        if filtered != {'query-beta': expected['query-beta']}:
            raise AssertionError(f'query_filter failed: {filtered}')

        assert_tid_mapping(conn, function_schema, payload, doc_count)

    print('unified BM25+SAE PostgreSQL payload smoke passed')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_unified_pg_'))
        print(f'keeping smoke output in {base}')
        temp_pg = (
            TempPostgres(base, args.shared_preload)
            if args.temp_postgres else None
        )
        try:
            if temp_pg is not None:
                temp_pg.start()
            run_smoke(base, repo_root, args, temp_pg.dsn if temp_pg else args.dsn)
        finally:
            if temp_pg is not None:
                temp_pg.stop()
        return 0
    with tempfile.TemporaryDirectory(prefix='sae_unified_pg_') as tmp:
        base = Path(tmp)
        temp_pg = (
            TempPostgres(base, args.shared_preload)
            if args.temp_postgres else None
        )
        try:
            if temp_pg is not None:
                temp_pg.start()
            run_smoke(base, repo_root, args, temp_pg.dsn if temp_pg else args.dsn)
        finally:
            if temp_pg is not None:
                temp_pg.stop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
