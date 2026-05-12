#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import psycopg
from psycopg import sql

from research_sae_common import read_json
from test_research_sae_block_max_pg_generation import (
    assert_tid_mapping,
    query_dims,
    register_function,
)
from test_research_sae_block_max_pg_readonly import TempPostgres
from test_research_sae_block_max_sql_sidecar import make_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a packed PostgreSQL SAE generation smoke test.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--keep-output', action='store_true')
    parser.add_argument(
        '--schema',
        default='sae_research_packed_pg_generation_smoke',
    )
    parser.add_argument('--library', type=Path)
    parser.add_argument(
        '--temp-postgres',
        action='store_true',
        help='Start an isolated PostgreSQL server without shared preload.',
    )
    return parser.parse_args()


def run_query(
    conn: psycopg.Connection,
    schema: str,
    query_id: str,
    summary: dict,
) -> list[int]:
    dims, weights = query_dims(summary, query_id)
    rows = conn.execute(
        sql.SQL(
            """
            SELECT r.doc_ord
            FROM sae_generations AS g,
                 {}.psql_bm25s_sae_block_max_query_generation(
                     g.generation,
                     %s::int4[],
                     %s::real[],
                     %s::int4,
                     NULL::tid[]
                 ) AS r
            WHERE g.generation_id = 'packed-smoke'
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (dims, weights, int(summary['top_k'])),
    ).fetchall()
    return [int(row[0]) for row in rows]


def run_candidate_query(
    conn: psycopg.Connection,
    schema: str,
    query_id: str,
    summary: dict,
) -> tuple[list[int], list[tuple]]:
    dims, weights = query_dims(summary, query_id)
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.doc_ord,
                r.selected_terms,
                r.candidate_docs,
                r.generator_entry_visits,
                r.generator_decoded_postings,
                r.rerank_binary_steps,
                r.rerank_doc_terms
            FROM sae_generations AS g,
                 {}.psql_bm25s_sae_candidate_rerank_generation_by_id(
                     'sae_generations'::regclass,
                     g.generation_id,
                     %s::int4[],
                     %s::real[],
                     %s::int4,
                     %s::int4,
                     %s::int4,
                     NULL::tid[]
                 ) AS r
            WHERE g.generation_id = 'packed-smoke'
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (dims, weights, int(summary['top_k']), 2, 6),
    ).fetchall()
    return [int(row[0]) for row in rows], rows


def assert_packed_diagnostics(
    conn: psycopg.Connection,
    schema: str,
    query_id: str,
    summary: dict,
) -> None:
    dims, weights = query_dims(summary, query_id)
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.block_entry_binary_steps,
                r.memory_bytes,
                r.decoded_postings
            FROM sae_generations AS g,
                 {}.psql_bm25s_sae_block_max_query_generation(
                     g.generation,
                     %s::int4[],
                     %s::real[],
                     %s::int4,
                     NULL::tid[]
                 ) AS r
            WHERE g.generation_id = 'packed-smoke'
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (dims, weights, int(summary['top_k'])),
    ).fetchall()
    if not rows:
        raise AssertionError('expected packed diagnostic rows')
    if any(int(row[0]) != 0 for row in rows):
        raise AssertionError(f'expected query-plan lookup path: {rows}')
    if any(int(row[1]) <= 0 or int(row[2]) <= 0 for row in rows):
        raise AssertionError(f'expected populated diagnostics: {rows}')


def assert_candidate_rerank(
    conn: psycopg.Connection,
    schema: str,
    summary: dict,
) -> None:
    for query_id, expected in summary['expected_doc_ords'].items():
        actual, rows = run_candidate_query(conn, schema, query_id, summary)
        if actual != expected:
            raise AssertionError(
                f'candidate rerank mismatch for {query_id}: '
                f'expected={expected} actual={actual}'
            )
        if not rows:
            raise AssertionError('expected candidate rerank rows')
        if any(int(row[1]) != 2 for row in rows):
            raise AssertionError(f'expected two selected terms: {rows}')
        if any(int(row[2]) <= 0 for row in rows):
            raise AssertionError(f'expected candidate docs: {rows}')
        if any(int(row[3]) != 2 for row in rows):
            raise AssertionError(f'expected impact-head generator path: {rows}')
        if any(int(row[4]) <= 0 for row in rows):
            raise AssertionError(f'expected decoded impact-head postings: {rows}')
        if any(int(row[5]) != 0 for row in rows):
            raise AssertionError(f'expected doc-vector rerank path: {rows}')
        if any(int(row[6]) <= 0 for row in rows):
            raise AssertionError(f'expected doc-vector term scans: {rows}')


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
    generation_path = output_dir / 'packed_generation.bin'
    summary_path = output_dir / 'packed_generation_summary.json'
    output_dir.mkdir(parents=True, exist_ok=True)
    exporter = (
        repo_root / 'scripts'
        / 'research_sae_block_max_export_packed_microblock.py'
    )
    subprocess.run(
        [
            sys.executable,
            str(exporter),
            '--run-id',
            'packed-pg-generation-smoke',
            '--documents',
            str(documents_path),
            '--queries',
            str(queries_path),
            '--doc-latents',
            str(doc_latents_path),
            '--query-latents',
            str(query_latents_path),
            '--payload',
            str(generation_path),
            '--summary',
            str(summary_path),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            '3',
            '--layout',
            'sae_tree',
            '--micro-block-size',
            '2',
            '--include-doc-vectors',
            '--impact-head-size',
            '6',
        ],
        check=True,
    )

    library = args.library or repo_root / 'psql_bm25s.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')
    summary = read_json(summary_path)
    generation = generation_path.read_bytes()

    with psycopg.connect(dsn, autocommit=True) as conn:
        register_function(conn, args.schema, library.resolve())
        conn.execute(
            'CREATE TEMP TABLE sae_generations('
            'generation_id text PRIMARY KEY, generation bytea NOT NULL)'
        )
        conn.execute(
            'INSERT INTO sae_generations(generation_id, generation) '
            'VALUES (%s, %s)',
            ('packed-smoke', generation),
        )
        conn.execute(
            'INSERT INTO sae_generations(generation_id, generation) '
            'VALUES (%s, %s)',
            ('smoke', generation),
        )
        for query_id, expected in summary['expected_doc_ords'].items():
            actual = run_query(conn, args.schema, query_id, summary)
            if actual != expected:
                raise AssertionError(
                    f'packed generation mismatch for {query_id}: '
                    f'expected={expected} actual={actual}'
                )
        assert_packed_diagnostics(
            conn,
            args.schema,
            next(iter(summary['expected_doc_ords'])),
            summary,
        )
        assert_tid_mapping(conn, args.schema, summary)
        assert_candidate_rerank(conn, args.schema, summary)

    print('packed PostgreSQL SAE generation smoke passed')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_packed_generation_pg_'))
        print(f'keeping smoke output in {base}')
        temp_pg = TempPostgres(base) if args.temp_postgres else None
        try:
            if temp_pg is not None:
                temp_pg.start()
            run_smoke(base, repo_root, args, temp_pg.dsn if temp_pg else args.dsn)
        finally:
            if temp_pg is not None:
                temp_pg.stop()
        return 0
    with tempfile.TemporaryDirectory(prefix='sae_packed_generation_pg_') as tmp:
        base = Path(tmp)
        temp_pg = TempPostgres(base) if args.temp_postgres else None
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
