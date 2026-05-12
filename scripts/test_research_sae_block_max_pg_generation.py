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
from test_research_sae_block_max_pg_readonly import TempPostgres
from test_research_sae_block_max_sql_sidecar import make_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a compact PostgreSQL-resident SAE generation smoke.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--keep-output', action='store_true')
    parser.add_argument('--schema', default='sae_research_pg_generation_smoke')
    parser.add_argument('--library', type=Path)
    parser.add_argument(
        '--temp-postgres',
        action='store_true',
        help='Start an isolated PostgreSQL server without shared preload.',
    )
    return parser.parse_args()


def register_function(conn: psycopg.Connection, schema: str, library: Path) -> None:
    conn.execute(sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
        sql.Identifier(schema),
    ))
    conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_generation_create_table(
                schema_name text,
                table_name text
            )
            RETURNS void
            AS {}, 'psql_bm25s_sae_generation_create_table'
            LANGUAGE C VOLATILE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_generation_upsert(
                generation_table regclass,
                generation_id text,
                generation bytea,
                metadata jsonb DEFAULT '{{}}'::jsonb
            )
            RETURNS void
            AS {}, 'psql_bm25s_sae_generation_upsert'
            LANGUAGE C VOLATILE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_generation_delete(
                generation_table regclass,
                generation_id text
            )
            RETURNS boolean
            AS {}, 'psql_bm25s_sae_generation_delete'
            LANGUAGE C VOLATILE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_generation_list(
                generation_table regclass
            )
            RETURNS TABLE(
                generation_id text,
                generation_bytes int8,
                metadata jsonb,
                created_at timestamptz
            )
            AS {}, 'psql_bm25s_sae_generation_list'
            LANGUAGE C STABLE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_block_max_query_generation(
                generation bytea,
                query_dims int4[],
                query_weights real[],
                k int4 DEFAULT 100,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                rank int4,
                ctid tid,
                doc_ord int4,
                score float8,
                opened_blocks int4,
                opened_docs int4,
                scored_docs int4,
                block_entry_visits int8,
                block_entry_binary_steps int8,
                posting_slice_hits int8,
                decoded_postings int8,
                memory_bytes int8
            )
            AS {}, 'psql_bm25s_sae_block_max_query_generation'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_candidate_rerank_generation(
                generation bytea,
                query_dims int4[],
                query_weights real[],
                k int4 DEFAULT 100,
                active_dims int4 DEFAULT 12,
                postings_per_dim int4 DEFAULT 32,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                rank int4,
                ctid tid,
                doc_ord int4,
                score float8,
                selected_terms int4,
                candidate_docs int4,
                scored_docs int4,
                generator_entry_visits int8,
                generator_decoded_postings int8,
                candidate_postings int8,
                rerank_binary_steps int8,
                rerank_slice_hits int8,
                rerank_score_terms int8,
                rerank_doc_terms int8,
                memory_bytes int8
            )
            AS {}, 'psql_bm25s_sae_candidate_rerank_generation'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_readonly_index_query(
                generation_table regclass,
                index_id text,
                query_dims int4[],
                query_weights real[],
                k int4 DEFAULT 100,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                rank int4,
                ctid tid,
                doc_ord int4,
                score float8,
                opened_blocks int4,
                opened_docs int4,
                scored_docs int4,
                block_entry_visits int8,
                block_entry_binary_steps int8,
                posting_slice_hits int8,
                decoded_postings int8,
                memory_bytes int8
            )
            AS {}, 'psql_bm25s_sae_block_max_query_generation_by_id'
            LANGUAGE C STABLE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_block_max_query_generation_by_id(
                generation_table regclass,
                generation_id text,
                query_dims int4[],
                query_weights real[],
                k int4 DEFAULT 100,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                rank int4,
                ctid tid,
                doc_ord int4,
                score float8,
                opened_blocks int4,
                opened_docs int4,
                scored_docs int4,
                block_entry_visits int8,
                block_entry_binary_steps int8,
                posting_slice_hits int8,
                decoded_postings int8,
                memory_bytes int8
            )
            AS {}, 'psql_bm25s_sae_block_max_query_generation_by_id'
            LANGUAGE C STABLE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_candidate_rerank_generation_by_id(
                generation_table regclass,
                generation_id text,
                query_dims int4[],
                query_weights real[],
                k int4 DEFAULT 100,
                active_dims int4 DEFAULT 12,
                postings_per_dim int4 DEFAULT 32,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                rank int4,
                ctid tid,
                doc_ord int4,
                score float8,
                selected_terms int4,
                candidate_docs int4,
                scored_docs int4,
                generator_entry_visits int8,
                generator_decoded_postings int8,
                candidate_postings int8,
                rerank_binary_steps int8,
                rerank_slice_hits int8,
                rerank_score_terms int8,
                rerank_doc_terms int8,
                memory_bytes int8
            )
            AS {}, 'psql_bm25s_sae_candidate_rerank_generation_by_id'
            LANGUAGE C STABLE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )


def query_dims(summary: dict, query_id: str) -> tuple[list[int], list[float]]:
    rows = summary['query_dimensions'][query_id]
    return (
        [int(row['global_dim_id']) for row in rows],
        [float(row['query_weight']) for row in rows],
    )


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
            WHERE g.generation_id = 'smoke'
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (dims, weights, int(summary['top_k'])),
    ).fetchall()
    return [int(row[0]) for row in rows]


def assert_tid_mapping(
    conn: psycopg.Connection,
    schema: str,
    summary: dict,
) -> None:
    dims, weights = query_dims(summary, 'query-alpha')
    conn.execute('DROP TABLE IF EXISTS sae_pg_docs')
    conn.execute(
        'CREATE TEMP TABLE sae_pg_docs AS '
        'SELECT generate_series(0, %s)::int AS doc_ord',
        (summary['index']['documents'] - 1,),
    )
    rows = conn.execute(
        sql.SQL(
            """
            WITH doc_tids AS (
                SELECT array_agg(ctid ORDER BY doc_ord) AS tids
                FROM sae_pg_docs
            )
            SELECT r.rank, r.ctid::text, r.doc_ord, r.opened_docs
            FROM sae_generations AS g,
                 doc_tids,
                 {}.psql_bm25s_sae_block_max_query_generation(
                     g.generation,
                     %s::int4[],
                     %s::real[],
                     %s::int4,
                     doc_tids.tids
                 ) AS r
            WHERE g.generation_id = 'smoke'
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (dims, weights, int(summary['top_k'])),
    ).fetchall()
    if not rows:
        raise AssertionError('expected TID-mapped generation rows')
    if any(row[1] is None for row in rows):
        raise AssertionError(f'expected non-null TIDs: {rows}')
    if any(row[3] <= 0 for row in rows):
        raise AssertionError(f'expected diagnostics to be populated: {rows}')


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
    generation_path = output_dir / 'generation.bin'
    summary_path = output_dir / 'generation_summary.json'
    output_dir.mkdir(parents=True, exist_ok=True)
    exporter = repo_root / 'scripts' / 'research_sae_block_max_export_generation.py'
    subprocess.run(
        [
            sys.executable,
            str(exporter),
            '--run-id',
            'pg-generation-smoke',
            '--documents',
            str(documents_path),
            '--queries',
            str(queries_path),
            '--doc-latents',
            str(doc_latents_path),
            '--query-latents',
            str(query_latents_path),
            '--generation',
            str(generation_path),
            '--summary',
            str(summary_path),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            '3',
            '--layout',
            'sae_tree',
            '--block-size',
            '2',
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
            ('smoke', generation),
        )
        for query_id, expected in summary['expected_doc_ords'].items():
            actual = run_query(conn, args.schema, query_id, summary)
            if actual != expected:
                raise AssertionError(
                    f'generation ranking mismatch for {query_id}: '
                    f'expected={expected} actual={actual}'
                )
        assert_tid_mapping(conn, args.schema, summary)

    print('compact PostgreSQL SAE generation smoke passed')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_generation_pg_'))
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
    with tempfile.TemporaryDirectory(prefix='sae_generation_pg_') as tmp:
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
