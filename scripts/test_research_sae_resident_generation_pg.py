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
        description='Run a PostgreSQL-resident SAE generation smoke test.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--keep-output', action='store_true')
    parser.add_argument(
        '--schema',
        default='sae_research_resident_generation_smoke',
    )
    parser.add_argument('--library', type=Path)
    parser.add_argument('--doc-super-block-size', type=int, default=0)
    parser.add_argument(
        '--temp-postgres',
        action='store_true',
        help='Start an isolated PostgreSQL server without shared preload.',
    )
    return parser.parse_args()


def run_direct_query(
    conn: psycopg.Connection,
    schema: str,
    query_id: str,
    summary: dict,
) -> list[tuple[int, float, int, int, int, int]]:
    dims, weights = query_dims(summary, query_id)
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.doc_ord,
                r.score,
                r.opened_docs,
                r.block_entry_binary_steps,
                r.decoded_postings,
                r.memory_bytes
            FROM {}.sae_generations AS g,
                 {}.psql_bm25s_sae_block_max_query_generation(
                     g.generation,
                     %s::int4[],
                     %s::real[],
                     %s::int4,
                     NULL::tid[]
                 ) AS r
            WHERE g.generation_id = 'resident-smoke'
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema), sql.Identifier(schema)),
        (dims, weights, int(summary['top_k'])),
    ).fetchall()
    return [
        (
            int(row[0]),
            float(row[1]),
            int(row[2]),
            int(row[3]),
            int(row[4]),
            int(row[5]),
        )
        for row in rows
    ]


def run_resident_query(
    conn: psycopg.Connection,
    schema: str,
    query_id: str,
    summary: dict,
) -> list[tuple[int, float, int, int, int, int]]:
    dims, weights = query_dims(summary, query_id)
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.doc_ord,
                r.score,
                r.opened_docs,
                r.block_entry_binary_steps,
                r.decoded_postings,
                r.memory_bytes
            FROM {}.psql_bm25s_sae_readonly_index_query(
                'sae_generations'::regclass,
                %s::text,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        ('resident-smoke', dims, weights, int(summary['top_k'])),
    ).fetchall()
    return [
        (
            int(row[0]),
            float(row[1]),
            int(row[2]),
            int(row[3]),
            int(row[4]),
            int(row[5]),
        )
        for row in rows
    ]


def assert_resident_tid_mapping(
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
            FROM doc_tids,
                 {}.psql_bm25s_sae_readonly_index_query(
                     'sae_generations'::regclass,
                     %s::text,
                     %s::int4[],
                     %s::real[],
                     %s::int4,
                     doc_tids.tids
                 ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        ('resident-smoke', dims, weights, int(summary['top_k'])),
    ).fetchall()
    if not rows:
        raise AssertionError('expected resident TID-mapped rows')
    if any(row[1] is None for row in rows):
        raise AssertionError(f'expected non-null resident TIDs: {rows}')
    if any(row[3] <= 0 for row in rows):
        raise AssertionError(f'expected resident diagnostics: {rows}')


def assert_resident_visibility_continuation(
    conn: psycopg.Connection,
    schema: str,
    summary: dict,
) -> None:
    dims, weights = query_dims(summary, 'query-alpha')
    full_rows = conn.execute(
        sql.SQL(
            """
            SELECT r.doc_ord, r.score
            FROM {}.psql_bm25s_sae_readonly_index_query(
                'sae_generations'::regclass,
                %s::text,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        ('resident-smoke', dims, weights, 3),
    ).fetchall()
    if len(full_rows) < 3:
        raise AssertionError(f'expected enough rows for MVCC smoke: {full_rows}')

    hidden = [int(full_rows[0][0])]
    expected = [
        int(row[0])
        for row in full_rows
        if int(row[0]) not in hidden
    ][:2]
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
                SELECT array_agg(
                    CASE
                        WHEN doc_ord = ANY(%s::int4[]) THEN NULL::tid
                        ELSE ctid
                    END
                    ORDER BY doc_ord
                ) AS tids
                FROM sae_pg_docs
            )
            SELECT r.rank, r.ctid::text, r.doc_ord, r.opened_docs
            FROM doc_tids,
                 {}.psql_bm25s_sae_readonly_index_query(
                     'sae_generations'::regclass,
                     %s::text,
                     %s::int4[],
                     %s::real[],
                     %s::int4,
                     doc_tids.tids
                 ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (hidden, 'resident-smoke', dims, weights, 2),
    ).fetchall()
    actual = [int(row[2]) for row in rows]
    if actual != expected:
        raise AssertionError(
            f'visible continuation mismatch: hidden={hidden} '
            f'expected={expected} actual={actual}'
        )
    if any(row[1] is None for row in rows):
        raise AssertionError(f'visible rows should have non-null TIDs: {rows}')
    if rows[0][3] <= 2:
        raise AssertionError(
            f'expected continuation past invisible high-score docs: {rows}'
        )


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
    generation_path = output_dir / 'resident_generation.bin'
    summary_path = output_dir / 'resident_generation_summary.json'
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
            'resident-pg-generation-smoke',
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
            'sae_overlap_greedy',
            '--micro-block-size',
            '1',
            '--doc-super-block-size',
            str(args.doc_super_block_size),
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
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_create_table(%s, %s)'
            ).format(sql.Identifier(args.schema)),
            (args.schema, 'sae_generations'),
        )
        relation_name = f'{args.schema}.sae_generations'
        conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_upsert('
                '%s::regclass, %s, %s, %s::jsonb)'
            ).format(sql.Identifier(args.schema)),
            (
                relation_name,
                'resident-smoke',
                generation,
                '{"purpose": "smoke", "phase": "4.0"}',
            ),
        )
        conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_upsert('
                '%s::regclass, %s, %s, %s::jsonb)'
            ).format(sql.Identifier(args.schema)),
            (relation_name, 'smoke', generation, '{"purpose": "direct"}'),
        )
        conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_upsert('
                '%s::regclass, %s, %s, NULL::jsonb)'
            ).format(sql.Identifier(args.schema)),
            (relation_name, 'delete-smoke', generation),
        )
        deleted = conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_delete('
                '%s::regclass, %s)'
            ).format(sql.Identifier(args.schema)),
            (relation_name, 'delete-smoke'),
        ).fetchone()[0]
        if not deleted:
            raise AssertionError('expected delete-smoke generation to delete')
        listed = conn.execute(
            sql.SQL(
                'SELECT generation_id, generation_bytes, metadata '
                'FROM {}.psql_bm25s_sae_generation_list(%s::regclass)'
            ).format(sql.Identifier(args.schema)),
            (relation_name,),
        ).fetchall()
        listed_ids = [row[0] for row in listed]
        if listed_ids != ['resident-smoke', 'smoke']:
            raise AssertionError(f'unexpected generation list: {listed}')
        if any(int(row[1]) != len(generation) for row in listed):
            raise AssertionError(f'unexpected generation bytes: {listed}')
        if listed[0][2]['phase'] != '4.0':
            raise AssertionError(f'unexpected generation metadata: {listed}')
        conn.execute(
            sql.SQL('SET search_path TO {}, pg_temp').format(
                sql.Identifier(args.schema),
            )
        )
        for query_id, expected in summary['expected_doc_ords'].items():
            direct = run_direct_query(conn, args.schema, query_id, summary)
            resident = run_resident_query(conn, args.schema, query_id, summary)
            direct_doc_ords = [row[0] for row in direct]
            resident_doc_ords = [row[0] for row in resident]
            if resident_doc_ords != expected:
                raise AssertionError(
                    f'resident ranking mismatch for {query_id}: '
                    f'expected={expected} actual={resident_doc_ords}'
                )
            if resident != direct:
                raise AssertionError(
                    f'resident/direct mismatch for {query_id}: '
                    f'direct={direct} resident={resident}'
                )
            if any(row[4] != 0 for row in resident):
                raise AssertionError(
                    f'expected doc-bound fast path for {query_id}: '
                    f'{resident}'
                )
            if (
                summary['packed'].get('version') == 2
                and all(row[3] == 0 for row in resident)
            ):
                raise AssertionError(
                    f'expected super-block directory visits for {query_id}: '
                    f'{resident}'
                )
        assert_resident_tid_mapping(conn, args.schema, summary)
        assert_resident_visibility_continuation(conn, args.schema, summary)
        assert_tid_mapping(conn, args.schema, summary)

    print('resident PostgreSQL SAE generation smoke passed')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_resident_generation_pg_'))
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
    with tempfile.TemporaryDirectory(prefix='sae_resident_generation_pg_') as tmp:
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
