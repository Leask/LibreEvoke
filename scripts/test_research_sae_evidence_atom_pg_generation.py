#!/usr/bin/env python3

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import psycopg
from psycopg import sql

from research_sae_milestone4_evidence_payload import COMPACT_MAGIC, build_payload
from test_research_sae_block_max_pg_readonly import TempPostgres


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a PostgreSQL EATMH001/EATMH002 evidence-atom smoke.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--keep-output', action='store_true')
    parser.add_argument('--schema', default='sae_evidence_atom_pg_smoke')
    parser.add_argument('--library', type=Path)
    parser.add_argument(
        '--temp-postgres',
        action='store_true',
        help='Start an isolated PostgreSQL server without shared preload.',
    )
    return parser.parse_args()


def register_functions(
    conn: psycopg.Connection,
    schema: str,
    library: Path,
) -> None:
    conn.execute(
        sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
            sql.Identifier(schema),
        )
    )
    conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_evidence_atom_query(
                generation bytea,
                query_atoms int4[],
                query_weights real[],
                k int4 DEFAULT 100,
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
            AS {}, 'psql_bm25s_evidence_atom_query'
            LANGUAGE C STABLE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_evidence_atom_query_by_id(
                generation_table regclass,
                generation_id text,
                query_atoms int4[],
                query_weights real[],
                k int4 DEFAULT 100,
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
            AS {}, 'psql_bm25s_evidence_atom_query_by_id'
            LANGUAGE C STABLE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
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
            CREATE FUNCTION {}.psql_bm25s_sae_generation_cache_clear()
            RETURNS void
            AS {}, 'psql_bm25s_sae_generation_cache_clear'
            LANGUAGE C VOLATILE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.psql_bm25s_sae_generation_cache_state()
            RETURNS TABLE(
                relation_oid oid,
                generation_id text,
                payload_kind text,
                revision text,
                memory_bytes int8,
                hits int8,
                doc_count int4
            )
            AS {}, 'psql_bm25s_sae_generation_cache_state'
            LANGUAGE C STABLE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )


def make_payload(
    path: Path,
    *,
    variant: str = 'base',
) -> tuple[bytes, list[int], list[float], list[int]]:
    doc_ids = ['doc-a', 'doc-b', 'doc-c', 'doc-d']
    doc_row_budget = 0
    magic = None
    if variant == 'updated':
        rows = [
            {'latent:gpu': 0.10, 'token:cuda': 0.05, 'token:kernel': 0.40},
            {'latent:gpu': 0.20, 'token:cuda': 0.10, 'token:memory': 0.50},
            {'latent:graph': 0.80, 'token:graph': 1.10, 'token:neural': 0.70},
            {'latent:gpu': 1.20, 'token:optimization': 1.50},
        ]
    else:
        rows = [
            {'latent:gpu': 0.35, 'token:cuda': 1.00, 'token:kernel': 0.40},
            {'latent:gpu': 0.90, 'token:cuda': 0.20, 'token:memory': 0.50},
            {'latent:graph': 0.80, 'token:graph': 1.10, 'token:neural': 0.70},
            {'latent:gpu': 0.40, 'token:optimization': 0.95},
        ]
    if variant == 'compact':
        doc_row_budget = 1
        magic = COMPACT_MAGIC
    payload = build_payload(
        rows=rows,
        candidate_rows=rows,
        doc_ids=doc_ids,
        head_size=3,
        doc_row_budget=doc_row_budget,
        **({'magic': magic} if magic is not None else {}),
    )
    payload.write(path)
    query_atoms = {
        'latent:gpu': 2.0,
        'token:cuda': 1.0,
        'token:optimization': 0.5,
    }
    ranking, _counters = payload.query(query_atoms, top_k=3)
    doc_ord_by_id = {
        doc_id: doc_ord
        for doc_ord, doc_id in enumerate(doc_ids)
    }
    dims = [
        payload.atom_to_ord[atom]
        for atom in query_atoms
    ]
    weights = [
        float(weight)
        for weight in query_atoms.values()
    ]
    expected = [
        doc_ord_by_id[doc_id]
        for doc_id, _score in ranking
    ]
    return path.read_bytes(), dims, weights, expected


def cache_rows(conn: psycopg.Connection, schema: str) -> list[tuple]:
    return conn.execute(
        sql.SQL(
            """
            SELECT generation_id, payload_kind, hits, doc_count
            FROM {}.psql_bm25s_sae_generation_cache_state()
            ORDER BY generation_id, payload_kind
            """
        ).format(sql.Identifier(schema))
    ).fetchall()


def assert_cache_state(
    conn: psycopg.Connection,
    schema: str,
    *,
    expected_rows: int,
    min_hits: int = 0,
) -> None:
    rows = cache_rows(conn, schema)
    if len(rows) != expected_rows:
        raise AssertionError(
            f'unexpected cache row count: expected={expected_rows} rows={rows}'
        )
    if rows and int(rows[0][2]) < min_hits:
        raise AssertionError(f'expected cache hits >= {min_hits}: {rows}')
    if rows and rows[0][1] != 'evidence_atom':
        raise AssertionError(f'expected evidence cache row: {rows}')


def query_direct(
    conn: psycopg.Connection,
    schema: str,
    generation: bytes,
    dims: list[int],
    weights: list[float],
    *,
    k: int,
) -> list[tuple[int, float, int, int, int]]:
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.doc_ord,
                r.score,
                r.candidate_docs,
                r.scored_docs,
                r.rerank_score_terms
            FROM {}.psql_bm25s_evidence_atom_query(
                %s::bytea,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (generation, dims, weights, k),
    ).fetchall()
    return [
        (int(row[0]), float(row[1]), int(row[2]), int(row[3]), int(row[4]))
        for row in rows
    ]


def query_by_id(
    conn: psycopg.Connection,
    schema: str,
    dims: list[int],
    weights: list[float],
    *,
    k: int,
) -> list[tuple[int, float, int, int, int]]:
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.doc_ord,
                r.score,
                r.candidate_docs,
                r.scored_docs,
                r.rerank_score_terms
            FROM {}.psql_bm25s_evidence_atom_query_by_id(
                'evidence_generations'::regclass,
                %s::text,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        ('evidence-smoke', dims, weights, k),
    ).fetchall()
    return [
        (int(row[0]), float(row[1]), int(row[2]), int(row[3]), int(row[4]))
        for row in rows
    ]


def assert_tid_visibility(
    conn: psycopg.Connection,
    schema: str,
    generation: bytes,
    dims: list[int],
    weights: list[float],
    expected: list[int],
) -> None:
    hidden = [expected[0]]
    conn.execute(
        'CREATE TEMP TABLE evidence_docs AS '
        'SELECT generate_series(0, 3) AS doc_ord'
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
                FROM evidence_docs
            )
            SELECT r.ctid::text, r.doc_ord
            FROM doc_tids,
                 {}.psql_bm25s_evidence_atom_query(
                     %s::bytea,
                     %s::int4[],
                     %s::real[],
                     %s::int4,
                     doc_tids.tids
                 ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (hidden, generation, dims, weights, 2),
    ).fetchall()
    actual = [int(row[1]) for row in rows]
    visible_expected = [
        doc_ord
        for doc_ord in expected
        if doc_ord not in hidden
    ][:2]
    if actual != visible_expected:
        raise AssertionError(
            f'evidence visibility mismatch: expected={visible_expected} '
            f'actual={actual}'
        )
    if any(row[0] is None for row in rows):
        raise AssertionError(f'expected non-null visible TIDs: {rows}')


def run_smoke(base: Path, repo_root: Path, args: argparse.Namespace, dsn: str) -> None:
    payload_path = base / 'evidence.bin'
    updated_payload_path = base / 'evidence_updated.bin'
    generation, dims, weights, expected = make_payload(payload_path)
    (
        updated_generation,
        updated_dims,
        updated_weights,
        updated_expected,
    ) = make_payload(updated_payload_path, variant='updated')
    compact_payload_path = base / 'evidence_compact.bin'
    (
        compact_generation,
        compact_dims,
        compact_weights,
        compact_expected,
    ) = make_payload(compact_payload_path, variant='compact')
    library = args.library or repo_root / 'psql_bm25s.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')

    with psycopg.connect(dsn, autocommit=True) as conn:
        register_functions(conn, args.schema, library.resolve())
        conn.execute(
            sql.SQL('SET search_path TO {}, pg_temp').format(
                sql.Identifier(args.schema),
            )
        )
        direct = query_direct(
            conn,
            args.schema,
            generation,
            dims,
            weights,
            k=3,
        )
        direct_doc_ords = [row[0] for row in direct]
        if direct_doc_ords != expected:
            raise AssertionError(
                f'direct evidence mismatch: expected={expected} '
                f'actual={direct_doc_ords}'
            )
        if direct[0][2] <= 0 or direct[0][3] <= 0 or direct[0][4] <= 0:
            raise AssertionError(f'expected populated diagnostics: {direct}')
        compact_direct = query_direct(
            conn,
            args.schema,
            compact_generation,
            compact_dims,
            compact_weights,
            k=3,
        )
        compact_doc_ords = [row[0] for row in compact_direct]
        if compact_doc_ords != compact_expected:
            raise AssertionError(
                f'compact direct mismatch: expected={compact_expected} '
                f'actual={compact_doc_ords}'
            )

        conn.execute(
            sql.SQL('SELECT {}.psql_bm25s_sae_generation_create_table(%s, %s)')
            .format(sql.Identifier(args.schema)),
            (args.schema, 'evidence_generations'),
        )
        conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_upsert('
                '%s::regclass, %s, %s, %s::jsonb)'
            ).format(sql.Identifier(args.schema)),
            (
                f'{args.schema}.evidence_generations',
                'evidence-smoke',
                generation,
                '{"purpose": "evidence-atom-smoke"}',
            ),
        )
        assert_cache_state(conn, args.schema, expected_rows=0)
        resident = query_by_id(conn, args.schema, dims, weights, k=3)
        if resident != direct:
            raise AssertionError(f'resident/direct mismatch: {resident} {direct}')
        assert_cache_state(conn, args.schema, expected_rows=1)
        resident_again = query_by_id(conn, args.schema, dims, weights, k=3)
        if resident_again != direct:
            raise AssertionError(
                f'resident cache-hit mismatch: {resident_again} {direct}'
            )
        assert_cache_state(conn, args.schema, expected_rows=1, min_hits=1)
        conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_upsert('
                '%s::regclass, %s, %s, %s::jsonb)'
            ).format(sql.Identifier(args.schema)),
            (
                f'{args.schema}.evidence_generations',
                'evidence-compact',
                compact_generation,
                '{"purpose": "evidence-atom-compact-smoke"}',
            ),
        )
        compact_resident = conn.execute(
            sql.SQL(
                """
                SELECT r.doc_ord, r.score
                FROM {}.psql_bm25s_evidence_atom_query_by_id(
                    'evidence_generations'::regclass,
                    %s::text,
                    %s::int4[],
                    %s::real[],
                    %s::int4,
                    NULL::tid[]
                ) AS r
                ORDER BY r.rank
                """
            ).format(sql.Identifier(args.schema)),
            ('evidence-compact', compact_dims, compact_weights, 3),
        ).fetchall()
        compact_resident_doc_ords = [int(row[0]) for row in compact_resident]
        if compact_resident_doc_ords != compact_expected:
            raise AssertionError(
                f'compact resident mismatch: expected={compact_expected} '
                f'actual={compact_resident_doc_ords}'
            )
        assert_cache_state(conn, args.schema, expected_rows=2)

        updated_direct = query_direct(
            conn,
            args.schema,
            updated_generation,
            updated_dims,
            updated_weights,
            k=3,
        )
        updated_direct_doc_ords = [row[0] for row in updated_direct]
        if updated_direct_doc_ords != updated_expected:
            raise AssertionError(
                f'updated direct mismatch: expected={updated_expected} '
                f'actual={updated_direct_doc_ords}'
            )
        if updated_expected == expected:
            raise AssertionError('updated payload should change ranking order')
        conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_upsert('
                '%s::regclass, %s, %s, %s::jsonb)'
            ).format(sql.Identifier(args.schema)),
            (
                f'{args.schema}.evidence_generations',
                'evidence-smoke',
                updated_generation,
                '{"purpose": "evidence-atom-updated"}',
            ),
        )
        assert_cache_state(conn, args.schema, expected_rows=1)
        updated_resident = query_by_id(
            conn,
            args.schema,
            updated_dims,
            updated_weights,
            k=3,
        )
        if updated_resident != updated_direct:
            raise AssertionError(
                f'updated resident/direct mismatch: '
                f'{updated_resident} {updated_direct}'
            )
        assert_cache_state(conn, args.schema, expected_rows=2)

        deleted = conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_delete('
                '%s::regclass, %s)'
            ).format(sql.Identifier(args.schema)),
            (f'{args.schema}.evidence_generations', 'evidence-smoke'),
        ).fetchone()[0]
        if not deleted:
            raise AssertionError('expected evidence-smoke generation delete')
        assert_cache_state(conn, args.schema, expected_rows=1)
        conn.execute(
            sql.SQL('SELECT {}.psql_bm25s_sae_generation_cache_clear()')
            .format(sql.Identifier(args.schema))
        )
        assert_cache_state(conn, args.schema, expected_rows=0)

        assert_tid_visibility(conn, args.schema, generation, dims, weights, expected)

    print('PostgreSQL EATMH001/EATMH002 evidence-atom smoke passed')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_evidence_atom_pg_'))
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
    with tempfile.TemporaryDirectory(prefix='sae_evidence_atom_pg_') as tmp:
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
