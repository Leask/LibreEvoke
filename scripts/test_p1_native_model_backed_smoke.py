#!/usr/bin/env python3
"""Smoke-test P1 atoms through the native II-42 model-backed DB path."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a native P1 model-backed atom-table smoke test.',
    )
    parser.add_argument('--admin-dsn', default='dbname=postgres')
    parser.add_argument('--db-name', default='')
    parser.add_argument('--keep-db', action='store_true')
    return parser.parse_args()


def generated_db_name() -> str:
    stamp = int(time.time())
    return f'ii42_p1_native_smoke_{os.getpid()}_{stamp}'


def admin_execute(admin_dsn: str, query: sql.SQL, params: tuple = ()) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(query, params)


def create_database(admin_dsn: str, db_name: str) -> None:
    admin_execute(
        admin_dsn,
        sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(
            sql.Identifier(db_name),
        ),
    )


def drop_database(admin_dsn: str, db_name: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = %s
              AND pid <> pg_backend_pid()
            """,
            (db_name,),
        )
        conn.execute(
            sql.SQL('DROP DATABASE IF EXISTS {}').format(
                sql.Identifier(db_name),
            ),
        )


def write_atom_jsonl(path: Path) -> None:
    rows = [
        {
            'atom_ids': [0, 3],
            'atom_impacts': [1.0, 0.5],
            'atom_sources': [1, 1],
            'id': 'doc-a',
        },
        {
            'atom_ids': [0, 2],
            'atom_impacts': [0.4, 0.9],
            'atom_sources': [1, 1],
            'id': 'doc-b',
        },
        {
            'atom_ids': [3, 4],
            'atom_impacts': [0.8, 0.7],
            'atom_sources': [1, 1],
            'id': 'doc-c',
        },
    ]
    path.write_text(
        ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows),
        encoding='utf-8',
    )


def run_command(argv: list[str], *, cwd: Path = REPO_ROOT) -> None:
    print('+', ' '.join(argv), flush=True)
    subprocess.run(argv, cwd=cwd, check=True)


def create_checkout(root: Path) -> Path:
    output = root / 'ii42_p1_m549u_smoke'
    run_command([
        sys.executable,
        str(REPO_ROOT / 'scripts/create_p1_m549u_checkout.py'),
        '--output',
        str(output),
        '--model-id',
        'ii42_p1_m549u_smoke',
        '--atom-space',
        'p1_m549u_signed_coordinate_v1',
        '--bm25-weight',
        '0.10',
        '--sae-weight',
        '0.90',
        '--overwrite',
    ])
    return output


def load_atoms(db_name: str, atom_jsonl: Path) -> None:
    run_command([
        sys.executable,
        str(REPO_ROOT / 'scripts/load_p1_atom_jsonl_to_pg.py'),
        '--dsn',
        f'dbname={db_name}',
        '--schema',
        'p1',
        '--table',
        'doc_atoms',
        '--input',
        str(atom_jsonl),
        '--create-schema',
        '--truncate',
    ])


def setup_sql(conn: psycopg.Connection[Any], checkout: Path) -> None:
    with conn.transaction():
        conn.execute('CREATE EXTENSION ii42')
        conn.execute('CREATE SCHEMA IF NOT EXISTS p1')
        conn.execute("SELECT ii42_model_create_table('p1', 'models')")
        conn.execute("SELECT ii42_sae_generation_create_table('p1', 'generations')")
        conn.execute(
            """
            SELECT ii42_model_register(
                'p1.models'::regclass,
                'ii42_p1_m549u_smoke',
                %s,
                '{"purpose": "p1-native-smoke"}'::jsonb
            )
            """,
            (str(checkout),),
        )
        conn.execute("""
            CREATE TABLE docs (
                id int PRIMARY KEY,
                body text NOT NULL
            )
        """)
        conn.execute("""
            INSERT INTO docs(id, body) VALUES
                (1, 'body doc-a'),
                (2, 'body doc-b'),
                (3, 'body doc-c')
        """)
        conn.execute(
            sql.SQL("""
            CREATE INDEX docs_body_p1_idx
            ON docs
            USING ii42 (body)
            WITH (
                sae = true,
                model = 'ii42_p1_m549u_smoke',
                model_path = {},
                generation_table = 'p1.generations',
                generation_id = 'p1_generation',
                atom_space = 'p1_m549u_signed_coordinate_v1',
                scoring_profile = 'bm25sae_v1'
            )
            """).format(sql.Literal(str(checkout))),
        )


def fetch_one_json(conn: psycopg.Connection[Any], query: str) -> dict[str, Any]:
    value = conn.execute(query).fetchone()[0]
    if not isinstance(value, dict):
        raise TypeError(f'expected json object, got {type(value)!r}')
    return value


def assert_native_path(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    status = fetch_one_json(
        conn,
        """
        SELECT ii42_evidence_atom_table_status(
            'p1.doc_atoms'::regclass,
            'doc_id'::name,
            'atom_ids'::name,
            'atom_impacts'::name,
            'atom_sources'::name
        )
        """,
    )
    if status.get('is_valid') is not True:
        raise AssertionError(f'P1 atom table is invalid: {status}')

    build_plan = fetch_one_json(
        conn,
        """
        SELECT ii42_model_generation_build_plan(
            'docs_body_p1_idx'::regclass,
            'p1.doc_atoms'::regclass,
            'doc_id'::name,
            'atom_ids'::name,
            'atom_impacts'::name,
            128,
            'atom_sources'::name
        )
        """,
    )
    if build_plan.get('can_publish') is not True:
        raise AssertionError(f'P1 build plan cannot publish: {build_plan}')
    if build_plan.get('requires_query_runtime') is not False:
        raise AssertionError(f'P1 build plan unexpectedly requires runtime: {build_plan}')

    with conn.transaction():
        conn.execute(
            """
            SELECT ii42_model_generation_upsert_from_table(
                'docs_body_p1_idx'::regclass,
                'p1.doc_atoms'::regclass,
                'doc_id'::name,
                'atom_ids'::name,
                'atom_impacts'::name,
                128,
                'atom_sources'::name,
                '{"purpose": "p1-native-smoke"}'::jsonb
            )
            """,
        )

    deployment = fetch_one_json(
        conn,
        "SELECT ii42_model_deployment_status('docs_body_p1_idx'::regclass)",
    )
    if deployment.get('atom_query_ready') is not True:
        raise AssertionError(f'atom query path is not ready: {deployment}')
    if deployment.get('text_query_ready') is not False:
        raise AssertionError(f'P1 smoke should not claim text runtime: {deployment}')

    rows = conn.execute(
        """
        SELECT rank, doc_ord, score
        FROM ii42_model_query_atoms(
            'docs_body_p1_idx'::regclass,
            ARRAY[0, 3]::int4[],
            ARRAY[1.0, 0.75]::real[],
            3
        )
        ORDER BY rank
        """,
    ).fetchall()
    if len(rows) != 3:
        raise AssertionError(f'expected 3 atom-query rows, got {rows}')
    scores = [float(row[2]) for row in rows]
    if scores != sorted(scores, reverse=True):
        raise AssertionError(f'query scores are not sorted: {rows}')
    if scores[0] <= 1.0:
        raise AssertionError(f'top P1 score is too low: {rows}')

    return {
        'atom_query_rows': [
            {
                'doc_ord': int(row[1]),
                'rank': int(row[0]),
                'score': float(row[2]),
            }
            for row in rows
        ],
        'build_plan': build_plan,
        'deployment': deployment,
        'table_status': status,
    }


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    db_name = args.db_name or generated_db_name()
    create_database(args.admin_dsn, db_name)
    try:
        with tempfile.TemporaryDirectory(prefix='ii42_p1_native_') as tmp:
            root = Path(tmp)
            checkout = create_checkout(root)
            atom_jsonl = root / 'doc_atoms.jsonl'
            write_atom_jsonl(atom_jsonl)
            load_atoms(db_name, atom_jsonl)
            with psycopg.connect(f'dbname={db_name}') as conn:
                setup_sql(conn, checkout)
                result = assert_native_path(conn)
            result['database'] = db_name
            result['model_checkout'] = str(checkout)
            return result
    finally:
        if not args.keep_db:
            drop_database(args.admin_dsn, db_name)


def main() -> int:
    result = run_smoke(parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
