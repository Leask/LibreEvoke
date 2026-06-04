#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


DB_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run an A150 model registry and reloption smoke test.',
    )
    parser.add_argument('--psql', default='psql')
    parser.add_argument('--admin-db', default='postgres')
    parser.add_argument('--db', default='ii42_a150_smoke')
    parser.add_argument('--keep-db', action='store_true')
    return parser.parse_args()


def psql_cmd(args: argparse.Namespace, dbname: str) -> list[str]:
    return [
        args.psql,
        '-X',
        '-d',
        dbname,
        '-v',
        'ON_ERROR_STOP=1',
    ]


def run_psql(args: argparse.Namespace, dbname: str, sql: str) -> str:
    result = subprocess.run(
        psql_cmd(args, dbname),
        input=sql,
        text=True,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result.stdout.strip()


def run_psql_expect_error(
    args: argparse.Namespace,
    dbname: str,
    sql: str,
    expected: str,
) -> None:
    result = subprocess.run(
        psql_cmd(args, dbname),
        input=sql,
        text=True,
        check=False,
        capture_output=True,
    )
    if result.returncode == 0:
        raise AssertionError('expected psql command to fail')
    combined = f'{result.stdout}\n{result.stderr}'
    if expected not in combined:
        raise AssertionError(
            f'expected error containing {expected!r}, got: {combined.strip()}',
        )


def validate_db_name(dbname: str) -> None:
    if DB_NAME_RE.fullmatch(dbname) is None:
        raise ValueError(f'unsafe database name: {dbname}')


def reset_db(args: argparse.Namespace) -> None:
    validate_db_name(args.db)
    run_psql(
        args,
        args.admin_db,
        f'''
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{args.db}'
          AND pid <> pg_backend_pid();
        DROP DATABASE IF EXISTS {args.db};
        CREATE DATABASE {args.db} TEMPLATE template0;
        ''',
    )


def drop_db(args: argparse.Namespace) -> None:
    validate_db_name(args.db)
    run_psql(
        args,
        args.admin_db,
        f'''
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{args.db}'
          AND pid <> pg_backend_pid();
        DROP DATABASE IF EXISTS {args.db};
        ''',
    )


def write_model_checkout(root: Path) -> Path:
    model_path = root / 'pplx_sae_m150_a150_smoke'
    (model_path / 'encoder').mkdir(parents=True)
    (model_path / 'sae').mkdir()
    (model_path / 'calibration').mkdir()
    manifest = {
        'schema_version': 1,
        'model_id': 'pplx_sae_m150_a150_smoke',
        'api_version': 'A150',
        'encoder_type': 'text_to_sae_atoms',
        'runtime': 'mock',
        'latent_dims': 128,
        'query_active': 16,
        'doc_active': 32,
        'index_compatibility': {
            'atom_space': 'a150_smoke',
            'scoring': 'bm25sae_v1',
        },
    }
    (model_path / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True),
        encoding='utf-8',
    )
    return model_path


def write_invalid_model_checkout(root: Path) -> Path:
    model_path = root / 'invalid_a150_smoke'
    model_path.mkdir()
    manifest = {
        'schema_version': 1,
        'model_id': 'invalid_a150_smoke',
    }
    (model_path / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True),
        encoding='utf-8',
    )
    return model_path


def smoke_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA a150;

    SELECT ii42_model_create_table('a150', 'models');
    SELECT ii42_model_register(
        'a150.models'::regclass,
        'pplx_sae_m150_a150_smoke',
        '{escaped_path}',
        '{{"purpose": "smoke"}}'::jsonb
    );
    SELECT ii42_sae_generation_create_table('a150', 'generations');

    DO $$
    DECLARE
        model_count int;
        manifest_model_id text;
    BEGIN
        SELECT count(*)
        INTO model_count
        FROM ii42_model_list('a150.models'::regclass);

        IF model_count <> 1 THEN
            RAISE EXCEPTION 'expected one A150 model, got %', model_count;
        END IF;

        SELECT manifest->>'model_id'
        INTO manifest_model_id
        FROM ii42_model_list('a150.models'::regclass);

        IF manifest_model_id <> 'pplx_sae_m150_a150_smoke' THEN
            RAISE EXCEPTION 'unexpected manifest model id: %',
                manifest_model_id;
        END IF;
    END;
    $$;

    CREATE TABLE docs (
        id serial PRIMARY KEY,
        body text
    );
    INSERT INTO docs (body) VALUES
        ('alpha beta'),
        ('semantic sparse atoms');

    CREATE INDEX docs_a150_idx
    ON docs
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'smoke_generation'
    );

    DO $$
    DECLARE
        opts jsonb;
    BEGIN
        SELECT ii42_index_model_options('docs_a150_idx'::regclass)
        INTO opts;

        IF opts->>'model' <> 'pplx_sae_m150_a150_smoke' THEN
            RAISE EXCEPTION 'model option not round-tripped: %', opts;
        END IF;

        IF opts->>'a150_model' <> 'pplx_sae_m150_a150_smoke' THEN
            RAISE EXCEPTION 'legacy A150 option not round-tripped: %', opts;
        END IF;

        IF (opts->>'is_model_configured')::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'model configured flag is false: %', opts;
        END IF;

        IF (opts->>'is_generation_configured')::boolean IS DISTINCT FROM true
        THEN
            RAISE EXCEPTION 'generation configured flag is false: %', opts;
        END IF;

        IF to_regprocedure(
            'ii42_model_query_atoms(regclass,integer[],real[],integer,tid[])'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_query_atoms is missing';
        END IF;
    END;
    $$;
    '''


def main() -> None:
    args = parse_args()
    reset_db(args)
    try:
        with tempfile.TemporaryDirectory(prefix='ii42_a150_') as tmp:
            root = Path(tmp)
            model_path = write_model_checkout(root)
            invalid_model_path = write_invalid_model_checkout(root)
            run_psql(args, args.db, smoke_sql(model_path))
            run_psql_expect_error(
                args,
                args.db,
                f"SELECT ii42_model_manifest('{invalid_model_path}');",
                'invalid A150 model manifest',
            )
            run_psql_expect_error(
                args,
                args.db,
                '''
                SELECT *
                FROM ii42_model_query_atoms(
                    'docs_a150_idx'::regclass,
                    ARRAY[1]::int4[],
                    ARRAY[1.0]::real[],
                    10
                );
                ''',
                'expected exactly one SAE generation row',
            )
    finally:
        if not args.keep_db:
            drop_db(args)


if __name__ == '__main__':
    main()
