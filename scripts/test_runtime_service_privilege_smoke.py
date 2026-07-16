#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from test_onnxruntime_smoke import REPO_ROOT, create_tiny_fixture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Verify product/runtime service privilege boundaries.',
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    return parser.parse_args()


def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        text=True,
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        **kwargs,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result


def psql(psql_bin: Path, socket_dir: Path, port: int, sql: str) -> str:
    result = run(
        [
            str(psql_bin),
            '-X',
            '-q',
            '-t',
            '-A',
            '-h',
            str(socket_dir),
            '-p',
            str(port),
            '-d',
            'postgres',
            '-v',
            'ON_ERROR_STOP=1',
        ],
        input=sql,
    )
    return result.stdout.strip()


def privilege_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE ROLE ii42_model_app LOGIN;
    CREATE ROLE ii42_no_table_access LOGIN;
    CREATE SCHEMA model_privilege;

    SELECT ii42_model_create_table('model_privilege', 'models');
    SELECT ii42_sae_generation_create_table('model_privilege', 'generations');
    SELECT ii42_model_register(
        'model_privilege.models'::regclass,
        'ii42_tiny_onnx',
        '{escaped_path}',
        '{{"purpose": "model-runtime-privilege-smoke"}}'::jsonb
    );

    CREATE TABLE docs (
        id int PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO docs (id, body) VALUES
        (1, 'alpha cuda'),
        (2, 'semantic gpu'),
        (3, 'optimization graph');

    CREATE INDEX docs_body_idx
    ON docs
    USING ii42 (body)
    WITH (
        model = 'ii42_tiny_onnx',
        model_path = '{escaped_path}',
        generation_table = 'model_privilege.generations',
        generation_id = 'tiny_generation',
        atom_space = 'ii42_tiny_atoms',
        scoring_profile = 'bm25sae_v1'
    );

    SELECT ii42_model_generation_upsert(
        'docs_body_idx'::regclass,
        ii42_evidence_atom_build_generation(
            3,
            ARRAY['doc-a', 'doc-b', 'doc-c']::text[],
            ARRAY[
                'latent:gpu',
                'token:cuda',
                'token:optimization'
            ]::text[],
            ARRAY[1, 0, 0]::int2[],
            ARRAY[0, 2, 4, 6]::int4[],
            ARRAY[0, 1, 0, 1, 0, 2]::int4[],
            ARRAY[0.35, 1.00, 0.90, 0.20, 0.40, 0.95]::real[],
            ARRAY[0, 3, 5, 6]::int4[],
            ARRAY[1, 2, 0, 0, 1, 2]::int4[],
            ARRAY[0.90, 0.40, 0.35, 1.00, 0.20, 0.95]::real[]
        ),
        '{{"purpose": "model-runtime-privilege-smoke"}}'::jsonb
    );

    SELECT ii42_index_model_delta_store(
        'docs_body_idx'::regclass,
        ii42_evidence_atom_build_generation(
            1,
            ARRAY['delta-doc']::text[],
            ARRAY['latent:privilege']::text[],
            ARRAY[1]::int2[],
            ARRAY[0, 1]::int4[],
            ARRAY[0]::int4[],
            ARRAY[1.0]::real[],
            ARRAY[0, 1]::int4[],
            ARRAY[0]::int4[],
            ARRAY[1.0]::real[]
        ),
        1,
        '0123456789abcdef0123456789abcdef'
    );

    GRANT USAGE ON SCHEMA model_privilege TO ii42_model_app;
    GRANT SELECT ON model_privilege.generations TO ii42_model_app;
    GRANT SELECT ON docs TO ii42_model_app;
    CREATE SCHEMA app_owned AUTHORIZATION ii42_model_app;

    DO $$
    DECLARE
        service_status jsonb;
    BEGIN
        SELECT ii42_runtime_service_status() INTO service_status;
        IF (
            service_status->>'ready_for_text_encoding'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'runtime service is not ready: %',
                service_status;
        END IF;
        IF service_status->>'queue_policy' <> 'fifo_bounded'
            OR service_status->>'queue_timeout_policy' <> 'none' THEN
            RAISE EXCEPTION
                'runtime queue policy contract changed: %',
                service_status;
        END IF;
        IF NOT (service_status ? 'canceled_requests')
            OR NOT (service_status ? 'orphan_responses')
            OR NOT (service_status ? 'worker_recoveries') THEN
            RAISE EXCEPTION
                'runtime recovery counters missing: %',
                service_status;
        END IF;
    END;
    $$;

    SET ROLE ii42_no_table_access;

    DO $$
    BEGIN
        PERFORM ii42_index_model_delta_load(
            'docs_body_idx'::regclass,
            '0123456789abcdef0123456789abcdef'
        );
        RAISE EXCEPTION
            'model delta load should require table SELECT privilege';
    EXCEPTION WHEN insufficient_privilege THEN
        NULL;
    END;
    $$;

    RESET ROLE;

    SET ROLE ii42_model_app;

    DO $$
    BEGIN
        IF ii42_index_model_delta_load(
            'docs_body_idx'::regclass,
            '0123456789abcdef0123456789abcdef'
        ) IS NULL THEN
            RAISE EXCEPTION
                'authorized model delta load unexpectedly returned NULL';
        END IF;
    END;
    $$;

    DO $$
    BEGIN
        PERFORM ii42_runtime_service_query_atoms(
            '{escaped_path}',
            'direct model path should stay privileged'
        );
        RAISE EXCEPTION 'direct runtime path should require superuser';
    EXCEPTION WHEN insufficient_privilege THEN
        NULL;
    END;
    $$;

    DO $$
    DECLARE
        actual int[];
        expected int[] := ARRAY[1, 0, 2]::int[];
    BEGIN
        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_search(
            'docs_body_idx'::regclass,
            'ordinary product query uses runtime worker',
            3
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION
                'ordinary product query mismatch: expected %, actual %',
                expected,
                actual;
        END IF;
    END;
    $$;

    CREATE TABLE app_owned.docs (
        id int PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO app_owned.docs (id, body) VALUES
        (1, 'alpha cuda'),
        (2, 'semantic gpu');
    CREATE INDEX docs_body_idx
    ON app_owned.docs
    USING ii42 (body)
    WITH (
        model = 'ii42_tiny_onnx',
        model_path = '{escaped_path}',
        generation_table = 'model_privilege.generations',
        generation_id = 'tiny_generation',
        atom_space = 'ii42_tiny_atoms',
        scoring_profile = 'bm25sae_v1'
    );

    DO $$
    BEGIN
        PERFORM *
        FROM ii42_model_search(
            'app_owned.docs_body_idx'::regclass,
            'ordinary-owned index must not read server-local model path',
            3
        );
        RAISE EXCEPTION
            'ordinary-owned model index should not execute ONNX runtime';
    EXCEPTION WHEN others THEN
        IF position(
            'must be owned by a superuser'
            IN SQLERRM
        ) = 0 THEN
            RAISE EXCEPTION
                'unexpected ordinary-owned index error: %',
                SQLERRM;
        END IF;
    END;
    $$;

    RESET ROLE;
    '''


def main() -> None:
    args = parse_args()
    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'

    with tempfile.TemporaryDirectory(prefix='ii42_model_priv_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        port = 55433
        socket_dir.mkdir()
        model_path = create_tiny_fixture(root)

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as f:
            f.write("\nshared_preload_libraries = 'ii42'\n")
            f.write("listen_addresses = ''\n")
            f.write("max_worker_processes = 16\n")

        started = False
        try:
            run([
                str(pg_ctl),
                '-D',
                str(data_dir),
                '-l',
                str(log_path),
                '-o',
                f'-k {socket_dir} -p {port}',
                'start',
                '-w',
            ])
            started = True
            try:
                psql(psql_bin, socket_dir, port, privilege_sql(model_path))
            except Exception:
                if log_path.exists():
                    print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
                raise
        finally:
            if started:
                subprocess.run(
                    [str(pg_ctl), '-D', str(data_dir), 'stop', '-m', 'fast'],
                    text=True,
                    cwd=REPO_ROOT,
                    check=False,
                    capture_output=True,
                )

    print('Runtime service privilege smoke passed')


if __name__ == '__main__':
    main()
