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
        sae = true,
        model_path = '{escaped_path}'
    );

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
        PERFORM *
        FROM ii42_search(
            'docs_body_idx'::regclass,
            'query without source table access',
            3
        );
        RAISE EXCEPTION
            'unified search should require source table SELECT privilege';
    EXCEPTION WHEN insufficient_privilege THEN
        NULL;
    END;
    $$;

    RESET ROLE;

    SET ROLE ii42_model_app;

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
        hit_count int;
    BEGIN
        SELECT count(*)
        INTO hit_count
        FROM ii42_search(
            'docs_body_idx'::regclass,
            'ordinary product query uses runtime worker',
            3
        );

        IF hit_count = 0 THEN
            RAISE EXCEPTION
                'authorized unified product query returned no rows';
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
    DO $$
    BEGIN
        EXECUTE format(
            'CREATE INDEX docs_body_idx ON app_owned.docs '
            || 'USING ii42 (body) '
            || 'WITH (sae = true, model_path = %L)',
            '{escaped_path}'
        );
        RAISE EXCEPTION
            'ordinary-owned SAE index should not read server-local model';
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

    DO $$
    BEGIN
        IF to_regclass('app_owned.docs_body_idx') IS NOT NULL THEN
            RAISE EXCEPTION
                'failed ordinary-owned SAE build left a partial index';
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
