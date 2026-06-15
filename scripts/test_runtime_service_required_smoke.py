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
        description=(
            'Verify ONNX-backed product queries require the shared '
            'ii42 runtime service.'
        ),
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


def runtime_required_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA model_required;

    SELECT ii42_model_create_table('model_required', 'models');
    SELECT ii42_sae_generation_create_table(
        'model_required',
        'generations'
    );
    SELECT ii42_model_register(
        'model_required.models'::regclass,
        'ii42_tiny_onnx',
        '{escaped_path}',
        '{{"purpose": "model-runtime-required-smoke"}}'::jsonb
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
        generation_table = 'model_required.generations',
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
        '{{"purpose": "model-runtime-required-smoke"}}'::jsonb
    );

    DO $$
    DECLARE
        service_status jsonb;
        runtime_status jsonb;
    BEGIN
        SELECT ii42_runtime_service_status() INTO service_status;
        IF (
            service_status->>'shared_memory_available'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'runtime service shared memory should be unavailable: %',
                service_status;
        END IF;
        IF (
            service_status->>'backend_model_loading_allowed'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'backend model loading must stay disabled: %',
                service_status;
        END IF;
        IF service_status->>'model_owner' <> 'runtime_worker' THEN
            RAISE EXCEPTION
                'runtime model owner contract changed: %',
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

        SELECT ii42_model_runtime_status('docs_body_idx'::regclass)
        INTO runtime_status;
        IF (
            runtime_status#>>'{{runtime,can_execute_in_this_build}}'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'runtime status should reject text execution: %',
                runtime_status;
        END IF;
        IF runtime_status#>>'{{runtime,runtime_error}}'
                NOT LIKE '%shared_preload_libraries%' THEN
            RAISE EXCEPTION
                'runtime status did not explain shared preload need: %',
                runtime_status;
        END IF;
    END;
    $$;

    DO $$
    BEGIN
        PERFORM *
        FROM ii42_model_search(
            'docs_body_idx'::regclass,
            'product query must not load ONNX in backend',
            3
        );
        RAISE EXCEPTION
            'ONNX product query should require the shared runtime service';
    EXCEPTION WHEN others THEN
        IF position(
            'ii42 SAE runtime service is not available'
            IN SQLERRM
        ) = 0 THEN
            RAISE EXCEPTION
                'unexpected product query failure: %',
                SQLERRM;
        END IF;
    END;
    $$;
    '''


def main() -> None:
    args = parse_args()
    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'

    with tempfile.TemporaryDirectory(prefix='ii42_model_required_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        port = 55434
        socket_dir.mkdir()
        model_path = create_tiny_fixture(root)

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as f:
            f.write("listen_addresses = ''\n")
            f.write("max_worker_processes = 8\n")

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
                psql(psql_bin, socket_dir, port, runtime_required_sql(
                    model_path,
                ))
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

    print('Runtime service required smoke passed')


if __name__ == '__main__':
    main()
