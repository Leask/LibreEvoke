#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from test_model_generation_build_job_smoke import (
    REPO_ROOT,
    assert_published_sql,
    cleanup_sql,
    psql,
    run,
    run_chunks_sql,
    setup_sql,
    start_job_sql,
)
from test_onnxruntime_smoke import create_tiny_fixture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run the II-42 generation build-job restart/resume smoke.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=2_048,
        help='Number of synthetic source documents.',
    )
    parser.add_argument(
        '--chunk-rows',
        type=int,
        default=257,
        help='Rows to encode per chunk worker call.',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=55436,
        help='Temporary PostgreSQL port.',
    )
    return parser.parse_args()


def configure_postgres(data_dir: Path) -> None:
    with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        handle.write("ii42.shared_generation_cache_size = '128MB'\n")
        handle.write("listen_addresses = ''\n")
        handle.write('max_worker_processes = 16\n')
        handle.write("ii42.maintenance_timer_interval_ms = '1000ms'\n")


def start_postgres(
    pg_ctl: Path,
    data_dir: Path,
    socket_dir: Path,
    port: int,
    log_path: Path,
) -> None:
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


def stop_postgres(pg_ctl: Path, data_dir: Path) -> None:
    run([
        str(pg_ctl),
        '-D',
        str(data_dir),
        'stop',
        '-m',
        'fast',
    ])


def run_one_batch_sql(job_id: str, chunk_rows: int, docs: int) -> str:
    escaped_job = job_id.replace("'", "''")
    return f'''
    DO $$
    DECLARE
        status jsonb;
        rows_done int;
    BEGIN
        SELECT ii42_model_generation_build_job_run_text_batch(
            'build_job.jobs'::regclass,
            '{escaped_job}',
            {chunk_rows},
            32,
            true,
            '{{"purpose": "generation-build-job-restart-smoke"}}'::jsonb
        )
        INTO status;
        rows_done := (status#>>'{{progress,rows_done}}')::int;

        IF status->>'state' NOT IN ('planned', 'running') THEN
            RAISE EXCEPTION
                'first batch should leave job resumable, got: %',
                status;
        END IF;
        IF rows_done <= 0 OR rows_done >= {docs} THEN
            RAISE EXCEPTION
                'first batch progress should be partial, got: %',
                status;
        END IF;
    END;
    $$;
    '''


def assert_resumable_after_restart_sql(job_id: str, docs: int) -> str:
    escaped_job = job_id.replace("'", "''")
    return f'''
    DO $$
    DECLARE
        status jsonb;
        rows_done int;
        staging_table text;
    BEGIN
        SELECT ii42_model_generation_build_job_status(
            'build_job.jobs'::regclass,
            '{escaped_job}'
        )
        INTO status;
        rows_done := (status#>>'{{progress,rows_done}}')::int;
        staging_table := status#>>'{{metadata,staging_table}}';

        IF status->>'state' NOT IN ('planned', 'running') THEN
            RAISE EXCEPTION
                'job should remain resumable after restart: %',
                status;
        END IF;
        IF rows_done <= 0 OR rows_done >= {docs} THEN
            RAISE EXCEPTION
                'partial progress should survive restart: %',
                status;
        END IF;
        IF to_regclass(staging_table) IS NULL THEN
            RAISE EXCEPTION
                'staging table should survive restart: %',
                status;
        END IF;
    END;
    $$;
    '''


def main() -> None:
    args = parse_args()
    if args.docs < 100:
        raise ValueError('--docs should be at least 100')
    if args.chunk_rows <= 0 or args.chunk_rows >= args.docs:
        raise ValueError('--chunk-rows must be positive and below --docs')

    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'

    with tempfile.TemporaryDirectory(prefix='ii42_generation_restart_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        model_path = create_tiny_fixture(root, 'ii42_build_job_onnx')

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        configure_postgres(data_dir)
        started = False
        try:
            start_postgres(
                pg_ctl,
                data_dir,
                socket_dir,
                args.port,
                log_path,
            )
            started = True
            psql(
                psql_bin,
                socket_dir,
                args.port,
                setup_sql(model_path, args.docs),
            )
            job_id = psql(psql_bin, socket_dir, args.port, start_job_sql())
            if not job_id:
                raise AssertionError('generation build job id was empty')

            psql(
                psql_bin,
                socket_dir,
                args.port,
                run_one_batch_sql(job_id, args.chunk_rows, args.docs),
            )
            stop_postgres(pg_ctl, data_dir)
            started = False

            start_postgres(
                pg_ctl,
                data_dir,
                socket_dir,
                args.port,
                log_path,
            )
            started = True
            psql(
                psql_bin,
                socket_dir,
                args.port,
                assert_resumable_after_restart_sql(job_id, args.docs),
            )
            psql(
                psql_bin,
                socket_dir,
                args.port,
                run_chunks_sql(job_id, args.chunk_rows),
            )
            psql(
                psql_bin,
                socket_dir,
                args.port,
                assert_published_sql(job_id, args.docs),
            )
            psql(psql_bin, socket_dir, args.port, cleanup_sql(job_id))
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

    print(json.dumps({
        'docs': args.docs,
        'chunk_rows': args.chunk_rows,
        'result': 'generation build job restart smoke passed',
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
