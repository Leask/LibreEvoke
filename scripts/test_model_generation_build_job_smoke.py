#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from test_onnxruntime_smoke import REPO_ROOT, create_tiny_fixture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the II-42 model generation build-job lifecycle smoke.',
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=1_024,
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
        default=55434,
        help='Temporary PostgreSQL port.',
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


def psql(
    psql_bin: Path,
    socket_dir: Path,
    port: int,
    sql: str,
) -> str:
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


def setup_sql(model_path: Path, docs: int) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA build_job;

    SELECT ii42_model_create_table('build_job', 'models');
    SELECT ii42_sae_generation_create_table('build_job', 'generations');
    SELECT ii42_model_generation_build_job_create_table(
        'build_job',
        'jobs'
    );

    SELECT ii42_model_register(
        'build_job.models'::regclass,
        'ii42_build_job_onnx',
        '{escaped_path}',
        '{{"purpose": "generation-build-job-smoke"}}'::jsonb
    );

    CREATE TABLE docs (
        id text PRIMARY KEY,
        body text NOT NULL
    );

    INSERT INTO docs (id, body)
    SELECT
        lpad(i::text, 8, '0'),
        concat_ws(
            ' ',
            'document', i,
            CASE i % 5
                WHEN 0 THEN 'cuda graph neural optimization'
                WHEN 1 THEN 'semantic sparse atom runtime'
                WHEN 2 THEN 'generation build chunk resume'
                WHEN 3 THEN 'postgres maintenance lifecycle'
                ELSE 'bm25 sae model backed index'
            END,
            'bucket', i % 97
        )
    FROM generate_series(1, {docs}) AS i;

    CREATE INDEX docs_body_idx
    ON docs
    USING ii42 (body)
    WITH (
        model = 'ii42_build_job_onnx',
        model_path = '{escaped_path}',
        generation_table = 'build_job.generations',
        generation_id = 'build_job_generation',
        atom_space = 'ii42_tiny_atoms',
        scoring_profile = 'bm25sae_v1',
        consistency = eventual
    );
    '''


def start_job_sql() -> str:
    return '''
    SELECT ii42_model_generation_build_job_start_text_table(
        'build_job.jobs'::regclass,
        'docs_body_idx'::regclass,
        'docs'::regclass,
        'id'::name,
        'body'::name,
        64,
        '{"purpose": "generation-build-job-smoke"}'::jsonb
    );
    '''


def cleanup_running_guard_sql(job_id: str) -> str:
    escaped_job = job_id.replace("'", "''")
    return f'''
    DO $$
    DECLARE
        failed boolean := false;
    BEGIN
        BEGIN
            PERFORM ii42_model_generation_build_job_cleanup(
                'build_job.jobs'::regclass,
                '{escaped_job}',
                true,
                false
            );
        EXCEPTION WHEN others THEN
            failed := SQLERRM LIKE
                'ii42 generation build job cleanup requires a finished job:%';
        END;

        IF failed IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'cleanup should reject unfinished build job';
        END IF;
    END;
    $$;
    '''


def run_chunks_sql(job_id: str, chunk_rows: int) -> str:
    escaped_job = job_id.replace("'", "''")
    return f'''
    DO $$
    DECLARE
        status jsonb;
        loops int := 0;
    BEGIN
        LOOP
            loops := loops + 1;
            SELECT ii42_model_generation_build_job_run_text_batch(
                'build_job.jobs'::regclass,
                '{escaped_job}',
                {chunk_rows},
                32,
                true,
                '{{"purpose": "generation-build-job-smoke"}}'::jsonb
            )
            INTO status;

            EXIT WHEN status->>'state' = 'published';
            IF status->>'state' NOT IN ('planned', 'running') THEN
                RAISE EXCEPTION 'unexpected build job state: %', status;
            END IF;
            IF loops > 1000 THEN
                RAISE EXCEPTION 'build job did not publish: %', status;
            END IF;
        END LOOP;
    END;
    $$;
    '''


def assert_published_sql(job_id: str, docs: int) -> str:
    escaped_job = job_id.replace("'", "''")
    return f'''
    DO $$
    DECLARE
        status jsonb;
        generation_status jsonb;
        deployment_status jsonb;
        row_count int;
    BEGIN
        SELECT ii42_model_generation_build_job_status(
            'build_job.jobs'::regclass,
            '{escaped_job}'
        )
        INTO status;

        IF status->>'state' <> 'published'
            OR status#>>'{{progress,phase}}' <> 'published'
            OR (status#>>'{{progress,rows_done}}')::int <> {docs}
            OR (status#>>'{{progress,rows_total}}')::int <> {docs}
            OR status#>>'{{metadata,generation_build_worker_policy,worker}}'
                <> 'ii42_model_generation_build_job_run_text_batch'
            OR status#>>'{{metadata,generation_build_worker_policy,concurrency,duplicate_worker_policy}}'
                <> 'skip_and_report' THEN
            RAISE EXCEPTION 'published build job status mismatch: %', status;
        END IF;

        SELECT ii42_model_index_status('docs_body_idx'::regclass)
        INTO generation_status;
        IF (generation_status->>'generation_exists')::boolean
                IS DISTINCT FROM true
            OR (generation_status->>'is_compatible')::boolean
                IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'generation should be ready: %', generation_status;
        END IF;

        SELECT ii42_model_deployment_status('docs_body_idx'::regclass)
        INTO deployment_status;
        IF (
            deployment_status->>'atom_query_ready'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'atom query should be ready: %', deployment_status;
        END IF;

        SELECT count(*)
        INTO row_count
        FROM ii42_model_search(
            'docs_body_idx'::regclass,
            'cuda graph neural optimization',
            20
        );
        IF row_count <> 20 THEN
            RAISE EXCEPTION 'product query returned % rows', row_count;
        END IF;
    END;
    $$;
    '''


def cleanup_sql(job_id: str) -> str:
    escaped_job = job_id.replace("'", "''")
    return f'''
    DO $$
    DECLARE
        before_status jsonb;
        after_status jsonb;
        staging_table text;
        still_exists regclass;
    BEGIN
        SELECT ii42_model_generation_build_job_status(
            'build_job.jobs'::regclass,
            '{escaped_job}'
        )
        INTO before_status;
        staging_table := before_status#>>'{{metadata,staging_table}}';
        IF NULLIF(staging_table, '') IS NULL THEN
            RAISE EXCEPTION 'build job did not record staging table: %',
                before_status;
        END IF;

        SELECT ii42_model_generation_build_job_cleanup(
            'build_job.jobs'::regclass,
            '{escaped_job}',
            true,
            false
        )
        INTO after_status;

        IF (
            after_status#>>'{{metadata,cleanup,staging_dropped}}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'cleanup did not drop staging table: %',
                after_status;
        END IF;

        EXECUTE 'SELECT to_regclass($1)' INTO still_exists USING staging_table;
        IF still_exists IS NOT NULL THEN
            RAISE EXCEPTION 'staging table still exists after cleanup: %',
                staging_table;
        END IF;
    END;
    $$;
    '''


def main() -> None:
    args = parse_args()
    if args.docs < 10:
        raise ValueError('--docs should be at least 10')
    if args.chunk_rows <= 0:
        raise ValueError('--chunk-rows must be positive')

    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'

    with tempfile.TemporaryDirectory(prefix='ii42_generation_job_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        model_path = create_tiny_fixture(root, 'ii42_build_job_onnx')

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as f:
            f.write("\nshared_preload_libraries = 'ii42'\n")
            f.write("ii42.shared_generation_cache_size = '128MB'\n")
            f.write("listen_addresses = ''\n")
            f.write('max_worker_processes = 16\n')
            f.write("ii42.maintenance_timer_interval_ms = '1000ms'\n")

        started = False
        try:
            run([
                str(pg_ctl),
                '-D',
                str(data_dir),
                '-l',
                str(log_path),
                '-o',
                f'-k {socket_dir} -p {args.port}',
                'start',
                '-w',
            ])
            started = True

            psql(psql_bin, socket_dir, args.port, setup_sql(model_path, args.docs))
            job_id = psql(psql_bin, socket_dir, args.port, start_job_sql())
            if not job_id:
                raise AssertionError('generation build job id was empty')

            psql(psql_bin, socket_dir, args.port, cleanup_running_guard_sql(job_id))
            psql(psql_bin, socket_dir, args.port, run_chunks_sql(job_id, args.chunk_rows))
            psql(psql_bin, socket_dir, args.port, assert_published_sql(job_id, args.docs))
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
        'result': 'generation build job smoke passed',
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
