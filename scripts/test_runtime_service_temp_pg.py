#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psycopg

from test_onnxruntime_smoke import REPO_ROOT, create_tiny_fixture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the unified runtime-service product smoke.',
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


def runtime_service_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE TABLE docs (
        id text PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO docs (id, body) VALUES
        ('doc-a', 'alpha cuda'),
        ('doc-b', 'semantic gpu'),
        ('doc-c', 'optimization graph');

    CREATE INDEX docs_body_idx
    ON docs
    USING ii42 (body)
    WITH (
        sae = true,
        consistency = eventual,
        auto_rebuild_threshold = 1
    );

    CREATE ROLE ii42_app_user;
    GRANT USAGE ON SCHEMA public TO ii42_app_user;
    GRANT SELECT ON TABLE docs TO ii42_app_user;

    DO $$
    DECLARE
        service_status jsonb;
        options jsonb;
        status jsonb;
        generation jsonb;
        cache_state jsonb;
        hit_count int;
        legacy_executable int;
        legacy_total int;
    BEGIN
        service_status := ii42_runtime_service_status();
        IF (service_status->>'shared_memory_available')::boolean
                IS DISTINCT FROM true
            OR (service_status->>'worker_ready')::boolean
                IS DISTINCT FROM true
            OR service_status->>'queue_policy' <> 'fifo_bounded'
            OR service_status->>'queue_timeout_policy' <> 'none'
            OR (service_status->>'queue_capacity')::int <= 0 THEN
            RAISE EXCEPTION 'runtime service is not ready: %',
                service_status;
        END IF;
        IF NOT (service_status ? 'canceled_requests')
            OR NOT (service_status ? 'orphan_responses')
            OR NOT (service_status ? 'worker_recoveries') THEN
            RAISE EXCEPTION 'runtime recovery counters missing: %',
                service_status;
        END IF;

        options := ii42_index_options('docs_body_idx'::regclass);
        IF options->>'index_type' <> 'bm25s_sae'
            OR options->>'model_path_source' <> 'environment'
            OR options->>'model_path' <> '{escaped_path}'
            OR options->>'model' <> 'ii42_tiny_onnx'
            OR options->>'atom_space' <> 'ii42_tiny_atoms'
            OR options->>'scoring_profile' <> 'bm25sae_v1'
            OR options->>'payload_owner' <> 'index_relation'
            OR options->>'lifecycle' <> 'postgresql_index' THEN
            RAISE EXCEPTION 'unified SAE options mismatch: %', options;
        END IF;

        status := ii42_index_status('docs_body_idx'::regclass);
        generation := status->'generation';
        IF status->>'api_version' <> 'ii42_index_v1'
            OR (status->>'query_ready')::boolean IS DISTINCT FROM true
            OR status->>'blocker' <> 'none'
            OR (generation->>'atomic')::boolean IS DISTINCT FROM true
            OR (generation->>'valid')::boolean IS DISTINCT FROM true
            OR NULLIF(generation->>'generation_id', '') IS NULL
            OR (generation#>>'{{lexical,pages}}')::int <= 0
            OR (generation#>>'{{semantic,present}}')::boolean
                IS DISTINCT FROM true
            OR (generation#>>'{{semantic,active}}')::boolean
                IS DISTINCT FROM true
            OR (generation#>>'{{semantic,record_count}}')::int <> 3 THEN
            RAISE EXCEPTION 'unified generation mismatch: %', status;
        END IF;

        SELECT count(*)
        INTO hit_count
        FROM ii42_search(
            'docs_body_idx'::regclass,
            'semantic sparse atoms',
            3
        );
        IF hit_count <> 3 THEN
            RAISE EXCEPTION 'runtime product query mismatch: %', hit_count;
        END IF;

        service_status := ii42_runtime_service_status();
        IF service_status->>'provider' <> 'cpu'
            OR service_status->>'active_provider' <> 'cpu' THEN
            RAISE EXCEPTION 'runtime service provider mismatch: %',
                service_status;
        END IF;

        cache_state := ii42_onnxruntime_cache_state();
        IF (cache_state->>'has_session')::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'direct-debug ONNX cache should stay empty: %', cache_state;
        END IF;

        SELECT
            count(*) FILTER (
                WHERE has_function_privilege(
                    'ii42_app_user', proc.oid, 'EXECUTE'
                )
            ),
            count(*)
        INTO legacy_executable, legacy_total
        FROM pg_catalog.pg_proc AS proc
        JOIN pg_catalog.pg_namespace AS namespace
          ON namespace.oid = proc.pronamespace
        JOIN pg_catalog.pg_extension AS extension
          ON extension.extnamespace = namespace.oid
        WHERE extension.extname = 'ii42'
          AND (
              left(proc.proname, 11) = 'ii42_model_'
              OR left(proc.proname, 9) = 'ii42_sae_'
              OR left(proc.proname, 17) = 'ii42_index_model_'
          );
        IF legacy_total <> 0 OR legacy_executable <> 0 THEN
            RAISE EXCEPTION
                'retired split API remains in catalog: total=%, public=%',
                legacy_total,
                legacy_executable;
        END IF;
    END;
    $$;
    '''


def run_concurrent_runtime_queries(socket_dir: Path, port: int) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'

    def query_once(worker_id: int) -> int:
        with psycopg.connect(dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT count(*)
                    FROM ii42_search(
                        'docs_body_idx'::regclass,
                        %s,
                        3
                    )
                    """,
                    (f'concurrent runtime worker {worker_id}',),
                )
                row = cur.fetchone()
        if row is None:
            raise AssertionError('concurrent query returned no row')
        return int(row[0])

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(query_once, worker_id)
            for worker_id in range(8)
        ]
        counts = [future.result() for future in futures]

    if counts != [3] * 8:
        raise AssertionError(f'unexpected concurrent row counts: {counts}')

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT ii42_runtime_service_status()')
            status = cur.fetchone()[0]
    if status.get('queue_policy') != 'fifo_bounded':
        raise AssertionError(f'FIFO queue policy missing: {status}')
    if status.get('queue_timeout_policy') != 'none':
        raise AssertionError(f'queue timeout policy changed: {status}')
    if int(status.get('queue_capacity', 0)) <= 0:
        raise AssertionError(f'FIFO queue capacity missing: {status}')
    for key in ('canceled_requests', 'orphan_responses', 'worker_recoveries'):
        if key not in status:
            raise AssertionError(f'runtime recovery counter missing: {status}')
    if int(status.get('requests', 0)) < 8:
        raise AssertionError(f'concurrent queries did not hit service: {status}')
    if int(status.get('successes', 0)) < 8:
        raise AssertionError(f'concurrent queries did not complete: {status}')


def run_maintenance_lock_contention_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    with (
        psycopg.connect(dsn, autocommit=False) as lock_conn,
        psycopg.connect(dsn, autocommit=True) as worker_conn,
    ):
        acquired = False
        for _ in range(50):
            with lock_conn.cursor() as lock_cur:
                lock_cur.execute(
                    """
                    SELECT ii42_index_try_maintenance_lock(
                        'docs_body_idx'::regclass
                    )
                    """,
                )
                acquired = lock_cur.fetchone()[0] is True
            if acquired:
                break
            lock_conn.rollback()
            time.sleep(0.1)
        if not acquired:
            raise AssertionError('failed to acquire maintenance lock')

        try:
            with worker_conn.cursor() as worker_cur:
                worker_cur.execute(
                    """
                    SELECT ii42_index_status('docs_body_idx'::regclass)
                    """,
                )
                before_status = worker_cur.fetchone()[0]
                worker_cur.execute(
                    """
                    INSERT INTO docs (id, body)
                    VALUES ('doc-d', 'lock protected semantic lifecycle')
                    """,
                )
                worker_cur.execute(
                    """
                    SELECT ii42_index_try_maintain(
                        'docs_body_idx'::regclass
                    )
                    """,
                )
                busy_result = str(worker_cur.fetchone()[0])
                worker_cur.execute(
                    """
                    SELECT ii42_index_status('docs_body_idx'::regclass)
                    """,
                )
                pending_status = worker_cur.fetchone()[0]

            if 'reason=lock_busy' not in busy_result:
                raise AssertionError(
                    f'maintenance lock did not block worker: {busy_result}',
                )
            if pending_status['generation']['generation_id'] != (
                before_status['generation']['generation_id']
            ):
                raise AssertionError(
                    'blocked maintenance published a partial generation',
                )
            if int(pending_status['generation']['semantic']['record_count']) != 3:
                raise AssertionError(
                    f'blocked semantic generation changed: {pending_status}',
                )
            if int(pending_status['details']['pending_writes']) < 1:
                raise AssertionError(
                    f'insert did not enter unified lifecycle debt: {pending_status}',
                )
        finally:
            with lock_conn.cursor() as lock_cur:
                lock_cur.execute(
                    """
                    SELECT ii42_index_maintenance_unlock(
                        'docs_body_idx'::regclass
                    )
                    """,
                )
            lock_conn.commit()

        with worker_conn.cursor() as worker_cur:
            worker_cur.execute(
                """
                SELECT ii42_index_maintain('docs_body_idx'::regclass)
                """,
            )
            worker_cur.fetchone()
            worker_cur.execute(
                """
                SELECT ii42_index_status('docs_body_idx'::regclass)
                """,
            )
            converged_status = worker_cur.fetchone()[0]
            worker_cur.execute(
                """
                SELECT source.id
                FROM ii42_search(
                    'docs_body_idx'::regclass,
                    'lock protected semantic lifecycle',
                    4
                ) AS hit
                JOIN docs AS source ON source.ctid = hit.ctid
                """,
            )
            result_ids = {str(row[0]) for row in worker_cur.fetchall()}

        generation = converged_status['generation']
        if generation['generation_id'] == before_status['generation'][
            'generation_id'
        ]:
            raise AssertionError('maintenance did not publish a generation')
        if not generation['atomic'] or not generation['valid']:
            raise AssertionError(
                f'converged generation is not atomic: {converged_status}',
            )
        if int(generation['semantic']['record_count']) != 4:
            raise AssertionError(
                f'semantic section did not converge: {converged_status}',
            )
        if 'doc-d' not in result_ids:
            raise AssertionError(
                f'converged document is not queryable: {result_ids}',
            )


def run_app_role_product_query(
    psql_bin: Path,
    socket_dir: Path,
    port: int,
) -> None:
    output = psql(
        psql_bin,
        socket_dir,
        port,
        """
        SET ROLE ii42_app_user;
        SELECT count(*)
        FROM ii42_search(
            'docs_body_idx'::regclass,
            'ordinary app role shared runtime query',
            3
        );
        SELECT
            ii42_index_status('docs_body_idx'::regclass)->>'query_ready',
            ii42_index_status('docs_body_idx'::regclass)
                #>>'{generation,atomic}';
        RESET ROLE;
        """,
    ).splitlines()

    if not output or output[0] != '3':
        raise AssertionError(f'app role product query mismatch: {output}')
    if len(output) < 2 or output[1] != 'true|true':
        raise AssertionError(f'app role lifecycle status mismatch: {output}')


def main() -> None:
    args = parse_args()
    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'

    with tempfile.TemporaryDirectory(prefix='ii42_model_service_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        port = 55432
        socket_dir.mkdir()
        model_path = create_tiny_fixture(root)
        escaped_model_path = str(model_path).replace("'", "''")

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as f:
            f.write("\nshared_preload_libraries = 'ii42'\n")
            f.write("ii42.shared_generation_cache_size = '64MB'\n")
            f.write(f"ii42.sae_model_path = '{escaped_model_path}'\n")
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
                f'-k {socket_dir} -p {port}',
                'start',
                '-w',
            ])
            started = True
            try:
                psql(psql_bin, socket_dir, port, runtime_service_sql(model_path))
                run_maintenance_lock_contention_probe(socket_dir, port)
                run_concurrent_runtime_queries(socket_dir, port)
                run_app_role_product_query(psql_bin, socket_dir, port)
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

    print('Runtime service temp PostgreSQL smoke passed')


if __name__ == '__main__':
    main()
