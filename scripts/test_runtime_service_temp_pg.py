#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import sys
import tempfile
from pathlib import Path

import psycopg

from test_onnxruntime_smoke import REPO_ROOT, create_tiny_fixture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the final-shape runtime shared runtime-service smoke.',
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
    CREATE SCHEMA model_service;

    SELECT ii42_model_create_table('model_service', 'models');
    SELECT ii42_sae_generation_create_table('model_service', 'generations');
    SELECT ii42_model_mutable_overlay_create_table(
        'model_service',
        'mutable_overlay'
    );
    SELECT ii42_model_semantic_debt_create_table(
        'model_service',
        'semantic_debt'
    );
    SELECT ii42_model_mutable_identity_create_table(
        'model_service',
        'document_identity'
    );
    SELECT ii42_model_register(
        'model_service.models'::regclass,
        'ii42_tiny_onnx',
        '{escaped_path}',
        '{{"purpose": "model-runtime-service-smoke"}}'::jsonb
    );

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
        model = 'ii42_tiny_onnx',
        model_path = '{escaped_path}',
        generation_table = 'model_service.generations',
        generation_id = 'tiny_generation',
        atom_space = 'ii42_tiny_atoms',
        scoring_profile = 'bm25sae_v1',
        consistency = eventual,
        semantic_overlay_table = 'model_service.mutable_overlay',
        semantic_debt_table = 'model_service.semantic_debt',
        document_identity_table = 'model_service.document_identity',
        document_id_column = 'id',
        semantic_maintenance_max_rows = 8,
        auto_rebuild_semantic_pending_docs = 1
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
        '{{
            "purpose": "model-runtime-service-smoke",
            "base_doc_ids_authoritative": true
        }}'::jsonb
    );

    SELECT ii42_model_mutable_identity_sync(
        'docs_body_idx'::regclass,
        'docs'::regclass,
        'id'
    );

    CREATE ROLE ii42_app_user;
    GRANT USAGE ON SCHEMA public, model_service TO ii42_app_user;
    GRANT SELECT ON TABLE docs TO ii42_app_user;
    GRANT SELECT ON TABLE model_service.models TO ii42_app_user;
    GRANT SELECT ON TABLE model_service.generations TO ii42_app_user;
    GRANT SELECT ON TABLE model_service.mutable_overlay TO ii42_app_user;
    GRANT SELECT ON TABLE model_service.semantic_debt TO ii42_app_user;
    GRANT SELECT ON TABLE model_service.document_identity TO ii42_app_user;

    DO $$
    DECLARE
        service_status jsonb;
        runtime_status jsonb;
        deployment_status jsonb;
        query_encoder_status jsonb;
        maintain_status jsonb;
        debt_status jsonb;
        overlay_status jsonb;
        cache_state jsonb;
        actual int[];
        expected int[] := ARRAY[1, 0, 2]::int[];
        retired_api text;
    BEGIN
        SELECT ii42_runtime_service_status() INTO service_status;
        IF (
            service_status->>'shared_memory_available'
        )::boolean IS DISTINCT FROM true
            OR (
                service_status->>'worker_ready'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'runtime service is not ready: %',
                service_status;
        END IF;
        IF service_status->>'queue_policy' <> 'fifo_bounded'
            OR service_status->>'queue_timeout_policy' <> 'none'
            OR (service_status->>'queue_capacity')::int <= 0 THEN
            RAISE EXCEPTION
                'runtime FIFO queue policy mismatch: %',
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
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'runtime should execute through service: %',
                runtime_status;
        END IF;

        SELECT ii42_model_deployment_status('docs_body_idx'::regclass)
        INTO deployment_status;
        IF (
            deployment_status->>'text_query_ready'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'text query should be deployment-ready: %',
                deployment_status;
        END IF;

        SELECT ii42_model_query_encoder_status('docs_body_idx'::regclass)
        INTO query_encoder_status;
        IF query_encoder_status->>'product_query_model_session_owner'
                <> 'shared_runtime_service'
            OR query_encoder_status->>'query_time_encoder_integration_path'
                <> 'sql_and_c_spi_shared_runtime_service'
            OR query_encoder_status->>'query_time_encoder_service_policy'
                <> 'product_query_requires_shared_runtime_service' THEN
            RAISE EXCEPTION
                'query encoder holder boundary mismatch: %',
                query_encoder_status;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_search(
            'docs_body_idx'::regclass,
            'semantic sparse atoms',
            3
        );
        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'runtime product query mismatch: %', actual;
        END IF;

        SELECT ii42_runtime_service_status() INTO service_status;
        IF service_status->>'provider' <> 'cpu'
            OR service_status->>'active_provider' <> 'cpu' THEN
            RAISE EXCEPTION 'runtime service provider mismatch: %',
                service_status;
        END IF;

        SELECT ii42_onnxruntime_cache_state() INTO cache_state;
        IF (cache_state->>'has_session')::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'direct-debug ONNX cache should stay empty: %',
                cache_state;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'model_service.semantic_debt'::regclass,
            'docs_body_idx'::regclass,
            'doc-b',
            'encode',
            (SELECT ctid FROM docs WHERE id = 'doc-b'),
            'runtime worker shared sparse posting path',
            NULL,
            '{{"source": "model_runtime-final-shared-maintenance"}}'::jsonb
        );
        SELECT ii42_model_semantic_debt_maintain(
            'docs_body_idx'::regclass,
            8
        )
        INTO maintain_status;
        IF maintain_status->>'operation' <> 'semantic_debt_maintain'
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_debt_input_source'
                <> 'sql_debt_ledger'
            OR maintain_status::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION 'shared sparse maintenance mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'model_service.semantic_debt'::regclass,
            'docs_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int <> 1
            OR debt_status::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION 'semantic debt status mismatch: %', debt_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'model_service.mutable_overlay'::regclass,
            'docs_body_idx'::regclass
        )
        INTO overlay_status;
        IF (overlay_status->>'delta_rows')::int < 1
            OR overlay_status::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION 'overlay status mismatch: %', overlay_status;
        END IF;

        FOREACH retired_api IN ARRAY ARRAY[
            'ii42_model_semantic_debt_maintain_native(regclass,integer)',
            'ii42_model_semantic_native_posting_writer_apply(regclass,integer)',
            'ii42_index_native_semantic_delta_status(regclass)',
            'ii42_evidence_atom_build_compact_generation_from_docs('
                || 'integer,text[],text[],integer[],integer[],text[],'
                || 'integer[],integer[],real[])',
            'ii42_evidence_atom_merge_compact_generation('
                || 'integer,bytea,integer[],text[],text[],integer[],'
                || 'text[],text[],integer[],text[],integer[],text[],'
                || 'text[],text[],integer[],integer[],text[],text[],'
                || 'text[],integer[],integer[],text[],integer[],'
                || 'integer[],real[])',
            'ii42_evidence_atom_fold_generation('
                || 'integer,bytea,bytea,integer[],text[],integer[],'
                || 'text[],integer[])',
            'ii42_sae_readonly_index_query('
                || 'regclass,text,integer[],real[],integer,tid[])',
            'ii42_sae_readonly_index_candidate_query('
                || 'regclass,text,integer[],real[],integer,integer,'
                || 'integer,tid[])'
        ] LOOP
            IF to_regprocedure(retired_api) IS NOT NULL THEN
                RAISE EXCEPTION 'retired semantic public API still exists: %',
                    retired_api;
            END IF;
        END LOOP;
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
                    FROM ii42_model_search(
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
        with lock_conn.cursor() as lock_cur:
            lock_cur.execute(
                """
                SELECT ii42_index_try_maintenance_lock(
                    'docs_body_idx'::regclass
                )
                """,
            )
            if lock_cur.fetchone()[0] is not True:
                raise AssertionError('failed to acquire maintenance lock')

        try:
            with worker_conn.cursor() as worker_cur:
                worker_cur.execute(
                    """
                    SELECT ii42_model_semantic_debt_maintain(
                        'docs_body_idx'::regclass,
                        8
                    )
                    """,
                )
                busy_status = worker_cur.fetchone()[0]
            if busy_status['reason'] != 'maintenance_lock_busy':
                raise AssertionError(
                    f'maintenance lock did not block worker: {busy_status}',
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
        FROM ii42_model_search(
            'docs_body_idx'::regclass,
            'ordinary app role shared runtime query',
            3
        );
        SELECT
            ii42_model_query_encoder_status('docs_body_idx'::regclass)
            ->>'product_query_model_session_owner',
            ii42_model_query_encoder_status('docs_body_idx'::regclass)
            ->>'query_time_encoder_integration_path',
            ii42_model_query_encoder_status('docs_body_idx'::regclass)
            ->>'query_time_encoder_service_policy';
        RESET ROLE;
        """,
    ).splitlines()

    if not output or output[0] != '3':
        raise AssertionError(f'app role product query mismatch: {output}')
    if len(output) < 2 or output[1] != (
        'shared_runtime_service|'
        'sql_and_c_spi_shared_runtime_service|'
        'product_query_requires_shared_runtime_service'
    ):
        raise AssertionError(f'app role holder boundary mismatch: {output}')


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

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as f:
            f.write("\nshared_preload_libraries = 'ii42'\n")
            f.write("ii42.shared_generation_cache_size = '64MB'\n")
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
