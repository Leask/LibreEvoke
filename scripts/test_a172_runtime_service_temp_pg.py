#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psycopg

from test_a172_onnxruntime_smoke import REPO_ROOT, create_tiny_fixture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run A172 shared runtime-service smoke in temp PostgreSQL.',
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


def run_concurrent_runtime_queries(socket_dir: Path, port: int) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'

    def query_once(worker_id: int) -> int:
        with psycopg.connect(dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT count(*)
                    FROM ii42_model_query_text(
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

    if int(status['busy_rejections']) != 0:
        raise AssertionError(f'runtime service rejected work: {status}')
    if int(status['successes']) < 34:
        raise AssertionError(f'runtime service missed successes: {status}')


def run_maintenance_lock_contention_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    doc_key = 'runtime-lock-doc'
    input_text = 'runtime lock contention should not encode'

    with (
        psycopg.connect(dsn, autocommit=False) as lock_conn,
        psycopg.connect(dsn, autocommit=True) as worker_conn,
    ):
        lock_acquired = False
        try:
            with lock_conn.cursor() as lock_cur:
                for _ in range(40):
                    lock_cur.execute(
                        """
                        SELECT ii42_index_try_maintenance_lock(
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    lock_acquired = bool(lock_cur.fetchone()[0])
                    if lock_acquired:
                        break
                    time.sleep(0.05)

                if not lock_acquired:
                    raise AssertionError(
                        'could not acquire maintenance lock for A172 probe',
                    )

                lock_cur.execute(
                    """
                    SELECT ii42_index_maintenance_lock_held(
                        'docs_body_idx'::regclass
                    )
                    """,
                )
                if bool(lock_cur.fetchone()[0]) is not True:
                    raise AssertionError(
                        'maintenance lock helper did not report held lock',
                    )

                with worker_conn.cursor() as worker_cur:
                    worker_cur.execute('SELECT ii42_onnxruntime_cache_clear()')
                    worker_cur.execute('SELECT ii42_runtime_service_status()')
                    service_status = worker_cur.fetchone()[0]
                    successes_before = int(service_status['successes'])

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_record(
                            'a172_service.semantic_debt'::regclass,
                            'docs_body_idx'::regclass,
                            %s,
                            'encode',
                            NULL::tid,
                            %s,
                            NULL,
                            '{"source": "a172-runtime-lock-contention"}'::jsonb
                        )
                        """,
                        (doc_key, input_text),
                    )

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_maintain(
                            'docs_body_idx'::regclass,
                            8
                        )
                        """,
                    )
                    maintain_status = worker_cur.fetchone()[0]
                    if maintain_status.get('reason') != 'maintenance_lock_busy':
                        raise AssertionError(
                            'maintenance did not skip busy lock: '
                            f'{maintain_status}',
                        )
                    if maintain_status.get('maintained') is not False:
                        raise AssertionError(
                            'busy-lock maintenance reported progress: '
                            f'{maintain_status}',
                        )

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    debt_status = worker_cur.fetchone()[0]
                    if int(debt_status['pending_total_tuples']) < 1:
                        raise AssertionError(
                            'busy-lock maintenance consumed semantic debt: '
                            f'{debt_status}',
                        )

                    worker_cur.execute('SELECT ii42_runtime_service_status()')
                    status_after_busy_lock = worker_cur.fetchone()[0]
                    successes_after = int(status_after_busy_lock['successes'])
                    if successes_after != successes_before:
                        raise AssertionError(
                            'busy-lock maintenance reached shared runtime: '
                            f'before={successes_before}, '
                            f'after={successes_after}',
                        )

                    worker_cur.execute('SELECT ii42_onnxruntime_cache_state()')
                    cache_state = worker_cur.fetchone()[0]
                    if bool(cache_state['has_session']) is not False:
                        raise AssertionError(
                            'busy-lock maintenance created backend-local '
                            f'ONNX cache: {cache_state}',
                        )
        finally:
            if lock_acquired:
                with lock_conn.cursor() as lock_cur:
                    lock_cur.execute(
                        """
                        SELECT ii42_index_maintenance_unlock(
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
            lock_conn.commit()

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT ii42_runtime_service_status()')
            successes_before = int(cur.fetchone()[0]['successes'])
            cur.execute(
                """
                SELECT ii42_model_semantic_debt_maintain(
                    'docs_body_idx'::regclass,
                    8
                )
                """,
            )
            maintain_status = cur.fetchone()[0]
            if maintain_status.get('operation') != 'semantic_debt_maintain':
                raise AssertionError(
                    'post-lock maintenance returned wrong operation: '
                    f'{maintain_status}',
                )
            if maintain_status.get('maintained') is not True:
                raise AssertionError(
                    'post-lock maintenance did not converge: '
                    f'{maintain_status}',
                )
            if int(maintain_status.get('encoded_rows', 0)) != 1:
                raise AssertionError(
                    'post-lock maintenance did not encode one row: '
                    f'{maintain_status}',
                )

            cur.execute('SELECT ii42_runtime_service_status()')
            successes_after = int(cur.fetchone()[0]['successes'])
            if successes_after <= successes_before:
                raise AssertionError(
                    'post-lock maintenance did not use shared runtime: '
                    f'before={successes_before}, after={successes_after}',
                )

            cur.execute(
                """
                SELECT ii42_model_semantic_debt_status(
                    'a172_service.semantic_debt'::regclass,
                    'docs_body_idx'::regclass
                )
                """,
            )
            debt_status = cur.fetchone()[0]
            if int(debt_status['pending_total_tuples']) != 0:
                raise AssertionError(
                    'post-lock maintenance left pending debt: '
                    f'{debt_status}',
                )

            cur.execute(
                """
                SELECT count(*)
                FROM a172_service.mutable_overlay
                WHERE index_oid = 'docs_body_idx'::regclass
                    AND doc_key = %s
                    AND operation = 'delta'
                """,
                (doc_key,),
            )
            overlay_rows = int(cur.fetchone()[0])
            if overlay_rows != 1:
                raise AssertionError(
                    'post-lock maintenance did not materialize overlay row: '
                    f'{overlay_rows}',
                )

            cur.execute('SELECT ii42_onnxruntime_cache_state()')
            cache_state = cur.fetchone()[0]
            if bool(cache_state['has_session']) is not False:
                raise AssertionError(
                    'post-lock maintenance created backend-local ONNX cache: '
                    f'{cache_state}',
                )


def run_native_posting_writer_lock_contention_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    doc_key = 'runtime-native-writer-lock-doc'
    input_text = 'runtime native posting writer lock contention should skip'

    with (
        psycopg.connect(dsn, autocommit=False) as lock_conn,
        psycopg.connect(dsn, autocommit=True) as worker_conn,
    ):
        lock_acquired = False
        try:
            with lock_conn.cursor() as lock_cur:
                for _ in range(40):
                    lock_cur.execute(
                        """
                        SELECT ii42_index_try_maintenance_lock(
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    lock_acquired = bool(lock_cur.fetchone()[0])
                    if lock_acquired:
                        break
                    time.sleep(0.05)

                if not lock_acquired:
                    raise AssertionError(
                        'could not acquire native writer maintenance lock',
                    )

                with worker_conn.cursor() as worker_cur:
                    worker_cur.execute('SELECT ii42_onnxruntime_cache_clear()')
                    worker_cur.execute('SELECT ii42_runtime_service_status()')
                    service_before = worker_cur.fetchone()[0]
                    successes_before = int(service_before['successes'])

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    debt_before = worker_cur.fetchone()[0]
                    encoded_before = int(debt_before['encoded_tuples'])

                    worker_cur.execute(
                        """
                        SELECT ii42_model_mutable_semantic_delta_generation_id(
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    delta_generation_id = worker_cur.fetchone()[0]

                    worker_cur.execute(
                        """
                        SELECT count(*)
                        FROM a172_service.generations
                        WHERE generation_id = %s
                        """,
                        (delta_generation_id,),
                    )
                    generation_rows_before = int(worker_cur.fetchone()[0])

                    worker_cur.execute(
                        """
                        SELECT ii42_model_mutable_overlay_status(
                            'a172_service.mutable_overlay'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    overlay_before = worker_cur.fetchone()[0]

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_record(
                            'a172_service.semantic_debt'::regclass,
                            'docs_native_body_idx'::regclass,
                            %s,
                            'encode',
                            NULL::tid,
                            %s,
                            NULL,
                            '{"source": "a172-native-writer-lock"}'::jsonb
                        )
                        """,
                        (doc_key, input_text),
                    )
                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_sync_native_counters(
                            'a172_service.semantic_debt'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_native_posting_writer_apply(
                            'docs_native_body_idx'::regclass,
                            8
                        )
                        """,
                    )
                    writer_status = worker_cur.fetchone()[0]
                    if writer_status.get('applied') is not False:
                        raise AssertionError(
                            'busy native writer reported progress: '
                            f'{writer_status}',
                        )
                    if writer_status.get('reason') != 'maintenance_lock_busy':
                        raise AssertionError(
                            'busy native writer returned wrong reason: '
                            f'{writer_status}',
                        )
                    if writer_status.get('maintenance_lock_acquired') is not False:
                        raise AssertionError(
                            'busy native writer claimed lock ownership: '
                            f'{writer_status}',
                        )
                    if writer_status.get('maintenance_lock_released') is not False:
                        raise AssertionError(
                            'busy native writer released an unowned lock: '
                            f'{writer_status}',
                        )

                    worker_cur.execute('SELECT ii42_runtime_service_status()')
                    service_after_busy = worker_cur.fetchone()[0]
                    if int(service_after_busy['successes']) != successes_before:
                        raise AssertionError(
                            'busy native writer reached shared runtime: '
                            f'before={successes_before}, '
                            f'after={service_after_busy}',
                        )

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    debt_after_busy = worker_cur.fetchone()[0]
                    if int(debt_after_busy['encoded_tuples']) != encoded_before:
                        raise AssertionError(
                            'busy native writer encoded debt despite lock: '
                            f'before={debt_before}, after={debt_after_busy}',
                        )
                    if int(debt_after_busy['pending_total_tuples']) < 1:
                        raise AssertionError(
                            'busy native writer consumed pending debt: '
                            f'{debt_after_busy}',
                        )
                    if bool(
                        debt_after_busy['native_semantic_debt_log_present'],
                    ) is not True:
                        raise AssertionError(
                            'busy native writer lost native debt log: '
                            f'{debt_after_busy}',
                        )

                    worker_cur.execute(
                        """
                        SELECT count(*)
                        FROM a172_service.generations
                        WHERE generation_id = %s
                        """,
                        (delta_generation_id,),
                    )
                    generation_rows_after = int(worker_cur.fetchone()[0])
                    if generation_rows_after != generation_rows_before:
                        raise AssertionError(
                            'busy native writer wrote generation-table rows: '
                            f'before={generation_rows_before}, '
                            f'after={generation_rows_after}',
                        )

                    worker_cur.execute(
                        """
                        SELECT ii42_model_mutable_overlay_status(
                            'a172_service.mutable_overlay'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    overlay_after_busy = worker_cur.fetchone()[0]
                    if (
                        overlay_after_busy['delta_rows']
                        != overlay_before['delta_rows']
                        or overlay_after_busy['tombstone_rows']
                        != overlay_before['tombstone_rows']
                    ):
                        raise AssertionError(
                            'busy native writer changed SQL overlay: '
                            f'before={overlay_before}, '
                            f'after={overlay_after_busy}',
                        )

                    worker_cur.execute('SELECT ii42_onnxruntime_cache_state()')
                    cache_state = worker_cur.fetchone()[0]
                    if bool(cache_state['has_session']) is not False:
                        raise AssertionError(
                            'busy native writer created backend-local ONNX '
                            f'cache: {cache_state}',
                        )
        finally:
            if lock_acquired:
                with lock_conn.cursor() as lock_cur:
                    lock_cur.execute(
                        """
                        SELECT ii42_index_maintenance_unlock(
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
            lock_conn.commit()

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT ii42_runtime_service_status()')
            successes_before = int(cur.fetchone()[0]['successes'])

            cur.execute(
                """
                SELECT ii42_model_semantic_native_posting_writer_apply(
                    'docs_native_body_idx'::regclass,
                    8
                )
                """,
            )
            writer_status = cur.fetchone()[0]
            if writer_status.get('applied') is not True:
                raise AssertionError(
                    'post-lock native writer did not converge: '
                    f'{writer_status}',
                )
            if (
                writer_status.get('semantic_posting_materialization_route')
                != 'native_semantic_append_merge_apply_from_encoded'
            ):
                raise AssertionError(
                    'post-lock native writer used unexpected route: '
                    f'{writer_status}',
                )

            cur.execute('SELECT ii42_runtime_service_status()')
            successes_after = int(cur.fetchone()[0]['successes'])
            if successes_after <= successes_before:
                raise AssertionError(
                    'post-lock native writer did not use shared runtime: '
                    f'before={successes_before}, after={successes_after}',
                )

            cur.execute(
                """
                SELECT ii42_model_semantic_debt_status(
                    'a172_service.semantic_debt'::regclass,
                    'docs_native_body_idx'::regclass
                )
                """,
            )
            debt_status = cur.fetchone()[0]
            if int(debt_status['pending_total_tuples']) != 0:
                raise AssertionError(
                    'post-lock native writer left pending debt: '
                    f'{debt_status}',
                )

            cur.execute(
                """
                SELECT array_agg(doc_key ORDER BY rank)
                FROM ii42_model_mutable_query_text(
                    'docs_native_body_idx'::regclass,
                    %s,
                    8
                )
                """,
                (input_text,),
            )
            doc_keys = cur.fetchone()[0] or []
            if doc_key not in doc_keys:
                raise AssertionError(
                    'post-lock native writer query missed doc: '
                    f'{doc_keys}',
                )

            cur.execute('SELECT ii42_onnxruntime_cache_state()')
            cache_state = cur.fetchone()[0]
            if bool(cache_state['has_session']) is not False:
                raise AssertionError(
                    'post-lock native writer created backend-local ONNX cache: '
                    f'{cache_state}',
                )


def run_native_preencoded_writer_lock_contention_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    doc_key = 'runtime-native-preencoded-lock-doc'
    input_text = 'runtime native preencoded writer lock contention should skip'

    with psycopg.connect(dsn, autocommit=True) as setup_conn:
        with setup_conn.cursor() as setup_cur:
            setup_cur.execute('SELECT ii42_onnxruntime_cache_clear()')
            setup_cur.execute('SELECT ii42_runtime_service_status()')
            successes_before_encode = int(setup_cur.fetchone()[0]['successes'])

            setup_cur.execute(
                """
                SELECT ii42_model_semantic_debt_record(
                    'a172_service.semantic_debt'::regclass,
                    'docs_native_body_idx'::regclass,
                    %s,
                    'encode',
                    NULL::tid,
                    %s,
                    NULL,
                    '{"source": "a172-native-preencoded-lock"}'::jsonb
                )
                """,
                (doc_key, input_text),
            )
            setup_cur.execute(
                """
                SELECT ii42_model_semantic_debt_sync_native_counters(
                    'a172_service.semantic_debt'::regclass,
                    'docs_native_body_idx'::regclass
                )
                """,
            )

            setup_cur.execute(
                """
                WITH writer_plan AS (
                    SELECT ii42_model_semantic_native_posting_writer_plan(
                        'docs_native_body_idx'::regclass,
                        8
                    ) AS p
                )
                SELECT
                    p,
                    ii42_model_semantic_native_ingestion_encode_batch(
                        'docs_native_body_idx'::regclass,
                        p->'batch_plan',
                        true
                    )
                FROM writer_plan
                """,
            )
            writer_plan, encode_batch = setup_cur.fetchone()
            encoded_records = encode_batch.get('encoded_records') or []
            if writer_plan.get('native_debt_log_selection_ready') is not True:
                raise AssertionError(
                    'preencoded lock writer setup batch was not ready: '
                    f'{writer_plan}',
                )
            if len(encoded_records) != 1:
                raise AssertionError(
                    'preencoded lock writer setup encoded wrong row count: '
                    f'{encode_batch}',
                )
            if int(encode_batch.get('encode_failed_rows', 0)) != 0:
                raise AssertionError(
                    'preencoded lock writer setup had encode failures: '
                    f'{encode_batch}',
                )
            if encoded_records[0].get('doc_key') != doc_key:
                raise AssertionError(
                    'preencoded lock writer setup encoded wrong doc: '
                    f'{encoded_records}',
                )
            query_atoms = [
                int(atom)
                for atom in encoded_records[0].get('atoms', [])
            ]
            query_weights = [
                float(weight)
                for weight in encoded_records[0].get('weights', [])
            ]
            if not query_atoms or len(query_atoms) != len(query_weights):
                raise AssertionError(
                    'preencoded lock writer setup encoded invalid atoms: '
                    f'{encoded_records}',
                )

            setup_cur.execute('SELECT ii42_runtime_service_status()')
            successes_after_encode = int(setup_cur.fetchone()[0]['successes'])
            if successes_after_encode <= successes_before_encode:
                raise AssertionError(
                    'preencoded setup did not use shared runtime: '
                    f'before={successes_before_encode}, '
                    f'after={successes_after_encode}',
                )
            setup_cur.execute('SELECT ii42_onnxruntime_cache_state()')
            cache_state = setup_cur.fetchone()[0]
            if bool(cache_state['has_session']) is not False:
                raise AssertionError(
                    'preencoded setup created backend-local ONNX cache: '
                    f'{cache_state}',
                )

    encoded_records_json = json.dumps(encoded_records)

    with (
        psycopg.connect(dsn, autocommit=False) as lock_conn,
        psycopg.connect(dsn, autocommit=True) as worker_conn,
    ):
        lock_acquired = False
        try:
            with lock_conn.cursor() as lock_cur:
                for _ in range(40):
                    lock_cur.execute(
                        """
                        SELECT ii42_index_try_maintenance_lock(
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    lock_acquired = bool(lock_cur.fetchone()[0])
                    if lock_acquired:
                        break
                    time.sleep(0.05)

                if not lock_acquired:
                    raise AssertionError(
                        'could not acquire native preencoded writer lock',
                    )

                with worker_conn.cursor() as worker_cur:
                    worker_cur.execute('SELECT ii42_onnxruntime_cache_clear()')
                    worker_cur.execute('SELECT ii42_runtime_service_status()')
                    service_before = worker_cur.fetchone()[0]
                    successes_before = int(service_before['successes'])

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    debt_before = worker_cur.fetchone()[0]
                    encoded_before = int(debt_before['encoded_tuples'])

                    worker_cur.execute(
                        """
                        SELECT ii42_model_mutable_semantic_delta_generation_id(
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    delta_generation_id = worker_cur.fetchone()[0]

                    worker_cur.execute(
                        """
                        SELECT count(*)
                        FROM a172_service.generations
                        WHERE generation_id = %s
                        """,
                        (delta_generation_id,),
                    )
                    generation_rows_before = int(worker_cur.fetchone()[0])

                    worker_cur.execute(
                        """
                        SELECT ii42_model_mutable_overlay_status(
                            'a172_service.mutable_overlay'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    overlay_before = worker_cur.fetchone()[0]

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_native_posting_writer_apply_from_encoded(
                            'docs_native_body_idx'::regclass,
                            %s::jsonb,
                            8,
                            128
                        )
                        """,
                        (encoded_records_json,),
                    )
                    writer_status = worker_cur.fetchone()[0]
                    if writer_status.get('applied') is not False:
                        raise AssertionError(
                            'busy preencoded writer reported progress: '
                            f'{writer_status}',
                        )
                    if writer_status.get('reason') != 'maintenance_lock_busy':
                        raise AssertionError(
                            'busy preencoded writer returned wrong reason: '
                            f'{writer_status}',
                        )
                    if writer_status.get('maintenance_lock_acquired') is not False:
                        raise AssertionError(
                            'busy preencoded writer claimed lock ownership: '
                            f'{writer_status}',
                        )
                    if writer_status.get('maintenance_lock_released') is not False:
                        raise AssertionError(
                            'busy preencoded writer released an unowned lock: '
                            f'{writer_status}',
                        )
                    if (
                        writer_status.get('native_record_stream_batch_consumed')
                        is not False
                    ):
                        raise AssertionError(
                            'busy preencoded writer consumed native stream: '
                            f'{writer_status}',
                        )

                    worker_cur.execute('SELECT ii42_runtime_service_status()')
                    service_after_busy = worker_cur.fetchone()[0]
                    if int(service_after_busy['successes']) != successes_before:
                        raise AssertionError(
                            'busy preencoded writer reached shared runtime: '
                            f'before={successes_before}, '
                            f'after={service_after_busy}',
                        )

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    debt_after_busy = worker_cur.fetchone()[0]
                    if int(debt_after_busy['encoded_tuples']) != encoded_before:
                        raise AssertionError(
                            'busy preencoded writer resolved debt despite lock: '
                            f'before={debt_before}, after={debt_after_busy}',
                        )
                    if int(debt_after_busy['pending_total_tuples']) < 1:
                        raise AssertionError(
                            'busy preencoded writer consumed pending debt: '
                            f'{debt_after_busy}',
                        )

                    worker_cur.execute(
                        """
                        SELECT count(*)
                        FROM a172_service.generations
                        WHERE generation_id = %s
                        """,
                        (delta_generation_id,),
                    )
                    generation_rows_after = int(worker_cur.fetchone()[0])
                    if generation_rows_after != generation_rows_before:
                        raise AssertionError(
                            'busy preencoded writer wrote generation rows: '
                            f'before={generation_rows_before}, '
                            f'after={generation_rows_after}',
                        )

                    worker_cur.execute(
                        """
                        SELECT ii42_model_mutable_overlay_status(
                            'a172_service.mutable_overlay'::regclass,
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
                    overlay_after_busy = worker_cur.fetchone()[0]
                    if (
                        overlay_after_busy['delta_rows']
                        != overlay_before['delta_rows']
                        or overlay_after_busy['tombstone_rows']
                        != overlay_before['tombstone_rows']
                    ):
                        raise AssertionError(
                            'busy preencoded writer changed SQL overlay: '
                            f'before={overlay_before}, '
                            f'after={overlay_after_busy}',
                        )

                    worker_cur.execute('SELECT ii42_onnxruntime_cache_state()')
                    cache_state = worker_cur.fetchone()[0]
                    if bool(cache_state['has_session']) is not False:
                        raise AssertionError(
                            'busy preencoded writer created backend-local ONNX '
                            f'cache: {cache_state}',
                        )
        finally:
            if lock_acquired:
                with lock_conn.cursor() as lock_cur:
                    lock_cur.execute(
                        """
                        SELECT ii42_index_maintenance_unlock(
                            'docs_native_body_idx'::regclass
                        )
                        """,
                    )
            lock_conn.commit()

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT ii42_runtime_service_status()')
            successes_before = int(cur.fetchone()[0]['successes'])

            cur.execute(
                """
                SELECT ii42_model_semantic_native_posting_writer_apply_from_encoded(
                    'docs_native_body_idx'::regclass,
                    %s::jsonb,
                    8,
                    128
                )
                """,
                (encoded_records_json,),
            )
            writer_status = cur.fetchone()[0]
            if writer_status.get('applied') is not True:
                raise AssertionError(
                    'post-lock preencoded writer did not converge: '
                    f'{writer_status}',
                )
            if writer_status.get('reason') != (
                'native_append_merge_apply_from_encoded_converged'
            ):
                raise AssertionError(
                    'post-lock preencoded writer returned wrong reason: '
                    f'{writer_status}',
                )
            if writer_status.get('direct_merge_apply_used') is not True:
                raise AssertionError(
                    'post-lock preencoded writer did not use merge route: '
                    f'{writer_status}',
                )

            cur.execute('SELECT ii42_runtime_service_status()')
            successes_after = int(cur.fetchone()[0]['successes'])
            if successes_after != successes_before:
                raise AssertionError(
                    'post-lock preencoded writer used runtime unexpectedly: '
                    f'before={successes_before}, after={successes_after}',
                )

            cur.execute(
                """
                SELECT ii42_model_semantic_debt_status(
                    'a172_service.semantic_debt'::regclass,
                    'docs_native_body_idx'::regclass
                )
                """,
            )
            debt_status = cur.fetchone()[0]
            if int(debt_status['pending_total_tuples']) != 0:
                raise AssertionError(
                    'post-lock preencoded writer left pending debt: '
                    f'{debt_status}',
                )

            cur.execute(
                """
                SELECT array_agg(doc_key ORDER BY rank)
                FROM ii42_model_mutable_query_atoms(
                    'docs_native_body_idx'::regclass,
                    %s::int4[],
                    %s::real[],
                    8
                )
                """,
                (query_atoms, query_weights),
            )
            doc_keys = cur.fetchone()[0] or []
            if doc_key not in doc_keys:
                raise AssertionError(
                    'post-lock preencoded writer atom query missed doc: '
                    f'{doc_keys}',
                )

            cur.execute('SELECT ii42_onnxruntime_cache_state()')
            cache_state = cur.fetchone()[0]
            if bool(cache_state['has_session']) is not False:
                raise AssertionError(
                    'post-lock preencoded writer created backend-local ONNX '
                    f'cache: {cache_state}',
                )


def run_touch_lock_contention_probe(socket_dir: Path, port: int) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    doc_key = 'runtime-touch-lock-doc'
    input_text = 'runtime touch lock contention should retry'

    with (
        psycopg.connect(dsn, autocommit=False) as lock_conn,
        psycopg.connect(dsn, autocommit=True) as worker_conn,
    ):
        lock_acquired = False
        successes_before_busy = 0
        encoded_before = 0
        try:
            with lock_conn.cursor() as lock_cur:
                for _ in range(40):
                    lock_cur.execute(
                        """
                        SELECT ii42_index_try_maintenance_lock(
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    lock_acquired = bool(lock_cur.fetchone()[0])
                    if lock_acquired:
                        break
                    time.sleep(0.05)

                if not lock_acquired:
                    raise AssertionError(
                        'could not acquire maintenance lock for A172 touch '
                        'probe',
                    )

                lock_cur.execute(
                    """
                    SELECT ii42_index_maintenance_lock_held(
                        'docs_body_idx'::regclass
                    )
                    """,
                )
                if bool(lock_cur.fetchone()[0]) is not True:
                    raise AssertionError(
                        'maintenance lock helper did not report held lock '
                        'for A172 touch probe',
                    )

                with worker_conn.cursor() as worker_cur:
                    worker_cur.execute('SELECT ii42_onnxruntime_cache_clear()')
                    worker_cur.execute('SELECT ii42_runtime_service_status()')
                    runtime_status = worker_cur.fetchone()[0]
                    successes_before_busy = int(runtime_status['successes'])

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    encoded_before = int(
                        worker_cur.fetchone()[0]['encoded_tuples'],
                    )

                    worker_cur.execute(
                        """
                        SELECT ii42_generation_cache_state_json(
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    cache_state = worker_cur.fetchone()[0]
                    wakeups_before = int(
                        cache_state['maintenance'][
                            'foreground_delta_offload_wakeups'
                        ],
                    )

                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_record(
                            'a172_service.semantic_debt'::regclass,
                            'docs_body_idx'::regclass,
                            %s,
                            'encode',
                            NULL::tid,
                            %s,
                            NULL,
                            '{"source": "a172-runtime-touch-lock"}'::jsonb
                        )
                        """,
                        (doc_key, input_text),
                    )

                    worker_cur.execute(
                        """
                        SELECT count(*)
                        FROM ii42_index_maintain_due(10)
                        WHERE index_oid = 'docs_body_idx'::regclass
                        """,
                    )
                    due_rows = int(worker_cur.fetchone()[0])
                    if due_rows != 0:
                        raise AssertionError(
                            'maintain_due emitted progress while lock busy: '
                            f'{due_rows}',
                        )

                    worker_cur.execute('SELECT ii42_index_touch_maintenance()')
                    touch_status = worker_cur.fetchone()[0]
                    if 'touched=true' not in touch_status:
                        raise AssertionError(
                            'touch maintenance did not accept busy-lock '
                            f'wakeup: {touch_status}',
                        )

                    worker_cur.execute(
                        """
                        SELECT ii42_generation_cache_state_json(
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    cache_state = worker_cur.fetchone()[0]
                    wakeups_after = int(
                        cache_state['maintenance'][
                            'foreground_delta_offload_wakeups'
                        ],
                    )
                    if wakeups_after <= wakeups_before:
                        raise AssertionError(
                            'touch wakeup counter did not advance while '
                            f'lock busy: before={wakeups_before}, '
                            f'after={wakeups_after}',
                        )

                    time.sleep(1.2)
                    worker_cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    debt_status = worker_cur.fetchone()[0]
                    if int(debt_status['pending_total_tuples']) < 1:
                        raise AssertionError(
                            'busy-lock touch worker consumed semantic debt: '
                            f'{debt_status}',
                        )

                    worker_cur.execute('SELECT ii42_runtime_service_status()')
                    successes_after_busy = int(
                        worker_cur.fetchone()[0]['successes'],
                    )
                    if successes_after_busy != successes_before_busy:
                        raise AssertionError(
                            'busy-lock touch worker reached shared runtime: '
                            f'before={successes_before_busy}, '
                            f'after={successes_after_busy}',
                        )

                    worker_cur.execute('SELECT ii42_onnxruntime_cache_state()')
                    local_cache = worker_cur.fetchone()[0]
                    if bool(local_cache['has_session']) is not False:
                        raise AssertionError(
                            'busy-lock touch worker created backend-local '
                            f'ONNX cache: {local_cache}',
                        )
        finally:
            if lock_acquired:
                with lock_conn.cursor() as lock_cur:
                    lock_cur.execute(
                        """
                        SELECT ii42_index_maintenance_unlock(
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
            lock_conn.commit()

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT ii42_index_touch_maintenance()')
            touch_status = cur.fetchone()[0]
            if 'touched=true' not in touch_status:
                raise AssertionError(
                    'post-lock touch maintenance did not accept wakeup: '
                    f'{touch_status}',
                )

            debt_status = None
            successes_after = successes_before_busy
            for _ in range(160):
                cur.execute(
                    """
                    SELECT ii42_model_semantic_debt_status(
                        'a172_service.semantic_debt'::regclass,
                        'docs_body_idx'::regclass
                    )
                    """,
                )
                debt_status = cur.fetchone()[0]
                cur.execute('SELECT ii42_runtime_service_status()')
                successes_after = int(cur.fetchone()[0]['successes'])
                if (
                    int(debt_status['pending_total_tuples']) == 0
                    and int(debt_status['encoded_tuples']) > encoded_before
                    and successes_after > successes_before_busy
                ):
                    break
                time.sleep(0.05)

            if debt_status is None:
                raise AssertionError('post-lock touch did not read debt status')
            if (
                int(debt_status['pending_total_tuples']) != 0
                or int(debt_status['encoded_tuples']) <= encoded_before
                or successes_after <= successes_before_busy
            ):
                raise AssertionError(
                    'post-lock touch worker did not converge through shared '
                    f'runtime: debt={debt_status}, '
                    f'before={successes_before_busy}, '
                    f'after={successes_after}',
                )

            cur.execute(
                """
                SELECT count(*)
                FROM a172_service.mutable_overlay
                WHERE index_oid = 'docs_body_idx'::regclass
                    AND doc_key = %s
                    AND operation = 'delta'
                """,
                (doc_key,),
            )
            overlay_rows = int(cur.fetchone()[0])
            if overlay_rows != 1:
                raise AssertionError(
                    'post-lock touch worker did not materialize overlay row: '
                    f'{overlay_rows}',
                )

            cur.execute('SELECT ii42_onnxruntime_cache_state()')
            local_cache = cur.fetchone()[0]
            if bool(local_cache['has_session']) is not False:
                raise AssertionError(
                    'post-lock touch worker created backend-local ONNX cache: '
                    f'{local_cache}',
                )


def run_dml_background_maintenance_probe(socket_dir: Path, port: int) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    insert_body = 'automatic runtime service dml insert'
    update_body = 'automatic runtime service dml update'
    rollback_body = 'aborted runtime service dml insert'
    non_indexed_marker = 'non indexed runtime service dml update'

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT ii42_onnxruntime_cache_clear()')
            cur.execute('SELECT ii42_runtime_service_status()')
            rollback_successes_before = int(cur.fetchone()[0]['successes'])

    with psycopg.connect(dsn, autocommit=False) as rollback_conn:
        with rollback_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO docs (id, body)
                VALUES (5, %s)
                RETURNING ctid
                """,
                (rollback_body,),
            )
            rollback_tid = cur.fetchone()[0]
            cur.execute(
                """
                SELECT doc_key
                FROM a172_service.semantic_debt
                WHERE index_oid = 'docs_body_idx'::regclass
                    AND heap_tid = %s::tid
                    AND input_text = %s
                    AND state = 'pending'
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (str(rollback_tid), rollback_body),
            )
            row = cur.fetchone()
            if row is None:
                raise AssertionError(
                    'DML rollback probe did not record transactional debt',
                )
            rollback_doc_key = row[0]
        rollback_conn.rollback()

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            def runtime_successes() -> int:
                cur.execute('SELECT ii42_runtime_service_status()')
                return int(cur.fetchone()[0]['successes'])

            def fetch_dml_debt_row(body: str, label: str) -> tuple:
                cur.execute(
                    """
                    SELECT doc_key, state, metadata
                    FROM a172_service.semantic_debt
                    WHERE index_oid = 'docs_body_idx'::regclass
                        AND input_text = %s
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (body,),
                )
                debt_row = cur.fetchone()
                if debt_row is None:
                    raise AssertionError(
                        f'DML {label} did not record semantic debt',
                    )
                doc_key, state, metadata = debt_row
                if metadata.get('recorded_by') != 'ii42_aminsert':
                    raise AssertionError(
                        f'DML {label} debt metadata mismatch: {metadata}',
                    )
                if metadata.get('recording_scope') != 'index_am_dml_encode':
                    raise AssertionError(
                        f'DML {label} debt scope mismatch: {metadata}',
                    )
                if state not in {'pending', 'encoded'}:
                    raise AssertionError(
                        f'DML {label} debt state mismatch: {state}',
                    )
                return debt_row

            def wait_for_convergence(
                expected_encoded: int,
                successes_before: int,
                label: str,
            ) -> None:
                debt_status = None
                successes_after = None
                for _ in range(240):
                    cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    debt_status = cur.fetchone()[0]
                    successes_after = runtime_successes()
                    if (
                        int(debt_status['pending_total_tuples']) == 0
                        and int(debt_status['encoded_tuples'])
                            >= expected_encoded
                        and successes_after > successes_before
                    ):
                        return
                    time.sleep(0.05)
                raise AssertionError(
                    f'DML {label} background worker did not converge through '
                    f'shared runtime service: debt={debt_status}, '
                    f'before={successes_before}, after={successes_after}',
                )

            def assert_overlay_row(doc_key: str, heap_tid: object) -> None:
                cur.execute(
                    """
                    SELECT count(*)
                    FROM a172_service.mutable_overlay
                    WHERE index_oid = 'docs_body_idx'::regclass
                        AND doc_key = %s
                        AND heap_tid = %s::tid
                        AND operation = 'delta'
                    """,
                    (doc_key, str(heap_tid)),
                )
                overlay_rows = int(cur.fetchone()[0])
                if overlay_rows != 1:
                    raise AssertionError(
                        'DML worker did not materialize row: '
                        f'doc_key={doc_key}, tid={heap_tid}, '
                        f'overlay_rows={overlay_rows}',
                    )

            def query_text_rows(query_text: str) -> list[tuple]:
                cur.execute(
                    """
                    SELECT doc_key, source_kind, from_delta
                    FROM ii42_model_mutable_query_text(
                        'docs_body_idx'::regclass,
                        %s,
                        8
                    )
                    """,
                    (query_text,),
                )
                return cur.fetchall()

            def assert_query_contains_delta_doc(
                query_text: str,
                doc_key: str,
                label: str,
            ) -> None:
                rows = query_text_rows(query_text)
                if not any(
                    row[0] == doc_key and bool(row[2])
                    for row in rows
                ):
                    raise AssertionError(
                        f'DML {label} query did not return delta doc: '
                        f'doc_key={doc_key}, rows={rows}',
                    )

            def assert_query_omits_doc(
                query_text: str,
                doc_key: str,
                label: str,
            ) -> None:
                rows = query_text_rows(query_text)
                if any(row[0] == doc_key for row in rows):
                    raise AssertionError(
                        f'DML {label} query returned tombstoned doc: '
                        f'doc_key={doc_key}, rows={rows}',
                    )

            def fetch_delete_debt_row(doc_key: str, heap_tid: object) -> dict:
                cur.execute(
                    """
                    SELECT state, metadata
                    FROM a172_service.semantic_debt
                    WHERE index_oid = 'docs_body_idx'::regclass
                        AND doc_key = %s
                        AND heap_tid = %s::tid
                        AND operation = 'delete'
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (doc_key, str(heap_tid)),
                )
                row = cur.fetchone()
                if row is None:
                    raise AssertionError(
                        'DML delete VACUUM did not record semantic debt: '
                        f'doc_key={doc_key}, tid={heap_tid}',
                    )
                state, metadata = row
                if state not in {'pending', 'cleared'}:
                    raise AssertionError(
                        f'DML delete debt state mismatch: {state}',
                    )
                if metadata.get('recorded_by') != 'ii42_ambulkdelete':
                    raise AssertionError(
                        f'DML delete debt metadata mismatch: {metadata}',
                    )
                if metadata.get('recording_scope') != 'index_am_vacuum_delete':
                    raise AssertionError(
                        f'DML delete debt scope mismatch: {metadata}',
                    )
                return metadata

            def wait_for_delete_convergence(
                expected_cleared: int,
                min_tombstones: int,
                label: str,
            ) -> None:
                debt_status = None
                overlay_status = None
                for _ in range(240):
                    cur.execute(
                        """
                        SELECT ii42_model_semantic_debt_status(
                            'a172_service.semantic_debt'::regclass,
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    debt_status = cur.fetchone()[0]
                    cur.execute(
                        """
                        SELECT ii42_model_mutable_overlay_status(
                            'a172_service.mutable_overlay'::regclass,
                            'docs_body_idx'::regclass
                        )
                        """,
                    )
                    overlay_status = cur.fetchone()[0]
                    if (
                        int(debt_status['pending_total_tuples']) == 0
                        and int(debt_status['cleared_tuples'])
                            >= expected_cleared
                        and int(overlay_status['tombstone_rows'])
                            >= min_tombstones
                    ):
                        return
                    time.sleep(0.05)
                raise AssertionError(
                    f'DML {label} delete worker did not converge: '
                    f'debt={debt_status}, overlay={overlay_status}',
                )

            def assert_no_rollback_residue(
                doc_key: str,
                heap_tid: object,
            ) -> None:
                cur.execute(
                    """
                    SELECT count(*)
                    FROM docs
                    WHERE id = 5
                        OR body = %s
                    """,
                    (rollback_body,),
                )
                heap_rows = int(cur.fetchone()[0])
                if heap_rows != 0:
                    raise AssertionError(
                        f'rolled back DML left heap rows: {heap_rows}',
                    )

                cur.execute(
                    """
                    SELECT count(*)
                    FROM a172_service.semantic_debt
                    WHERE index_oid = 'docs_body_idx'::regclass
                        AND (
                            input_text = %s
                            OR doc_key = %s
                            OR heap_tid = %s::tid
                        )
                    """,
                    (rollback_body, doc_key, str(heap_tid)),
                )
                debt_rows = int(cur.fetchone()[0])
                if debt_rows != 0:
                    raise AssertionError(
                        f'rolled back DML left semantic debt: {debt_rows}',
                    )

                cur.execute(
                    """
                    SELECT count(*)
                    FROM a172_service.mutable_overlay
                    WHERE index_oid = 'docs_body_idx'::regclass
                        AND (
                            doc_key = %s
                            OR heap_tid = %s::tid
                        )
                    """,
                    (doc_key, str(heap_tid)),
                )
                overlay_rows = int(cur.fetchone()[0])
                if overlay_rows != 0:
                    raise AssertionError(
                        f'rolled back DML left overlay rows: {overlay_rows}',
                    )

            def count_semantic_debt_rows() -> int:
                cur.execute(
                    """
                    SELECT count(*)
                    FROM a172_service.semantic_debt
                    WHERE index_oid = 'docs_body_idx'::regclass
                    """,
                )
                return int(cur.fetchone()[0])

            def count_overlay_rows() -> int:
                cur.execute(
                    """
                    SELECT count(*)
                    FROM a172_service.mutable_overlay
                    WHERE index_oid = 'docs_body_idx'::regclass
                    """,
                )
                return int(cur.fetchone()[0])

            time.sleep(1.2)
            assert_no_rollback_residue(rollback_doc_key, rollback_tid)
            rollback_successes_after = runtime_successes()
            if rollback_successes_after != rollback_successes_before:
                raise AssertionError(
                    'rolled back DML reached shared runtime service: '
                    f'before={rollback_successes_before}, '
                    f'after={rollback_successes_after}',
                )
            cur.execute('SELECT ii42_onnxruntime_cache_clear()')
            non_indexed_debt_before = count_semantic_debt_rows()
            non_indexed_overlay_before = count_overlay_rows()
            non_indexed_successes_before = runtime_successes()

            cur.execute(
                """
                UPDATE docs
                SET marker = %s
                WHERE id = 1
                """,
                (non_indexed_marker,),
            )

            time.sleep(1.2)
            non_indexed_debt_after = count_semantic_debt_rows()
            non_indexed_overlay_after = count_overlay_rows()
            non_indexed_successes_after = runtime_successes()
            if non_indexed_debt_after != non_indexed_debt_before:
                raise AssertionError(
                    'non-indexed DML update recorded semantic debt: '
                    f'before={non_indexed_debt_before}, '
                    f'after={non_indexed_debt_after}',
                )
            if non_indexed_overlay_after != non_indexed_overlay_before:
                raise AssertionError(
                    'non-indexed DML update wrote mutable overlay: '
                    f'before={non_indexed_overlay_before}, '
                    f'after={non_indexed_overlay_after}',
                )
            if non_indexed_successes_after != non_indexed_successes_before:
                raise AssertionError(
                    'non-indexed DML update reached shared runtime service: '
                    f'before={non_indexed_successes_before}, '
                    f'after={non_indexed_successes_after}',
                )

            cur.execute('SELECT ii42_onnxruntime_cache_state()')
            non_indexed_cache = cur.fetchone()[0]
            if bool(non_indexed_cache['has_session']):
                raise AssertionError(
                    'non-indexed DML update created backend-local ONNX cache: '
                    f'{non_indexed_cache}',
                )

            cur.execute(
                """
                SELECT count(*)
                FROM docs
                WHERE id = 1
                    AND marker = %s
                """,
                (non_indexed_marker,),
            )
            heap_hits = int(cur.fetchone()[0])
            if heap_hits != 1:
                raise AssertionError(
                    'non-indexed DML update did not update heap row: '
                    f'hits={heap_hits}',
                )

            successes_before_insert = runtime_successes()

            cur.execute(
                """
                INSERT INTO docs (id, body)
                VALUES (4, %s)
                RETURNING ctid
                """,
                (insert_body,),
            )
            inserted_tid = cur.fetchone()[0]
            inserted_doc_key = fetch_dml_debt_row(insert_body, 'insert')[0]
            wait_for_convergence(4, successes_before_insert, 'insert')
            assert_query_contains_delta_doc(
                insert_body,
                inserted_doc_key,
                'insert',
            )

            successes_before_update = runtime_successes()
            cur.execute(
                """
                UPDATE docs
                SET body = %s
                WHERE id = 4
                RETURNING ctid
                """,
                (update_body,),
            )
            updated_tid = cur.fetchone()[0]
            updated_doc_key = fetch_dml_debt_row(update_body, 'update')[0]
            wait_for_convergence(5, successes_before_update, 'update')
            assert_query_contains_delta_doc(
                update_body,
                updated_doc_key,
                'update',
            )

            cur.execute(
                """
                SELECT ii42_model_mutable_overlay_status(
                    'a172_service.mutable_overlay'::regclass,
                    'docs_body_idx'::regclass
                )
                """,
            )
            overlay_status = cur.fetchone()[0]
            if int(overlay_status['delta_rows']) < 5:
                raise AssertionError(
                    f'DML worker did not write overlay delta: {overlay_status}',
                )

            assert_overlay_row(inserted_doc_key, inserted_tid)
            assert_overlay_row(updated_doc_key, updated_tid)

            cur.execute('SELECT ii42_onnxruntime_cache_clear()')
            cur.execute('DELETE FROM docs WHERE id = 4')
            cur.execute('VACUUM docs')
            delete_metadata = fetch_delete_debt_row(
                updated_doc_key,
                updated_tid,
            )
            if int(delete_metadata.get('batch_size', 0)) < 1:
                raise AssertionError(
                    f'DML delete debt batch metadata mismatch: '
                    f'{delete_metadata}',
                )
            wait_for_delete_convergence(1, 1, 'delete')
            assert_query_omits_doc(update_body, updated_doc_key, 'delete')

            cur.execute('SELECT ii42_onnxruntime_cache_state()')
            cache_after = cur.fetchone()[0]
            if bool(cache_after['has_session']):
                raise AssertionError(
                    'DML background maintenance created backend-local '
                    f'ONNX cache: {cache_after}',
                )


def run_native_dml_background_maintenance_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    insert_body = 'automatic native runtime service dml insert'
    update_body = 'automatic native runtime service dml update'
    rollback_body = 'aborted native runtime service dml insert'

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            def runtime_successes() -> int:
                cur.execute('SELECT ii42_runtime_service_status()')
                return int(cur.fetchone()[0]['successes'])

            def native_debt_status() -> dict:
                cur.execute(
                    """
                    SELECT ii42_model_semantic_debt_status(
                        'a172_service.semantic_debt'::regclass,
                        'docs_native_body_idx'::regclass
                    )
                    """,
                )
                return cur.fetchone()[0]

            def native_delta_status() -> dict:
                cur.execute(
                    """
                    SELECT ii42_model_mutable_semantic_delta_status(
                        'docs_native_body_idx'::regclass
                    )
                    """,
                )
                return cur.fetchone()[0]

            def assert_native_sql_bridge_empty(label: str) -> None:
                cur.execute(
                    """
                    SELECT ii42_model_mutable_semantic_delta_generation_id(
                        'docs_native_body_idx'::regclass
                    )
                    """,
                )
                delta_generation_id = cur.fetchone()[0]
                cur.execute(
                    """
                    SELECT count(*)
                    FROM a172_service.generations
                    WHERE generation_id = %s
                    """,
                    (delta_generation_id,),
                )
                generation_rows = int(cur.fetchone()[0])
                if generation_rows != 0:
                    raise AssertionError(
                        f'native DML {label} wrote generation-table delta rows: '
                        f'{generation_rows}',
                    )

                cur.execute(
                    """
                    SELECT ii42_model_mutable_overlay_status(
                        'a172_service.mutable_overlay'::regclass,
                        'docs_native_body_idx'::regclass
                    )
                    """,
                )
                overlay_status = cur.fetchone()[0]
                if (
                    int(overlay_status['delta_rows']) != 0
                    or int(overlay_status['tombstone_rows']) != 0
                ):
                    raise AssertionError(
                        f'native DML {label} wrote SQL overlay rows: '
                        f'{overlay_status}',
                    )

            def wait_for_native_convergence(
                min_encoded: int | None,
                min_cleared: int,
                successes_before: int,
                label: str,
                require_runtime_success: bool,
                expect_native_delta: bool,
            ) -> None:
                debt_status = None
                delta_status = None
                successes_after = None
                for _ in range(240):
                    debt_status = native_debt_status()
                    delta_status = native_delta_status()
                    successes_after = runtime_successes()
                    runtime_ok = (
                        not require_runtime_success
                        or successes_after > successes_before
                    )
                    encoded_ok = (
                        min_encoded is None
                        or int(debt_status['encoded_tuples']) >= min_encoded
                    )
                    delta_ok = (
                        (
                            bool(delta_status['native_materialized_current'])
                            and bool(
                                delta_status[
                                    'native_direct_materialized_current'
                                ],
                            )
                            and not bool(
                                delta_status[
                                    'generation_table_materialized_current'
                                ],
                            )
                        )
                        if expect_native_delta
                        else (
                            bool(
                                delta_status[
                                    'foreground_query_semantic_delta_complete'
                                ],
                            )
                            and not bool(
                                delta_status[
                                    'generation_table_materialized_current'
                                ],
                            )
                        )
                    )
                    if (
                        int(debt_status['pending_total_tuples']) == 0
                        and encoded_ok
                        and int(debt_status['cleared_tuples']) >= min_cleared
                        and delta_ok
                        and runtime_ok
                    ):
                        assert_native_sql_bridge_empty(label)
                        return
                    time.sleep(0.05)
                raise AssertionError(
                    f'native DML {label} background worker did not converge: '
                    f'debt={debt_status}, delta={delta_status}, '
                    f'before={successes_before}, after={successes_after}',
                )

            def fetch_native_dml_debt_row(body: str, label: str) -> tuple:
                cur.execute(
                    """
                    SELECT doc_key, heap_tid, state, metadata
                    FROM a172_service.semantic_debt
                    WHERE index_oid = 'docs_native_body_idx'::regclass
                        AND input_text = %s
                        AND operation = 'encode'
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (body,),
                )
                row = cur.fetchone()
                if row is None:
                    raise AssertionError(
                        f'native DML {label} did not record semantic debt',
                    )
                doc_key, heap_tid, state, metadata = row
                if metadata.get('recorded_by') != 'ii42_aminsert':
                    raise AssertionError(
                        f'native DML {label} debt metadata mismatch: '
                        f'{metadata}',
                    )
                if metadata.get('recording_scope') != 'index_am_dml_encode':
                    raise AssertionError(
                        f'native DML {label} debt scope mismatch: {metadata}',
                    )
                if state not in {'pending', 'encoded'}:
                    raise AssertionError(
                        f'native DML {label} debt state mismatch: {state}',
                    )
                return doc_key, heap_tid

            def fetch_native_delete_debt_row(
                doc_key: str,
                heap_tid: object,
            ) -> dict:
                cur.execute(
                    """
                    SELECT state, metadata
                    FROM a172_service.semantic_debt
                    WHERE index_oid = 'docs_native_body_idx'::regclass
                        AND doc_key = %s
                        AND heap_tid = %s::tid
                        AND operation = 'delete'
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (doc_key, str(heap_tid)),
                )
                row = cur.fetchone()
                if row is None:
                    raise AssertionError(
                        'native DML delete VACUUM did not record debt: '
                        f'doc_key={doc_key}, tid={heap_tid}',
                    )
                state, metadata = row
                if state not in {'pending', 'cleared'}:
                    raise AssertionError(
                        f'native DML delete debt state mismatch: {state}',
                    )
                if metadata.get('recorded_by') != 'ii42_ambulkdelete':
                    raise AssertionError(
                        'native DML delete debt metadata mismatch: '
                        f'{metadata}',
                    )
                if metadata.get('recording_scope') != 'index_am_vacuum_delete':
                    raise AssertionError(
                        f'native DML delete debt scope mismatch: {metadata}',
                    )
                return metadata

            def native_query_rows(query_text: str) -> list[tuple]:
                cur.execute(
                    """
                    SELECT doc_key, source_kind, from_delta
                    FROM ii42_model_mutable_query_text(
                        'docs_native_body_idx'::regclass,
                        %s,
                        8
                    )
                    """,
                    (query_text,),
                )
                return cur.fetchall()

            def assert_native_query_contains_delta_doc(
                query_text: str,
                doc_key: str,
                label: str,
            ) -> None:
                rows = native_query_rows(query_text)
                if not any(
                    row[0] == doc_key and bool(row[2])
                    for row in rows
                ):
                    raise AssertionError(
                        f'native DML {label} query missed native delta doc: '
                        f'doc_key={doc_key}, rows={rows}',
                    )

            def assert_native_query_omits_doc(
                query_text: str,
                doc_key: str,
                label: str,
            ) -> None:
                rows = native_query_rows(query_text)
                if any(row[0] == doc_key for row in rows):
                    raise AssertionError(
                        f'native DML {label} query returned tombstoned doc: '
                        f'doc_key={doc_key}, rows={rows}',
                    )

            def assert_no_native_rollback_residue(
                doc_key: str,
                heap_tid: object,
            ) -> None:
                cur.execute(
                    """
                    SELECT count(*)
                    FROM docs_native
                    WHERE id = 4
                        OR body = %s
                    """,
                    (rollback_body,),
                )
                heap_rows = int(cur.fetchone()[0])
                if heap_rows != 0:
                    raise AssertionError(
                        f'native rollback left heap rows: {heap_rows}',
                    )

                cur.execute(
                    """
                    SELECT count(*)
                    FROM a172_service.semantic_debt
                    WHERE index_oid = 'docs_native_body_idx'::regclass
                        AND (
                            input_text = %s
                            OR doc_key = %s
                            OR heap_tid = %s::tid
                        )
                    """,
                    (rollback_body, doc_key, str(heap_tid)),
                )
                debt_rows = int(cur.fetchone()[0])
                if debt_rows != 0:
                    raise AssertionError(
                        f'native rollback left semantic debt: {debt_rows}',
                    )

                assert_native_sql_bridge_empty('rollback')

            def assert_native_debt_unchanged(
                before: dict,
                after: dict,
                label: str,
            ) -> None:
                if (
                    int(after['pending_total_tuples'])
                        != int(before['pending_total_tuples'])
                    or int(after['encoded_tuples'])
                        != int(before['encoded_tuples'])
                    or int(after['cleared_tuples'])
                        != int(before['cleared_tuples'])
                    or bool(after['native_semantic_debt_log_present'])
                        != bool(before['native_semantic_debt_log_present'])
                ):
                    raise AssertionError(
                        f'native {label} changed semantic debt counters: '
                        f'before={before}, after={after}',
                    )

            def expect_native_realtime_dml_failure(
                sql: str,
                params: tuple,
                label: str,
            ) -> None:
                try:
                    cur.execute(sql, params)
                except psycopg.Error as exc:
                    if (
                        'ii42 realtime model-backed DML requires synchronous '
                        'semantic posting'
                    ) not in str(exc):
                        raise AssertionError(
                            f'native realtime {label} failed differently: '
                            f'{exc}',
                        ) from exc
                    return
                raise AssertionError(
                    f'native realtime {label} unexpectedly succeeded',
                )

            def expect_native_realtime_query_failure(
                query_text: str,
                label: str,
            ) -> None:
                try:
                    cur.execute(
                        """
                        SELECT count(*)
                        FROM ii42_model_mutable_query_text(
                            'docs_native_body_idx'::regclass,
                            %s,
                            8
                        )
                        """,
                        (query_text,),
                    )
                except psycopg.Error as exc:
                    if (
                        'ii42 realtime model query requires current semantic '
                        'materialization'
                    ) not in str(exc):
                        raise AssertionError(
                            f'native realtime {label} failed differently: '
                            f'{exc}',
                        ) from exc
                    return
                raise AssertionError(
                    f'native realtime {label} unexpectedly succeeded',
                )

            cur.execute('SELECT ii42_onnxruntime_cache_clear()')
            initial_debt = native_debt_status()
            encoded_before = int(initial_debt['encoded_tuples'])
            cleared_before = int(initial_debt['cleared_tuples'])

            realtime_successes_before = runtime_successes()
            try:
                cur.execute(
                    "ALTER INDEX docs_native_body_idx SET "
                    "(consistency = 'realtime')",
                )
                expect_native_realtime_dml_failure(
                    """
                    INSERT INTO docs_native (id, body)
                    VALUES (5, %s)
                    """,
                    (
                        'native realtime semantic insert must fail before '
                        'runtime service',
                    ),
                    'insert',
                )
                expect_native_realtime_dml_failure(
                    """
                    UPDATE docs_native
                    SET body = %s
                    WHERE id = 1
                    """,
                    (
                        'native realtime semantic update must fail before '
                        'runtime service',
                    ),
                    'update',
                )
            finally:
                cur.execute(
                    "ALTER INDEX docs_native_body_idx SET "
                    "(consistency = 'eventual')",
                )

            cur.execute(
                """
                SELECT count(*)
                FROM docs_native
                WHERE id = 5
                    OR body = %s
                    OR (
                        id = 1
                        AND body <> 'native alpha cuda'
                    )
                """,
                (
                    'native realtime semantic insert must fail before '
                    'runtime service',
                ),
            )
            realtime_heap_rows = int(cur.fetchone()[0])
            if realtime_heap_rows != 0:
                raise AssertionError(
                    'native realtime DML fail-fast changed heap rows: '
                    f'{realtime_heap_rows}',
                )
            assert_native_debt_unchanged(
                initial_debt,
                native_debt_status(),
                'realtime DML fail-fast',
            )
            realtime_successes_after = runtime_successes()
            if realtime_successes_after != realtime_successes_before:
                raise AssertionError(
                    'native realtime DML fail-fast touched shared runtime: '
                    f'before={realtime_successes_before}, '
                    f'after={realtime_successes_after}',
                )
            cur.execute('SELECT ii42_onnxruntime_cache_state()')
            realtime_cache = cur.fetchone()[0]
            if bool(realtime_cache['has_session']):
                raise AssertionError(
                    'native realtime DML fail-fast created backend-local '
                    f'ONNX cache: {realtime_cache}',
                )

            rollback_successes_before = runtime_successes()
            with psycopg.connect(dsn, autocommit=False) as rollback_conn:
                with rollback_conn.cursor() as rollback_cur:
                    rollback_cur.execute(
                        """
                        INSERT INTO docs_native (id, body)
                        VALUES (4, %s)
                        RETURNING ctid
                        """,
                        (rollback_body,),
                    )
                    rollback_tid = rollback_cur.fetchone()[0]
                    rollback_cur.execute(
                        """
                        SELECT doc_key
                        FROM a172_service.semantic_debt
                        WHERE index_oid = 'docs_native_body_idx'::regclass
                            AND heap_tid = %s::tid
                            AND input_text = %s
                            AND operation = 'encode'
                            AND state = 'pending'
                        ORDER BY updated_at DESC
                        LIMIT 1
                        """,
                        (str(rollback_tid), rollback_body),
                    )
                    row = rollback_cur.fetchone()
                    if row is None:
                        raise AssertionError(
                            'native rollback probe did not record '
                            'transactional debt',
                        )
                    rollback_doc_key = row[0]
                rollback_conn.rollback()

            time.sleep(1.2)
            assert_no_native_rollback_residue(
                rollback_doc_key,
                rollback_tid,
            )
            rollback_debt_after = native_debt_status()
            assert_native_debt_unchanged(
                initial_debt,
                rollback_debt_after,
                'rollback',
            )
            rollback_successes_after = runtime_successes()
            if rollback_successes_after != rollback_successes_before:
                raise AssertionError(
                    'native rollback reached shared runtime service: '
                    f'before={rollback_successes_before}, '
                    f'after={rollback_successes_after}',
                )
            assert_native_query_omits_doc(
                rollback_body,
                rollback_doc_key,
                'rollback',
            )

            cur.execute(
                """
                SELECT ii42_index_try_maintenance_lock(
                    'docs_native_body_idx'::regclass
                )
                """,
            )
            insert_lock_acquired = bool(cur.fetchone()[0])
            if not insert_lock_acquired:
                raise AssertionError(
                    'could not acquire native maintenance lock for realtime '
                    'query preflight probe',
                )
            successes_before_insert = runtime_successes()
            try:
                cur.execute(
                    """
                    INSERT INTO docs_native (id, body)
                    VALUES (3, %s)
                    RETURNING ctid
                    """,
                    (insert_body,),
                )
                cur.fetchone()
                inserted_doc_key, _ = fetch_native_dml_debt_row(
                    insert_body,
                    'insert',
                )
                query_debt_before = native_debt_status()
                query_successes_before = runtime_successes()
                cur.execute(
                    "ALTER INDEX docs_native_body_idx SET "
                    "(consistency = 'realtime')",
                )
                expect_native_realtime_query_failure(
                    'native realtime freshness preflight must run before '
                    'runtime service',
                    'text query preflight',
                )
                assert_native_debt_unchanged(
                    query_debt_before,
                    native_debt_status(),
                    'realtime text query preflight',
                )
                query_successes_after = runtime_successes()
                if query_successes_after != query_successes_before:
                    raise AssertionError(
                        'native realtime query preflight touched shared '
                        f'runtime: before={query_successes_before}, '
                        f'after={query_successes_after}',
                    )
                cur.execute('SELECT ii42_onnxruntime_cache_state()')
                query_cache = cur.fetchone()[0]
                if bool(query_cache['has_session']):
                    raise AssertionError(
                        'native realtime query preflight created '
                        f'backend-local ONNX cache: {query_cache}',
                    )
            finally:
                cur.execute(
                    "ALTER INDEX docs_native_body_idx SET "
                    "(consistency = 'eventual')",
                )
                cur.execute(
                    """
                    SELECT ii42_index_maintenance_unlock(
                        'docs_native_body_idx'::regclass
                    )
                    """,
                )

            wait_for_native_convergence(
                encoded_before + 1,
                cleared_before,
                successes_before_insert,
                'insert',
                True,
                True,
            )
            assert_native_query_contains_delta_doc(
                insert_body,
                inserted_doc_key,
                'insert',
            )

            successes_before_update = runtime_successes()
            cur.execute(
                """
                UPDATE docs_native
                SET body = %s
                WHERE id = 3
                RETURNING ctid
                """,
                (update_body,),
            )
            cur.fetchone()
            updated_doc_key, updated_tid = fetch_native_dml_debt_row(
                update_body,
                'update',
            )
            wait_for_native_convergence(
                encoded_before + 2,
                cleared_before,
                successes_before_update,
                'update',
                True,
                True,
            )
            assert_native_query_contains_delta_doc(
                update_body,
                updated_doc_key,
                'update',
            )

            cur.execute('DELETE FROM docs_native WHERE id = 3')
            cur.execute('VACUUM docs_native')
            delete_metadata = fetch_native_delete_debt_row(
                updated_doc_key,
                updated_tid,
            )
            if int(delete_metadata.get('batch_size', 0)) < 1:
                raise AssertionError(
                    'native DML delete debt batch metadata mismatch: '
                    f'{delete_metadata}',
                )
            wait_for_native_convergence(
                None,
                cleared_before + 1,
                runtime_successes(),
                'delete',
                False,
                False,
            )
            assert_native_query_omits_doc(
                update_body,
                updated_doc_key,
                'delete',
            )

            cur.execute('SELECT ii42_onnxruntime_cache_state()')
            cache_after = cur.fetchone()[0]
            if bool(cache_after['has_session']):
                raise AssertionError(
                    'native DML background maintenance created backend-local '
                    f'ONNX cache: {cache_after}',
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
        FROM ii42_model_query_text(
            'docs_body_idx'::regclass,
            'ordinary app role shared runtime query',
            3
        );
        SELECT
            ii42_model_query_encoder_status('docs_body_idx'::regclass)
            ->>'product_query_model_holder',
            ii42_model_query_encoder_status('docs_body_idx'::regclass)
            ->>'backend_local_model_session_allowed_for_product_query',
            ii42_model_query_encoder_status('docs_body_idx'::regclass)
            ->>'backend_local_onnx_fallback_attached';
        RESET ROLE;
        """,
    ).splitlines()

    if not output or output[0] != '3':
        raise AssertionError(f'app role product query mismatch: {output}')
    if len(output) < 2 or output[1] != 'shared_runtime_service|false|false':
        raise AssertionError(f'app role holder boundary mismatch: {output}')


def run_shared_field_delta_probe(
    psql_bin: Path,
    socket_dir: Path,
    port: int,
) -> None:
    def fetch_cache_state() -> dict:
        output = psql(
            psql_bin,
            socket_dir,
            port,
            """
            SELECT ii42_generation_cache_state_json(
                'lexical_shared_delta_probe_idx'::regclass
            )::text;
            """,
        )
        return json.loads(output.splitlines()[-1])

    psql(
        psql_bin,
        socket_dir,
        port,
        """
        CREATE TABLE lexical_shared_delta_probe (
            id int PRIMARY KEY,
            title_tokens text[] NOT NULL,
            body_tokens text[] NOT NULL
        );
        INSERT INTO lexical_shared_delta_probe VALUES
            (1, ARRAY['shared','alpha'], ARRAY['holder','base']),
            (2, ARRAY['shared','beta'], ARRAY['holder','base']);

        CREATE INDEX lexical_shared_delta_probe_idx
        ON lexical_shared_delta_probe USING ii42 (title_tokens, body_tokens)
        WITH (
            consistency = 'eventual',
            field_aware = true,
            auto_rebuild_threshold = 1000,
            query_overlay_max_records = 10
        );
        """,
    )

    preload_result = psql(
        psql_bin,
        socket_dir,
        port,
        """
        SELECT ii42_generation_cache_preload(
            'lexical_shared_delta_probe_idx'::regclass
        );
        """,
    )
    if 'tier=shared_preload' not in preload_result:
        raise AssertionError(
            'A172 shared lexical base did not preload into holder: '
            f'{preload_result}',
        )

    state_before = fetch_cache_state()
    if (
        state_before['shared_holder_effective']['base_resident'] is not True
        or state_before['maintenance']['foreground_delta_local_builds'] != 0
    ):
        raise AssertionError(
            f'A172 shared lexical initial state mismatch: {state_before}',
        )

    psql(
        psql_bin,
        socket_dir,
        port,
        """
        INSERT INTO lexical_shared_delta_probe VALUES
            (3, ARRAY['shared','fresh'], ARRAY['holder','delta']);
        """,
    )

    state_after_insert = fetch_cache_state()
    if (
        state_after_insert['debt']['pending_writes'] != 1
        or state_after_insert['debt']['delta_records'] < 1
        or state_after_insert['shared_holder_effective']['base_resident']
        is not True
    ):
        raise AssertionError(
            'A172 shared lexical delta state mismatch: '
            f'{state_after_insert}',
        )
    local_builds_before = state_after_insert[
        'maintenance'
    ]['foreground_delta_local_builds']

    def query_ids() -> list[int]:
        query_output = psql(
            psql_bin,
            socket_dir,
            port,
            """
            SELECT COALESCE(json_agg(id ORDER BY score DESC, id)::text, '[]')
            FROM (
                SELECT d.id, h.score
                FROM ii42_field_aware_query_tokens(
                    'lexical_shared_delta_probe_idx'::regclass,
                    ARRAY['fresh','shared'],
                    ARRAY['title_tokens','body_tokens'],
                    ARRAY[2.0,1.0]::real[],
                    5
                ) h
                JOIN lexical_shared_delta_probe d ON d.ctid = h.ctid
            ) AS ranked;
            """,
        )
        return json.loads(query_output.splitlines()[-1])

    base_only_ids = query_ids()
    if 3 in base_only_ids:
        raise AssertionError(
            'A172 shared lexical query unexpectedly built local delta before '
            f'shared publish: {base_only_ids}',
        )

    state_after_query = fetch_cache_state()
    local_builds_after = state_after_query[
        'maintenance'
    ]['foreground_delta_local_builds']
    if (
        local_builds_after != local_builds_before
        or state_after_query['shared_holder_effective'][
            'base_resident'
        ] is not True
        or state_after_query['shared_holder_effective'][
            'needs_background_convergence'
        ] is not True
    ):
        raise AssertionError(
            'A172 shared lexical base-only eventual query state mismatch: '
            f'{state_after_insert} -> {state_after_query}',
        )

    maintain_output = psql(
        psql_bin,
        socket_dir,
        port,
        """
        SELECT ii42_index_try_maintain(
            'lexical_shared_delta_probe_idx'::regclass
        );
        """,
    )
    if (
        'reason=shared_delta' not in maintain_output
        and 'shared_text_delta_published=true' not in maintain_output
    ):
        raise AssertionError(
            'A172 shared lexical maintenance did not publish delta: '
            f'{maintain_output}',
        )

    shared_delta_ids = query_ids()
    if not shared_delta_ids or shared_delta_ids[0] != 3:
        raise AssertionError(
            'A172 shared lexical delta query missed fresh row after shared '
            f'publish: {shared_delta_ids}',
        )

    state_after_publish_query = fetch_cache_state()
    local_builds_final = state_after_publish_query[
        'maintenance'
    ]['foreground_delta_local_builds']
    if (
        local_builds_final != local_builds_before
        or state_after_publish_query[
            'shared_holder_effective'
        ]['lexical_delta_covered'] is not True
        or state_after_publish_query[
            'shared_holder_effective'
        ]['covered_delta_query_complete'] is not True
        or state_after_publish_query['shared_preload']['text_delta_current']
        is not True
    ):
        raise AssertionError(
            'A172 shared lexical query used backend-local delta after shared '
            f'publish: {state_after_query} -> {state_after_publish_query}',
        )


def runtime_service_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA a172_service;

    SELECT ii42_model_create_table('a172_service', 'models');
    SELECT ii42_sae_generation_create_table('a172_service', 'generations');
    SELECT ii42_model_mutable_overlay_create_table(
        'a172_service',
        'mutable_overlay'
    );
    SELECT ii42_model_semantic_debt_create_table(
        'a172_service',
        'semantic_debt'
    );
    SELECT ii42_model_register(
        'a172_service.models'::regclass,
        'ii42_a172_tiny_onnx',
        '{escaped_path}',
        '{{"purpose": "a172-runtime-service-smoke"}}'::jsonb
    );

    CREATE TABLE docs (
        id int PRIMARY KEY,
        body text NOT NULL,
        marker text NOT NULL DEFAULT 'base'
    );
    INSERT INTO docs (id, body) VALUES
        (1, 'alpha cuda'),
        (2, 'semantic gpu'),
        (3, 'optimization graph');

    CREATE INDEX docs_body_idx
    ON docs
    USING ii42 (body)
    WITH (
        model = 'ii42_a172_tiny_onnx',
        model_path = '{escaped_path}',
        generation_table = 'a172_service.generations',
        generation_id = 'tiny_generation',
        atom_space = 'a172_tiny_atoms',
        scoring_profile = 'bm25sae_v1',
        consistency = eventual,
        semantic_overlay_table = 'a172_service.mutable_overlay',
        semantic_debt_table = 'a172_service.semantic_debt',
        semantic_maintenance_max_rows = 8,
        auto_rebuild_semantic_pending_docs = 1
    );

    CREATE TABLE docs_native (
        id int PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO docs_native (id, body) VALUES
        (1, 'native alpha cuda'),
        (2, 'native semantic gpu');

    CREATE INDEX docs_native_body_idx
    ON docs_native
    USING ii42 (body)
    WITH (
        model = 'ii42_a172_tiny_onnx',
        model_path = '{escaped_path}',
        generation_table = 'a172_service.generations',
        generation_id = 'tiny_native_generation',
        atom_space = 'a172_tiny_atoms',
        scoring_profile = 'bm25sae_v1',
        consistency = eventual,
        semantic_overlay_table = 'a172_service.mutable_overlay',
        semantic_debt_table = 'a172_service.semantic_debt',
        semantic_maintenance_max_rows = 8,
        auto_rebuild_semantic_pending_docs = 1,
        native_semantic_delta_maintenance = true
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
        '{{"purpose": "a172-runtime-service-smoke"}}'::jsonb
    );

    SELECT ii42_model_generation_upsert(
        'docs_native_body_idx'::regclass,
        ii42_evidence_atom_build_generation(
            2,
            ARRAY['doc-native-a', 'doc-native-b']::text[],
            ARRAY[
                'latent:gpu',
                'token:cuda',
                'token:optimization'
            ]::text[],
            ARRAY[1, 0, 0]::int2[],
            ARRAY[0, 2, 4]::int4[],
            ARRAY[0, 1, 0, 2]::int4[],
            ARRAY[0.42, 0.95, 0.33, 0.80]::real[],
            ARRAY[0, 2, 3, 4]::int4[],
            ARRAY[1, 0, 1, 0]::int4[],
            ARRAY[0.95, 0.42, 0.33, 0.80]::real[]
        ),
        '{{"purpose": "a172-native-runtime-service-smoke"}}'::jsonb
    );

    CREATE ROLE ii42_app_user;
    GRANT USAGE ON SCHEMA public, a172_service TO ii42_app_user;
    GRANT SELECT ON TABLE docs TO ii42_app_user;
    GRANT SELECT ON TABLE a172_service.models TO ii42_app_user;
    GRANT SELECT ON TABLE a172_service.generations TO ii42_app_user;
    GRANT SELECT ON TABLE a172_service.mutable_overlay TO ii42_app_user;

    DO $$
    DECLARE
        service_status jsonb;
        service_status_before_maintain jsonb;
        cache_before_maintain jsonb;
        cache_after_maintain jsonb;
        runtime_status jsonb;
        deployment_status jsonb;
        query_encoder_status jsonb;
        maintain_status jsonb;
        native_writer_plan jsonb;
        native_writer_apply jsonb;
        stale_batch_plan jsonb;
        stale_encode_batch jsonb;
        stale_encoded_records jsonb;
        stale_error_seen boolean := false;
        stale_lock_reacquired boolean := false;
        try_maintain_result text;
        due_result text;
        due_status jsonb;
        due_maintain_status jsonb;
        debt_status jsonb;
        overlay_status jsonb;
        semantic_delta_status jsonb;
        semantic_delta_generation_id text;
        native_generation_rows int;
        native_query_rows jsonb;
        actual int[];
        expected int[] := ARRAY[1, 0, 2]::int[];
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
        IF (
            query_encoder_status
            ->>'query_time_encoder_product_path_ready'
        )::boolean IS DISTINCT FROM true
            OR query_encoder_status->>'product_query_model_holder'
                <> 'shared_runtime_service'
            OR (
                query_encoder_status
                ->>'runtime_service_required_for_product_query'
            )::boolean IS DISTINCT FROM true
            OR (
                query_encoder_status
                ->>'backend_local_model_session_allowed_for_product_query'
            )::boolean IS DISTINCT FROM false
            OR (
                query_encoder_status
                ->>'backend_local_onnx_fallback_attached'
            )::boolean IS DISTINCT FROM false
            OR query_encoder_status->>'backend_local_onnx_fallback_blocker'
                <> 'product_query_requires_shared_runtime_service' THEN
            RAISE EXCEPTION
                'query encoder shared-holder boundary mismatch: %',
                query_encoder_status;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_query_text(
            'docs_body_idx'::regclass,
            'runtime worker reaches tiny onnx',
            3
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'service query mismatch: expected %, actual %',
                expected,
                actual;
        END IF;

        FOR i IN 1..25 LOOP
            PERFORM count(*)
            FROM ii42_model_query_text(
                'docs_body_idx'::regclass,
                'runtime worker repeated text query regression',
                3
            );
        END LOOP;

        SELECT ii42_runtime_service_status() INTO service_status;
        IF (service_status->>'successes')::int < 26 THEN
            RAISE EXCEPTION 'runtime service did not record success: %',
                service_status;
        END IF;

        PERFORM ii42_onnxruntime_cache_clear();
        SELECT ii42_onnxruntime_cache_state()
        INTO cache_before_maintain;
        IF (
            cache_before_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'backend-local ONNX cache was not clear before maintenance: %',
                cache_before_maintain;
        END IF;

        ALTER INDEX docs_body_idx SET (consistency = 'realtime');
        SELECT ii42_runtime_service_status()
        INTO service_status_before_maintain;

        BEGIN
            INSERT INTO docs (id, body, marker)
            VALUES (
                4,
                'realtime semantic dml must fail before runtime service',
                'realtime'
            );
            RAISE EXCEPTION
                'A172 realtime INSERT unexpectedly reached semantic debt';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE
                'ii42 realtime model-backed DML requires synchronous semantic posting%' THEN
                RAISE;
            END IF;
        END;

        BEGIN
            UPDATE docs
            SET body = 'realtime semantic update must fail before runtime service'
            WHERE id = 1;
            RAISE EXCEPTION
                'A172 realtime UPDATE unexpectedly reached semantic debt';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE
                'ii42 realtime model-backed DML requires synchronous semantic posting%' THEN
                RAISE;
            END IF;
        END;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int
            <> (service_status_before_maintain->>'successes')::int THEN
            RAISE EXCEPTION
                'realtime DML fail-fast touched shared runtime: before=% after=%',
                service_status_before_maintain,
                service_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a172_service.semantic_debt'::regclass,
            'docs_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0 THEN
            RAISE EXCEPTION
                'realtime DML fail-fast left semantic debt: %',
                debt_status;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'realtime DML fail-fast created backend-local ONNX cache: %',
                cache_after_maintain;
        END IF;
        ALTER INDEX docs_body_idx SET (consistency = 'eventual');

        SELECT ii42_runtime_service_status()
        INTO service_status_before_maintain;

        PERFORM ii42_model_semantic_debt_record(
            'a172_service.semantic_debt'::regclass,
            'docs_body_idx'::regclass,
            'runtime-maint-doc',
            'encode',
            NULL::tid,
            'runtime worker semantic maintain via shared service',
            NULL,
            '{{"source": "a172-runtime-service-maintain"}}'::jsonb
        );

        ALTER INDEX docs_body_idx SET (consistency = 'realtime');
        SELECT ii42_runtime_service_status()
        INTO service_status_before_maintain;

        BEGIN
            PERFORM *
            FROM ii42_model_mutable_query_text(
                'docs_body_idx'::regclass,
                'realtime freshness preflight must run before encoding',
                3
            );
            RAISE EXCEPTION
                'A172 realtime text query unexpectedly encoded stale debt';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE
                'ii42 realtime model query requires current semantic materialization%' THEN
                RAISE;
            END IF;
        END;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int
            <> (service_status_before_maintain->>'successes')::int THEN
            RAISE EXCEPTION
                'realtime query preflight touched shared runtime: before=% after=%',
                service_status_before_maintain,
                service_status;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'realtime query preflight created backend-local ONNX cache: %',
                cache_after_maintain;
        END IF;
        ALTER INDEX docs_body_idx SET (consistency = 'eventual');

        SELECT ii42_model_semantic_debt_maintain(
            'docs_body_idx'::regclass,
            8
        )
        INTO maintain_status;

        IF maintain_status->>'operation' <> 'semantic_debt_maintain'
            OR (
                maintain_status->>'maintained'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR (maintain_status->>'failed_rows')::int <> 0
            OR maintain_status->>'semantic_debt_input_source'
                <> 'sql_debt_ledger' THEN
            RAISE EXCEPTION
                'semantic maintenance shared-runtime status mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a172_service.semantic_debt'::regclass,
            'docs_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int < 1 THEN
            RAISE EXCEPTION
                'semantic maintenance did not resolve debt: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a172_service.mutable_overlay'::regclass,
            'docs_body_idx'::regclass
        )
        INTO overlay_status;
        IF (overlay_status->>'delta_rows')::int < 1 THEN
            RAISE EXCEPTION
                'semantic maintenance did not write overlay delta: %',
                overlay_status;
        END IF;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int
            <= (service_status_before_maintain->>'successes')::int THEN
            RAISE EXCEPTION
                'semantic maintenance did not use shared runtime service: before=% after=%',
                service_status_before_maintain,
                service_status;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'semantic maintenance created backend-local ONNX cache: before=% after=%',
                cache_before_maintain,
                cache_after_maintain;
        END IF;

        SELECT ii42_runtime_service_status()
        INTO service_status_before_maintain;

        PERFORM ii42_model_semantic_debt_record(
            'a172_service.semantic_debt'::regclass,
            'docs_body_idx'::regclass,
            'runtime-due-doc',
            'encode',
            NULL::tid,
            'runtime worker maintain due via shared service',
            NULL,
            '{{"source": "a172-runtime-service-maintain-due"}}'::jsonb
        );

        SELECT result
        INTO due_result
        FROM ii42_index_maintain_due(10)
        WHERE index_oid = 'docs_body_idx'::regclass
        LIMIT 1;

        IF due_result LIKE '{{%' THEN
            due_status := due_result::jsonb;
        END IF;

        due_maintain_status := COALESCE(
            due_status->'maintain_result',
            due_status
        );

        IF due_result IS NULL THEN
            RAISE EXCEPTION
                'maintain_due did not select docs_body_idx';
        END IF;

        IF due_status IS NOT NULL
            AND (
                due_maintain_status->>'operation'
                    <> 'semantic_debt_maintain'
                OR (
                    due_maintain_status->>'maintained'
                )::boolean IS DISTINCT FROM true
                OR (due_maintain_status->>'encoded_rows')::int <> 1
                OR (due_maintain_status->>'failed_rows')::int <> 0
            ) THEN
            RAISE EXCEPTION
                'maintain_due JSON result mismatch: %',
                due_result;
        END IF;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int
            <= (service_status_before_maintain->>'successes')::int THEN
            RAISE EXCEPTION
                'maintain_due did not use shared runtime service: before=% after=%',
                service_status_before_maintain,
                service_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a172_service.semantic_debt'::regclass,
            'docs_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int < 2 THEN
            RAISE EXCEPTION
                'maintain_due did not resolve semantic debt: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a172_service.mutable_overlay'::regclass,
            'docs_body_idx'::regclass
        )
        INTO overlay_status;
        IF (overlay_status->>'delta_rows')::int < 2 THEN
            RAISE EXCEPTION
                'maintain_due did not write overlay delta: %',
                overlay_status;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'maintain_due created backend-local ONNX cache: %',
                cache_after_maintain;
        END IF;

        PERFORM ii42_onnxruntime_cache_clear();
        SELECT ii42_runtime_service_status()
        INTO service_status_before_maintain;

        PERFORM ii42_model_semantic_debt_record(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass,
            'runtime-native-doc',
            'encode',
            NULL::tid,
            'runtime worker native semantic pages via shared service',
            NULL,
            '{{"source": "a172-runtime-native-pages"}}'::jsonb
        );

        SELECT ii42_model_semantic_native_posting_writer_plan(
            'docs_native_body_idx'::regclass,
            8
        )
        INTO native_writer_plan;

        SELECT ii42_model_semantic_debt_maintain(
            'docs_native_body_idx'::regclass,
            8
        )
        INTO maintain_status;

        IF maintain_status->>'operation' <> 'semantic_debt_maintain'
            OR (
                maintain_status->>'maintained'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'reason'
                <> 'native_empty_tail_apply_from_encoded_converged'
            OR (
                maintain_status->>'native_only_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'semantic_debt_input_source'
                <> 'native_semantic_debt_log_batch_state'
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_empty_tail_apply_from_encoded' THEN
            RAISE EXCEPTION
                'native semantic maintenance shared-runtime mismatch: %',
                maintain_status;
        END IF;

        native_writer_apply :=
            COALESCE(
                maintain_status->'native_posting_writer_apply_locked',
                '{{}}'::jsonb
            );
        IF (
            native_writer_apply
            ->>'lock_owned_encoded_data_plane_attempted'
        )::boolean IS DISTINCT FROM true
            OR (
                native_writer_apply
                ->>'lock_owned_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (
                native_writer_apply
                ->>'final_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR native_writer_apply->>'writer_contract_gap'
                <> 'final_c_index_am_posting_writer_not_attached'
            OR native_writer_apply->>'current_orchestration'
                <> 'caller_locked_posting_writer_over_c_primitives'
            OR native_writer_apply->>'target_orchestration'
                <> 'single_c_index_am_posting_writer' THEN
            RAISE EXCEPTION
                'native posting writer apply contract mismatch: %',
                native_writer_apply;
        END IF;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int
            <= (service_status_before_maintain->>'successes')::int THEN
            RAISE EXCEPTION
                'native semantic maintenance did not use shared runtime service: before=% after=%',
                service_status_before_maintain,
                service_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int <> 1
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'native semantic maintenance debt status mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_native_body_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'native_materialized_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_direct_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status
                ->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'foreground_uses_native_semantic_delta'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'native semantic delta status mismatch: %',
                semantic_delta_status;
        END IF;

        semantic_delta_generation_id :=
            ii42_model_mutable_semantic_delta_generation_id(
                'docs_native_body_idx'::regclass
            );
        SELECT count(*)
        INTO native_generation_rows
        FROM a172_service.generations
        WHERE generation_id = semantic_delta_generation_id;
        IF native_generation_rows <> 0 THEN
            RAISE EXCEPTION
                'native semantic maintenance wrote generation-table delta rows: %',
                native_generation_rows;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a172_service.mutable_overlay'::regclass,
            'docs_native_body_idx'::regclass
        )
        INTO overlay_status;
        IF (overlay_status->>'delta_rows')::int <> 0
            OR (overlay_status->>'tombstone_rows')::int <> 0 THEN
            RAISE EXCEPTION
                'native semantic maintenance wrote SQL overlay rows: %',
                overlay_status;
        END IF;

        SELECT COALESCE(
            jsonb_agg(
                jsonb_build_object(
                    'rank', q.rank,
                    'doc_key', q.doc_key,
                    'source_kind', q.source_kind,
                    'from_delta', q.from_delta
                )
                ORDER BY q.rank
            ),
            '[]'::jsonb
        )
        INTO native_query_rows
        FROM ii42_model_mutable_query_text(
            'docs_native_body_idx'::regclass,
            'runtime worker native semantic pages via shared service',
            8
        ) AS q;

        IF NOT EXISTS (
            SELECT 1
            FROM jsonb_array_elements(native_query_rows) AS row(value)
            WHERE row.value->>'doc_key' = 'runtime-native-doc'
                AND (row.value->>'from_delta')::boolean IS TRUE
        ) THEN
            RAISE EXCEPTION
                'native semantic maintenance query missed native delta doc: %',
                native_query_rows;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'native semantic maintenance created backend-local ONNX cache: %',
                cache_after_maintain;
        END IF;

        PERFORM ii42_onnxruntime_cache_clear();
        SELECT ii42_runtime_service_status()
        INTO service_status_before_maintain;

        PERFORM ii42_model_semantic_debt_record(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass,
            'runtime-native-doc-public-writer',
            'encode',
            NULL::tid,
            'runtime public native posting writer via shared service',
            NULL,
            '{{"source": "a172-runtime-native-public-writer"}}'::jsonb
        );

        SELECT ii42_model_semantic_native_posting_writer_apply(
            'docs_native_body_idx'::regclass,
            8
        )
        INTO native_writer_apply;
        IF native_writer_apply->>'operation'
                <> 'semantic_native_posting_writer_apply'
            OR (
                native_writer_apply->>'applied'
            )::boolean IS DISTINCT FROM true
            OR native_writer_apply->>'writer_entrypoint'
                <> 'c_spi_native_posting_writer_apply'
            OR (
                native_writer_apply->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR (
                native_writer_apply->>'maintenance_lock_released'
            )::boolean IS DISTINCT FROM true
            OR (
                native_writer_apply
                ->>'final_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR native_writer_apply->>'writer_contract_gap'
                <> 'final_c_index_am_posting_writer_not_attached'
            OR native_writer_apply->>'current_orchestration'
                <> 'c_spi_native_posting_writer_over_c_primitives'
            OR native_writer_apply->>'target_orchestration'
                <> 'single_c_index_am_posting_writer'
            OR (
                native_writer_apply
                #>>'{{lock_owned_apply,lock_owned_encoded_data_plane_used}}'
            )::boolean IS DISTINCT FROM true
            OR native_writer_apply->>'semantic_posting_materialization_route'
                <> 'native_semantic_append_merge_apply_from_encoded' THEN
            RAISE EXCEPTION
                'public native posting writer contract mismatch: %',
                native_writer_apply;
        END IF;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int
            <= (service_status_before_maintain->>'successes')::int THEN
            RAISE EXCEPTION
                'public native posting writer did not use shared runtime service: before=% after=%',
                service_status_before_maintain,
                service_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int < 2
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'public native posting writer debt status mismatch: %',
                debt_status;
        END IF;

        semantic_delta_generation_id :=
            ii42_model_mutable_semantic_delta_generation_id(
                'docs_native_body_idx'::regclass
            );
        SELECT count(*)
        INTO native_generation_rows
        FROM a172_service.generations
        WHERE generation_id = semantic_delta_generation_id;
        IF native_generation_rows <> 0 THEN
            RAISE EXCEPTION
                'public native posting writer wrote generation-table delta rows: %',
                native_generation_rows;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a172_service.mutable_overlay'::regclass,
            'docs_native_body_idx'::regclass
        )
        INTO overlay_status;
        IF (overlay_status->>'delta_rows')::int <> 0
            OR (overlay_status->>'tombstone_rows')::int <> 0 THEN
            RAISE EXCEPTION
                'public native posting writer wrote SQL overlay rows: %',
                overlay_status;
        END IF;

        SELECT COALESCE(
            jsonb_agg(
                jsonb_build_object(
                    'rank', q.rank,
                    'doc_key', q.doc_key,
                    'source_kind', q.source_kind,
                    'from_delta', q.from_delta
                )
                ORDER BY q.rank
            ),
            '[]'::jsonb
        )
        INTO native_query_rows
        FROM ii42_model_mutable_query_text(
            'docs_native_body_idx'::regclass,
            'runtime public native posting writer via shared service',
            8
        ) AS q;

        IF NOT EXISTS (
            SELECT 1
            FROM jsonb_array_elements(native_query_rows) AS row(value)
            WHERE row.value->>'doc_key' = 'runtime-native-doc-public-writer'
                AND (row.value->>'from_delta')::boolean IS TRUE
        ) THEN
            RAISE EXCEPTION
                'public native posting writer query missed native delta doc: %',
                native_query_rows;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'public native posting writer created backend-local ONNX cache: %',
                cache_after_maintain;
        END IF;

        PERFORM ii42_onnxruntime_cache_clear();
        SELECT ii42_runtime_service_status()
        INTO service_status_before_maintain;

        PERFORM ii42_model_semantic_debt_record(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass,
            'runtime-native-doc-stale-a',
            'encode',
            NULL::tid,
            'runtime stale encoded native writer first row',
            NULL,
            '{{"source": "a172-runtime-native-stale-a"}}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass
        );

        SELECT ii42_model_semantic_native_posting_writer_plan(
            'docs_native_body_idx'::regclass,
            8
        )
        INTO native_writer_plan;
        stale_batch_plan := COALESCE(
            native_writer_plan->'batch_plan',
            '{{}}'::jsonb
        );
        stale_encode_batch :=
            ii42_model_semantic_native_ingestion_encode_batch(
                'docs_native_body_idx'::regclass,
                stale_batch_plan,
                true
            );
        stale_encoded_records := COALESCE(
            stale_encode_batch->'encoded_records',
            '[]'::jsonb
        );

        IF jsonb_array_length(stale_encoded_records) <> 1
            OR (
                stale_encode_batch->>'encode_failed_rows'
            )::int <> 0 THEN
            RAISE EXCEPTION
                'stale encoded writer setup failed: %',
                stale_encode_batch;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass,
            'runtime-native-doc-stale-b',
            'encode',
            NULL::tid,
            'runtime stale encoded native writer second row',
            NULL,
            '{{"source": "a172-runtime-native-stale-b"}}'::jsonb
        );

        SELECT ii42_model_semantic_native_posting_writer_apply_from_encoded(
            'docs_native_body_idx'::regclass,
            stale_encoded_records,
            8,
            128
        )
        INTO native_writer_apply;

        IF (native_writer_apply->>'applied')::boolean IS DISTINCT FROM false
            OR native_writer_apply->>'reason'
                <> 'native_record_stream_inconsistent'
            OR (
                native_writer_apply
                ->>'native_record_stream_batch_consumed'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'public pre-encoded native writer accepted stale batch: %',
                native_writer_apply;
        END IF;

        IF ii42_index_maintenance_lock_held(
            'docs_native_body_idx'::regclass
        ) IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'stale pre-encoded writer left maintenance lock held';
        END IF;

        stale_lock_reacquired :=
            ii42_index_try_maintenance_lock('docs_native_body_idx'::regclass);
        IF stale_lock_reacquired IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'stale pre-encoded writer did not release maintenance lock';
        END IF;
        PERFORM ii42_index_maintenance_unlock(
            'docs_native_body_idx'::regclass
        );
        IF ii42_index_maintenance_lock_held(
            'docs_native_body_idx'::regclass
        ) IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'stale pre-encoded writer lock release probe leaked lock';
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 2
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'stale pre-encoded writer consumed or cleared debt: %',
                debt_status;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'stale pre-encoded writer created backend-local ONNX cache: %',
                cache_after_maintain;
        END IF;

        SELECT ii42_model_semantic_native_posting_writer_apply(
            'docs_native_body_idx'::regclass,
            8
        )
        INTO native_writer_apply;
        IF (
            native_writer_apply->>'applied'
        )::boolean IS DISTINCT FROM true
            OR native_writer_apply->>'semantic_posting_materialization_route'
                <> 'native_semantic_append_merge_apply_from_encoded'
            OR (
                native_writer_apply
                #>>'{{lock_owned_apply,lock_owned_encoded_data_plane_used}}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'stale pre-encoded writer cleanup apply mismatch: %',
                native_writer_apply;
        END IF;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int
            <= (service_status_before_maintain->>'successes')::int THEN
            RAISE EXCEPTION
                'stale pre-encoded cleanup did not use shared runtime service: before=% after=%',
                service_status_before_maintain,
                service_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int < 4
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'stale pre-encoded cleanup debt status mismatch: %',
                debt_status;
        END IF;

        SELECT COALESCE(
            jsonb_agg(
                jsonb_build_object(
                    'rank', q.rank,
                    'doc_key', q.doc_key,
                    'source_kind', q.source_kind,
                    'from_delta', q.from_delta
                )
                ORDER BY q.rank
            ),
            '[]'::jsonb
        )
        INTO native_query_rows
        FROM ii42_model_mutable_query_text(
            'docs_native_body_idx'::regclass,
            'runtime stale encoded native writer second row',
            8
        ) AS q;

        IF NOT EXISTS (
            SELECT 1
            FROM jsonb_array_elements(native_query_rows) AS row(value)
            WHERE row.value->>'doc_key' = 'runtime-native-doc-stale-b'
                AND (row.value->>'from_delta')::boolean IS TRUE
        ) THEN
            RAISE EXCEPTION
                'stale pre-encoded cleanup query missed native delta doc: %',
                native_query_rows;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'stale pre-encoded cleanup created backend-local ONNX cache: %',
                cache_after_maintain;
        END IF;

        PERFORM ii42_onnxruntime_cache_clear();
        SELECT ii42_runtime_service_status()
        INTO service_status_before_maintain;

        PERFORM ii42_model_semantic_debt_record(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass,
            'runtime-native-doc-try-maintain',
            'encode',
            NULL::tid,
            'runtime worker native semantic try-maintain via shared service',
            NULL,
            '{{"source": "a172-runtime-native-try-maintain"}}'::jsonb
        );

        SELECT ii42_index_try_maintain('docs_native_body_idx'::regclass)
        INTO try_maintain_result;

        IF try_maintain_result IS NULL
            OR try_maintain_result NOT LIKE '%maintained=true%'
            OR try_maintain_result NOT LIKE '%reason=semantic_delta%'
        THEN
            RAISE EXCEPTION
                'native semantic try-maintain did not report semantic progress: %',
                try_maintain_result;
        END IF;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int
            <= (service_status_before_maintain->>'successes')::int THEN
            RAISE EXCEPTION
                'native semantic try-maintain did not use shared runtime service: before=% after=%',
                service_status_before_maintain,
                service_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a172_service.semantic_debt'::regclass,
            'docs_native_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int < 2
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'native semantic try-maintain debt status mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_native_body_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'native_materialized_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_direct_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status
                ->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'foreground_uses_native_semantic_delta'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'native semantic try-maintain delta status mismatch: %',
                semantic_delta_status;
        END IF;

        semantic_delta_generation_id :=
            ii42_model_mutable_semantic_delta_generation_id(
                'docs_native_body_idx'::regclass
            );
        SELECT count(*)
        INTO native_generation_rows
        FROM a172_service.generations
        WHERE generation_id = semantic_delta_generation_id;
        IF native_generation_rows <> 0 THEN
            RAISE EXCEPTION
                'native semantic try-maintain wrote generation-table delta rows: %',
                native_generation_rows;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a172_service.mutable_overlay'::regclass,
            'docs_native_body_idx'::regclass
        )
        INTO overlay_status;
        IF (overlay_status->>'delta_rows')::int <> 0
            OR (overlay_status->>'tombstone_rows')::int <> 0 THEN
            RAISE EXCEPTION
                'native semantic try-maintain wrote SQL overlay rows: %',
                overlay_status;
        END IF;

        SELECT COALESCE(
            jsonb_agg(
                jsonb_build_object(
                    'rank', q.rank,
                    'doc_key', q.doc_key,
                    'source_kind', q.source_kind,
                    'from_delta', q.from_delta
                )
                ORDER BY q.rank
            ),
            '[]'::jsonb
        )
        INTO native_query_rows
        FROM ii42_model_mutable_query_text(
            'docs_native_body_idx'::regclass,
            'runtime worker native semantic try-maintain via shared service',
            8
        ) AS q;

        IF NOT EXISTS (
            SELECT 1
            FROM jsonb_array_elements(native_query_rows) AS row(value)
            WHERE row.value->>'doc_key' = 'runtime-native-doc-try-maintain'
                AND (row.value->>'from_delta')::boolean IS TRUE
        ) THEN
            RAISE EXCEPTION
                'native semantic try-maintain query missed native delta doc: %',
                native_query_rows;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'native semantic try-maintain created backend-local ONNX cache: %',
                cache_after_maintain;
        END IF;
    END;
    $$;

    CREATE TEMP TABLE a172_touch_probe (
        successes_before int8 NOT NULL,
        wakeups_before int8 NOT NULL
    ) ON COMMIT PRESERVE ROWS;

    DO $$
    DECLARE
        service_status jsonb;
        cache_state jsonb;
        touch_status text;
    BEGIN
        SELECT ii42_runtime_service_status()
        INTO service_status;
        SELECT ii42_generation_cache_state_json('docs_body_idx'::regclass)
        INTO cache_state;

        INSERT INTO a172_touch_probe (
            successes_before,
            wakeups_before
        ) VALUES (
            (service_status->>'successes')::int8,
            (
                cache_state
                #>>'{{maintenance,foreground_delta_offload_wakeups}}'
            )::int8
        );

        PERFORM ii42_model_semantic_debt_record(
            'a172_service.semantic_debt'::regclass,
            'docs_body_idx'::regclass,
            'runtime-touch-doc',
            'encode',
            NULL::tid,
            'runtime worker touch wakeup via shared service',
            NULL,
            '{{"source": "a172-runtime-service-touch-wakeup"}}'::jsonb
        );

        SELECT ii42_index_touch_maintenance()
        INTO touch_status;
        IF touch_status NOT LIKE '%touched=true%'
            OR touch_status NOT LIKE '%mode=background_wakeup_deferred%' THEN
            RAISE EXCEPTION
                'touch maintenance did not defer transactional wakeup: %',
                touch_status;
        END IF;

        PERFORM pg_sleep(1.2);
        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int8
            <> (
                SELECT successes_before
                FROM a172_touch_probe
                ORDER BY successes_before DESC
                LIMIT 1
            ) THEN
            RAISE EXCEPTION
                'transactional touch launched worker before commit: %',
                service_status;
        END IF;
    END;
    $$;

    DO $$
    DECLARE
        attempt int;
        debt_status jsonb;
        overlay_status jsonb;
        service_status jsonb;
        cache_state jsonb;
        cache_after_maintain jsonb;
        probe record;
    BEGIN
        SELECT *
        INTO probe
        FROM a172_touch_probe
        ORDER BY successes_before DESC
        LIMIT 1;

        FOR attempt IN 1..120 LOOP
            SELECT ii42_model_semantic_debt_status(
                'a172_service.semantic_debt'::regclass,
                'docs_body_idx'::regclass
            )
            INTO debt_status;
            EXIT WHEN (debt_status->>'pending_total_tuples')::int = 0
                AND (debt_status->>'encoded_tuples')::int >= 3;
            PERFORM pg_sleep(0.05);
        END LOOP;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int < 3 THEN
            RAISE EXCEPTION
                'touch worker did not resolve semantic debt: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a172_service.mutable_overlay'::regclass,
            'docs_body_idx'::regclass
        )
        INTO overlay_status;
        IF (overlay_status->>'delta_rows')::int < 3 THEN
            RAISE EXCEPTION
                'touch worker did not write overlay delta: %',
                overlay_status;
        END IF;

        SELECT ii42_runtime_service_status()
        INTO service_status;
        IF (service_status->>'successes')::int8 <= probe.successes_before THEN
            RAISE EXCEPTION
                'touch worker did not use shared runtime service: before=% after=%',
                probe.successes_before,
                service_status;
        END IF;

        SELECT ii42_generation_cache_state_json('docs_body_idx'::regclass)
        INTO cache_state;
        IF (
            cache_state
            #>>'{{maintenance,foreground_delta_offload_wakeups}}'
        )::int8 <= probe.wakeups_before THEN
            RAISE EXCEPTION
                'touch worker did not record maintenance wakeup: before=% after=%',
                probe.wakeups_before,
                cache_state;
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after_maintain;
        IF (
            cache_after_maintain->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'touch worker created backend-local ONNX cache: %',
                cache_after_maintain;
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

    with tempfile.TemporaryDirectory(prefix='ii42_a172_service_') as tmp:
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
            f.write("max_worker_processes = 16\n")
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
                run_touch_lock_contention_probe(socket_dir, port)
                run_dml_background_maintenance_probe(socket_dir, port)
                run_native_dml_background_maintenance_probe(socket_dir, port)
                run_native_posting_writer_lock_contention_probe(
                    socket_dir,
                    port,
                )
                run_native_preencoded_writer_lock_contention_probe(
                    socket_dir,
                    port,
                )
                run_concurrent_runtime_queries(socket_dir, port)
                run_app_role_product_query(psql_bin, socket_dir, port)
                run_shared_field_delta_probe(psql_bin, socket_dir, port)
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

    print('A172 runtime service temp PostgreSQL smoke passed')


if __name__ == '__main__':
    main()
