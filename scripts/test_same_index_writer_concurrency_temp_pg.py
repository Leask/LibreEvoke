#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from ii42_test_support import (
    create_short_socket_root,
    extension_control_root,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PG_BIN = Path('/opt/homebrew/opt/postgresql@18/bin')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Validate writer, generation-barrier, and append-lock concurrency.'
        ),
    )
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument('--statement-timeout-ms', type=int, default=2000)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--model-writers', type=int, default=8)
    parser.add_argument('--model-readers', type=int, default=8)
    parser.add_argument('--model-cycles', type=int, default=12)
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument('--extension-control-dir', type=Path)
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        return int(listener.getsockname()[1])


def run(command: list[str], *, check: bool = True) -> None:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()


def configure_cluster(
    data_dir: Path,
    socket_dir: Path,
    port: int,
    extension_libdir: Path | None,
    extension_control_dir: Path | None,
) -> None:
    with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        if extension_libdir is not None:
            libdir = str(extension_libdir).replace("'", "''")
            handle.write(
                "dynamic_library_path = '"
                f'{libdir}:$libdir'
                "'\n"
            )
        if extension_control_dir is not None:
            control_dir = str(extension_control_dir).replace("'", "''")
            handle.write(
                "extension_control_path = '"
                f'{control_dir}:$system'
                "'\n"
            )
        handle.write("ii42.shared_generation_cache_size = '64MB'\n")
        handle.write("ii42.maintenance_timer_interval_ms = '60000ms'\n")
        handle.write('log_lock_waits = on\n')
        handle.write("deadlock_timeout = '100ms'\n")
        handle.write("listen_addresses = ''\n")
        handle.write(f"unix_socket_directories = '{socket_dir}'\n")
        handle.write(f'port = {port}\n')
        handle.write('max_worker_processes = 16\n')


def connect(
    socket_dir: Path,
    port: int,
    *,
    autocommit: bool,
) -> psycopg.Connection[Any]:
    return psycopg.connect(
        dbname='postgres',
        user='postgres',
        host=str(socket_dir),
        port=port,
        autocommit=autocommit,
    )


def setup(connection: psycopg.Connection[Any]) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            CREATE EXTENSION ii42;
            CREATE TABLE docs (
                id text PRIMARY KEY,
                body text NOT NULL
            );
            INSERT INTO docs VALUES ('base', 'base stable sentinel');
            CREATE INDEX docs_body_idx
            ON docs USING ii42 (body)
            WITH (
                consistency = eventual,
                auto_rebuild_threshold = 1000000
            );
            """
        )


def setup_model_realtime(
    connection: psycopg.Connection[Any],
    model_path: Path,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            CREATE TABLE model_docs (
                id text PRIMARY KEY,
                body text NOT NULL
            );
            INSERT INTO model_docs VALUES
                ('model-base-a', 'semantic retrieval database index'),
                ('model-base-b', 'clinical evidence cardiovascular trial'),
                ('model-base-c', 'astronomy galaxy telescope observation'),
                ('model-base-d', 'rare zebra quantum flux capacitor');
            """
        )
        cursor.execute(
            sql.SQL(
                """
                CREATE INDEX model_docs_body_idx
                ON model_docs USING ii42 (body)
                WITH (
                    sae = true,
                    model_path = {},
                    consistency = realtime,
                    auto_rebuild_threshold = 64
                )
                """
            ).format(sql.Literal(str(model_path)))
        )


def maintain(
    socket_dir: Path,
    port: int,
) -> str:
    with connect(socket_dir, port, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT ii42_index_maintain('docs_body_idx'::regclass)"
            )
            row = cursor.fetchone()
    if row is None:
        raise AssertionError('maintenance returned no row')
    return str(row[0])


def model_search_ids(
    connection: psycopg.Connection[Any],
    query: str,
    *,
    oracle: bool = False,
) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT set_config("
            "'ii42.test_unified_overlay_oracle', %s, false)",
            ('on' if oracle else 'off',),
        )
        cursor.execute(
            """
            SELECT docs.id
            FROM ii42_search(
                'model_docs_body_idx'::regclass,
                %s,
                100
            ) AS hit
            JOIN model_docs AS docs ON docs.ctid = hit.ctid
            ORDER BY docs.id
            """,
            (query,),
        )
        return [str(row[0]) for row in cursor.fetchall()]


def fetch_json(
    connection: psycopg.Connection[Any],
    query: str,
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(query)
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'invalid JSON result: {row}')
    return dict(row[0])


def maintain_model_until_clean(
    connection: psycopg.Connection[Any],
    *,
    max_attempts: int = 4,
) -> dict[str, Any]:
    results: list[str] = []

    for _ in range(max_attempts + 1):
        status_value = fetch_json(
            connection,
            "SELECT ii42_index_status("
            "'model_docs_body_idx'::regclass)",
        )
        details = status_value.get('details', {})
        if (
            int(details.get('delta_records', -1)) == 0
            and int(details.get('pending_writes', -1)) == 0
            and int(details.get('pending_deletes', -1)) == 0
            and details.get('stale') is False
        ):
            return {
                'results': results,
                'status': status_value,
            }
        if len(results) == max_attempts:
            break
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT ii42_index_try_maintain("
                "'model_docs_body_idx'::regclass)"
            )
            row = cursor.fetchone()
        if row is None:
            raise AssertionError('model maintenance returned no row')
        results.append(str(row[0]))

    evidence = {
        'results': results,
        'status': status_value,
    }
    raise AssertionError(
        'model maintenance did not converge within '
        f'{max_attempts} attempts: '
        f'{json.dumps(evidence, sort_keys=True)}'
    )


def active_generation_pages(status_value: dict[str, Any]) -> int:
    generation = status_value.get('generation', {})
    return (
        1
        + int(generation.get('primary', {}).get('pages', 0))
        + int(generation.get('posting', {}).get('pages', 0))
        + int(generation.get('delta', {}).get('pages', 0))
    )


def exercise_generation_staging_reuse(
    connection: psycopg.Connection[Any],
    *,
    cycles: int = 4,
) -> dict[str, Any]:
    snapshots: list[dict[str, Any]] = []

    def capture(phase: str, cycle: int, result: str) -> None:
        status_value = fetch_json(
            connection,
            "SELECT ii42_index_status("
            "'model_docs_body_idx'::regclass)",
        )
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT pg_relation_size("
                "'model_docs_body_idx'::regclass)"
            )
            relation_bytes = int(cursor.fetchone()[0])
        snapshots.append({
            'cycle': cycle,
            'phase': phase,
            'maintain_result': result,
            'physical_pages': int(
                status_value.get('details', {}).get('pages', -1)
            ),
            'relation_bytes': relation_bytes,
            'active_generation_pages': active_generation_pages(status_value),
            'generation': int(
                status_value.get('generation', {}).get('generation', -1)
            ),
            'delta_records': int(
                status_value.get('details', {}).get('delta_records', -1)
            ),
        })

    for cycle in range(cycles):
        doc_id = f'staging-reuse-{cycle}'
        with connection.cursor() as cursor:
            cursor.execute(
                'INSERT INTO model_docs VALUES (%s, %s)',
                (
                    doc_id,
                    'staging replacement semantic generation '
                    f'cycle {cycle}',
                ),
            )
        insert_maintenance = maintain_model_until_clean(connection)
        insert_result = ' -> '.join(insert_maintenance['results'])
        capture('insert', cycle, insert_result)
        with connection.cursor() as cursor:
            cursor.execute(
                'DELETE FROM model_docs WHERE id = %s',
                (doc_id,),
            )
            cursor.execute('VACUUM model_docs')
        delete_maintenance = maintain_model_until_clean(connection)
        delete_result = ' -> '.join(delete_maintenance['results'])
        capture('delete', cycle, delete_result)

    physical_pages = [
        int(snapshot['physical_pages'])
        for snapshot in snapshots
    ]
    active_pages = [
        int(snapshot['active_generation_pages'])
        for snapshot in snapshots
    ]
    warmup_pages = physical_pages[:4]
    steady_pages = physical_pages[4:]
    footprint_limit = (2 * max(active_pages)) + 2
    plateau_limit = max(warmup_pages) + 2
    normal_rows = model_search_ids(
        connection,
        'semantic retrieval database',
    )
    oracle_rows = model_search_ids(
        connection,
        'semantic retrieval database',
        oracle=True,
    )
    passed = (
        len(snapshots) == cycles * 2
        and all(
            int(snapshot['delta_records']) == 0
            for snapshot in snapshots
        )
        and max(physical_pages) <= footprint_limit
        and max(steady_pages) <= plateau_limit
        and normal_rows == oracle_rows
    )
    return {
        'cycles': cycles,
        'snapshots': snapshots,
        'footprint_limit_pages': footprint_limit,
        'plateau_limit_pages': plateau_limit,
        'maximum_physical_pages': max(physical_pages),
        'maximum_steady_pages': max(steady_pages),
        'normal_query_ids': normal_rows,
        'oracle_query_ids': oracle_rows,
        'passed': passed,
    }


def exercise_online_tail_handoff(
    socket_dir: Path,
    port: int,
) -> dict[str, Any]:
    observer = connect(socket_dir, port, autocommit=True)
    maintenance_ready = threading.Event()
    maintenance_run = threading.Event()
    maintenance_pid: list[int] = []

    def maintenance_actor() -> str:
        with connect(socket_dir, port, autocommit=True) as connection:
            lock_held = False
            results: list[str] = []
            try:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SET ii42.test_online_maintenance_pause_ms = '1000'"
                    )
                    cursor.execute('SELECT pg_backend_pid()')
                    maintenance_pid.append(int(cursor.fetchone()[0]))
                    cursor.execute(
                        "SELECT ii42_index_try_maintenance_lock("
                        "'model_docs_body_idx'::regclass)"
                    )
                    lock_row = cursor.fetchone()
                    if lock_row is None or lock_row[0] is not True:
                        raise AssertionError(
                            'tail-handoff actor could not acquire its '
                            'maintenance lock'
                        )
                    lock_held = True
                    maintenance_ready.set()
                    if not maintenance_run.wait(timeout=15.0):
                        raise TimeoutError(
                            'tail-handoff actor was not released to run'
                        )
                    for _ in range(2):
                        cursor.execute(
                            "SELECT ii42_index_try_maintain("
                            "'model_docs_body_idx'::regclass)"
                        )
                        row = cursor.fetchone()
                        if row is None:
                            raise AssertionError(
                                'tail-handoff maintenance returned no row'
                            )
                        results.append(str(row[0]))
                        if 'reason=shared_unified_delta' not in results[-1]:
                            break
            finally:
                if lock_held:
                    with connection.cursor() as cursor:
                        cursor.execute(
                            "SELECT ii42_index_maintenance_unlock("
                            "'model_docs_body_idx'::regclass)"
                        )
        return ' -> '.join(results)

    def wait_for_test_pause(
        pid: int,
        maintenance_future: concurrent.futures.Future[str],
    ) -> None:
        deadline = time.monotonic() + 15.0
        while True:
            with observer.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM pg_stat_activity
                        WHERE pid = %s
                          AND wait_event_type = 'Extension'
                    )
                    """,
                    (pid,),
                )
                found = bool(cursor.fetchone()[0])
            if found:
                return
            if maintenance_future.done():
                raise AssertionError(
                    'tail-handoff maintenance finished before the test '
                    f'pause: {maintenance_future.result()}'
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f'backend {pid} did not reach the maintenance test pause'
                )
            time.sleep(0.002)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            maintenance_future = executor.submit(maintenance_actor)
            if not maintenance_ready.wait(timeout=10.0):
                raise TimeoutError('tail-handoff maintenance did not start')
            with observer.cursor() as cursor:
                cursor.execute(
                    'INSERT INTO model_docs VALUES (%s, %s)',
                    (
                        'tail-seed',
                        'seedhandoffunique maintenance snapshot delta',
                    ),
                )
            baseline = fetch_json(
                observer,
                "SELECT ii42_index_status("
                "'model_docs_body_idx'::regclass)",
            )
            if int(
                baseline.get(
                    'generation',
                    {},
                ).get('primary', {}).get('start_block', -1)
            ) != 1:
                raise AssertionError(
                    'tail-handoff audit requires a first-generation layout: '
                    f'{baseline}'
                )
            with observer.cursor() as cursor:
                cursor.execute(
                    'ALTER INDEX model_docs_body_idx '
                    'SET (auto_rebuild_threshold = 1)'
                )
            maintenance_run.set()
            wait_for_test_pause(
                maintenance_pid[0],
                maintenance_future,
            )
            with observer.cursor() as cursor:
                cursor.execute(
                    'INSERT INTO model_docs VALUES (%s, %s)',
                    (
                        'tail-handoff',
                        'tailhandoffunique concurrent semantic delta',
                    ),
                )
            maintenance_result = maintenance_future.result(timeout=30.0)

        tail_status = fetch_json(
            observer,
            "SELECT ii42_index_status("
            "'model_docs_body_idx'::regclass)",
        )
        details = tail_status.get('details', {})
        normal_rows = model_search_ids(
            observer,
            'tailhandoffunique concurrent semantic delta',
        )
        oracle_rows = model_search_ids(
            observer,
            'tailhandoffunique concurrent semantic delta',
            oracle=True,
        )
        passed = (
            'tail_carried=true' in maintenance_result
            and 'tail_records=1' in maintenance_result
            and 'segment_reused=false' in maintenance_result
            and int(details.get('delta_records', -1)) == 1
            and int(details.get('pending_writes', -1)) == 1
            and int(details.get('pending_deletes', -1)) == 0
            and 'tail-handoff' in normal_rows
            and normal_rows == oracle_rows
        )
        evidence = {
            'maintenance_pid': maintenance_pid[0],
            'maintenance_result': maintenance_result,
            'tail_status': tail_status,
            'normal_query_ids': normal_rows,
            'oracle_query_ids': oracle_rows,
            'passed': passed,
        }
        if not passed:
            raise AssertionError(
                'online fallback tail handoff failed: '
                f'{json.dumps(evidence, sort_keys=True)}'
            )
        return evidence
    finally:
        maintenance_run.set()
        observer.close()


def verify_online_tail_handoff_after_restart(
    socket_dir: Path,
    port: int,
) -> dict[str, Any]:
    with connect(socket_dir, port, autocommit=True) as connection:
        before = fetch_json(
            connection,
            "SELECT ii42_index_status("
            "'model_docs_body_idx'::regclass)",
        )
        normal_rows = model_search_ids(
            connection,
            'tailhandoffunique concurrent semantic delta',
        )
        oracle_rows = model_search_ids(
            connection,
            'tailhandoffunique concurrent semantic delta',
            oracle=True,
        )
        compact_maintenance = maintain_model_until_clean(connection)
        compacted = compact_maintenance['status']
        with connection.cursor() as cursor:
            cursor.execute(
                "DELETE FROM model_docs "
                "WHERE id IN ('tail-seed', 'tail-handoff')"
            )
            cursor.execute('VACUUM model_docs')
        cleanup_maintenance = maintain_model_until_clean(connection)
        cleaned = cleanup_maintenance['status']
        with connection.cursor() as cursor:
            cursor.execute(
                'ALTER INDEX model_docs_body_idx '
                'SET (auto_rebuild_threshold = 64)'
            )

    before_details = before.get('details', {})
    compacted_details = compacted.get('details', {})
    cleaned_details = cleaned.get('details', {})
    passed = (
        int(before_details.get('delta_records', -1)) == 1
        and int(before_details.get('pending_writes', -1)) == 1
        and 'tail-handoff' in normal_rows
        and normal_rows == oracle_rows
        and int(compacted_details.get('delta_records', -1)) == 0
        and int(compacted_details.get('pending_writes', -1)) == 0
        and int(cleaned_details.get('delta_records', -1)) == 0
        and int(cleaned_details.get('pending_writes', -1)) == 0
        and int(cleaned.get('generation', {}).get('docs', -1)) == 4
    )
    evidence = {
        'before_compaction': before,
        'normal_query_ids': normal_rows,
        'oracle_query_ids': oracle_rows,
        'compact_results': compact_maintenance['results'],
        'compacted': compacted,
        'cleanup_results': cleanup_maintenance['results'],
        'cleaned': cleaned,
        'passed': passed,
    }
    if not passed:
        raise AssertionError(
            'online fallback tail restart failed: '
            f'{json.dumps(evidence, sort_keys=True)}'
        )
    return evidence


def search_ids(
    connection: psycopg.Connection[Any],
    query: str,
) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT docs.id
            FROM ii42_search('docs_body_idx'::regclass, %s, 10) AS hit
            JOIN docs ON docs.ctid = hit.ctid
            ORDER BY docs.id
            """,
            (query,),
        )
        return [str(row[0]) for row in cursor.fetchall()]


def status(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute("SELECT ii42_index_status('docs_body_idx'::regclass)")
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'invalid ii42 status: {row}')
    return dict(row[0])


def cache_status(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT ii42_generation_cache_state_json("
            "'docs_body_idx'::regclass)"
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'invalid ii42 cache status: {row}')
    return dict(row[0])


def exercise_writer_protocol(
    socket_dir: Path,
    port: int,
    statement_timeout_ms: int,
) -> dict[str, Any]:
    writer_a = connect(socket_dir, port, autocommit=False)
    writer_b = connect(socket_dir, port, autocommit=False)
    observer = connect(socket_dir, port, autocommit=True)
    maintenance_result = ''
    maintenance_results: list[str] = []

    try:
        with writer_a.cursor() as cursor:
            cursor.execute(
                f"SET statement_timeout = '{statement_timeout_ms}ms'"
            )
            cursor.execute(
                "INSERT INTO docs VALUES "
                "('abort-a', 'writer abortaunique rollback sentinel')"
            )

        started_at = time.monotonic()
        with writer_b.cursor() as cursor:
            cursor.execute(
                f"SET statement_timeout = '{statement_timeout_ms}ms'"
            )
            cursor.execute(
                "INSERT INTO docs VALUES "
                "('commit-b', 'writer commitbunique committed sentinel')"
            )
            second_writer_ms = (time.monotonic() - started_at) * 1000.0
            cursor.execute('SAVEPOINT writer_b_savepoint')
            cursor.execute(
                "INSERT INTO docs VALUES "
                "('savepoint-b', 'writer savepointunique rollback sentinel')"
            )
            cursor.execute('ROLLBACK TO SAVEPOINT writer_b_savepoint')
            cursor.execute('RELEASE SAVEPOINT writer_b_savepoint')
        writer_b.commit()

        if second_writer_ms >= statement_timeout_ms * 0.75:
            raise AssertionError(
                'second same-index writer was transaction-serialized: '
                f'{second_writer_ms:.1f}ms'
            )

        with observer.cursor() as cursor:
            cursor.execute('SELECT id FROM docs ORDER BY id')
            visible_while_a_open = [str(row[0]) for row in cursor.fetchall()]
        if visible_while_a_open != ['base', 'commit-b']:
            raise AssertionError(
                'transaction visibility changed while writer A was open: '
                f'{visible_while_a_open}'
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            maintenance_future = executor.submit(maintain, socket_dir, port)
            time.sleep(0.25)
            maintenance_waited = not maintenance_future.done()
            writer_a.rollback()
            maintenance_result = maintenance_future.result(timeout=15)
            maintenance_results.append(maintenance_result)

        if not maintenance_waited and 'lock_busy' not in maintenance_result:
            raise AssertionError(
                'maintenance crossed an active writer barrier: '
                f'{maintenance_result}'
            )
        deadline = time.monotonic() + 10.0
        while True:
            current_status = status(observer)
            details = current_status.get('details', {})
            if (
                int(details.get('pending_writes', -1)) == 0
                and int(details.get('pending_deletes', -1)) == 0
                and int(details.get('delta_records', -1)) == 0
            ):
                break
            if time.monotonic() >= deadline:
                raise AssertionError(
                    'writer debt did not converge: '
                    f'results={maintenance_results}, status={current_status}'
                )
            maintenance_result = maintain(socket_dir, port)
            maintenance_results.append(maintenance_result)
            time.sleep(0.05)

        details = current_status.get('details', {})
        maintenance_status = cache_status(observer).get('maintenance', {})
        if (
            int(details.get('pending_writes', -1)) != 0
            or int(details.get('pending_deletes', -1)) != 0
            or int(details.get('delta_records', -1)) != 0
        ):
            raise AssertionError(
                f'writer debt remained after maintenance: {current_status}'
            )
        required_hint_keys = {
            'work_hint_sequence',
            'work_hint_overflows',
            'work_hints_consumed',
            'pending_maintenance_hint_entries',
            'pending_preload_hint_entries',
            'maintenance_reconcile_age_ms',
            'preload_reconcile_age_ms',
            'maintenance_reconcile_count',
            'maintenance_reconcile_last_rows',
            'maintenance_reconcile_last_duration_us',
            'maintenance_reconcile_max_duration_us',
            'preload_reconcile_count',
            'preload_reconcile_last_rows',
            'preload_reconcile_last_duration_us',
            'preload_reconcile_max_duration_us',
        }
        if not required_hint_keys.issubset(maintenance_status):
            raise AssertionError(
                f'maintenance hint telemetry is incomplete: {current_status}'
            )

        committed = search_ids(observer, 'commitbunique')
        rolled_back = search_ids(observer, 'abortaunique')
        savepoint = search_ids(observer, 'savepointunique')
        if 'commit-b' not in committed:
            raise AssertionError(f'committed writer is missing: {committed}')
        if 'abort-a' in rolled_back:
            raise AssertionError(
                f'aborted writer remained searchable: {rolled_back}'
            )
        if 'savepoint-b' in savepoint:
            raise AssertionError(
                f'rolled-back savepoint remained searchable: {savepoint}'
            )
        if int(current_status.get('generation', {}).get('docs', -1)) != 2:
            raise AssertionError(
                'aborted writer rows changed the rebuilt document count: '
                f'{current_status}'
            )

        return {
            'second_writer_ms': round(second_writer_ms, 3),
            'maintenance_waited_for_writer': maintenance_waited,
            'maintenance_results': maintenance_results,
            'visible_while_writer_a_open': visible_while_a_open,
            'committed_query_ids': committed,
            'rollback_query_ids': rolled_back,
            'savepoint_query_ids': savepoint,
            'final_docs': int(
                current_status.get('generation', {}).get('docs', -1)
            ),
            'maintenance': maintenance_status,
        }
    finally:
        writer_a.close()
        writer_b.close()
        observer.close()


def exercise_model_realtime_concurrency(
    socket_dir: Path,
    port: int,
    *,
    readers: int,
    writers: int,
    cycles: int,
) -> dict[str, Any]:
    if readers <= 0 or writers <= 0 or cycles <= 0:
        raise ValueError('model concurrency dimensions must be positive')

    stop_event = threading.Event()
    start_barrier = threading.Barrier(readers + writers + 2, timeout=30.0)

    def configure(
        connection: psycopg.Connection[Any],
        application_name: str,
    ) -> None:
        with connection.cursor() as cursor:
            cursor.execute("SET statement_timeout = '30s'")
            cursor.execute("SET lock_timeout = '10s'")
            cursor.execute(
                "SELECT set_config('application_name', %s, false)",
                (application_name,),
            )

    def reader_actor(reader_id: int) -> dict[str, Any]:
        queries = 0
        try:
            with connect(socket_dir, port, autocommit=True) as connection:
                configure(connection, f'ii42-reader-{reader_id}')
                start_barrier.wait()
                while not stop_event.is_set():
                    if not model_search_ids(
                        connection,
                        'semantic retrieval database',
                    ):
                        raise AssertionError('model reader returned no rows')
                    queries += 1
            return {
                'actor': f'reader-{reader_id}',
                'ok': True,
                'queries': queries,
            }
        except Exception as error:
            stop_event.set()
            start_barrier.abort()
            return {
                'actor': f'reader-{reader_id}',
                'ok': False,
                'queries': queries,
                'error': str(error),
            }

    def writer_actor(writer_id: int) -> dict[str, Any]:
        operations = 0

        def require_visibility(
            connection: psycopg.Connection[Any],
            *,
            doc_id: str,
            query: str,
            expected: bool,
            phase: str,
        ) -> None:
            normal_ids = model_search_ids(connection, query)
            if (doc_id in normal_ids) is expected:
                return
            oracle_ids = model_search_ids(
                connection,
                query,
                oracle=True,
            )
            status = fetch_json(
                connection,
                "SELECT ii42_index_status("
                "'model_docs_body_idx'::regclass)",
            )
            cache = fetch_json(
                connection,
                "SELECT ii42_generation_cache_state_json("
                "'model_docs_body_idx'::regclass)",
            )
            raise AssertionError(json.dumps({
                'phase': phase,
                'doc_id': doc_id,
                'expected': expected,
                'normal_visible': doc_id in normal_ids,
                'oracle_visible': doc_id in oracle_ids,
                'normal_ids': normal_ids,
                'oracle_ids': oracle_ids,
                'status': status,
                'cache': cache,
            }, sort_keys=True))

        try:
            with connect(socket_dir, port, autocommit=True) as connection:
                configure(connection, f'ii42-writer-{writer_id}')
                start_barrier.wait()
                for cycle in range(cycles):
                    doc_id = f'model-writer-{writer_id}-{cycle}'
                    insert_query = 'inserted semantic retrieval'
                    update_query = 'updated database retrieval'
                    with connection.cursor() as cursor:
                        cursor.execute(
                            'INSERT INTO model_docs VALUES (%s, %s)',
                            (
                                doc_id,
                                f'{insert_query} writer {writer_id} '
                                f'cycle {cycle}',
                            ),
                        )
                    operations += 1
                    require_visibility(
                        connection,
                        doc_id=doc_id,
                        query=insert_query,
                        expected=True,
                        phase='insert',
                    )

                    with connection.cursor() as cursor:
                        cursor.execute(
                            'UPDATE model_docs SET body = %s WHERE id = %s',
                            (
                                f'{update_query} writer {writer_id} '
                                f'cycle {cycle}',
                                doc_id,
                            ),
                        )
                    operations += 1
                    require_visibility(
                        connection,
                        doc_id=doc_id,
                        query=update_query,
                        expected=True,
                        phase='update',
                    )

                    with connection.cursor() as cursor:
                        cursor.execute(
                            'DELETE FROM model_docs WHERE id = %s',
                            (doc_id,),
                        )
                    operations += 1
                    require_visibility(
                        connection,
                        doc_id=doc_id,
                        query=update_query,
                        expected=False,
                        phase='delete',
                    )
            return {
                'actor': f'writer-{writer_id}',
                'ok': True,
                'operations': operations,
            }
        except Exception as error:
            stop_event.set()
            start_barrier.abort()
            return {
                'actor': f'writer-{writer_id}',
                'ok': False,
                'operations': operations,
                'error': str(error),
            }

    def maintenance_actor() -> dict[str, Any]:
        calls = 0
        results: dict[str, int] = {}
        try:
            with connect(socket_dir, port, autocommit=True) as connection:
                configure(connection, 'ii42-maintenance')
                start_barrier.wait()
                while not stop_event.is_set():
                    with connection.cursor() as cursor:
                        cursor.execute(
                            "SELECT ii42_index_try_maintain("
                            "'model_docs_body_idx'::regclass)"
                        )
                        row = cursor.fetchone()
                    result = str(row[0]) if row is not None else 'missing'
                    reason = result.split('reason=', 1)[-1].split(
                        ',',
                        1,
                    )[0].rstrip(')')
                    results[reason] = results.get(reason, 0) + 1
                    calls += 1
                    time.sleep(0.005)
            return {
                'actor': 'maintenance',
                'ok': True,
                'calls': calls,
                'reasons': results,
            }
        except Exception as error:
            stop_event.set()
            start_barrier.abort()
            return {
                'actor': 'maintenance',
                'ok': False,
                'calls': calls,
                'reasons': results,
                'error': str(error),
            }

    def vacuum_actor() -> dict[str, Any]:
        calls = 0
        try:
            with connect(socket_dir, port, autocommit=True) as connection:
                configure(connection, 'ii42-vacuum')
                start_barrier.wait()
                while not stop_event.is_set():
                    with connection.cursor() as cursor:
                        cursor.execute('VACUUM model_docs')
                    calls += 1
                    time.sleep(0.005)
            return {
                'actor': 'vacuum',
                'ok': True,
                'calls': calls,
            }
        except Exception as error:
            stop_event.set()
            start_barrier.abort()
            return {
                'actor': 'vacuum',
                'ok': False,
                'calls': calls,
                'error': str(error),
            }

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=readers + writers + 2
    ) as executor:
        reader_futures = [
            executor.submit(reader_actor, reader_id)
            for reader_id in range(readers)
        ]
        writer_futures = [
            executor.submit(writer_actor, writer_id)
            for writer_id in range(writers)
        ]
        maintenance_future = executor.submit(maintenance_actor)
        vacuum_future = executor.submit(vacuum_actor)
        writer_results = [future.result() for future in writer_futures]
        stop_event.set()
        reader_results = [future.result() for future in reader_futures]
        maintenance_result = maintenance_future.result()
        vacuum_result = vacuum_future.result()

    with connect(socket_dir, port, autocommit=True) as connection:
        configure(connection, 'ii42-finalizer')
        with connection.cursor() as cursor:
            cursor.execute('VACUUM model_docs')
            cursor.execute('SELECT count(*) FROM model_docs')
            final_rows = int(cursor.fetchone()[0])
        final_maintenance = maintain_model_until_clean(connection)
        staging_reuse = exercise_generation_staging_reuse(connection)
        final_status = fetch_json(
            connection,
            "SELECT ii42_index_status("
            "'model_docs_body_idx'::regclass)",
        )
        runtime_status = fetch_json(
            connection,
            'SELECT ii42_runtime_service_status()',
        )
        normal_rows = model_search_ids(
            connection,
            'semantic retrieval database',
        )
        oracle_rows = model_search_ids(
            connection,
            'semantic retrieval database',
            oracle=True,
        )

    actors = reader_results + writer_results + [
        maintenance_result,
        vacuum_result,
    ]
    expected_operations = writers * cycles * 3
    observed_operations = sum(
        int(result.get('operations', 0))
        for result in writer_results
    )
    generation = final_status.get('generation', {})
    details = final_status.get('details', {})
    passed = (
        all(bool(actor.get('ok')) for actor in actors)
        and observed_operations == expected_operations
        and sum(
            int(actor.get('queries', 0))
            for actor in reader_results
        ) > 0
        and int(maintenance_result.get('calls', 0)) > 0
        and int(vacuum_result.get('calls', 0)) > 0
        and final_rows == 4
        and staging_reuse['passed']
        and int(generation.get('docs', -1)) == 4
        and int(details.get('pending_writes', -1)) == 0
        and int(details.get('pending_deletes', -1)) == 0
        and int(details.get('delta_records', -1)) == 0
        and final_status.get('query_ready') is True
        and normal_rows == oracle_rows
        and runtime_status.get('worker_ready') is True
        and int(runtime_status.get('failures', -1)) == 0
        and int(runtime_status.get('busy_rejections', -1)) == 0
    )
    evidence = {
        'readers': readers,
        'writers': writers,
        'cycles_per_writer': cycles,
        'actors': actors,
        'expected_operations': expected_operations,
        'observed_operations': observed_operations,
        'final_rows': final_rows,
        'final_maintenance': final_maintenance['results'],
        'generation_staging_reuse': staging_reuse,
        'final_status': final_status,
        'normal_query_ids': normal_rows,
        'oracle_query_ids': oracle_rows,
        'runtime_status': runtime_status,
        'passed': passed,
    }
    if not passed:
        raise AssertionError(
            'model-backed realtime concurrency failed: '
            f'{json.dumps(evidence, sort_keys=True)}'
        )
    return evidence


def main() -> None:
    args = parse_args()
    if (args.extension_libdir is None) != (
        args.extension_control_dir is None
    ):
        raise ValueError(
            '--extension-libdir and --extension-control-dir must be '
            'provided together'
        )
    if args.extension_libdir is not None:
        args.extension_libdir = args.extension_libdir.expanduser().resolve()
        args.extension_control_dir = extension_control_root(
            args.extension_control_dir.expanduser().resolve()
        )
    pg_bin = args.pg_bin.expanduser().resolve()
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    for executable in (initdb, pg_ctl, pg_bin / 'postgres'):
        if not executable.is_file():
            raise FileNotFoundError(f'missing PostgreSQL executable: {executable}')

    socket_root = create_short_socket_root('ii42-writer-')
    try:
        with tempfile.TemporaryDirectory(prefix='ii42-writer-data-') as temp:
            root = Path(temp)
            data_dir = root / 'data'
            socket_dir = socket_root / 's'
            log_path = root / 'postgres.log'
            socket_dir.mkdir()
            port = reserve_port()
            started = False
            try:
                run(
                    [
                        str(initdb),
                        '-D',
                        str(data_dir),
                        '-A',
                        'trust',
                        '-U',
                        'postgres',
                    ]
                )
                configure_cluster(
                    data_dir,
                    socket_dir,
                    port,
                    args.extension_libdir,
                    args.extension_control_dir,
                )
                run(
                    [
                        str(pg_ctl),
                        '-D',
                        str(data_dir),
                        '-l',
                        str(log_path),
                        'start',
                        '-w',
                    ]
                )
                started = True
                with connect(socket_dir, port, autocommit=True) as connection:
                    setup(connection)
                evidence = exercise_writer_protocol(
                    socket_dir,
                    port,
                    args.statement_timeout_ms,
                )
                if args.model_path is not None:
                    model_path = args.model_path.expanduser().resolve()
                    if not model_path.is_dir():
                        raise FileNotFoundError(
                            f'missing model checkout: {model_path}'
                        )
                    with connect(
                        socket_dir,
                        port,
                        autocommit=True,
                    ) as connection:
                        setup_model_realtime(connection, model_path)
                    tail_handoff = exercise_online_tail_handoff(
                        socket_dir,
                        port,
                    )
                    run(
                        [
                            str(pg_ctl),
                            '-D',
                            str(data_dir),
                            '-l',
                            str(log_path),
                            'restart',
                            '-m',
                            'fast',
                            '-w',
                        ]
                    )
                    tail_handoff['restart_and_compaction'] = (
                        verify_online_tail_handoff_after_restart(
                            socket_dir,
                            port,
                        )
                    )
                    tail_handoff['passed'] = (
                        bool(tail_handoff['passed'])
                        and bool(
                            tail_handoff[
                                'restart_and_compaction'
                            ]['passed']
                        )
                    )
                    evidence['online_tail_handoff'] = tail_handoff
                    evidence['model_realtime_concurrency'] = (
                        exercise_model_realtime_concurrency(
                            socket_dir,
                            port,
                            readers=args.model_readers,
                            writers=args.model_writers,
                            cycles=args.model_cycles,
                        )
                    )
            except Exception:
                if log_path.is_file():
                    print(
                        log_path.read_text(encoding='utf-8'),
                        file=sys.stderr,
                    )
                raise
            finally:
                if started:
                    run(
                        [
                            str(pg_ctl),
                            '-D',
                            str(data_dir),
                            'stop',
                            '-m',
                            'fast',
                            '-w',
                        ],
                        check=False,
                    )
    finally:
        shutil.rmtree(socket_root, ignore_errors=True)

    output = json.dumps(evidence, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f'{output}\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
