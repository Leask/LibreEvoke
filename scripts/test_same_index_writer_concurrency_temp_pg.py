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

from ii42_test_support import create_short_socket_root


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PG_BIN = Path('/opt/homebrew/opt/postgresql@18/bin')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Validate the same-index writer barrier and short mutation mutex.'
        ),
    )
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument('--statement-timeout-ms', type=int, default=2000)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--model-writers', type=int, default=8)
    parser.add_argument('--model-readers', type=int, default=8)
    parser.add_argument('--model-cycles', type=int, default=12)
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
) -> None:
    with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        handle.write("ii42.shared_generation_cache_size = '64MB'\n")
        handle.write("ii42.maintenance_timer_interval_ms = '60000ms'\n")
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


def setup_model_eventual(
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
                    consistency = eventual,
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


def exercise_model_eventual_concurrency(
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
    start_barrier = threading.Barrier(readers + writers + 1, timeout=30.0)

    def configure(connection: psycopg.Connection[Any]) -> None:
        with connection.cursor() as cursor:
            cursor.execute("SET statement_timeout = '30s'")
            cursor.execute("SET lock_timeout = '10s'")

    def reader_actor(reader_id: int) -> dict[str, Any]:
        queries = 0
        try:
            with connect(socket_dir, port, autocommit=True) as connection:
                configure(connection)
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
                configure(connection)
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
                configure(connection)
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

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=readers + writers + 1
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
        writer_results = [future.result() for future in writer_futures]
        stop_event.set()
        reader_results = [future.result() for future in reader_futures]
        maintenance_result = maintenance_future.result()

    with connect(socket_dir, port, autocommit=True) as connection:
        configure(connection)
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT ii42_index_maintain("
                "'model_docs_body_idx'::regclass)"
            )
            final_maintenance = str(cursor.fetchone()[0])
            cursor.execute('VACUUM model_docs')
            cursor.execute('SELECT count(*) FROM model_docs')
            final_rows = int(cursor.fetchone()[0])
        final_status = fetch_json(
            connection,
            "SELECT ii42_index_status("
            "'model_docs_body_idx'::regclass)",
        )
        runtime_status = fetch_json(
            connection,
            'SELECT ii42_runtime_service_status()',
        )

    actors = reader_results + writer_results + [maintenance_result]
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
        and final_rows == 4
        and int(generation.get('docs', -1)) == 4
        and int(details.get('pending_writes', -1)) == 0
        and int(details.get('pending_deletes', -1)) == 0
        and int(details.get('delta_records', -1)) == 0
        and final_status.get('query_ready') is True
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
        'final_maintenance': final_maintenance,
        'final_status': final_status,
        'runtime_status': runtime_status,
        'passed': passed,
    }
    if not passed:
        raise AssertionError(
            'model-backed eventual concurrency failed: '
            f'{json.dumps(evidence, sort_keys=True)}'
        )
    return evidence


def main() -> None:
    args = parse_args()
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
                configure_cluster(data_dir, socket_dir, port)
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
                        setup_model_eventual(connection, model_path)
                    evidence['model_eventual_concurrency'] = (
                        exercise_model_eventual_concurrency(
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
