#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import psycopg
from psycopg import sql

from ii42_test_support import extension_control_root


REPO_ROOT = Path(__file__).resolve().parents[1]
QUERY = 'obsidian hummingbird quantum relay exact sentinel'
DELTA_BUILD_LOCK_MAGIC = 0x49313432


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Exercise generation-keyed shared-cache waiters under '
            'stampede, timeout, cancellation, and publisher death.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--port', type=int, default=55458)
    parser.add_argument('--base-docs', type=int, default=64)
    parser.add_argument('--delta-docs', type=int, default=512)
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument(
        '--extension-control-dir',
        type=Path,
        help=(
            'PostgreSQL share directory containing extension/ii42.control, '
            'or the extension directory itself.'
        ),
    )
    return parser.parse_args()


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        result.check_returncode()
    return result


def configure_cluster(
    data_dir: Path,
    socket_dir: Path,
    port: int,
    extension_libdir: Path | None,
    extension_control_dir: Path | None,
) -> None:
    config = data_dir / 'postgresql.conf'
    with config.open('a', encoding='utf-8') as handle:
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
        handle.write("listen_addresses = ''\n")
        handle.write(f"unix_socket_directories = '{socket_dir}'\n")
        handle.write(f'port = {port}\n')
        handle.write('max_worker_processes = 24\n')
        handle.write("ii42.maintenance_timer_interval_ms = '60s'\n")
        handle.write("ii42.preload_timer_interval_ms = '60s'\n")
        handle.write("ii42.shared_generation_cache_size = '256MB'\n")


def connect(socket_dir: Path, port: int) -> psycopg.Connection[Any]:
    return psycopg.connect(
        dbname='postgres',
        user='postgres',
        host=str(socket_dir),
        port=port,
        autocommit=True,
    )


def document_body(prefix: str, ordinal: int) -> str:
    if ordinal % 8 == 0:
        return (
            f'{prefix} {ordinal} obsidian hummingbird quantum relay '
            'exact sentinel retrieval'
        )
    if ordinal % 8 == 1:
        return f'{prefix} {ordinal} postgresql index maintenance recovery'
    if ordinal % 8 == 2:
        return f'{prefix} {ordinal} cardiovascular clinical trial evidence'
    if ordinal % 8 == 3:
        return f'{prefix} {ordinal} astronomy telescope galaxy observation'
    return f'{prefix} {ordinal} ordinary background corpus document'


def insert_documents(
    connection: psycopg.Connection[Any],
    prefix: str,
    count: int,
) -> None:
    rows = [
        (f'{prefix}-{ordinal}', document_body(prefix, ordinal))
        for ordinal in range(count)
    ]
    with connection.transaction():
        with connection.cursor() as cursor:
            cursor.executemany(
                'INSERT INTO waiter_test.docs (id, body) VALUES (%s, %s)',
                rows,
            )


def setup(
    connection: psycopg.Connection[Any],
    model_path: Path,
    base_docs: int,
    delta_docs: int,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            CREATE EXTENSION ii42;
            CREATE SCHEMA waiter_test;
            CREATE TABLE waiter_test.docs (
                id text PRIMARY KEY,
                body text NOT NULL
            );
            '''
        )
    insert_documents(connection, 'base', base_docs)
    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL(
                '''
                CREATE INDEX docs_idx
                ON waiter_test.docs
                USING ii42 (body)
                WITH (
                    sae = true,
                    model_path = {},
                    consistency = eventual,
                    auto_rebuild_threshold = 2147483647,
                    auto_rebuild_delta_bytes = 1073741824
                )
                '''
            ).format(
                sql.Literal(str(model_path)),
            )
        )
    insert_documents(connection, 'delta', delta_docs)


def encode_query(
    connection: psycopg.Connection[Any],
) -> tuple[list[int], list[float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            SELECT ii42_encode_text_internal(
                'waiter_test.docs_idx'::regclass,
                %s
            )
            ''',
            (QUERY,),
        )
        encoded = cursor.fetchone()[0]
    return (
        [int(value) for value in encoded['atoms']],
        [float(value) for value in encoded['weights']],
    )


def query_once(
    connection: psycopg.Connection[Any],
    atoms: list[int],
    weights: list[float],
) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            SELECT source.id
            FROM ii42_index_semantic_query_internal(
                'waiter_test.docs_idx'::regclass,
                %s::int4[],
                %s::real[],
                20,
                ii42_index_generation_signature_internal(
                    'waiter_test.docs_idx'::regclass
                )
            ) AS result
            JOIN waiter_test.docs AS source
                ON source.ctid = result.ctid
            ORDER BY result.rank
            ''',
            (atoms, weights),
        )
        return [str(row[0]) for row in cursor.fetchall()]


def cache_state(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT ii42_generation_cache_state_json("
            "'waiter_test.docs_idx'::regclass)"
        )
        return cursor.fetchone()[0]


def clear_cache(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute('SELECT ii42_generation_cache_clear()')
    state = cache_state(connection)
    if state['shared_preload']['unified_delta_cache_current']:
        raise AssertionError(
            f'cache clear left a current unified delta cache: {state}'
        )
    if state['generation']['share_eligible']:
        raise AssertionError(
            'waiter test requires a non-share-eligible base generation: '
            f'{state}'
        )
    return state


def wait_until(
    description: str,
    fn: Callable[[], Any],
    timeout: float = 30.0,
) -> Any:
    deadline = time.monotonic() + timeout
    last_value: Any = None
    while time.monotonic() < deadline:
        last_value = fn()
        if last_value:
            return last_value
        time.sleep(0.001)
    raise TimeoutError(f'timed out waiting for {description}: {last_value!r}')


def wait_for_no_publishers(
    connection: psycopg.Connection[Any],
    timeout: float = 30.0,
) -> dict[str, Any]:
    return wait_until(
        'generation publisher shutdown',
        lambda: (
            state
            if (
                (state := cache_state(connection))['maintenance'][
                    'active_background_workers'
                ] == 0
                and state['maintenance'][
                    'pending_maintenance_worker_launches'
                ] == 0
            )
            else None
        ),
        timeout,
    )


def wait_for_current_cache(
    connection: psycopg.Connection[Any],
    timeout: float = 30.0,
) -> dict[str, Any]:
    return wait_until(
        'current unified delta cache',
        lambda: (
            state
            if (
                (state := cache_state(connection))['shared_preload'][
                    'unified_delta_cache_current'
                ]
                and not state['shared_preload'][
                    'unified_delta_cache_loading'
                ]
            )
            else None
        ),
        timeout,
    )


def run_query_connection(
    socket_dir: Path,
    port: int,
    atoms: list[int],
    weights: list[float],
    *,
    timeout_ms: int = 30_000,
    ready: threading.Event | None = None,
) -> list[str]:
    connection = connect(socket_dir, port)
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL('SET ii42.sae_delta_cache_wait_timeout = {}').format(
                    sql.Literal(f'{timeout_ms}ms'),
                )
            )
        if ready is not None:
            ready.set()
        return query_once(connection, atoms, weights)
    finally:
        connection.close()


def backend_activity(
    connection: psycopg.Connection[Any],
    backend_pid: int,
) -> dict[str, Any] | None:
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            SELECT jsonb_build_object(
                'state', state,
                'wait_event_type', wait_event_type,
                'wait_event', wait_event,
                'query', query
            )
            FROM pg_catalog.pg_stat_activity
            WHERE pid = %s
            ''',
            (backend_pid,),
        )
        row = cursor.fetchone()
    return None if row is None else row[0]


def hold_delta_build_lock(
    socket_dir: Path,
    port: int,
) -> psycopg.Connection[Any]:
    connection = connect(socket_dir, port)
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            SELECT pg_advisory_lock(
                (
                    'waiter_test.docs_idx'::regclass::oid::bigint << 32
                ) | %s::bigint
            )
            ''',
            (DELTA_BUILD_LOCK_MAGIC,),
        )
    return connection


def run_stampede_probe(
    control: psycopg.Connection[Any],
    socket_dir: Path,
    port: int,
    atoms: list[int],
    weights: list[float],
    concurrency: int,
) -> dict[str, Any]:
    wait_for_no_publishers(control)
    wait_for_current_cache(control)
    build_lock = hold_delta_build_lock(socket_dir, port)
    before = clear_cache(control)
    barrier = threading.Barrier(concurrency, timeout=30.0)

    def worker() -> list[str]:
        connection = connect(socket_dir, port)
        try:
            barrier.wait()
            return query_once(connection, atoms, weights)
        finally:
            connection.close()

    started = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=concurrency
        ) as executor:
            futures = [
                executor.submit(worker)
                for _ in range(concurrency)
            ]

            def stampede_wait_state() -> dict[str, Any] | None:
                for future in futures:
                    if future.done() and future.exception() is not None:
                        raise future.exception()
                state = cache_state(control)
                if (
                    state['maintenance']['generation_wait_sleeps']
                    > before['maintenance']['generation_wait_sleeps']
                ):
                    return state
                if all(future.done() for future in futures):
                    raise AssertionError(
                        'stampede queries completed without a generation '
                        f'wait: before={before}, after={state}'
                    )
                return None

            try:
                wait_until(
                    'stampede generation waiters',
                    stampede_wait_state,
                    10.0,
                )
            except BaseException:
                build_lock.close()
                build_lock = None
                raise
            build_lock.close()
            build_lock = None
            rows = [future.result(timeout=30.0) for future in futures]
    finally:
        if build_lock is not None:
            build_lock.close()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    after = cache_state(control)
    before_waits = before['maintenance']
    after_waits = after['maintenance']
    if len({tuple(result) for result in rows}) != 1:
        raise AssertionError('stampede queries returned different results')
    if (
        after_waits['generation_wait_prepares']
        <= before_waits['generation_wait_prepares']
    ):
        raise AssertionError(f'stampede did not prepare a waiter: {after}')
    if (
        after_waits['generation_wait_sleeps']
        <= before_waits['generation_wait_sleeps']
    ):
        raise AssertionError(f'stampede did not sleep on a waiter: {after}')
    if after['shared_preload']['unified_delta_cache_entries'] != 1:
        raise AssertionError(f'stampede did not publish one cache: {after}')
    if after_waits['foreground_delta_local_builds'] != 0:
        raise AssertionError(f'foreground built a private delta cache: {after}')
    return {
        'concurrency': concurrency,
        'elapsed_ms': round(elapsed_ms, 3),
        'wait_prepares': (
            after_waits['generation_wait_prepares']
            - before_waits['generation_wait_prepares']
        ),
        'wait_sleeps': (
            after_waits['generation_wait_sleeps']
            - before_waits['generation_wait_sleeps']
        ),
        'wait_timeouts': (
            after_waits['generation_wait_timeouts']
            - before_waits['generation_wait_timeouts']
        ),
    }


def run_timeout_probe(
    control: psycopg.Connection[Any],
    socket_dir: Path,
    port: int,
    atoms: list[int],
    weights: list[float],
) -> dict[str, Any]:
    wait_for_no_publishers(control)
    wait_for_current_cache(control)
    build_lock = hold_delta_build_lock(socket_dir, port)
    before = clear_cache(control)['maintenance']
    message = ''
    try:
        run_query_connection(
            socket_dir,
            port,
            atoms,
            weights,
            timeout_ms=1,
        )
    except psycopg.Error as exc:
        message = str(exc)
    finally:
        build_lock.close()
    if 'timed out waiting for the shared ii42 SAE delta cache' not in message:
        raise AssertionError(f'wait timeout did not fail closed: {message!r}')
    after = cache_state(control)['maintenance']
    if (
        after['generation_wait_prepares']
        <= before['generation_wait_prepares']
    ):
        raise AssertionError('timeout path did not prepare a waiter')
    if (
        after['generation_wait_interrupts']
        <= before['generation_wait_interrupts']
    ):
        raise AssertionError('timeout cleanup was not recorded')
    wait_for_current_cache(control)
    rows = query_once(control, atoms, weights)
    if not rows:
        raise AssertionError('query did not recover after wait timeout')
    return {
        'error': message.splitlines()[0],
        'wait_timeouts': (
            after['generation_wait_timeouts']
            - before['generation_wait_timeouts']
        ),
        'wait_interrupts': (
            after['generation_wait_interrupts']
            - before['generation_wait_interrupts']
        ),
    }


def run_cancellation_probe(
    control: psycopg.Connection[Any],
    socket_dir: Path,
    port: int,
    atoms: list[int],
    weights: list[float],
) -> dict[str, Any]:
    wait_for_no_publishers(control)
    wait_for_current_cache(control)
    build_lock = hold_delta_build_lock(socket_dir, port)
    before = clear_cache(control)['maintenance']
    query_connection = connect(socket_dir, port)
    with query_connection.cursor() as cursor:
        cursor.execute(
            "SET ii42.sae_delta_cache_wait_timeout = '5s'"
        )
    query_backend_pid = query_connection.info.backend_pid
    wait_activity: dict[str, Any] | None = None
    message = ''

    def query() -> list[str]:
        return query_once(query_connection, atoms, weights)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = executor.submit(query)
        wait_activity = wait_until(
            f'generation waiter backend {query_backend_pid}',
            lambda: (
                activity
                if (
                    (activity := backend_activity(
                        control,
                        query_backend_pid,
                    ))
                    is not None
                    and activity['wait_event_type'] == 'Extension'
                )
                else None
            ),
            10.0,
        )
        with control.cursor() as cursor:
            cursor.execute(
                'SELECT pg_cancel_backend(%s)',
                (query_backend_pid,),
            )
            if not cursor.fetchone()[0]:
                raise AssertionError(
                    f'could not cancel waiter backend {query_backend_pid}'
        )
        try:
            future.result(timeout=10.0)
        except (psycopg.Error, concurrent.futures.CancelledError) as exc:
            message = str(exc)
    finally:
        build_lock.close()
        executor.shutdown(wait=True, cancel_futures=True)
        query_connection.close()
    if 'canceling statement due to user request' not in message:
        raise AssertionError(f'waiter cancellation did not propagate: {message}')
    after = cache_state(control)['maintenance']
    if (
        after['generation_wait_interrupts']
        <= before['generation_wait_interrupts']
    ):
        raise AssertionError(
            'caller cancellation cleanup was not recorded: '
            f'backend={query_backend_pid}, activity={wait_activity}, '
            f'before={before}, after={after}'
        )
    wait_for_current_cache(control)
    rows = query_once(control, atoms, weights)
    if not rows:
        raise AssertionError('query did not recover after caller cancellation')
    return {
        'backend_pid': query_backend_pid,
        'error': message.splitlines()[0],
        'wait_event_type': wait_activity['wait_event_type'],
        'wait_event': wait_activity['wait_event'],
        'wait_interrupts': (
            after['generation_wait_interrupts']
            - before['generation_wait_interrupts']
        ),
    }


def publisher_pid(connection: psycopg.Connection[Any]) -> int | None:
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            SELECT pid
            FROM pg_stat_activity
            WHERE backend_type = 'ii42 preload'
              AND datname = current_database()
            ORDER BY backend_start DESC
            LIMIT 1
            '''
        )
        row = cursor.fetchone()
    return None if row is None else int(row[0])


def run_publisher_death_probe(
    control: psycopg.Connection[Any],
    socket_dir: Path,
    port: int,
    atoms: list[int],
    weights: list[float],
) -> dict[str, Any]:
    wait_for_no_publishers(control)
    wait_for_current_cache(control)
    build_lock = hold_delta_build_lock(socket_dir, port)
    before = clear_cache(control)['maintenance']
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = executor.submit(
            run_query_connection,
            socket_dir,
            port,
            atoms,
            weights,
        )
        pid = wait_until(
            'targeted generation publisher',
            lambda: publisher_pid(control),
            10.0,
        )
        with control.cursor() as cursor:
            cursor.execute('SELECT pg_terminate_backend(%s)', (pid,))
            if not cursor.fetchone()[0]:
                raise AssertionError(
                    f'could not terminate publisher {pid}'
                )
        build_lock.close()
        build_lock = None
        rows = future.result(timeout=30.0)
    finally:
        if build_lock is not None:
            build_lock.close()
        executor.shutdown(wait=True, cancel_futures=True)
    if not rows:
        raise AssertionError('waiter did not recover after publisher death')
    after = cache_state(control)['maintenance']
    if (
        after['generation_wait_broadcasts']
        < before['generation_wait_broadcasts'] + 64
    ):
        raise AssertionError('publisher exit did not broadcast waiter stripes')
    if (
        after['generation_wait_prepares']
        <= before['generation_wait_prepares']
    ):
        raise AssertionError('publisher-death query did not use a waiter')
    return {
        'terminated_pid': pid,
        'broadcasts': (
            after['generation_wait_broadcasts']
            - before['generation_wait_broadcasts']
        ),
        'wait_prepares': (
            after['generation_wait_prepares']
            - before['generation_wait_prepares']
        ),
    }


def execute(args: argparse.Namespace) -> dict[str, Any]:
    args.model_path = args.model_path.expanduser().resolve()
    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)
    if args.concurrency < 2:
        raise ValueError('concurrency must be at least 2')
    if (args.extension_libdir is None) != (
        args.extension_control_dir is None
    ):
        raise ValueError(
            '--extension-libdir and --extension-control-dir must be '
            'provided together'
        )
    if args.extension_libdir is not None:
        args.extension_libdir = args.extension_libdir.resolve()
    if args.extension_control_dir is not None:
        args.extension_control_dir = extension_control_root(
            args.extension_control_dir
        )

    with tempfile.TemporaryDirectory(
        prefix='ii42_generation_waiter_',
        dir='/tmp',
    ) as temp_dir:
        root = Path(temp_dir)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        run([
            str(args.pg_bin / 'initdb'),
            '-D',
            str(data_dir),
            '-A',
            'trust',
            '-U',
            'postgres',
            '--no-locale',
        ])
        configure_cluster(
            data_dir,
            socket_dir,
            args.port,
            args.extension_libdir,
            args.extension_control_dir,
        )
        run([
            str(args.pg_bin / 'pg_ctl'),
            '-D',
            str(data_dir),
            '-l',
            str(log_path),
            'start',
            '-w',
        ])
        control: psycopg.Connection[Any] | None = None
        try:
            control = connect(socket_dir, args.port)
            setup(
                control,
                args.model_path,
                args.base_docs,
                args.delta_docs,
            )
            atoms, weights = encode_query(control)
            wait_for_no_publishers(control)
            if not query_once(control, atoms, weights):
                raise AssertionError('initial cache warmup returned no rows')
            wait_for_current_cache(control)
            wait_for_no_publishers(control)
            result = {
                'stampede': run_stampede_probe(
                    control,
                    socket_dir,
                    args.port,
                    atoms,
                    weights,
                    args.concurrency,
                ),
                'timeout': run_timeout_probe(
                    control,
                    socket_dir,
                    args.port,
                    atoms,
                    weights,
                ),
                'cancellation': run_cancellation_probe(
                    control,
                    socket_dir,
                    args.port,
                    atoms,
                    weights,
                ),
                'publisher_death': run_publisher_death_probe(
                    control,
                    socket_dir,
                    args.port,
                    atoms,
                    weights,
                ),
                'final_state': cache_state(control),
            }
        except BaseException:
            if log_path.is_file():
                print(log_path.read_text(encoding='utf-8')[-12_000:])
            raise
        finally:
            if control is not None:
                control.close()
            run([
                str(args.pg_bin / 'pg_ctl'),
                '-D',
                str(data_dir),
                'stop',
                '-m',
                'immediate',
                '-w',
            ], check=False)
    return result


def main() -> int:
    args = parse_args()
    report = execute(args)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + '\n', encoding='utf-8')
    print(rendered)
    print('Generation waiter temp PostgreSQL smoke passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
