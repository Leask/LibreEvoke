#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psycopg

from test_unified_index_lifecycle_smoke import (
    configure_cluster,
    connect,
    extension_control_root,
    restart_cluster,
    run,
    sql_literal,
    start_cluster,
    stop_cluster,
)


INDEX_COUNT = 4
HOT_INDEX = 0
SINGLE_WORKER_LIMIT = 1
PARALLEL_WORKER_LIMIT = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prove fair eventual semantic maintenance under sustained ingress.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument('--extension-control-dir', type=Path)
    parser.add_argument('--port', type=int, default=55591)
    parser.add_argument('--single-duration-seconds', type=float, default=18.0)
    parser.add_argument(
        '--parallel-duration-seconds',
        type=float,
        default=28.0,
    )
    parser.add_argument(
        '--drain-timeout-seconds',
        type=float,
        default=150.0,
    )
    parser.add_argument('--restart-timeout-seconds', type=float, default=45.0)
    parser.add_argument('--writer-batch-size', type=int, default=8)
    parser.add_argument('--writer-interval-seconds', type=float, default=0.25)
    parser.add_argument('--keep', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def index_name(schema: str, ordinal: int) -> str:
    return f'{schema}.docs_{ordinal}_idx'


def table_name(schema: str, ordinal: int) -> str:
    return f'{schema}.docs_{ordinal}'


def fetch_status(
    connection: psycopg.Connection[Any],
    name: str,
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_status(%s::regclass)',
            (name,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise RuntimeError(f'ii42_index_status failed for {name}')
    return dict(row[0])


def fetch_cache_state(
    connection: psycopg.Connection[Any],
    name: str,
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_runtime_state_json(%s::regclass)',
            (name,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise RuntimeError(
            f'ii42_index_runtime_state_json failed for {name}'
        )
    return dict(row[0])


def maintenance_metrics(cache: dict[str, Any]) -> dict[str, Any]:
    maintenance = cache.get('maintenance')
    if not isinstance(maintenance, dict):
        raise RuntimeError('cache state is missing maintenance metrics')
    return maintenance


def completion_state(status: dict[str, Any]) -> dict[str, Any]:
    generation = status.get('generation')
    if not isinstance(generation, dict):
        raise RuntimeError('ii42 status omitted generation')
    delta = generation.get('delta')
    if not isinstance(delta, dict):
        raise RuntimeError('ii42 generation status omitted delta')
    completion = delta.get('semantic_completion')
    if not isinstance(completion, dict):
        raise RuntimeError('ii42 status omitted semantic completion')
    return dict(completion)


def completion_total(status: dict[str, Any]) -> int:
    telemetry = completion_state(status).get('telemetry')
    if not isinstance(telemetry, dict):
        raise RuntimeError('ii42 status omitted completion telemetry')
    return int(telemetry.get('completed') or 0)


def generation_number(status: dict[str, Any]) -> int:
    generation = status.get('generation')
    if not isinstance(generation, dict):
        raise RuntimeError('ii42 status omitted generation')
    return int(generation.get('generation') or 0)


def segment_count(status: dict[str, Any]) -> int:
    generation = status.get('generation')
    if not isinstance(generation, dict):
        raise RuntimeError('ii42 status omitted generation')
    primary = generation.get('primary')
    if not isinstance(primary, dict):
        raise RuntimeError('ii42 status omitted primary generation')
    return int(primary.get('segment_count') or 0)


def delta_records(status: dict[str, Any]) -> int:
    details = status.get('details')
    if not isinstance(details, dict):
        raise RuntimeError('ii42 status omitted index details')
    return int(details.get('delta_records') or 0)


def acquire_guard(
    socket_dir: Path,
    port: int,
    name: str,
) -> psycopg.Connection[Any]:
    connection = connect(socket_dir, port)
    deadline = time.monotonic() + 10.0
    while True:
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_try_maintenance_lock(%s::regclass)',
                (name,),
            )
            acquired = bool(cursor.fetchone()[0])
        if acquired:
            return connection
        if time.monotonic() >= deadline:
            connection.close()
            raise TimeoutError(f'could not acquire maintenance guard: {name}')
        time.sleep(0.01)


def release_guard(
    connection: psycopg.Connection[Any],
    name: str,
) -> None:
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_maintenance_unlock(%s::regclass)',
                (name,),
            )
    finally:
        connection.close()


def configure_worker_limit(
    connection: psycopg.Connection[Any],
    worker_limit: int,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            'ALTER SYSTEM SET ii42.maintenance_worker_limit = '
            f"'{int(worker_limit)}'",
        )
        cursor.execute('SELECT pg_reload_conf()')
    deadline = time.monotonic() + 10.0
    while True:
        with connection.cursor() as cursor:
            cursor.execute('SHOW ii42.maintenance_worker_limit')
            observed = int(cursor.fetchone()[0])
        if observed == worker_limit:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                'maintenance worker limit did not reload: '
                f'expected={worker_limit}, observed={observed}'
            )
        time.sleep(0.05)


def setup_scenario(
    connection: psycopg.Connection[Any],
    schema: str,
    model_path: Path,
) -> list[str]:
    names: list[str] = []
    with connection.cursor() as cursor:
        cursor.execute(f'DROP SCHEMA IF EXISTS {schema} CASCADE')
        cursor.execute(f'CREATE SCHEMA {schema}')
        for ordinal in range(INDEX_COUNT):
            table = table_name(schema, ordinal)
            name = index_name(schema, ordinal)
            names.append(name)
            cursor.execute(
                f"""
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    body text NOT NULL
                );
                INSERT INTO {table} VALUES (
                    -1,
                    'semantic fairness baseline {ordinal}'
                );
                CREATE INDEX docs_{ordinal}_idx
                ON {table}
                USING ii42 (body)
                WITH (
                    sae = true,
                    model_path = {sql_literal(str(model_path))},
                    consistency = eventual,
                    auto_preload = 0
                );
                """
            )
    return names


def insert_seed(
    connection: psycopg.Connection[Any],
    schema: str,
    ordinal: int,
    row_count: int,
) -> None:
    table = table_name(schema, ordinal)
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            INSERT INTO {table} (id, body)
            SELECT
                value,
                'semantic fairness index {ordinal} marker ' || value::text
            FROM generate_series(1, %s::bigint) AS value
            """,
            (row_count,),
        )


def query_rows(
    connection: psycopg.Connection[Any],
    schema: str,
    ordinal: int,
    *,
    oracle: bool,
) -> list[tuple[int, float]]:
    table = table_name(schema, ordinal)
    name = index_name(schema, ordinal)
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT set_config("
            "'ii42.test_unified_overlay_oracle', %s, false)",
            ('on' if oracle else 'off',),
        )
        cursor.execute(
            f"""
            SELECT source.id, hit.score::float8
            FROM ii42_search(
                %s::regclass,
                %s,
                20
            ) AS hit
            JOIN {table} AS source
              ON source.ctid = hit.ctid
            ORDER BY hit.score DESC, source.id
            """,
            (name, f'semantic fairness index {ordinal} marker'),
        )
        return [
            (int(row[0]), round(float(row[1]), 5))
            for row in cursor.fetchall()
        ]


def assert_oracle_parity(
    connection: psycopg.Connection[Any],
    schema: str,
) -> dict[str, bool]:
    parity: dict[str, bool] = {}
    for ordinal in range(INDEX_COUNT):
        normal = query_rows(
            connection,
            schema,
            ordinal,
            oracle=False,
        )
        oracle = query_rows(
            connection,
            schema,
            ordinal,
            oracle=True,
        )
        parity[index_name(schema, ordinal)] = normal == oracle
    return parity


def writer_loop(
    socket_dir: Path,
    port: int,
    schema: str,
    args: argparse.Namespace,
    stop_event: threading.Event,
    result: dict[str, Any],
) -> None:
    connection: psycopg.Connection[Any] | None = None
    next_id = 1_000_000
    inserted = 0
    errors: list[str] = []
    try:
        connection = connect(socket_dir, port)
        table = table_name(schema, HOT_INDEX)
        while not stop_event.is_set():
            last_id = next_id + args.writer_batch_size - 1
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    INSERT INTO {table} (id, body)
                    SELECT
                        value,
                        'semantic fairness hot stream ' || value::text
                    FROM generate_series(
                        %s::bigint,
                        %s::bigint
                    ) AS value
                    """,
                    (next_id, last_id),
                )
            inserted += args.writer_batch_size
            next_id = last_id + 1
            stop_event.wait(args.writer_interval_seconds)
    except Exception as error:
        errors.append(f'{type(error).__name__}: {error}')
        stop_event.set()
    finally:
        if connection is not None:
            connection.close()
        result['inserted'] = inserted
        result['errors'] = errors


def wait_for_drain(
    connection: psycopg.Connection[Any],
    names: list[str],
    timeout_seconds: float,
) -> tuple[dict[str, dict[str, Any]], float]:
    started = time.monotonic()
    final: dict[str, dict[str, Any]] = {}
    while True:
        final = {
            name: fetch_status(connection, name)
            for name in names
        }
        converged = all(
            bool(completion_state(status).get('converged'))
            and delta_records(status) == 0
            for status in final.values()
        )
        if converged:
            return final, time.monotonic() - started
        if time.monotonic() - started >= timeout_seconds:
            cache = fetch_cache_state(connection, names[0])
            raise TimeoutError(
                'eventual maintenance did not drain: '
                + json.dumps(
                    {
                        'cache': cache,
                        'indexes': final,
                    },
                    sort_keys=True,
                )
            )
        time.sleep(0.1)


def run_scenario(
    connection: psycopg.Connection[Any],
    socket_dir: Path,
    port: int,
    model_path: Path,
    worker_limit: int,
    duration_seconds: float,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[str]]:
    schema = f'eventual_fairness_w{worker_limit}'
    configure_worker_limit(connection, worker_limit)
    names = setup_scenario(connection, schema, model_path)
    guards = [
        acquire_guard(socket_dir, port, name)
        for name in names
    ]
    # Parallel seeds must outlive the one-second supervisor launch cadence.
    # Short jobs make the concurrency assertion depend on scheduling jitter.
    seed_rows = (
        [2048, 128, 128, 128]
        if worker_limit == SINGLE_WORKER_LIMIT
        else [4096, 2048, 2048, 2048]
    )
    for ordinal, row_count in enumerate(seed_rows):
        insert_seed(connection, schema, ordinal, row_count)

    baseline_status = {
        name: fetch_status(connection, name)
        for name in names
    }
    baseline_cache = fetch_cache_state(connection, names[0])
    pending_parity = assert_oracle_parity(connection, schema)
    for guard, name in zip(guards, names, strict=True):
        release_guard(guard, name)

    stop_event = threading.Event()
    writer_result: dict[str, Any] = {}
    writer = threading.Thread(
        target=writer_loop,
        args=(
            socket_dir,
            port,
            schema,
            args,
            stop_event,
            writer_result,
        ),
        daemon=True,
    )
    writer.start()

    started = time.monotonic()
    first_progress_seconds: dict[str, float] = {}
    max_active_workers = 0
    max_hot_delta_records = 0
    structural_progress_while_writing = False
    samples = 0
    try:
        while time.monotonic() - started < duration_seconds:
            statuses = {
                name: fetch_status(connection, name)
                for name in names
            }
            cache = fetch_cache_state(connection, names[0])
            maintenance = maintenance_metrics(cache)
            elapsed = time.monotonic() - started
            samples += 1
            max_active_workers = max(
                max_active_workers,
                int(
                    maintenance.get(
                        'active_index_maintenance_workers',
                    )
                    or 0
                ),
            )
            max_hot_delta_records = max(
                max_hot_delta_records,
                delta_records(statuses[names[HOT_INDEX]]),
            )
            for name, status in statuses.items():
                if (
                    name not in first_progress_seconds
                    and completion_total(status)
                    > completion_total(baseline_status[name])
                ):
                    first_progress_seconds[name] = round(elapsed, 3)
            hot_status = statuses[names[HOT_INDEX]]
            hot_baseline = baseline_status[names[HOT_INDEX]]
            if writer.is_alive() and (
                generation_number(hot_status) >
                    generation_number(hot_baseline) or
                segment_count(hot_status) != segment_count(hot_baseline)
            ):
                structural_progress_while_writing = True
            if writer_result.get('errors'):
                break
            time.sleep(0.05)
    finally:
        stop_event.set()
        writer.join(timeout=10.0)
    if writer.is_alive():
        raise RuntimeError('sustained ingress writer did not stop')

    final_status, drain_seconds = wait_for_drain(
        connection,
        names,
        args.drain_timeout_seconds,
    )
    final_cache = fetch_cache_state(connection, names[0])
    baseline_maintenance = maintenance_metrics(baseline_cache)
    final_maintenance = maintenance_metrics(final_cache)
    final_parity = assert_oracle_parity(connection, schema)
    overflow_delta = (
        int(final_maintenance.get('work_hint_overflows') or 0)
        - int(baseline_maintenance.get('work_hint_overflows') or 0)
    )
    service_delta = (
        int(final_maintenance.get('maintenance_service_count') or 0)
        - int(baseline_maintenance.get('maintenance_service_count') or 0)
    )

    failures: list[str] = []
    missing_progress = [
        name for name in names
        if name not in first_progress_seconds
    ]
    if missing_progress:
        failures.append(
            'indexes made no semantic progress: '
            + ', '.join(missing_progress)
        )
    # Scalar x86_64 hosts can take roughly 15 seconds to first serve the hot
    # index after the three cold indexes. Keep this bound independent from
    # the longer full-drain allowance so fairness regressions still fail.
    progress_limit = 18.0
    late_progress = {
        name: seconds
        for name, seconds in first_progress_seconds.items()
        if seconds > progress_limit
    }
    if late_progress:
        failures.append(
            'index service exceeded fairness bound: '
            + json.dumps(late_progress, sort_keys=True)
        )
    if worker_limit == 1 and max_active_workers > 1:
        failures.append(
            'single-worker scenario exceeded one active maintenance worker'
        )
    if worker_limit > 1 and max_active_workers < 2:
        failures.append(
            'parallel scenario never observed concurrent maintenance workers'
        )
    if worker_limit > 1 and not structural_progress_while_writing:
        failures.append(
            'parallel scenario made no structural progress during ingress'
        )
    if writer_result.get('errors'):
        failures.append(
            'foreground writer failed: '
            + json.dumps(writer_result['errors'])
        )
    if overflow_delta != 0:
        failures.append(f'work hint overflow delta is {overflow_delta}')
    if service_delta < INDEX_COUNT:
        failures.append(
            'maintenance service counter did not cover every index: '
            f'{service_delta}'
        )
    if not all(pending_parity.values()):
        failures.append('pending normal/oracle parity failed')
    if not all(final_parity.values()):
        failures.append('final normal/oracle parity failed')

    return (
        {
            'worker_limit': worker_limit,
            'duration_seconds': duration_seconds,
            'seed_rows': seed_rows,
            'writer': writer_result,
            'samples': samples,
            'first_progress_seconds': first_progress_seconds,
            'progress_limit_seconds': progress_limit,
            'max_active_index_maintenance_workers': max_active_workers,
            'max_hot_delta_records': max_hot_delta_records,
            'structural_progress_while_writing':
                structural_progress_while_writing,
            'drain_seconds': round(drain_seconds, 3),
            'work_hint_overflow_delta': overflow_delta,
            'maintenance_service_delta': service_delta,
            'pending_oracle_parity': pending_parity,
            'final_oracle_parity': final_parity,
            'baseline_status': baseline_status,
            'final_status': final_status,
            'failures': failures,
            'passed': not failures,
        },
        names,
    )


def run_restart_reconciliation(
    connection: psycopg.Connection[Any],
    socket_dir: Path,
    port: int,
    pg_ctl: Path,
    data_dir: Path,
    log_path: Path,
    schema: str,
    names: list[str],
    timeout_seconds: float,
) -> tuple[dict[str, Any], psycopg.Connection[Any]]:
    realtime_bm25_table = f'{schema}.realtime_bm25_docs'
    realtime_bm25_index = f'{schema}.realtime_bm25_docs_idx'
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            CREATE TABLE {realtime_bm25_table} (
                id bigint PRIMARY KEY,
                body text NOT NULL
            );
            INSERT INTO {realtime_bm25_table}
            VALUES (-1, 'realtime lexical restart baseline');
            CREATE INDEX realtime_bm25_docs_idx
            ON {realtime_bm25_table}
            USING ii42 (body)
            WITH (
                consistency = realtime,
                auto_preload = 0
            )
            """
        )
    realtime_names = [
        realtime_bm25_index,
    ]
    guarded_names = names + realtime_names
    guards = [
        acquire_guard(socket_dir, port, name)
        for name in guarded_names
    ]
    for ordinal in range(INDEX_COUNT):
        table = table_name(schema, ordinal)
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                INSERT INTO {table} (id, body)
                VALUES (
                    %s,
                    %s
                )
                """,
                (
                    9_000_000 + ordinal,
                    f'semantic fairness restart marker {ordinal}',
                ),
            )
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            INSERT INTO {realtime_bm25_table} (id, body)
            VALUES (
                9000200,
                'realtime lexical restart marker'
            )
            """
        )
    pending_before = {
        name: completion_state(fetch_status(connection, name))
        for name in names
    }
    realtime_pending_before = {
        name: delta_records(fetch_status(connection, name))
        for name in realtime_names
    }

    restart_cluster(pg_ctl, data_dir, log_path)
    for guard in guards:
        try:
            guard.close()
        except Exception:
            pass
    try:
        connection.close()
    except Exception:
        pass
    connection = connect(socket_dir, port)

    started = time.monotonic()
    first_converged_seconds: dict[str, float] = {}
    while True:
        statuses = {
            name: fetch_status(connection, name)
            for name in names
        }
        realtime_statuses = {
            name: fetch_status(connection, name)
            for name in realtime_names
        }
        elapsed = time.monotonic() - started
        for name, status in statuses.items():
            if (
                name not in first_converged_seconds
                and completion_state(status).get('converged')
                and delta_records(status) == 0
            ):
                first_converged_seconds[name] = round(elapsed, 3)
        for name, status in realtime_statuses.items():
            if (
                name not in first_converged_seconds
                and delta_records(status) == 0
            ):
                first_converged_seconds[name] = round(elapsed, 3)
        if len(first_converged_seconds) == len(guarded_names):
            break
        if elapsed >= timeout_seconds:
            raise TimeoutError(
                'restart reconciliation did not converge: '
                + json.dumps(
                    {
                        'eventual': statuses,
                        'realtime': realtime_statuses,
                    },
                    sort_keys=True,
                )
            )
        time.sleep(0.1)

    parity = assert_oracle_parity(connection, schema)
    failures: list[str] = []
    if not all(
        int(state.get('pending') or 0) > 0
        for state in pending_before.values()
    ):
        failures.append('restart fixture did not persist pending work')
    if not all(
        records > 0
        for records in realtime_pending_before.values()
    ):
        failures.append(
            'realtime BM25 restart fixture did not persist delta work'
        )
    if not all(parity.values()):
        failures.append('restart normal/oracle parity failed')
    return (
        {
            'pending_before_restart': pending_before,
            'realtime_delta_before_restart': realtime_pending_before,
            'first_converged_seconds': first_converged_seconds,
            'oracle_parity': parity,
            'failures': failures,
            'passed': not failures,
        },
        connection,
    )


def main() -> None:
    args = parse_args()
    args.pg_bin = args.pg_bin.expanduser().resolve()
    args.model_path = args.model_path.expanduser().resolve()
    if args.extension_libdir is not None:
        args.extension_libdir = (
            args.extension_libdir.expanduser().resolve()
        )
    if args.extension_control_dir is not None:
        args.extension_control_dir = extension_control_root(
            args.extension_control_dir.expanduser().resolve()
        )
    if not (args.model_path / 'manifest.json').is_file():
        raise FileNotFoundError(
            f'model checkout is missing: {args.model_path}'
        )
    if args.writer_batch_size <= 0:
        raise ValueError('writer-batch-size must be positive')
    if args.writer_interval_seconds <= 0:
        raise ValueError('writer-interval-seconds must be positive')

    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'
    temporary = tempfile.TemporaryDirectory(delete=not args.keep)
    root = Path(temporary.name)
    data_dir = root / 'data'
    socket_dir = root / 'socket'
    log_path = root / 'postgres.log'
    socket_dir.mkdir()
    if args.keep:
        print(f'using temporary cluster at {root}', flush=True)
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
        args.port,
        args.extension_libdir,
        args.extension_control_dir,
    )
    with (data_dir / 'postgresql.conf').open(
        'a',
        encoding='utf-8',
    ) as handle:
        handle.write('ii42.runtime_worker_count = 4\n')
        handle.write('ii42.maintenance_worker_limit = 1\n')
    start_cluster(pg_ctl, data_dir, log_path)

    connection = connect(socket_dir, args.port)
    scenarios: list[dict[str, Any]] = []
    restart_result: dict[str, Any] = {}
    try:
        with connection.cursor() as cursor:
            cursor.execute('CREATE EXTENSION ii42')
        single, _ = run_scenario(
            connection,
            socket_dir,
            args.port,
            args.model_path,
            SINGLE_WORKER_LIMIT,
            args.single_duration_seconds,
            args,
        )
        scenarios.append(single)
        parallel, names = run_scenario(
            connection,
            socket_dir,
            args.port,
            args.model_path,
            PARALLEL_WORKER_LIMIT,
            args.parallel_duration_seconds,
            args,
        )
        scenarios.append(parallel)
        restart_result, connection = run_restart_reconciliation(
            connection,
            socket_dir,
            args.port,
            pg_ctl,
            data_dir,
            log_path,
            'eventual_fairness_w4',
            names,
            args.restart_timeout_seconds,
        )
        failures = [
            f'workers={scenario["worker_limit"]}: {failure}'
            for scenario in scenarios
            for failure in scenario['failures']
        ]
        failures.extend(
            f'restart: {failure}'
            for failure in restart_result['failures']
        )
        report = {
            'scenarios': scenarios,
            'restart_reconciliation': restart_result,
            'failures': failures,
            'passed': not failures,
        }
        rendered = json.dumps(report, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + '\n', encoding='utf-8')
        print(rendered)
        if failures:
            raise SystemExit(1)
    finally:
        if not connection.closed:
            connection.close()
        stop_cluster(pg_ctl, data_dir)
        if args.keep:
            print(f'kept temporary cluster at {root}')
        else:
            temporary.cleanup()


if __name__ == '__main__':
    main()
