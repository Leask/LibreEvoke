#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg

from test_p2_mutable_lifecycle_smoke import (
    configure_cluster,
    connect,
    restart_cluster,
    run,
    sql_literal,
    start_cluster,
    stop_cluster,
)


SCHEMA = 'eventual_frontier_bench'
INDEX_NAME = f'{SCHEMA}.docs_idx'
DEFAULT_LEVELS = (1000, 10000, 50000, 200000)
MAINTENANCE_FIELD_RE = re.compile(r'([a-z_]+)=([^,)]*)')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Measure relation-owned semantic frontier drain scaling.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--server-model-path', type=Path)
    parser.add_argument('--dsn')
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument('--extension-control-dir', type=Path)
    parser.add_argument('--port', type=int, default=55589)
    parser.add_argument(
        '--levels',
        default=','.join(str(level) for level in DEFAULT_LEVELS),
    )
    parser.add_argument('--insert-batch-size', type=int, default=1000)
    parser.add_argument('--restart-after-batches', type=int, default=2)
    parser.add_argument('--max-steady-scan-records', type=int, default=1024)
    parser.add_argument('--max-total-scan-multiplier', type=float, default=6.0)
    parser.add_argument(
        '--convergent',
        action='store_true',
        help='Build and require the convergent segmented storage route.',
    )
    parser.add_argument('--enforce-gates', action='store_true')
    parser.add_argument('--keep', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def parse_levels(raw: str) -> tuple[int, ...]:
    levels = tuple(sorted({int(value) for value in raw.split(',')}))
    if not levels or any(level <= 0 for level in levels):
        raise ValueError('levels must contain positive integers')
    return levels


def fetch_status(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_status(%s::regclass)',
            (INDEX_NAME,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise RuntimeError('ii42_index_status did not return JSON')
    return dict(row[0])


def completion_state(status: dict[str, Any]) -> dict[str, Any]:
    generation = status.get('generation')
    if not isinstance(generation, dict):
        raise RuntimeError(
            'ii42 status omitted generation: '
            f'{json.dumps(status, sort_keys=True)}'
        )
    delta = generation.get('delta')
    if not isinstance(delta, dict):
        raise RuntimeError(
            'ii42 generation status omitted delta: '
            f'{json.dumps(status, sort_keys=True)}'
        )
    completion = delta.get('semantic_completion')
    if not isinstance(completion, dict):
        raise RuntimeError(
            'ii42 generation status omitted semantic completion: '
            f'{json.dumps(status, sort_keys=True)}'
        )
    return dict(completion)


def maintenance_fields(result: str) -> dict[str, str]:
    return {
        key: value
        for key, value in MAINTENANCE_FIELD_RE.findall(result)
    }


def acquire_guard(
    connection: psycopg.Connection[Any],
) -> None:
    deadline = time.monotonic() + 10.0
    while True:
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_try_maintenance_lock(%s::regclass)',
                (INDEX_NAME,),
            )
            acquired = bool(cursor.fetchone()[0])
        if acquired:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError('could not acquire semantic frontier guard')
        time.sleep(0.01)


def release_guard(
    connection: psycopg.Connection[Any],
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_maintenance_unlock(%s::regclass)',
            (INDEX_NAME,),
        )


def reset_level(
    connection: psycopg.Connection[Any],
    model_path: Path,
    *,
    convergent: bool,
) -> None:
    with connection.cursor() as cursor:
        if not convergent:
            cursor.execute(
                'SET ii42.test_legacy_v2_build = true'
            )
        try:
            cursor.execute(
                f"""
                CREATE EXTENSION IF NOT EXISTS ii42;
                DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
                CREATE SCHEMA {SCHEMA};
                CREATE TABLE {SCHEMA}.docs (
                    id bigint PRIMARY KEY,
                    body text NOT NULL
                );
                INSERT INTO {SCHEMA}.docs VALUES (
                    -1,
                    'semantic frontier baseline document'
                );
                CREATE INDEX docs_idx
                ON {SCHEMA}.docs
                USING ii42 (body)
                WITH (
                    sae = true,
                    model_path = {sql_literal(str(model_path))},
                    consistency = eventual,
                    auto_rebuild_threshold = 1000000,
                    auto_rebuild_delta_bytes = 2000000000,
                    auto_preload = 0
                );
                """
            )
        finally:
            if not convergent:
                cursor.execute(
                    'RESET ii42.test_legacy_v2_build'
                )


def insert_pending(
    connection: psycopg.Connection[Any],
    count: int,
    batch_size: int,
) -> float:
    started = time.perf_counter()
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                INSERT INTO {SCHEMA}.docs (id, body)
                SELECT
                    ordinal,
                    'semantic frontier lexical marker '
                    || ordinal::text
                FROM generate_series(
                    %s::bigint,
                    %s::bigint
                ) AS ordinal
                """,
                (start, stop - 1),
            )
    return (time.perf_counter() - started) * 1000.0


def query_rows(
    connection: psycopg.Connection[Any],
    *,
    oracle: bool,
) -> list[tuple[int, float]]:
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
                '{INDEX_NAME}'::regclass,
                'semantic frontier lexical marker',
                20
            ) AS hit
            JOIN {SCHEMA}.docs AS source
              ON source.ctid = hit.ctid
            ORDER BY hit.score DESC, source.id
            """
        )
        return [
            (int(row[0]), round(float(row[1]), 5))
            for row in cursor.fetchall()
        ]


def maintain_once(
    connection: psycopg.Connection[Any],
) -> tuple[str, dict[str, Any], float]:
    started = time.perf_counter()
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_maintain(%s::regclass)',
            (INDEX_NAME,),
        )
        result = str(cursor.fetchone()[0])
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return result, fetch_status(connection), elapsed_ms


def run_level(
    write_connection: psycopg.Connection[Any],
    maintenance_connection: psycopg.Connection[Any],
    level: int,
    args: argparse.Namespace,
    restart_callback: Any | None,
) -> tuple[
    dict[str, Any],
    psycopg.Connection[Any],
    psycopg.Connection[Any],
]:
    model_path = args.server_model_path or args.model_path

    reset_level(
        write_connection,
        model_path,
        convergent=args.convergent,
    )
    acquire_guard(maintenance_connection)
    insert_ms = insert_pending(
        write_connection,
        level,
        args.insert_batch_size,
    )
    before = fetch_status(write_connection)
    before_completion = completion_state(before)
    pending_rows = query_rows(write_connection, oracle=False)
    pending_oracle_rows = query_rows(write_connection, oracle=True)
    batches: list[dict[str, Any]] = []
    restarted = False
    completed_batches = 0
    total_started = time.perf_counter()

    while True:
        result, status, elapsed_ms = maintain_once(
            maintenance_connection
        )
        completion = completion_state(status)
        telemetry_value = completion.get('telemetry')
        telemetry = (
            dict(telemetry_value)
            if isinstance(telemetry_value, dict)
            else None
        )
        fields = maintenance_fields(result)
        semantic_call = 'mode=semantic_completion' in result
        completed = 0
        retired = 0
        if semantic_call:
            if telemetry is not None:
                completed = int(telemetry['last_batch_completed'])
                retired = int(telemetry['last_batch_retired'])
            else:
                completed = int(fields.get('semantic_completed', '0'))
                retired = int(fields.get('semantic_retired', '0'))
        batch = {
            'result': result,
            'elapsed_ms': round(elapsed_ms, 3),
            'delta_records': int(
                status['generation']['delta']['records']
            ),
            'pending_lower_bound': int(completion['pending']),
            'pending_exact': bool(completion['pending_exact']),
            'semantic_call': semantic_call,
            'completed': completed,
            'retired': retired,
            'scan_records': int(
                telemetry['last_frontier_scanned_records']
            ) if semantic_call and telemetry is not None else 0,
            'scan_bytes': int(
                telemetry['last_frontier_scanned_bytes']
            ) if semantic_call and telemetry is not None else 0,
            'xid_lock_windows': int(
                telemetry['last_frontier_xid_lock_windows']
            ) if semantic_call and telemetry is not None else 0,
            'reconstructed': bool(
                telemetry['last_frontier_reconstructed']
            ) if semantic_call and telemetry is not None else False,
            'telemetry_available': telemetry is not None,
            'after_restart': restarted,
        }
        batches.append(batch)
        if batch['completed'] > 0 or batch['retired'] > 0:
            completed_batches += 1

        if (
            restart_callback is not None
            and not restarted
            and completed_batches >= args.restart_after_batches
            and int(completion['pending']) > 0
        ):
            old_write_connection = write_connection
            old_maintenance_connection = maintenance_connection
            (
                write_connection,
                maintenance_connection,
            ) = restart_callback()
            old_write_connection.close()
            old_maintenance_connection.close()
            acquire_guard(maintenance_connection)
            restarted = True

        if (
            int(status['generation']['delta']['records']) == 0
            and bool(completion['pending_exact'])
            and int(completion['pending']) == 0
        ):
            final_status = status
            break
        if len(batches) > (level // 16) + 128:
            raise TimeoutError(
                f'semantic frontier did not converge at level {level}'
            )

    total_ms = (time.perf_counter() - total_started) * 1000.0
    final_rows = query_rows(write_connection, oracle=False)
    final_oracle_rows = query_rows(write_connection, oracle=True)
    semantic_batches = [
        batch
        for batch in batches
        if batch['completed'] > 0 or batch['retired'] > 0
    ]
    steady_batches = [
        batch
        for batch in semantic_batches[1:]
        if not batch['pending_exact']
    ]
    restart_reconstructed = any(
        batch['after_restart'] and batch['reconstructed']
        for batch in semantic_batches
    )
    total_scan_records = sum(
        int(batch['scan_records']) for batch in batches
    )
    max_steady_scan_records = max(
        (
            int(batch['scan_records'])
            for batch in steady_batches
            if not batch['reconstructed']
        ),
        default=0,
    )
    allowed_total_scan_records = int(
        args.max_total_scan_multiplier * level
    ) + 4096
    failures: list[str] = []
    if pending_rows != pending_oracle_rows:
        failures.append('pending query differs from full-overlay oracle')
    if final_rows != final_oracle_rows:
        failures.append('final query differs from full-overlay oracle')
    if (
        not args.convergent
        and (
            not semantic_batches
            or not semantic_batches[0]['reconstructed']
        )
    ):
        failures.append('initial frontier reconstruction was not observed')
    if restarted and restart_reconstructed:
        failures.append('durable frontier reconstructed after restart')
    if max_steady_scan_records > args.max_steady_scan_records:
        failures.append('steady-state batch scan exceeded its bound')
    if total_scan_records > allowed_total_scan_records:
        failures.append('total frontier scan exceeded its linear bound')
    storage = final_status['generation']['layout'].get('storage')
    if args.convergent and storage != 'convergent_segments':
        failures.append('index did not use convergent segmented storage')

    release_guard(maintenance_connection)
    return (
        {
            'level': level,
            'insert_ms': round(insert_ms, 3),
            'drain_ms': round(total_ms, 3),
            'drain_rows_per_second': round(
                level * 1000.0 / max(total_ms, 0.001),
                3,
            ),
            'initial_delta_records': int(
                before['generation']['delta']['records']
            ),
            'initial_pending_lower_bound': int(
                before_completion['pending']
            ),
            'semantic_batches': len(semantic_batches),
            'maintenance_calls': len(batches),
            'restarted': restarted,
            'total_scan_records': total_scan_records,
            'allowed_total_scan_records': allowed_total_scan_records,
            'max_steady_scan_records': max_steady_scan_records,
            'max_steady_scan_limit': args.max_steady_scan_records,
            'total_xid_lock_windows': sum(
                int(batch['xid_lock_windows']) for batch in batches
            ),
            'pending_oracle_exact': pending_rows == pending_oracle_rows,
            'final_oracle_exact': final_rows == final_oracle_rows,
            'final_status': final_status,
            'batches': batches,
            'failures': failures,
            'passed': not failures,
        },
        write_connection,
        maintenance_connection,
    )


def benchmark_connections(
    args: argparse.Namespace,
) -> tuple[
    psycopg.Connection[Any],
    psycopg.Connection[Any],
    Any | None,
    Any,
]:
    if args.dsn:
        write_connection = psycopg.connect(args.dsn, autocommit=True)
        maintenance_connection = psycopg.connect(
            args.dsn,
            autocommit=True,
        )
        return (
            write_connection,
            maintenance_connection,
            None,
            lambda: None,
        )

    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'
    temporary = tempfile.TemporaryDirectory(delete=not args.keep)
    root = Path(temporary.name)
    data_dir = root / 'data'
    socket_dir = root / 'socket'
    log_path = root / 'postgres.log'
    socket_dir.mkdir()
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
        handle.write(
            "ii42.maintenance_timer_interval_ms = '3600000ms'\n"
        )
    start_cluster(pg_ctl, data_dir, log_path)

    def reconnect_after_restart() -> tuple[
        psycopg.Connection[Any],
        psycopg.Connection[Any],
    ]:
        restart_cluster(pg_ctl, data_dir, log_path)
        return (
            connect(socket_dir, args.port),
            connect(socket_dir, args.port),
        )

    def cleanup() -> None:
        stop_cluster(pg_ctl, data_dir)
        if args.keep:
            print(f'kept temporary cluster at {root}')
        else:
            temporary.cleanup()

    try:
        write_connection = connect(socket_dir, args.port)
        maintenance_connection = connect(socket_dir, args.port)
    except Exception:
        cleanup()
        raise

    return (
        write_connection,
        maintenance_connection,
        reconnect_after_restart,
        cleanup,
    )


def main() -> None:
    args = parse_args()
    levels = parse_levels(args.levels)
    if args.insert_batch_size <= 0:
        raise ValueError('insert-batch-size must be positive')
    if args.restart_after_batches < 0:
        raise ValueError('restart-after-batches must not be negative')
    if not (args.model_path / 'manifest.json').is_file():
        raise FileNotFoundError(
            f'model checkout is missing: {args.model_path}'
        )

    (
        write_connection,
        maintenance_connection,
        restart_callback,
        cleanup,
    ) = benchmark_connections(args)
    observations: list[dict[str, Any]] = []
    try:
        for level in levels:
            (
                observation,
                write_connection,
                maintenance_connection,
            ) = run_level(
                write_connection,
                maintenance_connection,
                level,
                args,
                restart_callback,
            )
            observations.append(observation)
        failures = [
            f'{row["level"]}: {failure}'
            for row in observations
            for failure in row['failures']
        ]
        report = {
            'storage_route': (
                'convergent_segments' if args.convergent else 'default'
            ),
            'levels': list(levels),
            'batch_limit': 256,
            'max_steady_scan_records': args.max_steady_scan_records,
            'max_total_scan_multiplier':
                args.max_total_scan_multiplier,
            'observations': observations,
            'failures': failures,
            'passed': not failures,
        }
        rendered = json.dumps(report, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + '\n', encoding='utf-8')
        print(rendered)
        if args.enforce_gates and failures:
            raise SystemExit(1)
    finally:
        try:
            if not write_connection.closed:
                with write_connection.cursor() as cursor:
                    cursor.execute(
                        f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE'
                    )
        finally:
            if not write_connection.closed:
                write_connection.close()
            if not maintenance_connection.closed:
                maintenance_connection.close()
            cleanup()


if __name__ == '__main__':
    main()
