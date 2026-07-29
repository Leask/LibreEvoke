#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg

from ii42_test_support import extension_control_root
from benchmark_unified_delta_incremental_capacity import (
    INDEX_NAME,
    SCHEMA,
    model_identity,
    setup,
)
from test_p2_mutable_lifecycle_smoke import (
    cache_state,
    configure_cluster,
    crash_restart_cluster,
    restart_cluster,
    run,
    sql_literal,
    start_cluster,
    stop_cluster,
)
from test_unified_delta_incremental_cache import (
    raw_state_integer,
    rows_match,
)


PRESSURE_STATES = {'compact_due', 'estimated_oversized'}
SECOND_INDEX_NAME = f'{SCHEMA}.docs_idx_secondary'
QUERY = 'semantic retrieval database evidence'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Validate proactive SAE delta pressure compaction and exact '
            'oversized-cache fail-fast behavior.'
        ),
    )
    parser.add_argument('--dsn')
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--server-model-path', type=Path)
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument('--extension-control-dir', type=Path)
    parser.add_argument('--port', type=int, default=55585)
    parser.add_argument(
        '--shared-cache-size',
        default='1MB',
        help='Shared generation arena used by an isolated test cluster.',
    )
    parser.add_argument('--pressure-chunk-size', type=int, default=20)
    parser.add_argument('--pressure-max-rows', type=int, default=300)
    parser.add_argument('--oversized-chunk-size', type=int, default=100)
    parser.add_argument('--oversized-max-rows', type=int, default=3000)
    parser.add_argument(
        '--compaction-timeout-seconds',
        type=float,
        default=180.0,
    )
    parser.add_argument(
        '--first-fail-max-seconds',
        type=float,
        default=5.0,
    )
    parser.add_argument(
        '--repeat-fail-max-seconds',
        type=float,
        default=1.0,
    )
    parser.add_argument(
        '--max-temp-bytes',
        type=int,
        default=512 * 1024 * 1024,
    )
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def configure_pressure_cluster(
    data_dir: Path,
    socket_dir: Path,
    args: argparse.Namespace,
) -> None:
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
            'ii42.shared_generation_cache_size = '
            f"'{args.shared_cache_size}'\n"
        )
    config = (data_dir / 'postgresql.conf').read_text(encoding='utf-8')
    for required in (
        'shared_preload_libraries',
        'shared_generation_cache_size',
    ):
        if required not in config:
            raise AssertionError(
                'CAP-5 cluster is missing required setting: '
                f'{required}'
            )


def pressure_view(state: dict[str, Any]) -> dict[str, Any]:
    shared = state.get('shared_preload')
    if not isinstance(shared, dict):
        raise AssertionError('cache state is missing shared_preload')
    pressure = shared.get('delta_pressure')
    if not isinstance(pressure, dict):
        raise AssertionError('cache state is missing delta_pressure')
    return pressure


def create_secondary_index(
    connection: psycopg.Connection[Any],
    model_path: Path,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            CREATE INDEX docs_idx_secondary
            ON {SCHEMA}.docs
            USING ii42 (body)
            WITH (
                sae = true,
                model_path = {sql_literal(str(model_path))},
                consistency = realtime,
                auto_rebuild_threshold = 1000000,
                auto_rebuild_delta_bytes = 2000000000,
                auto_preload = 0
            )
            """
        )


def acquire_maintenance_gate(
    dsn: str,
    index_name: str,
) -> psycopg.Connection[Any]:
    connection = psycopg.connect(dsn, autocommit=True)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_try_maintenance_lock(%s::regclass)',
                (index_name,),
            )
            if cursor.fetchone()[0] is True:
                return connection
        time.sleep(0.02)
    connection.close()
    raise AssertionError(
        f'could not acquire the maintenance gate for {index_name}'
    )


def release_maintenance_gate(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> None:
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_maintenance_unlock(%s::regclass)',
                (index_name,),
            )
    finally:
        connection.close()


def release_maintenance_gates(
    gates: dict[str, psycopg.Connection[Any]],
) -> None:
    for index_name, connection in list(gates.items()):
        release_maintenance_gate(connection, index_name)
        del gates[index_name]


def query_rows(
    connection: psycopg.Connection[Any],
    index_name: str,
    *,
    oracle: bool,
) -> list[tuple[str, float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT set_config("
            "'ii42.test_unified_overlay_oracle', %s, false)",
            ('on' if oracle else 'off',),
        )
        cursor.execute(
            f"""
            SELECT source.id::text, hit.score::float8
            FROM ii42_search(%s::regclass, %s, 100) AS hit
            JOIN {SCHEMA}.docs AS source
              ON source.ctid = hit.ctid
            ORDER BY hit.score DESC, source.id
            """,
            (index_name, QUERY),
        )
        return [
            (str(row[0]), float(row[1]))
            for row in cursor.fetchall()
        ]


def append_rich_range(
    connection: psycopg.Connection[Any],
    start: int,
    stop: int,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            INSERT INTO {SCHEMA}.docs (id, body)
            SELECT ordinal,
                   repeat(
                       'semantic retrieval database evidence ranking '
                       'clinical scientific corpus query document ',
                       8
                   ) || ' capacity token ' || ordinal::text
            FROM generate_series(%s::bigint, %s::bigint) AS ordinal
            """,
            (start, stop - 1),
        )


def wait_for_aggregate_pressure(
    connection: psycopg.Connection[Any],
    *,
    start_ordinal: int,
    chunk_size: int,
    max_rows: int,
) -> tuple[
    int,
    list[tuple[str, float]],
    bool,
    dict[str, Any],
]:
    inserted = 0
    results: list[tuple[str, float]] = []
    exact = False
    state = cache_state(connection, SECOND_INDEX_NAME)
    while inserted < max_rows:
        append_rich_range(
            connection,
            start_ordinal + inserted,
            start_ordinal + inserted + chunk_size,
        )
        inserted += chunk_size
        results, exact = query_exact(connection, INDEX_NAME)
        state = cache_state(connection, SECOND_INDEX_NAME)
        pressure = pressure_view(state)
        if (
            pressure.get('state') in PRESSURE_STATES and
            int(pressure['estimated_bytes']) <
            int(pressure['high_watermark_bytes'])
        ):
            return inserted, results, exact, state
        if (
            int(pressure['estimated_bytes']) >=
            int(pressure['high_watermark_bytes'])
        ):
            break
    raise AssertionError(
        'aggregate active delta bytes did not reach pressure before the '
        'single-index estimate at '
        f'{max_rows} rows: {json.dumps(pressure_view(state), sort_keys=True)}'
    )


def wait_for_compaction(
    connection: psycopg.Connection[Any],
    index_name: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    state: dict[str, Any] = {}
    while time.monotonic() < deadline:
        state = cache_state(connection, index_name)
        if raw_state_integer(state, 'delta_records') == 0:
            return state
        time.sleep(0.05)
    raise AssertionError(
        'incremental compaction did not converge: '
        f'{json.dumps(state, sort_keys=True)}'
    )


def temp_bytes(connection: psycopg.Connection[Any]) -> int:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT temp_bytes::int8
            FROM pg_stat_database
            WHERE datname = current_database()
            """
        )
        row = cursor.fetchone()
    if row is None:
        raise AssertionError('current database stats are unavailable')
    return int(row[0])


def index_status(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_status(%s::regclass)',
            (INDEX_NAME,),
        )
        value = cursor.fetchone()[0]
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise AssertionError('ii42_index_status did not return an object')
    if value.get('sae_enabled'):
        pressure = value.get('delta_pressure')
        if not isinstance(pressure, dict):
            raise AssertionError(
                'ii42_index_status did not expose delta_pressure'
            )
    return value


def query_exact(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> tuple[list[tuple[str, float]], bool]:
    normal = query_rows(connection, index_name, oracle=False)
    oracle = query_rows(connection, index_name, oracle=True)
    return normal, rows_match(normal, oracle)


def qualify_recovery(dsn: str) -> dict[str, Any]:
    connection = psycopg.connect(dsn, autocommit=True)
    try:
        primary_results, primary_exact = query_exact(
            connection,
            INDEX_NAME,
        )
        secondary_results, secondary_exact = query_exact(
            connection,
            SECOND_INDEX_NAME,
        )
        primary_pressure = pressure_view(
            cache_state(connection, INDEX_NAME)
        )
        secondary_pressure = pressure_view(
            cache_state(connection, SECOND_INDEX_NAME)
        )
    finally:
        connection.close()
    return {
        'primary_result_count': len(primary_results),
        'secondary_result_count': len(secondary_results),
        'primary_exact': primary_exact,
        'secondary_exact': secondary_exact,
        'primary_pressure': primary_pressure,
        'secondary_pressure': secondary_pressure,
        'passed': (
            primary_exact and
            secondary_exact and
            bool(primary_results) and
            bool(secondary_results) and
            primary_pressure.get('state') == 'none' and
            secondary_pressure.get('state') == 'none'
        ),
    }


def query_until_exact_oversized(
    connection: psycopg.Connection[Any],
    *,
    start_ordinal: int,
    chunk_size: int,
    max_rows: int,
) -> dict[str, Any]:
    inserted = 0
    successful_queries = 0
    first_failure_seconds = 0.0
    error_state: dict[str, str] = {}
    last_state: dict[str, Any] = {}

    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT set_config("
            "'ii42.sae_delta_cache_wait_timeout', '30000', false)"
        )
    while inserted < max_rows:
        append_rich_range(
            connection,
            start_ordinal + inserted,
            start_ordinal + inserted + chunk_size,
        )
        inserted += chunk_size
        with connection.cursor() as cursor:
            cursor.execute('SELECT ii42_generation_cache_clear()')
        started = time.monotonic()
        try:
            _, exact = query_exact(connection, INDEX_NAME)
            if not exact:
                raise AssertionError(
                    'shared query diverged from the full-overlay oracle'
                )
            successful_queries += 1
        except psycopg.errors.ProgramLimitExceeded as error:
            first_failure_seconds = time.monotonic() - started
            error_state = {
                'sqlstate': str(error.sqlstate),
                'message': str(error).splitlines()[0],
            }
            last_state = cache_state(connection, INDEX_NAME)
            break

    if not error_state:
        raise AssertionError(
            'exact shared cache did not exceed the arena after '
            f'{inserted} rows'
        )
    return {
        'inserted_rows': inserted,
        'successful_queries': successful_queries,
        'first_failure_seconds': round(first_failure_seconds, 6),
        'error': error_state,
        'state': last_state,
    }


def repeat_fail_fast(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> dict[str, Any]:
    started = time.monotonic()
    error_state: dict[str, str] = {}
    try:
        query_rows(connection, index_name, oracle=False)
    except psycopg.errors.ProgramLimitExceeded as error:
        error_state = {
            'sqlstate': str(error.sqlstate),
            'message': str(error).splitlines()[0],
        }
    elapsed = time.monotonic() - started
    return {
        'elapsed_seconds': round(elapsed, 6),
        'error': error_state,
    }


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    connection = psycopg.connect(args.dsn, autocommit=True)
    maintenance_gates: dict[str, psycopg.Connection[Any]] = {}
    try:
        setup(connection, args.server_model_path)
        create_secondary_index(connection, args.server_model_path)
        initial_status = index_status(connection)
        temp_before = temp_bytes(connection)

        for index_name in (INDEX_NAME, SECOND_INDEX_NAME):
            maintenance_gates[index_name] = acquire_maintenance_gate(
                args.dsn,
                index_name,
            )
        (
            pressure_rows,
            pressure_results,
            pressure_exact,
            pressure_state,
        ) = wait_for_aggregate_pressure(
            connection,
            start_ordinal=1,
            chunk_size=args.pressure_chunk_size,
            max_rows=args.pressure_max_rows,
        )
        pressure_cache_state = cache_state(connection, INDEX_NAME)
        release_maintenance_gates(maintenance_gates)

        first_compacted_state = wait_for_compaction(
            connection,
            INDEX_NAME,
            args.compaction_timeout_seconds,
        )
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_try_maintain(%s::regclass)',
                (SECOND_INDEX_NAME,),
            )
            secondary_reset_result = str(cursor.fetchone()[0])
        secondary_compacted_state = wait_for_compaction(
            connection,
            SECOND_INDEX_NAME,
            args.compaction_timeout_seconds,
        )
        first_recovered_results, first_recovered_exact = query_exact(
            connection,
            INDEX_NAME,
        )
        secondary_recovered_results, secondary_recovered_exact = query_exact(
            connection,
            SECOND_INDEX_NAME,
        )

        for index_name in (INDEX_NAME, SECOND_INDEX_NAME):
            maintenance_gates[index_name] = acquire_maintenance_gate(
                args.dsn,
                index_name,
            )
        oversized = query_until_exact_oversized(
            connection,
            start_ordinal=1000000,
            chunk_size=args.oversized_chunk_size,
            max_rows=args.oversized_max_rows,
        )
        secondary_failure = repeat_fail_fast(
            connection,
            SECOND_INDEX_NAME,
        )
        repeat_failure = repeat_fail_fast(connection, INDEX_NAME)
        oversized_state = oversized['state']
        multi_index_oversized_state = cache_state(connection, INDEX_NAME)
        shared = oversized_state['shared_preload']
        last_miss = shared['last_unified_delta_admission_miss']
        arena_size = int(shared['arena_size'])
        exact_miss_bytes = int(last_miss['bytes'])
        oversized_registry_entries = int(
            multi_index_oversized_state['shared_preload']['registry'][
                'oversized_identity_entries'
            ]
        )
        release_maintenance_gates(maintenance_gates)

        maintenance_started = time.monotonic()
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_try_maintain(%s::regclass)',
                (INDEX_NAME,),
            )
            maintenance_result = str(cursor.fetchone()[0])
        maintenance_seconds = time.monotonic() - maintenance_started
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_try_maintain(%s::regclass)',
                (SECOND_INDEX_NAME,),
            )
            secondary_maintenance_result = str(cursor.fetchone()[0])
        final_state = wait_for_compaction(
            connection,
            INDEX_NAME,
            args.compaction_timeout_seconds,
        )
        secondary_final_state = wait_for_compaction(
            connection,
            SECOND_INDEX_NAME,
            args.compaction_timeout_seconds,
        )
        final_results, final_exact = query_exact(connection, INDEX_NAME)
        secondary_final_results, secondary_final_exact = query_exact(
            connection,
            SECOND_INDEX_NAME,
        )
        final_status = index_status(connection)
        temp_after = temp_bytes(connection)
    finally:
        release_maintenance_gates(maintenance_gates)
        connection.close()

    temp_delta = max(temp_after - temp_before, 0)
    aggregate_pressure = pressure_view(pressure_state)
    gates = {
        'aggregate_pressure_crossed_high_watermark': (
            aggregate_pressure.get('state') in PRESSURE_STATES
        ),
        'aggregate_pressure_not_single_index_estimate': (
            int(aggregate_pressure['estimated_bytes']) <
            int(aggregate_pressure['high_watermark_bytes']) and
            int(aggregate_pressure['active_bytes']) > 0 and
            int(aggregate_pressure['projected_bytes']) >=
            int(aggregate_pressure['high_watermark_bytes'])
        ),
        'pressure_candidate_matches_estimate': (
            int(pressure_state['shared_preload']['candidate_bytes']) ==
            int(aggregate_pressure['estimated_bytes'])
        ),
        'pressure_query_matches_oracle': pressure_exact,
        'pressure_cache_is_current': bool(
            pressure_cache_state['shared_preload'][
                'unified_delta_cache_current'
            ]
        ),
        'proactive_compaction_converged': (
            raw_state_integer(first_compacted_state, 'delta_records') == 0
        ),
        'proactive_compaction_query_matches_oracle': (
            first_recovered_exact and
            bool(first_recovered_results)
        ),
        'secondary_reset_compaction_converged': (
            raw_state_integer(
                secondary_compacted_state,
                'delta_records',
            ) == 0 and
            secondary_recovered_exact and
            bool(secondary_recovered_results)
        ),
        'exact_payload_exceeded_arena': exact_miss_bytes > arena_size,
        'first_exact_failure_is_bounded': (
            oversized['error'].get('sqlstate') == '54000' and
            float(oversized['first_failure_seconds']) <=
            args.first_fail_max_seconds
        ),
        'secondary_exact_failure_is_bounded': (
            secondary_failure['error'].get('sqlstate') == '54000' and
            float(secondary_failure['elapsed_seconds']) <=
            args.first_fail_max_seconds
        ),
        'oversized_registry_retains_both_indexes': (
            oversized_registry_entries >= 2
        ),
        'primary_remains_fail_fast_after_secondary': (
            repeat_failure['error'].get('sqlstate') == '54000' and
            float(repeat_failure['elapsed_seconds']) <=
            args.repeat_fail_max_seconds
        ),
        'incremental_compaction_route_used': (
            'reason=incremental_unified_compaction' in maintenance_result
        ),
        'final_query_matches_oracle': (
            final_exact and
            bool(final_results)
        ),
        'secondary_final_query_matches_oracle': (
            secondary_final_exact and
            bool(secondary_final_results)
        ),
        'pressure_cleared_for_both_indexes': (
            pressure_view(final_state).get('state') == 'none' and
            pressure_view(secondary_final_state).get('state') == 'none'
        ),
        'temporary_disk_is_bounded': temp_delta <= args.max_temp_bytes,
    }
    return {
        'route': 'unified delta pressure and forward progress',
        'model': model_identity(args.model_path),
        'server_model_path': str(args.server_model_path),
        'pressure_rows': pressure_rows,
        'pressure_result_count': len(pressure_results),
        'pressure_state': aggregate_pressure,
        'first_compacted_state': pressure_view(first_compacted_state),
        'secondary_reset_result': secondary_reset_result,
        'secondary_compacted_state': pressure_view(
            secondary_compacted_state
        ),
        'oversized': {
            key: value
            for key, value in oversized.items()
            if key != 'state'
        },
        'oversized_pressure_state': pressure_view(oversized_state),
        'exact_miss_bytes': exact_miss_bytes,
        'arena_size': arena_size,
        'secondary_failure': secondary_failure,
        'repeat_failure': repeat_failure,
        'oversized_registry_entries': oversized_registry_entries,
        'maintenance_result': maintenance_result,
        'secondary_maintenance_result': secondary_maintenance_result,
        'maintenance_seconds': round(maintenance_seconds, 6),
        'final_pressure_state': pressure_view(final_state),
        'secondary_final_pressure_state': pressure_view(
            secondary_final_state
        ),
        'initial_status': initial_status,
        'final_status': final_status,
        'temp_bytes_before': temp_before,
        'temp_bytes_after': temp_after,
        'temp_bytes_delta': temp_delta,
        'gates': gates,
        'passed': all(gates.values()),
    }


def main() -> int:
    args = parse_args()
    args.model_path = args.model_path.expanduser().resolve()
    if not (args.model_path / 'manifest.json').is_file():
        raise FileNotFoundError(
            f'model checkout is missing: {args.model_path}'
        )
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
    args.server_model_path = (
        args.server_model_path.expanduser().resolve()
        if args.server_model_path is not None
        else args.model_path
    )

    if args.dsn:
        report = run_audit(args)
    else:
        initdb = args.pg_bin / 'initdb'
        pg_ctl = args.pg_bin / 'pg_ctl'
        with tempfile.TemporaryDirectory(
            prefix='ii42_cap5_pressure_',
        ) as tmp:
            root = Path(tmp)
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
            configure_pressure_cluster(data_dir, socket_dir, args)
            args.dsn = (
                f'host={socket_dir} port={args.port} '
                'dbname=postgres user=postgres'
            )
            started = False
            try:
                start_cluster(pg_ctl, data_dir, log_path)
                started = True
                report = run_audit(args)
                restart_cluster(pg_ctl, data_dir, log_path)
                cold_restart = qualify_recovery(args.dsn)
                crash_restart_cluster(pg_ctl, data_dir, log_path)
                crash_restart = qualify_recovery(args.dsn)
                report['cold_restart'] = cold_restart
                report['crash_restart'] = crash_restart
                report['gates'][
                    'cold_restart_preserves_exact_recovery'
                ] = bool(cold_restart['passed'])
                report['gates'][
                    'crash_restart_preserves_exact_recovery'
                ] = bool(crash_restart['passed'])
                report['passed'] = all(report['gates'].values())
            except Exception:
                if log_path.exists():
                    print(
                        log_path.read_text(
                            encoding='utf-8',
                            errors='replace',
                        )
                    )
                raise
            finally:
                if started:
                    stop_cluster(pg_ctl, data_dir)

    rendered = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
