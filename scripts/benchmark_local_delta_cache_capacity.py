#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import psycopg

from benchmark_unified_delta_incremental_capacity import (
    INDEX_NAME,
    SCHEMA,
    append_range,
    model_identity,
    parse_levels,
    setup,
)
from test_p2_mutable_lifecycle_smoke import cache_state
from test_unified_delta_incremental_cache import (
    query_rows,
    raw_state_integer,
    rows_match,
)


DEFAULT_LEVELS = (1000, 10000, 100000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Measure exact transaction-local SAE delta-cache reuse at '
            '1K/10K/100K durable records.'
        ),
    )
    parser.add_argument('--dsn', required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--server-model-path', type=Path, required=True)
    parser.add_argument(
        '--levels',
        default=','.join(str(level) for level in DEFAULT_LEVELS),
    )
    parser.add_argument('--insert-batch-size', type=int, default=1000)
    parser.add_argument('--query-runs', type=int, default=100)
    parser.add_argument(
        '--local-cache-max-records',
        type=int,
        default=200000,
    )
    parser.add_argument(
        '--local-cache-max-bytes',
        type=int,
        default=1024 * 1024 * 1024,
    )
    parser.add_argument(
        '--max-repeated-query-memory-growth-bytes',
        type=int,
        default=16 * 1024 * 1024,
    )
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(math.ceil(len(ordered) * fraction) - 1, 0)
    return ordered[index]


def local_cache_stats(
    connection: psycopg.Connection[Any],
) -> dict[str, int]:
    state = cache_state(connection, INDEX_NAME)
    return {
        'entries': raw_state_integer(state, 'local_delta_cache_entries'),
        'retained_bytes': raw_state_integer(
            state,
            'local_delta_cache_retained_bytes',
        ),
        'hits': raw_state_integer(state, 'local_delta_cache_hits'),
        'builds': raw_state_integer(state, 'local_delta_cache_builds'),
        'evictions': raw_state_integer(
            state,
            'local_delta_cache_evictions',
        ),
    }


def backend_memory_bytes(
    connection: psycopg.Connection[Any],
) -> int:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT COALESCE(sum(total_bytes), 0)::int8 '
            'FROM pg_backend_memory_contexts'
        )
        return int(cursor.fetchone()[0])


def acquire_maintenance_gate(
    dsn: str,
) -> psycopg.Connection[Any]:
    connection = psycopg.connect(dsn, autocommit=True)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_try_maintenance_lock(%s::regclass)',
                (INDEX_NAME,),
            )
            if cursor.fetchone()[0] is True:
                return connection
        time.sleep(0.02)
    connection.close()
    raise AssertionError('could not acquire the maintenance test gate')


def release_maintenance_gate(
    connection: psycopg.Connection[Any],
) -> None:
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_index_maintenance_unlock(%s::regclass)',
                (INDEX_NAME,),
            )
    finally:
        connection.close()


def run_unchanged_queries(
    connection: psycopg.Connection[Any],
    runs: int,
) -> tuple[list[tuple[str, float]], dict[str, float], int, int]:
    started = time.perf_counter()
    rows = query_rows(connection, oracle=False)
    first_query_ms = (time.perf_counter() - started) * 1000.0
    memory_after_build = backend_memory_bytes(connection)
    samples: list[float] = []
    for _ in range(runs - 1):
        query_started = time.perf_counter()
        current = query_rows(connection, oracle=False)
        samples.append((time.perf_counter() - query_started) * 1000.0)
        if not rows_match(rows, current):
            raise AssertionError('unchanged local-cache query result changed')
    memory_after_reuse = backend_memory_bytes(connection)
    return (
        rows,
        {
            'first_query_ms': round(first_query_ms, 3),
            'reuse_median_ms': round(statistics.median(samples), 3),
            'reuse_p95_ms': round(percentile(samples, 0.95), 3),
        },
        memory_after_build,
        memory_after_reuse,
    )


def begin_capacity_transaction(
    connection: psycopg.Connection[Any],
    args: argparse.Namespace,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute('BEGIN ISOLATION LEVEL REPEATABLE READ')
        cursor.execute(
            "SELECT set_config("
            "'ii42.sae_local_delta_cache_max_records', %s, true)",
            (str(args.local_cache_max_records),),
        )
        cursor.execute(
            "SELECT set_config("
            "'ii42.sae_local_delta_cache_max_bytes', %s, true)",
            (str(args.local_cache_max_bytes),),
        )


def insert_local(
    connection: psycopg.Connection[Any],
    row_id: int,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            f'INSERT INTO {SCHEMA}.docs (id, body) VALUES (%s, %s)',
            (
                row_id,
                'semantic retrieval database evidence '
                f'transaction local capacity {abs(row_id)}',
            ),
        )


def observe_level(
    connection: psycopg.Connection[Any],
    level: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    baseline_stats = local_cache_stats(connection)
    memory_before = backend_memory_bytes(connection)
    begin_capacity_transaction(connection, args)
    insert_local(connection, -(level * 10 + 1))

    first_rows, first_latency, first_memory, first_reuse_memory = (
        run_unchanged_queries(connection, args.query_runs)
    )
    first_oracle = query_rows(connection, oracle=True)
    first_stats = local_cache_stats(connection)

    insert_local(connection, -(level * 10 + 2))
    second_rows, second_latency, second_memory, second_reuse_memory = (
        run_unchanged_queries(connection, args.query_runs)
    )
    second_oracle = query_rows(connection, oracle=True)
    second_stats = local_cache_stats(connection)
    with connection.cursor() as cursor:
        cursor.execute('COMMIT')
    after_commit_stats = local_cache_stats(connection)
    memory_after_commit = backend_memory_bytes(connection)

    return {
        'prefix_records': level,
        'query_runs_per_identity': args.query_runs,
        'first_oracle_exact': rows_match(first_rows, first_oracle),
        'second_oracle_exact': rows_match(second_rows, second_oracle),
        'first_result_count': len(first_rows),
        'second_result_count': len(second_rows),
        'first_latency': first_latency,
        'second_latency': second_latency,
        'baseline_stats': baseline_stats,
        'first_stats': first_stats,
        'second_stats': second_stats,
        'after_commit_stats': after_commit_stats,
        'memory_before_bytes': memory_before,
        'memory_after_first_build_bytes': first_memory,
        'memory_after_first_reuse_bytes': first_reuse_memory,
        'memory_after_second_build_bytes': second_memory,
        'memory_after_second_reuse_bytes': second_reuse_memory,
        'memory_after_commit_bytes': memory_after_commit,
        'first_reuse_memory_growth_bytes': max(
            first_reuse_memory - first_memory,
            0,
        ),
        'second_reuse_memory_growth_bytes': max(
            second_reuse_memory - second_memory,
            0,
        ),
    }


def overflow_probe(
    connection: psycopg.Connection[Any],
    current_records: int,
) -> dict[str, Any]:
    before = local_cache_stats(connection)
    error_state: dict[str, str] = {}
    with connection.cursor() as cursor:
        cursor.execute('BEGIN ISOLATION LEVEL REPEATABLE READ')
        cursor.execute(
            "SELECT set_config("
            "'ii42.sae_local_delta_cache_max_records', %s, true)",
            (str(current_records),),
        )
    insert_local(connection, -(current_records * 10 + 9))
    try:
        query_rows(connection, oracle=False)
    except psycopg.errors.ProgramLimitExceeded as error:
        error_state = {
            'sqlstate': str(error.sqlstate),
            'message': str(error).splitlines()[0],
        }
    with connection.cursor() as cursor:
        cursor.execute('ROLLBACK')
    after = local_cache_stats(connection)
    return {
        'configured_max_records': current_records,
        'error': error_state,
        'before_stats': before,
        'after_stats': after,
        'passed': (
            error_state.get('sqlstate') == '54000' and
            after['entries'] == 0 and
            after['retained_bytes'] == 0
        ),
    }


def evaluate(
    observations: list[dict[str, Any]],
    overflow: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    failures: list[str] = []
    for observation in observations:
        level = observation['prefix_records']
        baseline = observation['baseline_stats']
        first = observation['first_stats']
        second = observation['second_stats']
        after = observation['after_commit_stats']
        expected_hits = args.query_runs - 1
        if not observation['first_oracle_exact']:
            failures.append(f'{level}: first identity differs from oracle')
        if not observation['second_oracle_exact']:
            failures.append(f'{level}: second identity differs from oracle')
        if (
            first['builds'] - baseline['builds'] != 1 or
            first['hits'] - baseline['hits'] != expected_hits
        ):
            failures.append(f'{level}: unchanged searches did not reuse once')
        if (
            second['builds'] - first['builds'] != 1 or
            second['hits'] - first['hits'] != expected_hits
        ):
            failures.append(f'{level}: DML did not force one exact rebuild')
        if after['entries'] != 0 or after['retained_bytes'] != 0:
            failures.append(f'{level}: commit retained private cache state')
        if first['retained_bytes'] > args.local_cache_max_bytes:
            failures.append(f'{level}: first view exceeded byte budget')
        if second['retained_bytes'] > args.local_cache_max_bytes:
            failures.append(f'{level}: second view exceeded byte budget')
        if (
            observation['first_reuse_memory_growth_bytes'] >
            args.max_repeated_query_memory_growth_bytes
        ):
            failures.append(f'{level}: first reuse retained excess memory')
        if (
            observation['second_reuse_memory_growth_bytes'] >
            args.max_repeated_query_memory_growth_bytes
        ):
            failures.append(f'{level}: second reuse retained excess memory')
    if not overflow['passed']:
        failures.append('oversized local view did not fail deterministically')
    return {'failures': failures, 'passed': not failures}


def main() -> int:
    args = parse_args()
    levels = parse_levels(args.levels)
    if args.query_runs < 2 or args.insert_batch_size <= 0:
        raise ValueError('query-runs must be >= 2 and batch size positive')
    if levels[-1] + 2 > args.local_cache_max_records:
        raise ValueError('record budget must cover the largest test identity')
    if not (args.model_path / 'manifest.json').is_file():
        raise FileNotFoundError(f'model checkout is missing: {args.model_path}')

    setup_connection = psycopg.connect(args.dsn, autocommit=True)
    transaction_connection = psycopg.connect(args.dsn, autocommit=True)
    maintenance_gate: psycopg.Connection[Any] | None = None
    observations: list[dict[str, Any]] = []
    current_records = 0
    next_row_id = 0
    try:
        setup(setup_connection, args.server_model_path)
        maintenance_gate = acquire_maintenance_gate(args.dsn)
        for level in levels:
            required = level - current_records
            if required < 0:
                raise AssertionError('capacity levels overlap probe records')
            append_range(
                setup_connection,
                next_row_id,
                next_row_id + required,
                args.insert_batch_size,
            )
            next_row_id += required
            state = cache_state(setup_connection, INDEX_NAME)
            observed_records = raw_state_integer(state, 'delta_records')
            if observed_records != level:
                raise AssertionError(
                    f'expected {level} durable records, got '
                    f'{observed_records}'
                )
            observations.append(
                observe_level(transaction_connection, level, args)
            )
            current_records = level + 2
        overflow = overflow_probe(transaction_connection, current_records)
        gates = evaluate(observations, overflow, args)
        report = {
            'route': 'transaction-local unified-delta cache capacity',
            'external_cluster': True,
            'model': model_identity(args.model_path),
            'server_model_path': str(args.server_model_path),
            'levels': list(levels),
            'query_runs': args.query_runs,
            'local_cache_max_records': args.local_cache_max_records,
            'local_cache_max_bytes': args.local_cache_max_bytes,
            'observations': observations,
            'overflow_probe': overflow,
            'gates': gates,
            'passed': gates['passed'],
        }
    finally:
        if maintenance_gate is not None:
            release_maintenance_gate(maintenance_gate)
        with setup_connection.cursor() as cursor:
            cursor.execute(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE')
        setup_connection.close()
        transaction_connection.close()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
