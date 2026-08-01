#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg

from test_p2_mutable_lifecycle_smoke import (
    cache_state,
    configure_cluster,
    connect,
    run,
    sql_literal,
    start_cluster,
    stop_cluster,
)
from test_unified_delta_incremental_cache import (
    query_rows,
    raw_state_integer,
    rows_match,
    wait_for_current_cache,
)


SCHEMA = 'cap2_incremental'
INDEX_NAME = f'{SCHEMA}.docs_idx'
DEFAULT_LEVELS = (1000, 10000, 100000)
REQUIRED_MODEL_CLUSTER_SETTINGS = (
    'shared_preload_libraries',
    'shared_generation_cache_size',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Measure one-record unified-delta publication over exact '
            '1K/10K/100K compiled prefixes.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument(
        '--server-model-path',
        type=Path,
        help=(
            'Model path visible to an external PostgreSQL server. Defaults '
            'to --model-path for a locally managed temporary cluster.'
        ),
    )
    parser.add_argument(
        '--dsn',
        help=(
            'Connect to a fresh external PostgreSQL cluster instead of '
            'starting a local temporary cluster.'
        ),
    )
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument('--extension-control-dir', type=Path)
    parser.add_argument('--port', type=int, default=55584)
    parser.add_argument(
        '--levels',
        default=','.join(str(level) for level in DEFAULT_LEVELS),
    )
    parser.add_argument('--insert-batch-size', type=int, default=1000)
    parser.add_argument('--query-runs', type=int, default=21)
    parser.add_argument('--samples-per-level', type=int, default=5)
    parser.add_argument(
        '--shared-cache-size',
        default='768MB',
        help='Restart-only shared generation arena used by the test cluster.',
    )
    parser.add_argument(
        '--max-100k-to-1k-ratio',
        type=float,
        default=1.5,
    )
    parser.add_argument('--enforce-gates', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def parse_levels(value: str) -> tuple[int, ...]:
    levels = tuple(sorted({int(item) for item in value.split(',')}))
    if not levels or any(level <= 0 for level in levels):
        raise ValueError('levels must be positive integers')
    return levels


def validate_model_cluster_config(data_dir: Path) -> None:
    config = (data_dir / 'postgresql.conf').read_text(encoding='utf-8')
    missing = [
        setting
        for setting in REQUIRED_MODEL_CLUSTER_SETTINGS
        if setting not in config
    ]
    if missing:
        raise AssertionError(
            'model-backed CAP-2 cluster is missing required settings: '
            f'{missing}'
        )


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(math.ceil(len(ordered) * fraction) - 1, 0)
    return ordered[index]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def model_identity(model_path: Path) -> dict[str, Any]:
    manifest_path = model_path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    return {
        'path': str(model_path),
        'model_id': manifest.get('model_id'),
        'runtime_abi': manifest.get('runtime_abi'),
        'manifest_sha256': sha256_file(manifest_path),
    }


def setup(
    connection: psycopg.Connection[Any],
    model_path: Path,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            CREATE EXTENSION IF NOT EXISTS ii42;
            DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
            CREATE SCHEMA {SCHEMA};
            CREATE TABLE {SCHEMA}.docs (
                id bigint PRIMARY KEY,
                body text NOT NULL
            );
            INSERT INTO {SCHEMA}.docs VALUES
                (-3, 'semantic retrieval baseline database'),
                (-2, 'clinical evidence cardiovascular treatment'),
                (-1, 'astronomy telescope galaxy observation');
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


def append_range(
    connection: psycopg.Connection[Any],
    start: int,
    stop: int,
    batch_size: int,
) -> None:
    current = start
    while current < stop:
        batch_stop = min(current + batch_size, stop)
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                INSERT INTO {SCHEMA}.docs (id, body)
                SELECT ordinal,
                       'semantic retrieval database evidence '
                       || 'capacity token ' || ordinal::text
                FROM generate_series(%s::bigint, %s::bigint) AS ordinal
                """,
                (current, batch_stop - 1),
            )
        current = batch_stop


def clear_shared_cache(connection: psycopg.Connection[Any]) -> None:
    with connection.cursor() as cursor:
        cursor.execute('SELECT ii42_generation_cache_clear()')


def incremental_metrics(state: dict[str, Any]) -> dict[str, int]:
    return {
        'publishes': raw_state_integer(
            state,
            'shared_preload_unified_delta_incremental_publishes',
        ),
        'records': raw_state_integer(
            state,
            'shared_preload_unified_delta_incremental_records',
        ),
        'bytes': raw_state_integer(
            state,
            'shared_preload_unified_delta_incremental_bytes',
        ),
        'timing_samples': raw_state_integer(
            state,
            'shared_preload_unified_delta_incremental_timing_samples',
        ),
        'last_publish_us': raw_state_integer(
            state,
            'shared_preload_unified_delta_incremental_last_publish_us',
        ),
        'max_publish_us': raw_state_integer(
            state,
            'shared_preload_unified_delta_incremental_max_publish_us',
        ),
        'last_append_lock_us': raw_state_integer(
            state,
            'shared_preload_unified_delta_incremental_last_append_lock_us',
        ),
        'max_append_lock_us': raw_state_integer(
            state,
            'shared_preload_unified_delta_incremental_max_append_lock_us',
        ),
    }


def query_latency(
    connection: psycopg.Connection[Any],
    runs: int,
) -> dict[str, float]:
    samples: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        query_rows(connection, oracle=False)
        samples.append((time.perf_counter() - started) * 1000.0)
    return {
        'runs': float(runs),
        'median_ms': round(statistics.median(samples), 3),
        'p95_ms': round(percentile(samples, 0.95), 3),
        'max_ms': round(max(samples), 3),
    }


def prepare_exact_prefix(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    clear_shared_cache(connection)
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_generation_cache_preload(%s::regclass)',
            (INDEX_NAME,),
        )
        preload_state = str(cursor.fetchone()[0])
    if 'shared_unified_delta_cache_current=true' not in preload_state:
        raise AssertionError(
            'explicit prefix preload did not publish the current delta: '
            f'{preload_state}'
        )
    state = wait_for_current_cache(connection, timeout_seconds=120.0)
    chain_depth = raw_state_integer(
        state,
        'shared_preload_unified_delta_current_chain_depth',
    )
    if chain_depth != 1:
        raise AssertionError(
            'clean prefix publication did not produce chain depth one: '
            f'{state["raw_state"]}'
        )
    return state


def observe_one_append(
    connection: psycopg.Connection[Any],
    ordinal: int,
    query_runs: int,
    sample_count: int,
) -> dict[str, Any]:
    before_state = prepare_exact_prefix(connection)
    before = incremental_metrics(before_state)
    delta_records_before = raw_state_integer(
        before_state,
        'delta_records',
    )
    append_samples: list[float] = []
    publish_samples: list[int] = []
    append_lock_samples: list[int] = []
    per_append_exact = True
    oracle_exact = True
    after_state = before_state
    after = before
    normal_rows: list[tuple[str, float]] = []
    for offset in range(sample_count):
        sample_before = incremental_metrics(after_state)
        append_started = time.perf_counter()
        append_range(
            connection,
            ordinal + offset,
            ordinal + offset + 1,
            1,
        )
        append_samples.append(
            (time.perf_counter() - append_started) * 1000.0
        )
        after_state = wait_for_current_cache(
            connection,
            timeout_seconds=120.0,
        )
        after = incremental_metrics(after_state)
        publish_samples.append(after['last_publish_us'])
        append_lock_samples.append(after['last_append_lock_us'])
        per_append_exact = per_append_exact and (
            after['publishes'] - sample_before['publishes'] == 1 and
            after['records'] - sample_before['records'] == 1 and
            after['timing_samples'] -
            sample_before['timing_samples'] == 1
        )
        normal_rows = query_rows(connection, oracle=False)
        oracle_rows = query_rows(connection, oracle=True)
        oracle_exact = oracle_exact and rows_match(normal_rows, oracle_rows)
    delta_records_after = raw_state_integer(after_state, 'delta_records')

    return {
        'samples': sample_count,
        'append_ms': round(statistics.median(append_samples), 3),
        'append_p95_ms': round(percentile(append_samples, 0.95), 3),
        'delta_records_before': delta_records_before,
        'delta_records_after': delta_records_after,
        'incremental_publish_delta': (
            after['publishes'] - before['publishes']
        ),
        'incremental_record_delta': (
            after['records'] - before['records']
        ),
        'timing_sample_delta': (
            after['timing_samples'] - before['timing_samples']
        ),
        'per_append_incremental_exact': per_append_exact,
        'publish_us': statistics.median(publish_samples),
        'publish_p95_us': percentile(publish_samples, 0.95),
        'publish_us_samples': publish_samples,
        'append_lock_us': statistics.median(append_lock_samples),
        'append_lock_p95_us': percentile(append_lock_samples, 0.95),
        'append_lock_us_samples': append_lock_samples,
        'chain_depth': raw_state_integer(
            after_state,
            'shared_preload_unified_delta_current_chain_depth',
        ),
        'segment_records': raw_state_integer(
            after_state,
            'shared_preload_unified_delta_current_segment_records',
        ),
        'segment_bytes': raw_state_integer(
            after_state,
            'shared_preload_unified_delta_current_segment_bytes',
        ),
        'oracle_exact': oracle_exact,
        'result_count': len(normal_rows),
        'query_latency': query_latency(connection, query_runs),
    }


def ratio(numerator: float, denominator: float) -> float:
    return max(numerator, 1.0) / max(denominator, 1.0)


def evaluate_gates(
    observations: list[dict[str, Any]],
    max_ratio: float,
    enforce: bool,
) -> dict[str, Any]:
    failures: list[str] = []
    for observation in observations:
        level = observation['prefix_records']
        if observation['delta_records_before'] != level:
            failures.append(
                f'{level}: prefix record count does not match level'
            )
        if observation['delta_records_after'] != (
            level + observation['samples']
        ):
            failures.append(
                f'{level}: append samples changed the wrong record count'
            )
        if (
            observation['incremental_publish_delta'] !=
            observation['samples']
        ):
            failures.append(
                f'{level}: append samples did not each publish a segment'
            )
        if (
            observation['incremental_record_delta'] !=
            observation['samples']
        ):
            failures.append(
                f'{level}: incremental segments contain the wrong records'
            )
        if observation['timing_sample_delta'] != observation['samples']:
            failures.append(
                f'{level}: incremental timing sample count is wrong'
            )
        if observation['chain_depth'] != observation['samples'] + 1:
            failures.append(
                f'{level}: incremental child chain depth is wrong'
            )
        if not observation['per_append_incremental_exact']:
            failures.append(f'{level}: one append was not tail-only')
        if not observation['oracle_exact']:
            failures.append(f'{level}: native result differs from oracle')

    smallest = observations[0]
    largest = observations[-1]
    publish_ratio = ratio(
        float(largest['publish_us']),
        float(smallest['publish_us']),
    )
    lock_ratio = ratio(
        float(largest['append_lock_us']),
        float(smallest['append_lock_us']),
    )
    if enforce and publish_ratio > max_ratio:
        failures.append(
            f'largest/smallest publish ratio {publish_ratio:.3f} '
            f'exceeds {max_ratio:.3f}'
        )
    if enforce and lock_ratio > max_ratio:
        failures.append(
            f'largest/smallest append-lock ratio {lock_ratio:.3f} '
            f'exceeds {max_ratio:.3f}'
        )
    return {
        'largest_to_smallest_publish_ratio': round(publish_ratio, 4),
        'largest_to_smallest_append_lock_ratio': round(lock_ratio, 4),
        'max_ratio': max_ratio,
        'enforced': enforce,
        'failures': failures,
        'passed': not failures,
    }


def collect_observations(
    connection: psycopg.Connection[Any],
    args: argparse.Namespace,
    levels: tuple[int, ...],
    server_model_path: Path,
) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    setup(connection, server_model_path)
    inserted = 0
    for level in levels:
        append_range(
            connection,
            inserted,
            level,
            args.insert_batch_size,
        )
        inserted = level
        observation = observe_one_append(
            connection,
            inserted,
            args.query_runs,
            args.samples_per_level,
        )
        observation['prefix_records'] = level
        observations.append(observation)
        inserted += args.samples_per_level
    return observations


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    levels = parse_levels(args.levels)
    if (
        args.insert_batch_size <= 0 or
        args.query_runs <= 0 or
        args.samples_per_level <= 0 or
        args.samples_per_level >= 8
    ):
        raise ValueError(
            'insert-batch-size/query-runs must be positive and '
            'samples-per-level must be between 1 and 7'
        )
    if not (args.model_path / 'manifest.json').is_file():
        raise FileNotFoundError(
            f'model checkout is missing: {args.model_path}'
        )
    server_model_path = args.server_model_path or args.model_path

    observations: list[dict[str, Any]] = []
    if args.dsn:
        connection = psycopg.connect(args.dsn, autocommit=True)
        try:
            observations = collect_observations(
                connection,
                args,
                levels,
                server_model_path,
            )
        finally:
            with connection.cursor() as cursor:
                cursor.execute(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE')
            connection.close()
    else:
        initdb = args.pg_bin / 'initdb'
        pg_ctl = args.pg_bin / 'pg_ctl'
        with tempfile.TemporaryDirectory(
            prefix='ii42_cap2_capacity_',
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
            validate_model_cluster_config(data_dir)

            started = False
            connection: psycopg.Connection[Any] | None = None
            try:
                start_cluster(pg_ctl, data_dir, log_path)
                started = True
                connection = connect(socket_dir, args.port)
                observations = collect_observations(
                    connection,
                    args,
                    levels,
                    server_model_path,
                )
            finally:
                if connection is not None:
                    connection.close()
                if started:
                    stop_cluster(pg_ctl, data_dir)

    gates = evaluate_gates(
        observations,
        args.max_100k_to_1k_ratio,
        args.enforce_gates,
    )
    report = {
        'route': 'incremental unified-delta capacity',
        'model': model_identity(args.model_path),
        'server_model_path': str(server_model_path),
        'external_cluster': bool(args.dsn),
        'levels': list(levels),
        'insert_batch_size': args.insert_batch_size,
        'query_runs': args.query_runs,
        'samples_per_level': args.samples_per_level,
        'shared_cache_size': args.shared_cache_size,
        'observations': observations,
        'gates': gates,
        'passed': gates['passed'],
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    return report


def main() -> int:
    args = parse_args()
    report = run_benchmark(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
