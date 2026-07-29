#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEVELS = (0, 1, 32, 256, 1000)
QUERY = 'obsidian hummingbird quantum relay exact sentinel'
LIVE_SCHEMA = 'delta_bench'
REFERENCE_SCHEMA = 'delta_reference'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint_paths(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(root)
        digest.update(str(relative).encode('utf-8'))
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def command_output(command: list[str]) -> str:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            f'{" ".join(command)} failed: {detail or "unknown error"}'
        )
    return result.stdout.strip()


def host_snapshot() -> dict[str, Any]:
    load_1m, load_5m, load_15m = os.getloadavg()
    return {
        'platform': platform.platform(),
        'machine': platform.machine(),
        'logical_cpus': os.cpu_count(),
        'load_average': {
            '1m': round(load_1m, 3),
            '5m': round(load_5m, 3),
            '15m': round(load_15m, 3),
        },
    }


def source_identity() -> dict[str, Any]:
    source_paths = [
        REPO_ROOT / 'Makefile',
        REPO_ROOT / 'ii42.control',
        Path(__file__).resolve(),
        *sorted((REPO_ROOT / 'src').glob('**/*.[ch]')),
        *sorted((REPO_ROOT / 'sql').glob('*.sql')),
    ]
    missing = [str(path) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f'source identity inputs are missing: {", ".join(missing)}'
        )

    status = command_output([
        'git',
        'status',
        '--porcelain',
        '--untracked-files=normal',
    ])
    diff = subprocess.run(
        ['git', 'diff', '--binary', 'HEAD'],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    ).stdout
    return {
        'commit': command_output(['git', 'rev-parse', 'HEAD']),
        'tree': 'clean' if not status else 'dirty',
        'tracked_diff_sha256': hashlib.sha256(diff).hexdigest(),
        'product_source_sha256': fingerprint_paths(
            source_paths,
            REPO_ROOT,
        ),
        'identity_inputs': len(source_paths),
    }


def installed_extension_identity(pg_bin: Path) -> dict[str, Any]:
    pg_config = pg_bin / 'pg_config'
    pkglibdir = Path(command_output([
        str(pg_config),
        '--pkglibdir',
    ]))
    extension_dir = Path(command_output([
        str(pg_config),
        '--sharedir',
    ])) / 'extension'
    artifacts = [
        path
        for path in (
            pkglibdir / 'ii42.dylib',
            pkglibdir / 'ii42.so',
        )
        if path.is_file()
    ]
    control_path = extension_dir / 'ii42.control'
    if control_path.is_file():
        artifacts.append(control_path)
    artifacts.extend(sorted(extension_dir.glob('ii42--*.sql')))
    if not artifacts:
        raise FileNotFoundError(
            f'installed ii42 artifacts are missing for {pg_config}'
        )

    rows = [
        {
            'path': str(path),
            'size': path.stat().st_size,
            'sha256': sha256_file(path),
        }
        for path in artifacts
    ]
    fingerprint = hashlib.sha256(
        json.dumps(
            rows,
            sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8')
    ).hexdigest()
    return {
        'pg_config': str(pg_config),
        'postgresql_version': command_output([
            str(pg_config),
            '--version',
        ]),
        'artifacts': rows,
        'fingerprint': fingerprint,
    }


def model_identity(model_path: Path) -> dict[str, Any]:
    manifest_path = model_path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    rows: list[dict[str, Any]] = []
    for name, artifact in sorted(manifest.get('artifacts', {}).items()):
        path = model_path / artifact['path']
        if not path.is_file():
            raise FileNotFoundError(
                f'model artifact is missing: {name}: {path}'
            )
        actual = sha256_file(path)
        expected = artifact['sha256']
        if actual != expected:
            raise ValueError(
                f'model artifact checksum mismatch: {name}: '
                f'{actual} != {expected}'
            )
        rows.append({
            'name': name,
            'path': artifact['path'],
            'size': path.stat().st_size,
            'sha256': actual,
        })
    return {
        'path': str(model_path),
        'model_id': manifest.get('model_id'),
        'manifest_sha256': sha256_file(manifest_path),
        'artifacts': rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Benchmark the unified SAE delta query path against a fixed '
            'full-overlay correctness oracle.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--port', type=int, default=55448)
    parser.add_argument('--base-docs', type=int, default=256)
    parser.add_argument(
        '--levels',
        default=','.join(str(level) for level in DEFAULT_LEVELS),
    )
    parser.add_argument('--warm-runs', type=int, default=7)
    parser.add_argument(
        '--performance-trials',
        type=int,
        default=1,
        help=(
            'Independent warm-run groups; reported latency is the median '
            'of their p50 and p95 values.'
        ),
    )
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--concurrency', type=int, default=32)
    parser.add_argument('--skip-restart-probe', action='store_true')
    parser.add_argument(
        '--enforce-performance-gates',
        action='store_true',
        help='Require the production 101-run latency acceptance thresholds.',
    )
    parser.add_argument(
        '--full-overlay-baseline',
        type=Path,
        help='Full-overlay JSON used by the 10x speedup acceptance gate.',
    )
    parser.add_argument('--output', type=Path)
    expectation = parser.add_mutually_exclusive_group()
    expectation.add_argument('--expect-full-overlay', action='store_true')
    expectation.add_argument('--expect-delta-cache', action='store_true')
    return parser.parse_args()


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
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        result.check_returncode()


def parse_levels(value: str) -> tuple[int, ...]:
    levels = tuple(sorted({int(item) for item in value.split(',')}))
    if not levels or levels[0] != 0 or any(level < 0 for level in levels):
        raise ValueError('levels must be non-negative and include zero')
    return levels


def configure_cluster(
    data_dir: Path,
    socket_dir: Path,
    port: int,
) -> None:
    config = data_dir / 'postgresql.conf'
    with config.open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        handle.write("listen_addresses = ''\n")
        handle.write(f"unix_socket_directories = '{socket_dir}'\n")
        handle.write(f'port = {port}\n')
        handle.write('max_worker_processes = 16\n')
        handle.write("ii42.maintenance_timer_interval_ms = '100ms'\n")
        handle.write("ii42.shared_generation_cache_size = '256MB'\n")


def connect(
    socket_dir: Path,
    port: int,
) -> psycopg.Connection[Any]:
    return psycopg.connect(
        dbname='postgres',
        user='postgres',
        host=str(socket_dir),
        port=port,
        autocommit=True,
    )


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(math.ceil(len(ordered) * fraction) - 1, 0)
    return ordered[index]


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
    schema_name: str,
    prefix: str,
    start: int,
    stop: int,
) -> None:
    if stop <= start:
        return
    rows = [
        (
            f'{prefix}-{ordinal}',
            document_body(prefix, ordinal),
        )
        for ordinal in range(start, stop)
    ]
    with connection.transaction():
        with connection.cursor() as cursor:
            cursor.executemany(
                sql.SQL(
                    'INSERT INTO {}.docs (id, body) VALUES (%s, %s)'
                ).format(sql.Identifier(schema_name)),
                rows,
            )


def setup(
    connection: psycopg.Connection[Any],
    model_path: Path,
    base_docs: int,
    max_delta: int,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            CREATE EXTENSION ii42;
            CREATE SCHEMA delta_bench;
            CREATE TABLE delta_bench.docs (
                id text PRIMARY KEY,
                body text NOT NULL
            );
            '''
        )
    insert_documents(connection, LIVE_SCHEMA, 'base', 0, base_docs)
    threshold = max(max_delta + 1, 1001)
    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL(
                '''
            CREATE INDEX docs_idx
            ON delta_bench.docs
            USING ii42 (body)
            WITH (
                sae = true,
                model_path = {},
                consistency = eventual,
                auto_rebuild_threshold = {}
            )
            '''
            ).format(
                sql.Literal(str(model_path)),
                sql.Literal(threshold),
            )
        )


def setup_compacted(
    connection: psycopg.Connection[Any],
    model_path: Path,
    base_docs: int,
    delta_docs: int,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL(
                '''
                DROP SCHEMA IF EXISTS {} CASCADE;
                CREATE SCHEMA {};
                CREATE TABLE {}.docs (
                    id text PRIMARY KEY,
                    body text NOT NULL
                );
                '''
            ).format(
                sql.Identifier(REFERENCE_SCHEMA),
                sql.Identifier(REFERENCE_SCHEMA),
                sql.Identifier(REFERENCE_SCHEMA),
            )
        )
    insert_documents(
        connection,
        REFERENCE_SCHEMA,
        'base',
        0,
        base_docs,
    )
    insert_documents(
        connection,
        REFERENCE_SCHEMA,
        'delta',
        0,
        delta_docs,
    )
    threshold = max(delta_docs + 1, 1001)
    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL(
                '''
            CREATE INDEX docs_idx
            ON {}.docs
            USING ii42 (body)
            WITH (
                sae = true,
                model_path = {},
                consistency = eventual,
                auto_rebuild_threshold = {}
            )
            '''
            ).format(
                sql.Identifier(REFERENCE_SCHEMA),
                sql.Literal(str(model_path)),
                sql.Literal(threshold),
            )
        )


def query_atoms(
    connection: psycopg.Connection[Any],
    schema_name: str = LIVE_SCHEMA,
) -> tuple[list[int], list[float]]:
    index_name = f'{schema_name}.docs_idx'
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            SELECT ii42_encode_text_internal(
                %s::regclass,
                %s
            )
            ''',
            (index_name, QUERY),
        )
        encoded = cursor.fetchone()[0]
    return (
        [int(value) for value in encoded['atoms']],
        [float(value) for value in encoded['weights']],
    )


def backend_memory_bytes(connection: psycopg.Connection[Any]) -> int:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT COALESCE(sum(total_bytes), 0)::int8 '
            'FROM pg_backend_memory_contexts'
        )
        return int(cursor.fetchone()[0])


def query_once(
    connection: psycopg.Connection[Any],
    atoms: list[int],
    weights: list[float],
    top_k: int,
    schema_name: str = LIVE_SCHEMA,
) -> tuple[dict[str, Any], float]:
    index_name = f'{schema_name}.docs_idx'
    started = time.perf_counter()
    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL(
                '''
            WITH result AS MATERIALIZED (
                SELECT *
                FROM ii42_index_semantic_query_internal(
                    %s::regclass,
                    %s::int4[],
                    %s::real[],
                    %s,
                    ii42_index_generation_signature_internal(%s::regclass)
                )
            ),
            rows AS (
                SELECT
                    result.rank,
                    source.id,
                    result.score
                FROM result
                JOIN {}.docs AS source
                    ON source.ctid = result.ctid
                ORDER BY result.rank
            )
            SELECT jsonb_build_object(
                'rows',
                COALESCE(
                    (
                        SELECT jsonb_agg(
                            jsonb_build_array(id, score)
                            ORDER BY rank
                        )
                        FROM rows
                    ),
                    '[]'::jsonb
                ),
                'trace',
                COALESCE(
                    (
                        SELECT jsonb_build_object(
                            'memory_bytes', memory_bytes,
                            'overlay_full_scan_calls',
                                overlay_full_scan_calls,
                            'overlay_base_docs_scanned',
                                overlay_base_docs_scanned,
                            'overlay_delta_docs_scanned',
                                overlay_delta_docs_scanned,
                            'delta_cache_builds', delta_cache_builds,
                            'delta_cache_hits', delta_cache_hits,
                            'delta_cache_misses', delta_cache_misses,
                            'delta_cache_decoded_postings',
                                delta_cache_decoded_postings,
                            'generator_decoded_postings',
                                generator_decoded_postings,
                            'candidate_postings', candidate_postings,
                            'candidate_docs', candidate_docs,
                            'scored_docs', scored_docs,
                            'rerank_binary_steps',
                                rerank_binary_steps,
                            'rerank_slice_hits',
                                rerank_slice_hits,
                            'rerank_score_terms',
                                rerank_score_terms,
                            'rerank_doc_terms',
                                rerank_doc_terms
                        )
                        FROM result
                        ORDER BY rank
                        LIMIT 1
                    ),
                    jsonb_build_object()
                )
            )
            '''
            ).format(sql.Identifier(schema_name)),
            (index_name, atoms, weights, top_k, index_name),
        )
        payload = cursor.fetchone()[0]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return payload, elapsed_ms


def status(
    connection: psycopg.Connection[Any],
    schema_name: str = LIVE_SCHEMA,
) -> dict[str, Any]:
    index_name = f'{schema_name}.docs_idx'
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_status(%s::regclass)',
            (index_name,),
        )
        return cursor.fetchone()[0]


def cache_state(
    connection: psycopg.Connection[Any],
    schema_name: str = LIVE_SCHEMA,
) -> dict[str, Any]:
    index_name = f'{schema_name}.docs_idx'
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_generation_cache_state_json(%s::regclass)',
            (index_name,),
        )
        return cursor.fetchone()[0]


def wait_for_shared_delta_cache(
    connection: psycopg.Connection[Any],
    timeout_seconds: float = 30.0,
    schema_name: str = LIVE_SCHEMA,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    deadline = started + timeout_seconds
    with connection.cursor() as cursor:
        cursor.execute('SELECT ii42_index_touch_maintenance()')
    while True:
        state = cache_state(connection, schema_name)
        shared = state['shared_preload']
        if (
            shared.get('unified_delta_cache_current') is True
            and shared.get('unified_delta_cache_loading') is False
        ):
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return state, elapsed_ms
        if time.perf_counter() >= deadline:
            raise TimeoutError(
                'background maintenance did not publish the shared '
                'unified delta cache'
            )
        time.sleep(0.05)


def concurrent_cache_probe(
    socket_dir: Path,
    port: int,
    atoms: list[int],
    weights: list[float],
    top_k: int,
    workers: int,
) -> dict[str, Any]:
    control = connect(socket_dir, port)
    try:
        with control.cursor() as cursor:
            cursor.execute('SELECT ii42_generation_cache_clear()')
        before = cache_state(control)
        converged, converge_ms = wait_for_shared_delta_cache(control)
        barrier = threading.Barrier(workers)

        def worker() -> dict[str, Any]:
            connection = connect(socket_dir, port)
            try:
                barrier.wait(timeout=30)
                payload, elapsed_ms = query_once(
                    connection,
                    atoms,
                    weights,
                    top_k,
                )
                return {
                    'elapsed_ms': round(elapsed_ms, 3),
                    'row_digest': row_digest(payload['rows']),
                    'trace': payload['trace'],
                }
            finally:
                connection.close()

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers
        ) as executor:
            rows = list(executor.map(lambda _: worker(), range(workers)))
        after = cache_state(control)
    finally:
        control.close()

    return {
        'workers': workers,
        'before': before,
        'after_background_publish': converged,
        'background_publish_ms': round(converge_ms, 3),
        'after': after,
        'row_digests': sorted({row['row_digest'] for row in rows}),
        'builds': sum(
            int(row['trace'].get('delta_cache_builds', 0))
            for row in rows
        ),
        'hits': sum(
            int(row['trace'].get('delta_cache_hits', 0))
            for row in rows
        ),
        'p50_ms': round(statistics.median(
            row['elapsed_ms'] for row in rows
        ), 3),
        'p95_ms': round(percentile(
            [row['elapsed_ms'] for row in rows],
            0.95,
        ), 3),
    }


def restart_cache_probe(
    connection: psycopg.Connection[Any],
    pg_ctl: Path,
    data_dir: Path,
    log_path: Path,
    socket_dir: Path,
    port: int,
    atoms: list[int],
    weights: list[float],
    top_k: int,
) -> tuple[psycopg.Connection[Any], dict[str, Any]]:
    before_payload, _ = query_once(
        connection,
        atoms,
        weights,
        top_k,
    )
    before_state = cache_state(connection)
    connection.close()
    run([
        str(pg_ctl),
        '-D',
        str(data_dir),
        'stop',
        '-m',
        'fast',
        '-w',
    ])
    run([
        str(pg_ctl),
        '-D',
        str(data_dir),
        '-l',
        str(log_path),
        'start',
        '-w',
    ])
    restarted = connect(socket_dir, port)
    after_restart_state = cache_state(restarted)
    after_background_state, background_ms = wait_for_shared_delta_cache(
        restarted
    )
    cold_payload, cold_ms = query_once(
        restarted,
        atoms,
        weights,
        top_k,
    )
    after_cold_state = cache_state(restarted)
    warm_payload, warm_ms = query_once(
        restarted,
        atoms,
        weights,
        top_k,
    )
    after_warm_state = cache_state(restarted)
    return restarted, {
        'before_restart': before_state,
        'after_restart_before_query': after_restart_state,
        'after_background_publish': after_background_state,
        'background_publish_ms': round(background_ms, 3),
        'after_cold_query': after_cold_state,
        'after_warm_query': after_warm_state,
        'cold_ms': round(cold_ms, 3),
        'warm_ms': round(warm_ms, 3),
        'cold_trace': cold_payload['trace'],
        'warm_trace': warm_payload['trace'],
        'cold_exact_comparison': compare_rows(
            cold_payload['rows'],
            before_payload['rows'],
        ),
        'warm_exact_comparison': compare_rows(
            warm_payload['rows'],
            before_payload['rows'],
        ),
    }


def row_digest(rows: list[list[Any]]) -> str:
    canonical = json.dumps(
        rows,
        ensure_ascii=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def compare_rows(
    actual: list[list[Any]],
    expected: list[list[Any]],
    score_tolerance: float = 1e-6,
) -> dict[str, Any]:
    same_ids = (
        len(actual) == len(expected)
        and all(
            actual_row[0] == expected_row[0]
            for actual_row, expected_row in zip(actual, expected)
        )
    )
    max_score_delta = 0.0
    if len(actual) == len(expected):
        max_score_delta = max(
            (
                abs(float(actual_row[1]) - float(expected_row[1]))
                for actual_row, expected_row in zip(actual, expected)
            ),
            default=0.0,
        )
    return {
        'same_ids_and_order': same_ids,
        'max_score_delta': max_score_delta,
        'score_tolerance': score_tolerance,
        'passed': same_ids and max_score_delta <= score_tolerance,
    }


def benchmark_level(
    connection: psycopg.Connection[Any],
    atoms: list[int],
    weights: list[float],
    top_k: int,
    warm_runs: int,
    schema_name: str = LIVE_SCHEMA,
) -> dict[str, Any]:
    before_memory = backend_memory_bytes(connection)
    cold_payload, cold_ms = query_once(
        connection,
        atoms,
        weights,
        top_k,
        schema_name,
    )
    warm_latencies: list[float] = []
    warm_payload = cold_payload
    for _ in range(warm_runs):
        warm_payload, elapsed_ms = query_once(
            connection,
            atoms,
            weights,
            top_k,
            schema_name,
        )
        warm_latencies.append(elapsed_ms)
    after_memory = backend_memory_bytes(connection)
    rows = warm_payload['rows']
    return {
        'cold_ms': round(cold_ms, 3),
        'warm_p50_ms': round(statistics.median(warm_latencies), 3),
        'warm_p95_ms': round(percentile(warm_latencies, 0.95), 3),
        'backend_memory_before': before_memory,
        'backend_memory_after': after_memory,
        'backend_memory_growth': after_memory - before_memory,
        'row_digest': row_digest(rows),
        'rows': rows,
        'trace': warm_payload['trace'],
        'cold_trace': cold_payload['trace'],
    }


def benchmark_paired_level(
    live_connection: psycopg.Connection[Any],
    live_atoms: list[int],
    live_weights: list[float],
    reference_connection: psycopg.Connection[Any],
    reference_atoms: list[int],
    reference_weights: list[float],
    top_k: int,
    warm_runs: int,
    live_first: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    live_before = backend_memory_bytes(live_connection)
    reference_before = backend_memory_bytes(reference_connection)
    if live_first:
        live_cold, live_cold_ms = query_once(
            live_connection,
            live_atoms,
            live_weights,
            top_k,
            LIVE_SCHEMA,
        )
        reference_cold, reference_cold_ms = query_once(
            reference_connection,
            reference_atoms,
            reference_weights,
            top_k,
            REFERENCE_SCHEMA,
        )
    else:
        reference_cold, reference_cold_ms = query_once(
            reference_connection,
            reference_atoms,
            reference_weights,
            top_k,
            REFERENCE_SCHEMA,
        )
        live_cold, live_cold_ms = query_once(
            live_connection,
            live_atoms,
            live_weights,
            top_k,
            LIVE_SCHEMA,
        )

    live_latencies: list[float] = []
    reference_latencies: list[float] = []
    live_payload = live_cold
    reference_payload = reference_cold
    for run_index in range(warm_runs):
        run_live_first = (run_index % 2 == 0) == live_first
        if run_live_first:
            live_payload, live_ms = query_once(
                live_connection,
                live_atoms,
                live_weights,
                top_k,
                LIVE_SCHEMA,
            )
            reference_payload, reference_ms = query_once(
                reference_connection,
                reference_atoms,
                reference_weights,
                top_k,
                REFERENCE_SCHEMA,
            )
        else:
            reference_payload, reference_ms = query_once(
                reference_connection,
                reference_atoms,
                reference_weights,
                top_k,
                REFERENCE_SCHEMA,
            )
            live_payload, live_ms = query_once(
                live_connection,
                live_atoms,
                live_weights,
                top_k,
                LIVE_SCHEMA,
            )
        live_latencies.append(live_ms)
        reference_latencies.append(reference_ms)

    live_after = backend_memory_bytes(live_connection)
    reference_after = backend_memory_bytes(reference_connection)

    def result(
        cold_payload: dict[str, Any],
        cold_ms: float,
        warm_payload: dict[str, Any],
        latencies: list[float],
        memory_before: int,
        memory_after: int,
    ) -> dict[str, Any]:
        rows = warm_payload['rows']
        return {
            'cold_ms': round(cold_ms, 3),
            'warm_p50_ms': round(statistics.median(latencies), 3),
            'warm_p95_ms': round(percentile(latencies, 0.95), 3),
            'backend_memory_before': memory_before,
            'backend_memory_after': memory_after,
            'backend_memory_growth': memory_after - memory_before,
            'row_digest': row_digest(rows),
            'rows': rows,
            'trace': warm_payload['trace'],
            'cold_trace': cold_payload['trace'],
        }

    return (
        result(
            live_cold,
            live_cold_ms,
            live_payload,
            live_latencies,
            live_before,
            live_after,
        ),
        result(
            reference_cold,
            reference_cold_ms,
            reference_payload,
            reference_latencies,
            reference_before,
            reference_after,
        ),
    )


def summarize_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    trial_count = len(trials)

    if trial_count == 0:
        raise ValueError('at least one latency trial is required')
    representative = sorted(
        trials,
        key=lambda trial: trial['warm_p95_ms'],
    )[trial_count // 2].copy()
    representative['warm_p50_ms'] = round(
        statistics.median(
            trial['warm_p50_ms']
            for trial in trials
        ),
        3,
    )
    representative['warm_p95_ms'] = round(
        statistics.median(
            trial['warm_p95_ms']
            for trial in trials
        ),
        3,
    )
    representative['latency_trials'] = [
        {
            'warm_p50_ms': trial['warm_p50_ms'],
            'warm_p95_ms': trial['warm_p95_ms'],
        }
        for trial in trials
    ]
    return representative


def benchmark_trials(
    connection: psycopg.Connection[Any],
    atoms: list[int],
    weights: list[float],
    top_k: int,
    warm_runs: int,
    trial_count: int,
    schema_name: str = LIVE_SCHEMA,
) -> dict[str, Any]:
    return summarize_trials([
        benchmark_level(
            connection,
            atoms,
            weights,
            top_k,
            warm_runs,
            schema_name,
        )
        for _ in range(trial_count)
    ])


def benchmark_paired_trials(
    live_connection: psycopg.Connection[Any],
    live_atoms: list[int],
    live_weights: list[float],
    reference_connection: psycopg.Connection[Any],
    reference_atoms: list[int],
    reference_weights: list[float],
    top_k: int,
    warm_runs: int,
    trial_count: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    live_trials: list[dict[str, Any]] = []
    reference_trials: list[dict[str, Any]] = []

    for trial_index in range(trial_count):
        live_trial, reference_trial = benchmark_paired_level(
            live_connection,
            live_atoms,
            live_weights,
            reference_connection,
            reference_atoms,
            reference_weights,
            top_k,
            warm_runs,
            live_first=trial_index % 2 == 0,
        )
        live_trials.append(live_trial)
        reference_trials.append(reference_trial)

    p50_ratios = [
        live['warm_p50_ms'] / reference['warm_p50_ms']
        for live, reference in zip(live_trials, reference_trials)
    ]
    p95_ratios = [
        live['warm_p95_ms'] / reference['warm_p95_ms']
        for live, reference in zip(live_trials, reference_trials)
    ]
    pairing = {
        'method': (
            'query_interleaved_same_cluster_independent_connections'
        ),
        'p50_ratios': [round(value, 4) for value in p50_ratios],
        'p95_ratios': [round(value, 4) for value in p95_ratios],
        'median_p50_ratio': round(statistics.median(p50_ratios), 4),
        'median_p95_ratio': round(statistics.median(p95_ratios), 4),
    }
    return (
        summarize_trials(live_trials),
        summarize_trials(reference_trials),
        pairing,
    )


def check_expectations(
    levels: list[dict[str, Any]],
    concurrency: dict[str, Any] | None,
    restart: dict[str, Any] | None,
    expect_full_overlay: bool,
    expect_delta_cache: bool,
) -> list[str]:
    failures: list[str] = []
    for row in levels:
        level = row['delta_documents']
        trace = row['benchmark']['trace']
        if level == 0:
            if trace.get('overlay_full_scan_calls', 0) != 0:
                failures.append('delta=0 unexpectedly used full overlay')
            continue
        if expect_full_overlay:
            if trace.get('overlay_full_scan_calls', 0) != 1:
                failures.append(f'delta={level} did not use full overlay')
            if trace.get('overlay_base_docs_scanned', 0) <= 0:
                failures.append(f'delta={level} did not scan base documents')
        if expect_delta_cache:
            if trace.get('overlay_full_scan_calls', 0) != 0:
                failures.append(f'delta={level} still used full overlay')
            if trace.get('overlay_base_docs_scanned', 0) != 0:
                failures.append(f'delta={level} still scanned base documents')
            if (
                trace.get('delta_cache_hits', 0)
                + trace.get('delta_cache_builds', 0)
                <= 0
            ):
                failures.append(f'delta={level} did not use delta cache')
            shared = row['cache_state']['shared_preload']
            if shared.get('unified_delta_cache_entries') != 1:
                failures.append(
                    f'delta={level} does not have one shared delta cache'
                )
            if shared.get('unified_delta_cache_current') is not True:
                failures.append(
                    f'delta={level} shared delta cache is not current'
                )
            if shared.get('unified_delta_cache_loading') is not False:
                failures.append(
                    f'delta={level} shared delta cache is still loading'
                )
            compacted = row.get('compacted')
            if compacted is None:
                failures.append(
                    f'delta={level} does not have a compacted comparison'
                )
                continue
            if not compacted['exact_comparison']['passed']:
                failures.append(
                    f'delta={level} differs from compacted exact results'
                )
    if expect_delta_cache and concurrency is not None:
        shared = concurrency['after']['shared_preload']
        if len(concurrency['row_digests']) != 1:
            failures.append('concurrent delta queries returned different rows')
        published = concurrency[
            'after_background_publish'
        ]['shared_preload']
        if concurrency['builds'] != 0:
            failures.append(
                'foreground concurrent query rebuilt the shared cache'
            )
        if concurrency['hits'] != concurrency['workers']:
            failures.append(
                'concurrent queries did not all attach shared cache'
            )
        if published.get('unified_delta_cache_current') is not True:
            failures.append(
                'background worker did not republish cleared cache'
            )
        if shared.get('unified_delta_cache_entries') != 1:
            failures.append(
                'concurrent queries did not converge to one shared cache'
            )
        if shared.get('unified_delta_cache_current') is not True:
            failures.append('concurrent shared delta cache is not current')
        if shared.get('unified_delta_cache_loading') is not False:
            failures.append(
                'concurrent shared delta cache is still loading'
            )
    if expect_delta_cache and restart is not None:
        before = restart['before_restart']['shared_preload']
        cold_start = restart[
            'after_restart_before_query'
        ]['shared_preload']
        background = restart[
            'after_background_publish'
        ]['shared_preload']
        after_cold = restart['after_cold_query']['shared_preload']
        after_warm = restart['after_warm_query']['shared_preload']
        if before.get('unified_delta_cache_entries') != 1:
            failures.append('restart probe did not begin with one cache')
        cold_entries = cold_start.get('unified_delta_cache_entries')
        cold_current = cold_start.get('unified_delta_cache_current')
        if cold_entries not in (0, 1):
            failures.append(
                'restart initial observation has an invalid cache count'
            )
        if cold_entries == 0 and cold_current is not False:
            failures.append(
                'restart empty initial observation reports a current cache'
            )
        if cold_entries == 1 and cold_current is not True:
            failures.append(
                'restart republished cache is not current'
            )
        if background.get('unified_delta_cache_entries') != 1:
            failures.append(
                'background worker did not republish cache after restart'
            )
        if background.get('unified_delta_cache_current') is not True:
            failures.append(
                'background post-restart delta cache is not current'
            )
        if restart['cold_trace'].get('delta_cache_builds') != 0:
            failures.append('first post-restart query rebuilt cache')
        if restart['cold_trace'].get('delta_cache_hits') != 1:
            failures.append('first post-restart query did not hit cache')
        if restart['warm_trace'].get('delta_cache_hits') != 1:
            failures.append('second post-restart query did not hit cache')
        if after_cold.get('unified_delta_cache_entries') != 1:
            failures.append('first post-restart query changed cache count')
        if after_warm.get('unified_delta_cache_entries') != 1:
            failures.append('post-restart warm query changed cache count')
        if after_warm.get('unified_delta_cache_current') is not True:
            failures.append('post-restart unified delta cache is not current')
        if after_warm.get('unified_delta_cache_loading') is not False:
            failures.append('post-restart unified delta cache is loading')
        if not restart['cold_exact_comparison']['passed']:
            failures.append('first post-restart query changed exact results')
        if not restart['warm_exact_comparison']['passed']:
            failures.append('warm post-restart query changed exact results')
    return failures


def performance_gate_summary(
    levels: list[dict[str, Any]],
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    by_level = {
        int(row['delta_documents']): row
        for row in levels
    }
    maximum = max(by_level)
    small_levels = [
        level
        for level in by_level
        if 1 <= level <= 32
    ]
    base_ratio = by_level[0]['compacted'][
        'delta_to_compacted_p95_ratio'
    ]
    small_ratio = max(
        by_level[level]['compacted']['delta_to_compacted_p95_ratio']
        for level in small_levels
    )
    threshold_ratio = by_level[maximum]['compacted'][
        'delta_to_compacted_p95_ratio'
    ]
    current_p95 = by_level[maximum]['benchmark']['warm_p95_ms']
    baseline_p95: float | None = None
    speedup: float | None = None
    failures: list[str] = []

    if baseline is None:
        failures.append('full-overlay baseline is required')
    else:
        baseline_rows = {
            int(row['delta_documents']): row
            for row in baseline.get('results', [])
        }
        if int(baseline.get('base_documents', -1)) != int(
            levels[0]['compacted']['documents']
        ):
            failures.append('full-overlay baseline base size differs')
        if maximum not in baseline_rows:
            failures.append(
                f'full-overlay baseline has no delta={maximum} row'
            )
        else:
            baseline_p95 = baseline_rows[maximum][
                'benchmark'
            ]['warm_p95_ms']
            speedup = baseline_p95 / current_p95

    if base_ratio > 1.03:
        failures.append(
            f'base-only p95 ratio {base_ratio:.4f} exceeds 1.03'
        )
    if small_ratio > 1.15:
        failures.append(
            f'delta 1-32 p95 ratio {small_ratio:.4f} exceeds 1.15'
        )
    if threshold_ratio > 1.30:
        failures.append(
            f'threshold p95 ratio {threshold_ratio:.4f} exceeds 1.30'
        )
    if speedup is not None and speedup < 10.0:
        failures.append(
            f'threshold p95 speedup {speedup:.4f}x is below 10x'
        )

    return {
        'thresholds': {
            'base_only_max_ratio': 1.03,
            'delta_1_32_max_ratio': 1.15,
            'threshold_max_ratio': 1.30,
            'full_overlay_min_speedup': 10.0,
        },
        'observed': {
            'base_only_ratio': base_ratio,
            'delta_1_32_max_ratio': small_ratio,
            'threshold_ratio': threshold_ratio,
            'threshold_p95_ms': current_p95,
            'full_overlay_threshold_p95_ms': baseline_p95,
            'full_overlay_speedup': (
                round(speedup, 4)
                if speedup is not None
                else None
            ),
        },
        'failures': failures,
        'passed': not failures,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    levels = parse_levels(args.levels)
    if (
        args.base_docs <= 0
        or args.warm_runs <= 0
        or args.performance_trials <= 0
        or args.top_k <= 0
    ):
        raise ValueError(
            'base-docs, warm-runs, performance-trials, and top-k '
            'must be positive'
        )
    if not (args.model_path / 'manifest.json').is_file():
        raise FileNotFoundError(
            f'model checkout is missing: {args.model_path}'
        )
    if args.enforce_performance_gates:
        required_levels = {0, 1, 32}
        if not args.expect_delta_cache:
            raise ValueError(
                'performance gates require --expect-delta-cache'
            )
        if (
            args.base_docs < 4096
            or args.warm_runs < 101
            or args.performance_trials < 3
        ):
            raise ValueError(
                'performance gates require base-docs >= 4096 and '
                'at least 3 trials of 101 warm runs'
            )
        if not required_levels.issubset(levels) or levels[-1] <= 32:
            raise ValueError(
                'performance gates require levels 0, 1, 32, and a '
                'threshold level above 32'
            )
        if args.full_overlay_baseline is None:
            raise ValueError(
                'performance gates require --full-overlay-baseline'
            )
    baseline: dict[str, Any] | None = None
    if args.full_overlay_baseline is not None:
        baseline = json.loads(
            args.full_overlay_baseline.read_text(encoding='utf-8')
        )
    provenance = {
        'source': source_identity(),
        'installed_extension': installed_extension_identity(args.pg_bin),
        'model': model_identity(args.model_path),
        'host_start': host_snapshot(),
    }

    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'
    results: list[dict[str, Any]] = []
    concurrency_result: dict[str, Any] | None = None
    restart_result: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix='ii42_delta_benchmark_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        run([
            str(initdb),
            '-D',
            str(data_dir),
            '-A',
            'trust',
            '-U',
            'postgres',
        ])
        configure_cluster(
            data_dir,
            socket_dir,
            args.port,
        )
        started = False
        connection: psycopg.Connection[Any] | None = None
        reference_connection: psycopg.Connection[Any] | None = None
        try:
            run([
                str(pg_ctl),
                '-D',
                str(data_dir),
                '-l',
                str(log_path),
                'start',
                '-w',
            ])
            started = True
            connection = connect(socket_dir, args.port)
            reference_connection = connect(socket_dir, args.port)
            setup(
                connection,
                args.model_path,
                args.base_docs,
                levels[-1],
            )
            if args.expect_full_overlay:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SET ii42.test_unified_overlay_oracle = 'on'"
                    )
            atoms, weights = query_atoms(connection)
            previous = 0
            for level in levels:
                insert_documents(
                    connection,
                    LIVE_SCHEMA,
                    'delta',
                    previous,
                    level,
                )
                background_publish_ms = 0.0
                if level > 0:
                    _, background_publish_ms = wait_for_shared_delta_cache(
                        connection
                    )
                current_status = status(connection)
                setup_compacted(
                    reference_connection,
                    args.model_path,
                    args.base_docs,
                    level,
                )
                compact_atoms, compact_weights = query_atoms(
                    reference_connection,
                    REFERENCE_SCHEMA,
                )
                benchmark, compacted, pairing = benchmark_paired_trials(
                    connection,
                    atoms,
                    weights,
                    reference_connection,
                    compact_atoms,
                    compact_weights,
                    top_k=args.top_k,
                    warm_runs=args.warm_runs,
                    trial_count=args.performance_trials,
                )
                results.append({
                    'delta_documents': level,
                    'delta_records': int(
                        current_status['details']['delta_records']
                    ),
                    'background_publish_ms': round(
                        background_publish_ms,
                        3,
                    ),
                    'benchmark': benchmark,
                    'cache_state': cache_state(connection),
                    'compacted': {
                        'documents': args.base_docs + level,
                        'benchmark': compacted,
                        'exact_comparison': compare_rows(
                            benchmark['rows'],
                            compacted['rows'],
                        ),
                        'pairing': pairing,
                        'delta_to_compacted_p95_ratio':
                            pairing['median_p95_ratio'],
                    },
                })
                previous = level
            with reference_connection.cursor() as cursor:
                cursor.execute(
                    sql.SQL('DROP SCHEMA {} CASCADE').format(
                        sql.Identifier(REFERENCE_SCHEMA)
                    )
                )
            reference_connection.close()
            reference_connection = None
            if levels[-1] > 0 and args.concurrency > 0:
                concurrency_result = concurrent_cache_probe(
                    socket_dir,
                    args.port,
                    atoms,
                    weights,
                    args.top_k,
                    args.concurrency,
                )
            if (
                levels[-1] > 0
                and args.expect_delta_cache
                and not args.skip_restart_probe
            ):
                connection, restart_result = restart_cache_probe(
                    connection,
                    pg_ctl,
                    data_dir,
                    log_path,
                    socket_dir,
                    args.port,
                    atoms,
                    weights,
                    args.top_k,
                )
        finally:
            if reference_connection is not None:
                reference_connection.close()
            if connection is not None:
                connection.close()
            if started:
                run([
                    str(pg_ctl),
                    '-D',
                    str(data_dir),
                    'stop',
                    '-m',
                    'fast',
                ], check=False)

    failures = check_expectations(
        results,
        concurrency_result,
        restart_result,
        args.expect_full_overlay,
        args.expect_delta_cache,
    )
    performance_gates: dict[str, Any] | None = None
    if args.enforce_performance_gates:
        performance_gates = performance_gate_summary(results, baseline)
        failures.extend(performance_gates['failures'])
    provenance['host_end'] = host_snapshot()
    report = {
        'route': 'unified SAE delta query benchmark',
        'provenance': provenance,
        'base_documents': args.base_docs,
        'levels': list(levels),
        'warm_runs': args.warm_runs,
        'performance_trials': args.performance_trials,
        'top_k': args.top_k,
        'shared_preload': True,
        'shared_cache': True,
        'concurrency': concurrency_result,
        'restart': restart_result,
        'performance_gates': performance_gates,
        'expectation': (
            'delta_cache'
            if args.expect_delta_cache
            else 'full_overlay'
            if args.expect_full_overlay
            else 'observe'
        ),
        'results': results,
        'failures': failures,
        'passed': not failures,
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
