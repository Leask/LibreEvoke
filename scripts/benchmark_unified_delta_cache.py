#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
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
DEFAULT_MODEL_PATH = Path(
    '/Volumes/Betty/Tmp/ii42-p2-model-checkouts/'
    'ii42_p2_p22_nfcorpus_v2_smoke'
)
DEFAULT_LEVELS = (0, 1, 32, 256, 1000)
QUERY = 'obsidian hummingbird quantum relay exact sentinel'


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
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--port', type=int, default=55448)
    parser.add_argument('--base-docs', type=int, default=256)
    parser.add_argument(
        '--levels',
        default=','.join(str(level) for level in DEFAULT_LEVELS),
    )
    parser.add_argument('--warm-runs', type=int, default=7)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--concurrency', type=int, default=32)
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
                'INSERT INTO delta_bench.docs (id, body) VALUES (%s, %s)',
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
    insert_documents(connection, 'base', 0, base_docs)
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
        cursor.execute('SELECT ii42_generation_cache_clear()')
        cursor.execute(
            '''
            DROP SCHEMA delta_bench CASCADE;
            CREATE SCHEMA delta_bench;
            CREATE TABLE delta_bench.docs (
                id text PRIMARY KEY,
                body text NOT NULL
            );
            '''
        )
    insert_documents(connection, 'base', 0, base_docs)
    insert_documents(connection, 'delta', 0, delta_docs)
    threshold = max(delta_docs + 1, 1001)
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


def query_atoms(
    connection: psycopg.Connection[Any],
) -> tuple[list[int], list[float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            SELECT ii42_encode_text_internal(
                'delta_bench.docs_idx'::regclass,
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
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    with connection.cursor() as cursor:
        cursor.execute(
            '''
            WITH result AS MATERIALIZED (
                SELECT *
                FROM ii42_index_semantic_query_internal(
                    'delta_bench.docs_idx'::regclass,
                    %s::int4[],
                    %s::real[],
                    %s
                )
            ),
            rows AS (
                SELECT
                    result.rank,
                    source.id,
                    result.score
                FROM result
                JOIN delta_bench.docs AS source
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
                    '{}'::jsonb
                )
            )
            ''',
            (atoms, weights, top_k),
        )
        payload = cursor.fetchone()[0]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return payload, elapsed_ms


def status(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT ii42_index_status('delta_bench.docs_idx'::regclass)"
        )
        return cursor.fetchone()[0]


def cache_state(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT ii42_generation_cache_state_json("
            "'delta_bench.docs_idx'::regclass)"
        )
        return cursor.fetchone()[0]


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
) -> dict[str, Any]:
    before_memory = backend_memory_bytes(connection)
    cold_payload, cold_ms = query_once(
        connection,
        atoms,
        weights,
        top_k,
    )
    warm_latencies: list[float] = []
    warm_payload = cold_payload
    for _ in range(warm_runs):
        warm_payload, elapsed_ms = query_once(
            connection,
            atoms,
            weights,
            top_k,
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


def check_expectations(
    levels: list[dict[str, Any]],
    concurrency: dict[str, Any] | None,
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
        if shared.get('unified_delta_cache_entries') != 1:
            failures.append(
                'concurrent queries did not converge to one shared cache'
            )
        if shared.get('unified_delta_cache_current') is not True:
            failures.append('concurrent shared delta cache is not current')
        if shared.get('unified_delta_cache_loading') is not False:
            failures.append('concurrent shared delta cache is still loading')
    return failures


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    levels = parse_levels(args.levels)
    if args.base_docs <= 0 or args.warm_runs <= 0 or args.top_k <= 0:
        raise ValueError('base-docs, warm-runs, and top-k must be positive')
    if not (args.model_path / 'manifest.json').is_file():
        raise FileNotFoundError(
            f'model checkout is missing: {args.model_path}'
        )

    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'
    results: list[dict[str, Any]] = []
    concurrency_result: dict[str, Any] | None = None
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
        configure_cluster(data_dir, socket_dir, args.port)
        started = False
        connection: psycopg.Connection[Any] | None = None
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
            setup(
                connection,
                args.model_path,
                args.base_docs,
                levels[-1],
            )
            atoms, weights = query_atoms(connection)
            previous = 0
            for level in levels:
                insert_documents(connection, 'delta', previous, level)
                current_status = status(connection)
                benchmark = benchmark_level(
                    connection,
                    atoms,
                    weights,
                    args.top_k,
                    args.warm_runs,
                )
                results.append({
                    'delta_documents': level,
                    'delta_records': int(
                        current_status['details']['delta_records']
                    ),
                    'benchmark': benchmark,
                    'cache_state': cache_state(connection),
                })
                previous = level
            if levels[-1] > 0 and args.concurrency > 0:
                concurrency_result = concurrent_cache_probe(
                    socket_dir,
                    args.port,
                    atoms,
                    weights,
                    args.top_k,
                    args.concurrency,
                )
            for result in results:
                level = result['delta_documents']
                setup_compacted(
                    connection,
                    args.model_path,
                    args.base_docs,
                    level,
                )
                compact_atoms, compact_weights = query_atoms(connection)
                compacted = benchmark_level(
                    connection,
                    compact_atoms,
                    compact_weights,
                    args.top_k,
                    args.warm_runs,
                )
                delta_p95 = result['benchmark']['warm_p95_ms']
                compacted_p95 = compacted['warm_p95_ms']
                result['compacted'] = {
                    'documents': args.base_docs + level,
                    'benchmark': compacted,
                    'exact_comparison': compare_rows(
                        result['benchmark']['rows'],
                        compacted['rows'],
                    ),
                    'delta_to_compacted_p95_ratio': round(
                        delta_p95 / compacted_p95,
                        4,
                    ),
                }
        finally:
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
        args.expect_full_overlay,
        args.expect_delta_cache,
    )
    report = {
        'route': 'unified SAE delta query benchmark',
        'model_path': str(args.model_path),
        'base_documents': args.base_docs,
        'levels': list(levels),
        'warm_runs': args.warm_runs,
        'top_k': args.top_k,
        'concurrency': concurrency_result,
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
