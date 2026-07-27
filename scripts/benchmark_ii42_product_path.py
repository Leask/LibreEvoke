#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psycopg


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PG_BIN = Path('/opt/homebrew/opt/postgresql@18/bin')
DEFAULT_OUTPUT = Path('/Volumes/Betty/Tmp/ii42_product_path_benchmark.json')
DEFAULT_QUERIES = [
    'CUDA graph neural network optimization',
    'policy climate graph retrieval',
    'semantic sparse atom ranking',
    'genomics vaccine trial evidence',
]
RUNTIME_COUNTERS = (
    'requests',
    'successes',
    'failures',
    'runtime_runs',
    'runtime_total_us',
    'encoded_texts',
    'batch_successes',
    'worker_recoveries',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark II-42 BM25 and semantic-enabled index paths.',
    )
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument('--work-dir', type=Path, default=Path('/Volumes/Betty/Tmp'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--port', type=int, default=55452)
    parser.add_argument('--docs', type=int, default=10_000)
    parser.add_argument('--corpus-jsonl', type=Path)
    parser.add_argument('--corpus-limit', type=int)
    parser.add_argument('--repeats', type=int, default=12)
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--shared-cache-mb', type=int, default=512)
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument('--extension-control-dir', type=Path)
    parser.add_argument(
        '--onnxruntime-intra-op-threads',
        type=int,
        default=0,
        help=(
            'CPU intra-op thread cap for the isolated PostgreSQL instance. '
            'Zero preserves the ONNX Runtime default.'
        ),
    )
    parser.add_argument(
        '--model-path',
        type=Path,
        help=(
            'Current P2 runtime ABI v2 semantic model checkout. Required '
            'unless --skip-semantic is used.'
        ),
    )
    parser.add_argument('--skip-semantic', action='store_true')
    parser.add_argument('--keep-pg', action='store_true')
    return parser.parse_args()


def run(
    cmd: list[str | Path],
    *,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [str(item) for item in cmd],
        input=input_text,
        text=True,
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result


def timed(cur: psycopg.Cursor[Any], label: str, sql_text: str, params=()) -> float:
    start = time.perf_counter()
    cur.execute(sql_text, params)
    elapsed = time.perf_counter() - start
    print(f'{label}: {elapsed:.3f}s', flush=True)
    return elapsed


def summarize_ms(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95_index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1))
    return {
        'count': len(ordered),
        'mean_ms': statistics.fmean(ordered),
        'p50_ms': ordered[len(ordered) // 2],
        'p95_ms': ordered[p95_index],
        'min_ms': ordered[0],
        'max_ms': ordered[-1],
    }


def runtime_phase_summary(
    before: dict[str, Any],
    after: dict[str, Any],
    wall_seconds: float,
) -> dict[str, Any]:
    counters = {
        key: int(after.get(key, 0)) - int(before.get(key, 0))
        for key in RUNTIME_COUNTERS
    }
    runs = counters['runtime_runs']
    encoded_texts = counters['encoded_texts']
    runtime_seconds = counters['runtime_total_us'] / 1_000_000.0
    return {
        **counters,
        'wall_seconds': wall_seconds,
        'runtime_seconds': runtime_seconds,
        'non_runtime_seconds': max(0.0, wall_seconds - runtime_seconds),
        'runtime_wall_share': (
            runtime_seconds / wall_seconds if wall_seconds > 0.0 else 0.0
        ),
        'average_batch_size': encoded_texts / runs if runs else 0.0,
        'single_request_execution': runs > 0 and encoded_texts == runs,
        'last_batch_size': int(after.get('last_batch_size', 0)),
        'max_observed_batch_size': int(
            after.get('max_observed_batch_size', 0)
        ),
        'max_supported_batch_size': int(
            after.get('max_supported_batch_size', 1)
        ),
        'runtime_max_us': int(after.get('runtime_max_us', 0)),
    }


def query_latency(
    cur: psycopg.Cursor[Any],
    sql_text: str,
    params: tuple[Any, ...],
    repeats: int,
) -> dict[str, Any]:
    values: list[float] = []
    rows = None
    for _ in range(repeats):
        start = time.perf_counter()
        cur.execute(sql_text, params)
        rows = cur.fetchall()
        values.append((time.perf_counter() - start) * 1000.0)
    summary = summarize_ms(values)
    summary['sample_rows'] = rows[:3] if rows else []
    return summary


def explain(
    cur: psycopg.Cursor[Any],
    sql_text: str,
    params: tuple[Any, ...],
) -> str:
    cur.execute('EXPLAIN (ANALYZE, BUFFERS, VERBOSE) ' + sql_text, params)
    return '\n'.join(row[0] for row in cur.fetchall())


def atom_outputs_match(
    single: dict[str, Any],
    batched: dict[str, Any],
) -> bool:
    if single.get('atoms') != batched.get('atoms'):
        return False
    single_weights = single.get('weights')
    batch_weights = batched.get('weights')
    if not isinstance(single_weights, list) or not isinstance(
        batch_weights,
        list,
    ):
        return False
    if len(single_weights) != len(batch_weights):
        return False
    return all(
        math.isclose(float(left), float(right), rel_tol=1e-5, abs_tol=1e-6)
        for left, right in zip(single_weights, batch_weights, strict=True)
    )


def benchmark_runtime_batch_encoding(
    cur: psycopg.Cursor[Any],
    model_path: Path,
    text_count: int = 64,
) -> dict[str, Any]:
    manifest = json.loads(
        (model_path / 'manifest.json').read_text(encoding='utf-8')
    )
    manifest_batch_size = int(
        manifest.get('runtime_parameters', {}).get('max_batch_size', 32)
    )
    batch_size = max(1, min(32, manifest_batch_size))
    texts = [
        f'{DEFAULT_QUERIES[i % len(DEFAULT_QUERIES)]} document {i}'
        for i in range(text_count)
    ]

    cur.execute('SELECT ii42_runtime_service_status()')
    single_before = cur.fetchone()[0]
    started = time.perf_counter()
    single_results: list[dict[str, Any]] = []
    for text_value in texts:
        cur.execute(
            'SELECT ii42_runtime_service_query_atoms(%s, %s)',
            (str(model_path), text_value),
        )
        single_results.append(cur.fetchone()[0])
    single_seconds = time.perf_counter() - started
    cur.execute('SELECT ii42_runtime_service_status()')
    single_after = cur.fetchone()[0]

    cur.execute('SELECT ii42_runtime_service_status()')
    batch_before = cur.fetchone()[0]
    started = time.perf_counter()
    batch_results: list[dict[str, Any]] = []
    for offset in range(0, len(texts), batch_size):
        cur.execute(
            'SELECT ii42_runtime_service_query_atoms_batch(%s, %s)',
            (str(model_path), texts[offset:offset + batch_size]),
        )
        envelope = cur.fetchone()[0]
        batch_results.extend(envelope['results'])
    batch_seconds = time.perf_counter() - started
    cur.execute('SELECT ii42_runtime_service_status()')
    batch_after = cur.fetchone()[0]

    mismatches = sum(
        not atom_outputs_match(single, batched)
        for single, batched in zip(
            single_results,
            batch_results,
            strict=True,
        )
    )
    return {
        'text_count': text_count,
        'batch_size': batch_size,
        'parity_mismatches': mismatches,
        'single': runtime_phase_summary(
            single_before,
            single_after,
            single_seconds,
        ),
        'batch': runtime_phase_summary(
            batch_before,
            batch_after,
            batch_seconds,
        ),
        'wall_speedup': (
            single_seconds / batch_seconds if batch_seconds > 0.0 else None
        ),
    }


def pick_text(record: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = record.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return None


def load_jsonl_docs(
    cur: psycopg.Cursor[Any],
    path: Path,
    limit: int | None,
) -> dict[str, Any]:
    loaded = 0
    skipped = 0
    started = time.perf_counter()
    copy_sql = 'COPY bench.docs (id, title, body) FROM STDIN'
    with path.open('r', encoding='utf-8') as handle:
        with cur.copy(copy_sql) as copy:
            for line_no, line in enumerate(handle, start=1):
                if limit is not None and loaded >= limit:
                    break
                stripped = line.strip()
                if not stripped:
                    skipped += 1
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f'invalid JSONL at {path}:{line_no}: {exc}'
                    ) from exc
                doc_id = pick_text(record, ('id', 'doc_id', 'paper_id', 'pmid'))
                title = pick_text(record, ('title', 'name', 'heading')) or ''
                body = pick_text(
                    record,
                    (
                        'body',
                        'abstract',
                        'text',
                        'content',
                        'markdown',
                        'document',
                    ),
                )
                if doc_id is None or body is None:
                    skipped += 1
                    continue
                copy.write_row((doc_id, title, body))
                loaded += 1
    if loaded == 0:
        raise ValueError(f'no usable documents loaded from {path}')
    return {
        'path': str(path),
        'limit': limit,
        'loaded': loaded,
        'skipped': skipped,
        'seconds': time.perf_counter() - started,
    }


def extension_control_root(path: Path) -> Path:
    resolved = path.resolve()
    if (resolved / 'extension' / 'ii42.control').is_file():
        return resolved
    if (resolved / 'ii42.control').is_file():
        return resolved.parent
    raise FileNotFoundError(
        'ii42.control is missing below extension control path: '
        f'{resolved}'
    )


def configure_postgres(data_dir: Path, args: argparse.Namespace) -> None:
    with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        if args.extension_libdir is not None:
            libdir = str(args.extension_libdir).replace("'", "''")
            handle.write(
                "dynamic_library_path = '"
                f'{libdir}:$libdir'
                "'\n"
            )
        if args.extension_control_dir is not None:
            control_dir = str(args.extension_control_dir).replace("'", "''")
            handle.write(
                "extension_control_path = '"
                f'{control_dir}:$system'
                "'\n"
            )
        handle.write("listen_addresses = ''\n")
        handle.write('max_worker_processes = 16\n')
        handle.write(
            f"ii42.shared_generation_cache_size = '{args.shared_cache_mb}MB'\n"
        )
        handle.write(
            'ii42.onnxruntime_intra_op_threads = '
            f'{args.onnxruntime_intra_op_threads}\n'
        )
        handle.write('ii42.preload_timer_interval_ms = 1000\n')
        handle.write('ii42.maintenance_timer_interval_ms = 60000\n')


def setup_bm25(
    cur: psycopg.Cursor[Any],
    docs: int,
    repeats: int,
    corpus_jsonl: Path | None,
    corpus_limit: int | None,
) -> dict[str, Any]:
    results: dict[str, Any] = {
        'requested_docs': docs,
        'corpus_jsonl': str(corpus_jsonl) if corpus_jsonl else None,
    }
    timed(cur, 'create bench schema/table', """
        CREATE SCHEMA bench;
        CREATE TABLE bench.docs (
            id text PRIMARY KEY,
            title text NOT NULL,
            body text NOT NULL
        )
    """)
    if corpus_jsonl is None:
        results['insert_seconds'] = timed(cur, 'insert synthetic docs', """
            INSERT INTO bench.docs (id, title, body)
            SELECT
                i::text,
                concat_ws(' ',
                    CASE WHEN i %% 2 = 0 THEN 'cuda' ELSE 'policy' END,
                    CASE WHEN i %% 3 = 0 THEN 'graph' ELSE 'language' END,
                    CASE WHEN i %% 5 = 0 THEN 'neural' ELSE 'evidence' END,
                    'document', i::text
                ),
                concat_ws(' ',
                    CASE WHEN i %% 2 = 0 THEN 'cuda graph optimization'
                        ELSE 'public policy regulation' END,
                    CASE WHEN i %% 3 = 0 THEN 'semantic retrieval ranking'
                        ELSE 'climate health evidence' END,
                    CASE WHEN i %% 7 = 0 THEN 'sparse atom model'
                        ELSE 'dense vector baseline' END,
                    CASE WHEN i %% 11 = 0 THEN 'neural network gpu'
                        ELSE 'journal abstract text' END,
                    md5(i::text), md5((i * 17)::text)
                )
            FROM generate_series(1, %s) AS g(i)
        """, (docs,))
        results['docs'] = docs
    else:
        loaded = load_jsonl_docs(cur, corpus_jsonl, corpus_limit)
        results['load_jsonl'] = loaded
        results['insert_seconds'] = loaded['seconds']
        results['docs'] = loaded['loaded']
    results['body_index_seconds'] = timed(cur, 'create body index', """
        CREATE INDEX docs_body_ii42_idx
        ON bench.docs USING ii42 (body)
        WITH (method = 'lucene', idf_method = 'lucene', consistency = 'manual')
    """)
    results['field_index_seconds'] = timed(cur, 'create field-aware index', """
        CREATE INDEX docs_title_body_field_ii42_idx
        ON bench.docs USING ii42 (title, body)
        WITH (
            method = 'lucene',
            idf_method = 'lucene',
            consistency = 'manual',
            field_aware = true
        )
    """)
    timed(cur, 'analyze docs', 'ANALYZE bench.docs')
    cur.execute("""
        SELECT relname, pg_relation_size(oid)
        FROM pg_class
        WHERE relname IN (
            'docs',
            'docs_body_ii42_idx',
            'docs_title_body_field_ii42_idx'
        )
        ORDER BY relname
    """)
    results['relation_sizes'] = cur.fetchall()

    body_sql = """
        SELECT d.id, h.score
        FROM ii42_search(
            'bench.docs_body_ii42_idx'::regclass,
            %s,
            20
        ) AS h
        JOIN bench.docs AS d ON d.ctid = h.ctid
        ORDER BY h.score DESC, d.id
        LIMIT 20
    """
    body_direct_sql = """
        SELECT d.id, h.score
        FROM ii42_query(
            'bench.docs_body_ii42_idx'::regclass,
            %s,
            20,
            NULL
        ) AS h
        JOIN bench.docs AS d ON d.ctid = h.ctid
        ORDER BY h.score DESC, d.id
        LIMIT 20
    """
    field_sql = """
        SELECT d.id, h.score
        FROM ii42_field_aware_query(
            'bench.docs_title_body_field_ii42_idx'::regclass,
            %s,
            ARRAY['title', 'body']::text[],
            ARRAY[2.0, 1.0]::real[],
            20
        ) AS h
        JOIN bench.docs AS d ON d.ctid = h.ctid
        ORDER BY h.score DESC, d.id
        LIMIT 20
    """
    results['queries'] = {}
    for query_text in DEFAULT_QUERIES:
        results['queries'][query_text] = {
            'body': query_latency(cur, body_sql, (query_text,), repeats),
            'body_direct_diagnostic': query_latency(
                cur,
                body_direct_sql,
                (query_text,),
                repeats,
            ),
            'field_aware': query_latency(cur, field_sql, (query_text,), repeats),
        }
    results['body_explain'] = explain(cur, body_sql, (DEFAULT_QUERIES[0],))
    results['field_explain'] = explain(cur, field_sql, (DEFAULT_QUERIES[0],))
    results['body_source_lookup'] = summarize_source_lookup_plan(
        results['body_explain']
    )
    results['field_source_lookup'] = summarize_source_lookup_plan(
        results['field_explain']
    )
    return results


def setup_semantic(
    cur: psycopg.Cursor[Any],
    model_path: Path,
    repeats: int,
) -> dict[str, Any]:
    cur.execute('SELECT count(*) FROM bench.docs')
    results: dict[str, Any] = {'docs': int(cur.fetchone()[0])}
    escaped_path = str(model_path).replace("'", "''")
    cur.execute('SELECT ii42_runtime_service_status()')
    runtime_before_index = cur.fetchone()[0]
    results['index_seconds'] = timed(cur, 'create unified SAE index', f"""
        CREATE INDEX docs_body_semantic_idx
        ON bench.docs
        USING ii42 (body)
        WITH (
            sae = true,
            model_path = '{escaped_path}',
            consistency = manual
        )
    """)
    cur.execute('SELECT ii42_runtime_service_status()')
    runtime_after_index = cur.fetchone()[0]
    results['index_runtime_phase'] = runtime_phase_summary(
        runtime_before_index,
        runtime_after_index,
        results['index_seconds'],
    )
    cur.execute("""
        SELECT pg_relation_size('bench.docs_body_semantic_idx'::regclass)
    """)
    results['index_bytes'] = int(cur.fetchone()[0])
    cur.execute("""
        SELECT ii42_index_status('bench.docs_body_semantic_idx'::regclass)
    """)
    results['status'] = cur.fetchone()[0]
    cur.execute("""
        SELECT ii42_generation_cache_preload(
            'bench.docs_body_semantic_idx'::regclass
        )
    """)
    results['generation_cache_preload'] = cur.fetchone()[0]
    cur.execute("""
        SELECT ii42_generation_cache_state_json(
            'bench.docs_body_semantic_idx'::regclass
        )
    """)
    results['generation_cache_state'] = cur.fetchone()[0]

    unified_query_sql = """
        SELECT source.id, hit.score
        FROM ii42_search(
            'bench.docs_body_semantic_idx'::regclass,
            %s,
            20
        ) AS hit
        JOIN bench.docs AS source ON source.ctid = hit.ctid
        ORDER BY hit.score DESC, source.id
        LIMIT 20
    """
    results['queries'] = {}
    cur.execute('SELECT ii42_runtime_service_status()')
    runtime_before_queries = cur.fetchone()[0]
    query_phase_started = time.perf_counter()
    for query_text in DEFAULT_QUERIES:
        results['queries'][query_text] = query_latency(
            cur,
            unified_query_sql,
            (query_text,),
            repeats,
        )
    results['explain'] = explain(
        cur,
        unified_query_sql,
        (DEFAULT_QUERIES[0],),
    )
    results['source_lookup'] = summarize_source_lookup_plan(
        results['explain']
    )
    query_phase_seconds = time.perf_counter() - query_phase_started
    cur.execute('SELECT ii42_runtime_service_status()')
    runtime_after_queries = cur.fetchone()[0]
    results['query_runtime_phase'] = runtime_phase_summary(
        runtime_before_queries,
        runtime_after_queries,
        query_phase_seconds,
    )
    results['runtime_status'] = runtime_after_queries
    cur.execute(
        """
        SELECT candidate_docs, candidate_postings,
               rerank_doc_terms, memory_bytes
        FROM ii42_search_semantic_internal(
            'bench.docs_body_semantic_idx'::regclass,
            %s,
            20
        )
        ORDER BY rank
        LIMIT 1
        """,
        ('cuda graph runtime sae query',),
    )
    diagnostic_row = cur.fetchone()
    results['internal_semantic_diagnostics'] = diagnostic_row
    results['batch_encoding_diagnostic'] = benchmark_runtime_batch_encoding(
        cur,
        model_path,
    )
    return results


def run_concurrent_semantic_queries(
    dsn: str,
    concurrency: int,
) -> list[dict[str, Any]]:
    sql_text = """
        SELECT count(*)
        FROM ii42_search(
            'bench.docs_body_semantic_idx'::regclass,
            %s,
            20
        )
    """

    ready = threading.Barrier(concurrency, timeout=30.0)

    def query_once(worker_id: int) -> dict[str, Any]:
        total_started = time.perf_counter()
        try:
            with psycopg.connect(dsn, autocommit=True) as conn:
                connected_at = time.perf_counter()
                with conn.cursor() as cur:
                    cur.execute(sql_text, ('semantic backend warmup',))
                    cur.fetchone()
                warmed_at = time.perf_counter()
                ready.wait()
                query_started = time.perf_counter()
                with conn.cursor() as cur:
                    cur.execute(sql_text, (f'concurrent query {worker_id}',))
                    row = cur.fetchone()
                query_finished = time.perf_counter()
        except Exception:
            ready.abort()
            raise

        query_ms = (query_finished - query_started) * 1000.0
        return {
            'worker': worker_id,
            'ok': True,
            # Keep ms as the engine-query measurement used by older readers.
            'ms': query_ms,
            'query_ms': query_ms,
            'connection_ms': (connected_at - total_started) * 1000.0,
            'warmup_ms': (warmed_at - connected_at) * 1000.0,
            'barrier_wait_ms': (query_started - warmed_at) * 1000.0,
            'total_ms': (query_finished - total_started) * 1000.0,
            'rows': int(row[0]) if row else 0,
        }

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(query_once, i) for i in range(concurrency)]
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({'ok': False, 'error': str(exc)})
    return sorted(results, key=lambda item: item.get('worker', -1))


def summarize_concurrent_queries(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    successful = [row for row in rows if row.get('ok')]

    def metric(name: str) -> dict[str, float] | None:
        values = [float(row[name]) for row in successful]
        return summarize_ms(values) if values else None

    return {
        'workers': len(rows),
        'successes': len(successful),
        'failures': len(rows) - len(successful),
        'query_ms': metric('query_ms'),
        'connection_ms': metric('connection_ms'),
        'warmup_ms': metric('warmup_ms'),
        'barrier_wait_ms': metric('barrier_wait_ms'),
        'total_ms': metric('total_ms'),
    }


def summarize_source_lookup_plan(plan: str) -> dict[str, bool]:
    return {
        'tid_scan': 'Tid Scan on bench.docs' in plan,
        'sequential_scan': 'Seq Scan on bench.docs' in plan,
    }


def validate_benchmark_results(
    results: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    bm25 = results.get('bm25')
    if not isinstance(bm25, dict):
        errors.append('BM25 benchmark results are missing')
    else:
        require_tid_lookup = int(bm25.get('docs', 0)) >= 10_000
        for name in ('body_source_lookup', 'field_source_lookup'):
            lookup = bm25.get(name)
            if not isinstance(lookup, dict):
                errors.append(f'{name} evidence is missing')
                continue
            if require_tid_lookup and not lookup.get('tid_scan'):
                errors.append(f'{name} did not use TID source lookup')
            if require_tid_lookup and lookup.get('sequential_scan'):
                errors.append(f'{name} scanned the complete source relation')

    semantic = results.get('semantic_enabled')
    if semantic is not None:
        status = semantic.get('status', {})
        if not status.get('query_ready'):
            errors.append('semantic index is not query ready')
        if not status.get('model_artifacts_valid'):
            errors.append('semantic model artifacts are invalid')
        if not status.get('runtime_signature_matches'):
            errors.append('semantic runtime signature does not match')

        runtime_phase = semantic.get('index_runtime_phase', {})
        if int(runtime_phase.get('failures', 0)) != 0:
            errors.append('semantic index build reported runtime failures')
        if int(runtime_phase.get('encoded_texts', 0)) != int(
            semantic.get('docs', 0)
        ):
            errors.append('semantic index build did not encode every document')
        if (
            int(semantic.get('docs', 0)) > 1
            and runtime_phase.get('single_request_execution')
        ):
            errors.append('semantic index build did not use batch encoding')

        batch = semantic.get('batch_encoding_diagnostic', {})
        if int(batch.get('parity_mismatches', -1)) != 0:
            errors.append('batch encoding does not match single-text output')

        require_tid_lookup = int(semantic.get('docs', 0)) >= 10_000
        lookup = semantic.get('source_lookup')
        if not isinstance(lookup, dict):
            errors.append('semantic source lookup evidence is missing')
        elif require_tid_lookup:
            if not lookup.get('tid_scan'):
                errors.append('semantic source join did not use TID lookup')
            if lookup.get('sequential_scan'):
                errors.append(
                    'semantic source join scanned the complete relation'
                )

        concurrency = results.get('semantic_concurrency_summary', {})
        if int(concurrency.get('workers', 0)) <= 0:
            errors.append('semantic concurrency evidence is missing')
        if int(concurrency.get('failures', -1)) != 0:
            errors.append('semantic concurrent queries reported failures')
        if int(concurrency.get('successes', 0)) != int(
            concurrency.get('workers', -1)
        ):
            errors.append('not every semantic concurrent query succeeded')

        runtime_after = results.get('runtime_after_concurrency', {})
        if not runtime_after.get('worker_ready'):
            errors.append('runtime worker is not ready after concurrency')
        if int(runtime_after.get('queue_depth', -1)) != 0:
            errors.append('runtime queue did not drain after concurrency')
        for counter in (
            'failures',
            'busy_rejections',
            'orphan_responses',
            'canceled_requests',
        ):
            if int(runtime_after.get(counter, 0)) != 0:
                errors.append(
                    f'runtime reported nonzero {counter} after concurrency'
                )

    return {
        'passed': not errors,
        'errors': errors,
    }


def cleanup_product_cluster(
    root: Path,
    pg_bin: Path,
    data_dir: Path,
    *,
    started: bool,
    keep_pg: bool,
) -> None:
    if keep_pg:
        return
    if started:
        stopped = run(
            [pg_bin / 'pg_ctl', '-D', data_dir, 'stop', '-m', 'fast'],
            check=False,
        )
        if stopped.returncode != 0:
            print(
                'benchmark PostgreSQL did not stop; preserving workdir: '
                f'{root}',
                file=sys.stderr,
            )
            return
    shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    args = parse_args()
    if not args.skip_semantic and args.model_path is None:
        raise ValueError(
            '--model-path is required unless --skip-semantic is used'
        )
    if args.model_path is not None:
        args.model_path = args.model_path.expanduser().resolve()
        manifest_path = args.model_path / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f'model manifest was not found: {manifest_path}'
            )
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (
            manifest.get('schema_version') != 1
            or manifest.get('api_version') != 'ii42_model_v1'
            or manifest.get('runtime_abi')
            != 'ii42_p2_unified_text_atoms_v2'
        ):
            raise ValueError(
                '--model-path must use the current II-42 model contract'
            )
    if not 0 <= args.onnxruntime_intra_op_threads <= 256:
        raise ValueError(
            '--onnxruntime-intra-op-threads must be between 0 and 256'
        )
    if args.extension_libdir is not None:
        args.extension_libdir = args.extension_libdir.resolve()
        extension_libraries = [
            args.extension_libdir / name
            for name in ('ii42.so', 'ii42.dylib')
        ]
        if not any(path.is_file() for path in extension_libraries):
            raise FileNotFoundError(
                'ii42 extension library is missing from '
                f'{args.extension_libdir}'
            )
    if args.extension_control_dir is not None:
        args.extension_control_dir = extension_control_root(
            args.extension_control_dir
        )
    args.work_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='ii42_product_pg_', dir=args.work_dir))
    data_dir = root / 'data'
    socket_dir = root / 'socket'
    log_path = root / 'postgres.log'
    socket_dir.mkdir()
    started = False
    results: dict[str, Any] = {
        'workdir': str(root),
        'workdir_retained': args.keep_pg,
        'onnxruntime_intra_op_threads': (
            args.onnxruntime_intra_op_threads
        ),
        'extension_libdir': (
            str(args.extension_libdir)
            if args.extension_libdir is not None
            else None
        ),
        'extension_control_dir': (
            str(args.extension_control_dir)
            if args.extension_control_dir is not None
            else None
        ),
    }

    print(f'workdir={root}', flush=True)
    run([args.pg_bin / 'initdb', '-D', data_dir, '-A', 'trust'])
    configure_postgres(data_dir, args)
    try:
        run([
            args.pg_bin / 'pg_ctl',
            '-D',
            data_dir,
            '-l',
            log_path,
            '-o',
            f'-k {socket_dir} -p {args.port}',
            'start',
            '-w',
        ])
        started = True
        dsn = f'host={socket_dir} port={args.port} dbname=postgres'
        with psycopg.connect(dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                timed(cur, 'create extension', 'CREATE EXTENSION ii42')
                cur.execute('SELECT ii42_onnxruntime_build_info()')
                results['onnx_build_info'] = cur.fetchone()[0]
                if (
                    not args.skip_semantic
                    and not results['onnx_build_info'].startswith('enabled:')
                ):
                    raise RuntimeError(
                        'semantic-enabled product benchmark requires an '
                        'ONNX-enabled ii42 build; rebuild with '
                        'II42_ENABLE_ONNXRUNTIME=1 or pass --skip-semantic for '
                        'the BM25-only benchmark surface'
                    )
                cur.execute('SELECT ii42_runtime_service_status()')
                results['runtime_initial'] = cur.fetchone()[0]
                results['bm25'] = setup_bm25(
                    cur,
                    docs=args.docs,
                    repeats=args.repeats,
                    corpus_jsonl=args.corpus_jsonl,
                    corpus_limit=args.corpus_limit,
                )
                if not args.skip_semantic:
                    results['semantic_enabled'] = setup_semantic(
                        cur,
                        model_path=args.model_path,
                        repeats=args.repeats,
                    )
        if not args.skip_semantic:
            concurrency_rows = run_concurrent_semantic_queries(
                dsn,
                args.concurrency,
            )
            results['semantic_concurrency'] = concurrency_rows
            results['semantic_concurrency_summary'] = (
                summarize_concurrent_queries(concurrency_rows)
            )
            with psycopg.connect(dsn, autocommit=True) as conn:
                with conn.cursor() as cur:
                    cur.execute('SELECT ii42_runtime_service_status()')
                    results['runtime_after_concurrency'] = cur.fetchone()[0]
        results['validation'] = validate_benchmark_results(results)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, indent=2, default=str) + '\n',
            encoding='utf-8',
        )
        print(f'results={args.output}', flush=True)
        if not results['validation']['passed']:
            for error in results['validation']['errors']:
                print(f'benchmark validation failed: {error}', file=sys.stderr)
            return 1
        return 0
    except Exception:
        if log_path.exists():
            print(log_path.read_text(encoding='utf-8')[-12000:], file=sys.stderr)
        raise
    finally:
        cleanup_product_cluster(
            root,
            args.pg_bin,
            data_dir,
            started=started,
            keep_pg=args.keep_pg,
        )


if __name__ == '__main__':
    raise SystemExit(main())
