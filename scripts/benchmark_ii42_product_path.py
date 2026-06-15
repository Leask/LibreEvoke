#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import subprocess
import sys
import tempfile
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark II-42 BM25 and model-backed product paths.',
    )
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument('--work-dir', type=Path, default=Path('/Volumes/Betty/Tmp'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--port', type=int, default=55452)
    parser.add_argument('--bm25-docs', type=int, default=250_000)
    parser.add_argument('--sae-docs', type=int, default=10_000)
    parser.add_argument('--corpus-jsonl', type=Path)
    parser.add_argument('--corpus-limit', type=int)
    parser.add_argument('--repeats', type=int, default=12)
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--shared-cache-mb', type=int, default=512)
    parser.add_argument('--skip-sae', action='store_true')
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


def create_tiny_fixture(root: Path) -> Path:
    output = root / 'ii42_product_tiny_onnx'
    run([
        sys.executable,
        REPO_ROOT / 'scripts/create_runtime_fixture.py',
        '--output',
        output,
        '--model-id',
        'ii42_product_tiny_onnx',
        '--atom-space',
        'product_tiny_atoms',
        '--tiny-onnx',
        '--runtime-input-name',
        'tokens',
        '--runtime-atom-ids-name',
        'sparse_ids',
        '--runtime-atom-weights-name',
        'sparse_values',
        '--runtime-max-length',
        '4',
        '--runtime-hash-modulo',
        '1024',
        '--runtime-output-max-atoms',
        '8',
        '--overwrite',
    ])
    return output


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


def configure_postgres(data_dir: Path, args: argparse.Namespace) -> None:
    with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        handle.write("listen_addresses = ''\n")
        handle.write('max_worker_processes = 16\n')
        handle.write(
            f"ii42.shared_generation_cache_size = '{args.shared_cache_mb}MB'\n"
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
            'field_aware': query_latency(cur, field_sql, (query_text,), repeats),
        }
    results['body_explain'] = explain(cur, body_sql, (DEFAULT_QUERIES[0],))
    results['field_explain'] = explain(cur, field_sql, (DEFAULT_QUERIES[0],))
    return results


def setup_sae(
    cur: psycopg.Cursor[Any],
    root: Path,
    docs: int,
    repeats: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {'docs': docs}
    model_path = create_tiny_fixture(root)
    escaped_path = str(model_path).replace("'", "''")
    timed(cur, 'create model tables', """
        CREATE SCHEMA sae;
        SELECT ii42_model_create_table('sae', 'models');
        SELECT ii42_sae_generation_create_table('sae', 'generations');
    """)
    timed(cur, 'register tiny model', f"""
        SELECT ii42_model_register(
            'sae.models'::regclass,
            'ii42_product_tiny_onnx',
            '{escaped_path}',
            '{{"purpose":"product-path-benchmark"}}'::jsonb
        )
    """)
    timed(cur, 'create sae docs/index', f"""
        CREATE TABLE bench.sae_docs (
            id integer PRIMARY KEY,
            body text NOT NULL
        );
        INSERT INTO bench.sae_docs (id, body)
        SELECT i, 'runtime document ' || i::text || ' cuda graph sae'
        FROM generate_series(1, {docs}) AS g(i);
        CREATE INDEX sae_docs_body_idx
        ON bench.sae_docs
        USING ii42 (body)
        WITH (
            model = 'ii42_product_tiny_onnx',
            model_path = '{escaped_path}',
            generation_table = 'sae.generations',
            generation_id = 'product_tiny_generation',
            atom_space = 'product_tiny_atoms',
            scoring_profile = 'bm25sae_v1'
        )
    """)
    timed(cur, 'create atom source table', f"""
        CREATE TABLE bench.sae_atom_source AS
        SELECT
            id::text AS doc_id,
            ARRAY[
                (1000 + (id %% 1024))::int4,
                (3000 + ((id * 7) %% 1024))::int4,
                (5000 + ((id * 13) %% 1024))::int4,
                0,
                1,
                2
            ]::int4[] AS atom_ids,
            ARRAY[
                1.0,
                0.8,
                0.6,
                CASE WHEN id %% 2 = 0 THEN 0.9 ELSE 0.2 END,
                CASE WHEN id %% 3 = 0 THEN 0.8 ELSE 0.3 END,
                CASE WHEN id %% 5 = 0 THEN 0.7 ELSE 0.4 END
            ]::real[] AS atom_impacts
        FROM generate_series(1, {docs}) AS g(id)
    """)
    results['generation_seconds'] = timed(cur, 'build/upsert generation', """
        SELECT ii42_model_generation_upsert_from_table(
            'bench.sae_docs_body_idx'::regclass,
            'bench.sae_atom_source'::regclass,
            'doc_id',
            'atom_ids',
            'atom_impacts',
            64,
            NULL,
            '{"purpose":"product-path-benchmark"}'::jsonb
        )
    """)
    model_query_sql = """
        SELECT rank, doc_ord, score, candidate_docs,
               candidate_postings, rerank_doc_terms, memory_bytes
        FROM ii42_model_search(
            'bench.sae_docs_body_idx'::regclass,
            %s,
            20
        )
    """
    results['query'] = query_latency(
        cur,
        model_query_sql,
        ('cuda graph runtime sae query',),
        repeats,
    )
    results['explain'] = explain(
        cur,
        model_query_sql,
        ('cuda graph runtime sae query',),
    )
    cur.execute('SELECT ii42_runtime_service_status()')
    results['runtime_status'] = cur.fetchone()[0]
    return results


def run_concurrent_model_queries(dsn: str, concurrency: int) -> list[dict[str, Any]]:
    sql_text = """
        SELECT count(*)
        FROM ii42_model_search(
            'bench.sae_docs_body_idx'::regclass,
            %s,
            20
        )
    """

    def query_once(worker_id: int) -> dict[str, Any]:
        start = time.perf_counter()
        with psycopg.connect(dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(sql_text, (f'concurrent query {worker_id}',))
                row = cur.fetchone()
        return {
            'worker': worker_id,
            'ok': True,
            'ms': (time.perf_counter() - start) * 1000.0,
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


def main() -> int:
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='ii42_product_pg_', dir=args.work_dir))
    data_dir = root / 'data'
    socket_dir = root / 'socket'
    log_path = root / 'postgres.log'
    socket_dir.mkdir()
    started = False
    results: dict[str, Any] = {'workdir': str(root)}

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
                    not args.skip_sae
                    and not results['onnx_build_info'].startswith('enabled:')
                ):
                    raise RuntimeError(
                        'model-backed product path benchmark requires an '
                        'ONNX-enabled ii42 build; rebuild with '
                        'II42_ENABLE_ONNXRUNTIME=1 or pass --skip-sae for '
                        'the BM25-only benchmark surface'
                    )
                cur.execute('SELECT ii42_runtime_service_status()')
                results['runtime_initial'] = cur.fetchone()[0]
                results['bm25'] = setup_bm25(
                    cur,
                    docs=args.bm25_docs,
                    repeats=args.repeats,
                    corpus_jsonl=args.corpus_jsonl,
                    corpus_limit=args.corpus_limit,
                )
                if not args.skip_sae:
                    results['sae'] = setup_sae(
                        cur,
                        root=root,
                        docs=args.sae_docs,
                        repeats=args.repeats,
                    )
        if not args.skip_sae:
            results['sae_concurrency'] = run_concurrent_model_queries(
                dsn,
                args.concurrency,
            )
            with psycopg.connect(dsn, autocommit=True) as conn:
                with conn.cursor() as cur:
                    cur.execute('SELECT ii42_runtime_service_status()')
                    results['runtime_after_concurrency'] = cur.fetchone()[0]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, indent=2, default=str) + '\n',
            encoding='utf-8',
        )
        print(f'results={args.output}', flush=True)
        return 0
    except Exception:
        if log_path.exists():
            print(log_path.read_text(encoding='utf-8')[-12000:], file=sys.stderr)
        raise
    finally:
        if started and not args.keep_pg:
            run(
                [args.pg_bin / 'pg_ctl', '-D', data_dir, 'stop', '-m', 'fast'],
                check=False,
            )


if __name__ == '__main__':
    raise SystemExit(main())
