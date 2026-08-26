#!/usr/bin/env python3
"""Run a resumable full-PubMed index-time alpha-mass A/B locally."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from benchmark_page_native_block_cost import expand_query
from benchmark_semantic_essential_maxscore import (
    load_manifest,
    percentile,
    query_once,
    set_route,
)
from ii42_test_support import extension_control_root
from test_convergent_sae_lifecycle_smoke import (
    configure_cluster,
    connect,
    is_converged,
    pg_config_value,
    reserve_port,
    semantic_accelerator_is_ready,
    start_cluster,
    stop_cluster,
)


DEFAULT_PG_BIN = Path('/opt/homebrew/opt/postgresql@18/bin')
DEFAULT_MODEL_PATH = Path(
    '/opt/homebrew/share/postgresql@18/ii42/models/default'
)
PROFILE_NAME = 'ii42.test_build_semantic_document_alpha_mass'
INDEX_NAME = 'bench.docs_idx'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'command',
        choices=('prepare', 'import', 'build', 'compare', 'run-all'),
    )
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument('--extension-control-dir', type=Path)
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--source-host', default='elm')
    parser.add_argument('--source-db', default='ii_dev')
    parser.add_argument('--source-table', default='commons.data_pubmed')
    parser.add_argument('--query-count', type=int, default=200)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--runtime-accelerator', action='append', default=[])
    parser.add_argument('--runtime-max-batch-size', type=int, default=4)
    parser.add_argument('--runtime-accelerator-weight', type=int, default=16)
    parser.add_argument('--runtime-document-pipeline-depth', type=int, default=320)
    return parser.parse_args()


def state_path(root: Path) -> Path:
    return root / 'state.json'


def read_state(root: Path) -> dict[str, Any]:
    path = state_path(root)
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'invalid state document: {path}')
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def update_state(root: Path, **values: Any) -> dict[str, Any]:
    state = read_state(root)
    state.update(values)
    state['updated_at_epoch'] = time.time()
    write_json(state_path(root), state)
    return state


def cluster_paths(root: Path) -> tuple[Path, Path, Path]:
    return root / 'data', root / 'socket', root / 'postgres.log'


def cluster_port(root: Path) -> int:
    value = (root / 'port').read_text(encoding='utf-8').strip()
    return int(value)


def cluster_is_running(pg_bin: Path, data_dir: Path) -> bool:
    result = subprocess.run(
        [str(pg_bin / 'pg_ctl'), '-D', str(data_dir), 'status'],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def start(root: Path, pg_bin: Path) -> None:
    data_dir, socket_dir, log_path = cluster_paths(root)
    if cluster_is_running(pg_bin, data_dir):
        return
    socket_dir.mkdir(parents=True, exist_ok=True)
    start_cluster(pg_bin / 'pg_ctl', data_dir, log_path)


def stop(root: Path, pg_bin: Path) -> None:
    data_dir, _, _ = cluster_paths(root)
    if cluster_is_running(pg_bin, data_dir):
        stop_cluster(pg_bin / 'pg_ctl', data_dir)


def database_connection(root: Path) -> psycopg.Connection[Any]:
    _, socket_dir, _ = cluster_paths(root)
    return connect(socket_dir, cluster_port(root))


def validate_common_args(args: argparse.Namespace) -> None:
    if args.query_count <= 0 or args.repetitions <= 0 or args.k <= 0:
        raise SystemExit('query count, repetitions, and k must be positive')
    if args.runtime_max_batch_size <= 0:
        raise SystemExit('runtime max batch size must be positive')
    if args.runtime_accelerator_weight <= 0:
        raise SystemExit('runtime accelerator weight must be positive')
    if args.runtime_document_pipeline_depth <= 0:
        raise SystemExit('runtime pipeline depth must be positive')


def prepare(args: argparse.Namespace) -> None:
    if args.extension_libdir is None or args.extension_control_dir is None:
        raise SystemExit('prepare requires extension library and control paths')
    root = args.root.resolve()
    pg_bin = args.pg_bin.resolve()
    data_dir, socket_dir, _ = cluster_paths(root)
    if data_dir.exists():
        print(f'cluster already exists: {data_dir}', flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    socket_dir.mkdir(parents=True, exist_ok=True)
    port = reserve_port()
    subprocess.run(
        [
            str(pg_bin / 'initdb'),
            '-D',
            str(data_dir),
            '-A',
            'trust',
            '-U',
            'postgres',
        ],
        check=True,
    )
    configure_cluster(
        data_dir,
        socket_dir,
        port,
        extension_libdir=args.extension_libdir.resolve(),
        system_libdir=pg_config_value(pg_bin, '--pkglibdir'),
        extension_control_dir=extension_control_root(
            args.extension_control_dir
        ),
        system_sharedir=pg_config_value(pg_bin, '--sharedir'),
    )
    accelerators = json.dumps([
        {
            'url': url,
            'weight': args.runtime_accelerator_weight,
            'max_batch_size': args.runtime_max_batch_size,
        }
        for url in args.runtime_accelerator
    ], separators=(',', ':')).replace("'", "''")
    with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as config:
        config.write("wal_level = 'minimal'\n")
        config.write('max_wal_senders = 0\n')
        config.write('archive_mode = off\n')
        config.write("checkpoint_timeout = '1h'\n")
        config.write("max_wal_size = '64GB'\n")
        config.write("min_wal_size = '4GB'\n")
        config.write("maintenance_work_mem = '4GB'\n")
        config.write("work_mem = '256MB'\n")
        config.write('ii42.maintenance_worker_limit = 4\n')
        config.write(
            f'ii42.runtime_max_batch_size = '
            f'{args.runtime_max_batch_size}\n'
        )
        config.write(
            'ii42.runtime_document_pipeline_depth = '
            f'{args.runtime_document_pipeline_depth}\n'
        )
        config.write(f"ii42.runtime_accelerators = '{accelerators}'\n")
        config.write("include_if_exists = 'ii42-alpha-profile.conf'\n")
    (data_dir / 'ii42-alpha-profile.conf').write_text(
        f'{PROFILE_NAME} = 1.0\n',
        encoding='utf-8',
    )
    (root / 'port').write_text(f'{port}\n', encoding='utf-8')
    update_state(
        root,
        prepared=True,
        port=port,
        runtime_accelerators=args.runtime_accelerator,
        model_path=str(args.model_path.resolve()),
    )
    print(f'prepared isolated cluster at {root}', flush=True)


def source_copy_sql(table_name: str) -> str:
    parts = table_name.split('.')
    if len(parts) != 2 or not all(part.replace('_', '').isalnum() for part in parts):
        raise ValueError(f'invalid source table: {table_name}')
    qualified = '.'.join(f'"{part}"' for part in parts)
    return (
        'COPY ('
        'SELECT article_uuid::text, '
        "concat_ws(E'\\n\\n', nullif(btrim(title), ''), "
        "nullif(btrim(abstract), ''))::text, "
        "coalesce(title, '')::text "
        f'FROM {qualified} '
        'WHERE article_uuid IS NOT NULL'
        ') TO STDOUT WITH (FORMAT binary)'
    )


def import_corpus(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    pg_bin = args.pg_bin.resolve()
    start(root, pg_bin)
    state = read_state(root)
    if state.get('import_complete') is True:
        print('full corpus import already complete', flush=True)
        return
    with database_connection(root) as connection:
        with connection.cursor() as cursor:
            cursor.execute('CREATE EXTENSION IF NOT EXISTS ii42')
            cursor.execute('CREATE SCHEMA IF NOT EXISTS bench')
            cursor.execute('DROP TABLE IF EXISTS bench.docs CASCADE')
            cursor.execute(
                'CREATE TABLE bench.docs ('
                'external_id text NOT NULL, body text NOT NULL, '
                'title text NOT NULL)'
            )
    remote_psql = [
        'sudo',
        '-u',
        'postgres',
        'psql',
        '-d',
        args.source_db,
        '-v',
        'ON_ERROR_STOP=1',
        '-c',
        source_copy_sql(args.source_table),
    ]
    remote_command = [
        'ssh',
        '-o',
        'BatchMode=yes',
        args.source_host,
        shlex.join(remote_psql),
    ]
    local_command = [
        str(pg_bin / 'psql'),
        '-h',
        str(cluster_paths(root)[1]),
        '-p',
        str(cluster_port(root)),
        '-U',
        'postgres',
        '-d',
        'postgres',
        '-v',
        'ON_ERROR_STOP=1',
        '-c',
        'COPY bench.docs (external_id, body, title) '
        'FROM STDIN WITH (FORMAT binary)',
    ]
    started = time.monotonic()
    update_state(root, import_started_at_epoch=time.time())
    with (root / 'import-remote.log').open('wb') as remote_log:
        remote = subprocess.Popen(
            remote_command,
            stdout=subprocess.PIPE,
            stderr=remote_log,
        )
        assert remote.stdout is not None
        local = subprocess.run(
            local_command,
            stdin=remote.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        remote.stdout.close()
        remote_status = remote.wait()
    (root / 'import-local.log').write_text(
        local.stdout,
        encoding='utf-8',
    )
    if remote_status != 0 or local.returncode != 0:
        raise RuntimeError(
            'streaming import failed: '
            f'remote={remote_status}, local={local.returncode}'
        )
    with database_connection(root) as connection:
        with connection.cursor() as cursor:
            cursor.execute('SELECT count(*) FROM bench.docs')
            document_count = int(cursor.fetchone()[0])
            cursor.execute('ANALYZE bench.docs')
            cursor.execute('DROP TABLE IF EXISTS bench.queries')
            cursor.execute(
                'CREATE TABLE bench.queries AS '
                'SELECT external_id AS query_id, title AS query_text '
                'FROM bench.docs TABLESAMPLE SYSTEM (0.2) REPEATABLE (42) '
                "WHERE title <> '' LIMIT %s",
                (args.query_count,),
            )
            cursor.execute('SELECT count(*) FROM bench.queries')
            query_count = int(cursor.fetchone()[0])
            cursor.execute(
                "SELECT pg_size_pretty(pg_total_relation_size('bench.docs'))"
            )
            heap_size = str(cursor.fetchone()[0])
    if query_count != args.query_count:
        raise RuntimeError(
            f'query sample incomplete: {query_count}/{args.query_count}'
        )
    update_state(
        root,
        import_complete=True,
        import_seconds=time.monotonic() - started,
        document_count=document_count,
        query_count=query_count,
        heap_size=heap_size,
    )
    print(
        f'imported {document_count:,} documents in '
        f'{time.monotonic() - started:.1f}s; heap={heap_size}',
        flush=True,
    )


def set_alpha_profile(root: Path, pg_bin: Path, alpha: float) -> None:
    if alpha <= 0.0 or alpha > 1.0:
        raise ValueError('alpha must be in (0, 1]')
    stop(root, pg_bin)
    data_dir = cluster_paths(root)[0]
    (data_dir / 'ii42-alpha-profile.conf').write_text(
        f'{PROFILE_NAME} = {alpha:.12g}\n',
        encoding='utf-8',
    )
    start(root, pg_bin)
    with database_connection(root) as connection:
        with connection.cursor() as cursor:
            cursor.execute(f'SHOW {PROFILE_NAME}')
            observed = float(cursor.fetchone()[0])
    if not math.isclose(observed, alpha, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f'alpha mismatch: expected={alpha}, got={observed}')


def sample_backend_rss(pid: int) -> int:
    result = subprocess.run(
        ['ps', '-o', 'rss=', '-p', str(pid)],
        check=False,
        capture_output=True,
        text=True,
    )
    value = result.stdout.strip()
    return int(value) * 1024 if value else 0


def build_index(
    root: Path,
    model_path: Path,
    output: Path,
    alpha: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    error: list[BaseException] = []
    started = time.monotonic()
    application_name = f'ii42_pubmed_alpha_{str(alpha).replace(".", "_")}'

    def worker() -> None:
        try:
            with database_connection(root) as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config('application_name', %s, false)",
                        (application_name,),
                    )
                    cursor.execute(
                        sql.SQL(
                            'CREATE INDEX docs_idx ON bench.docs '
                            'USING ii42 (body) WITH ('
                            'sae = true, auto_preload = 0, model_path = {})'
                        ).format(sql.Literal(str(model_path.resolve())))
                    )
        except BaseException as caught:
            error.append(caught)

    with database_connection(root) as connection:
        with connection.cursor() as cursor:
            cursor.execute('DROP INDEX IF EXISTS bench.docs_idx')
    thread = threading.Thread(target=worker, daemon=False)
    thread.start()
    peak_rss = 0
    samples: list[dict[str, Any]] = []
    while thread.is_alive():
        with database_connection(root) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    'SELECT pid FROM pg_stat_activity '
                    'WHERE application_name = %s',
                    (application_name,),
                )
                row = cursor.fetchone()
                pid = int(row[0]) if row is not None else 0
                cursor.execute(
                    'SELECT phase, blocks_done, blocks_total '
                    'FROM pg_stat_progress_create_index '
                    'WHERE pid = %s',
                    (pid,),
                )
                progress = cursor.fetchone()
        rss = sample_backend_rss(pid) if pid else 0
        peak_rss = max(peak_rss, rss)
        sample = {
            'elapsed_seconds': time.monotonic() - started,
            'pid': pid,
            'rss_bytes': rss,
            'phase': str(progress[0]) if progress is not None else '',
            'blocks_done': int(progress[1]) if progress is not None else 0,
            'blocks_total': int(progress[2]) if progress is not None else 0,
        }
        samples.append(sample)
        write_json(output.with_suffix('.progress.json'), sample)
        if progress is not None:
            print(
                f"{sample['phase']}: {sample['blocks_done']:,}/"
                f"{sample['blocks_total']:,}; rss={rss / 2**30:.2f} GiB",
                flush=True,
            )
        thread.join(timeout=30.0 if pid else 2.0)
    thread.join()
    if error:
        raise error[0]
    result['create_index_seconds'] = time.monotonic() - started
    result['build_peak_backend_rss_bytes'] = peak_rss
    result['build_samples'] = samples
    return result


def fetch_index_status(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT ii42_index_status('bench.docs_idx'::regclass)"
        )
        value = cursor.fetchone()[0]
    if not isinstance(value, dict):
        raise RuntimeError('invalid index status')
    return value


def wait_for_convergence(
    root: Path,
    expected_docs: int,
    timeout_seconds: float = 43_200.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_phase = ''
    while time.monotonic() < deadline:
        with database_connection(root) as connection:
            status = fetch_index_status(connection)
            if (
                is_converged(status)
                and semantic_accelerator_is_ready(status)
                and int(status['generation']['docs']) == expected_docs
            ):
                return status
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT ii42_index_maintain('bench.docs_idx'::regclass)"
                )
                row = cursor.fetchone()
        phase = str(row[0]) if row is not None else 'no_result'
        if phase != last_phase:
            print(f'maintenance: {phase}', flush=True)
            last_phase = phase
        time.sleep(30.0)
    raise TimeoutError('full PubMed index did not converge')


def ensure_test_query_function(connection: psycopg.Connection[Any]) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE OR REPLACE FUNCTION bench.test_query_topk('
            'regclass, int4[], real[], int4, boolean) RETURNS jsonb '
            "AS '$libdir/ii42', 'ii42_test_query_page_native_topk' "
            'LANGUAGE C STRICT'
        )


def query_rows(connection: psycopg.Connection[Any]) -> list[dict[str, str]]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT query_id, query_text FROM bench.queries '
            'ORDER BY query_id'
        )
        return [
            {'id': str(row[0]), 'text': str(row[1])}
            for row in cursor.fetchall()
        ]


def public_query_once(
    cursor: psycopg.Cursor[Any],
    query_text: str,
    k: int,
) -> tuple[list[str], float]:
    started = time.perf_counter()
    cursor.execute(
        'SELECT d.external_id '
        "FROM ii42_search('bench.docs_idx'::regclass, %s, %s) hit "
        'JOIN bench.docs d ON d.ctid = hit.ctid '
        'ORDER BY hit.score DESC, hit.doc_id ASC',
        (query_text, k),
    )
    rows = [str(row[0]) for row in cursor.fetchall()]
    return rows, (time.perf_counter() - started) * 1_000.0


def evaluate_profile(
    connection: psycopg.Connection[Any],
    model_path: Path,
    k: int,
    repetitions: int,
) -> dict[str, Any]:
    manifest = load_manifest(model_path)
    runtime_output = manifest['runtime_output']
    lexical_dims = int(runtime_output['lexical_dims'])
    semantic_dims = int(runtime_output['semantic_dims'])
    ensure_test_query_function(connection)
    queries = query_rows(connection)
    rows: list[dict[str, Any]] = []
    with connection.cursor() as cursor:
        set_route(cursor, 0, 0.0, True)
        for query in queries:
            cursor.execute(
                "SELECT ii42_encode_text_internal("
                "'bench.docs_idx'::regclass, %s)",
                (query['text'],),
            )
            encoded = cursor.fetchone()[0]
            ids, weights = expand_query(
                encoded,
                lexical_dims,
                semantic_dims,
                1,
            )
            public_query_once(cursor, query['text'], k)
            latencies: list[float] = []
            hits: list[str] = []
            for _ in range(repetitions):
                hits, elapsed_ms = public_query_once(
                    cursor,
                    query['text'],
                    k,
                )
                latencies.append(elapsed_ms)
            stats, _ = query_once(
                cursor,
                {'ids': ids, 'weights': weights},
                k,
            )
            rows.append({
                'query_id': query['id'],
                'query_text': query['text'],
                'hits': hits,
                'self_recall_100': 1.0 if query['id'] in hits else 0.0,
                'latency_ms': latencies,
                'stats': stats,
            })
            print(
                f"query {len(rows)}/{len(queries)}: "
                f"{statistics.median(latencies):.2f} ms",
                flush=True,
            )
    latencies = [value for row in rows for value in row['latency_ms']]
    counters = (
        'accelerator_clusters_opened',
        'accelerator_document_refs_examined',
        'accelerator_documents_scored',
        'accelerator_forward_bytes',
        'accelerator_owned_index_bytes',
        'semantic_bmp_postings_examined',
        'postings_examined',
    )
    summary = {
        'query_count': len(rows),
        'latency_p50_ms': statistics.median(latencies),
        'latency_p95_ms': percentile(latencies, 0.95),
        'self_recall_100': statistics.mean(
            row['self_recall_100'] for row in rows
        ),
    }
    for name in counters:
        summary[f'{name}_mean'] = statistics.mean(
            int(row['stats'][name]) for row in rows
        )
    return {'summary': summary, 'queries': rows}


def build_profile(args: argparse.Namespace) -> dict[str, Any]:
    if args.alpha is None or args.output is None:
        raise SystemExit('build requires --alpha and --output')
    root = args.root.resolve()
    pg_bin = args.pg_bin.resolve()
    state = read_state(root)
    if state.get('import_complete') is not True:
        raise RuntimeError('full corpus must be imported before build')
    set_alpha_profile(root, pg_bin, args.alpha)
    build = build_index(root, args.model_path, args.output, args.alpha)
    status = wait_for_convergence(root, int(state['document_count']))
    with database_connection(root) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT pg_relation_size('bench.docs_idx'::regclass)"
            )
            index_size = int(cursor.fetchone()[0])
        evaluation = evaluate_profile(
            connection,
            args.model_path,
            args.k,
            args.repetitions,
        )
    output = {
        'alpha': args.alpha,
        'document_count': int(state['document_count']),
        'query_count': int(state['query_count']),
        'index_size_bytes': index_size,
        'index_status': status,
        **build,
        **evaluation,
    }
    write_json(args.output, output)
    update_state(
        root,
        **{f'alpha_{args.alpha:g}_output': str(args.output.resolve())},
    )
    print(json.dumps(output['summary'], indent=2, sort_keys=True))
    return output


def result_overlap(left: list[str], right: list[str], k: int) -> float:
    baseline = set(left[:k])
    if not baseline:
        return 1.0 if not right else 0.0
    return len(baseline & set(right[:k])) / len(baseline)


def compare_outputs(args: argparse.Namespace) -> dict[str, Any]:
    if args.baseline is None or args.candidate is None or args.output is None:
        raise SystemExit('compare requires baseline, candidate, and output')
    baseline = json.loads(args.baseline.read_text(encoding='utf-8'))
    candidate = json.loads(args.candidate.read_text(encoding='utf-8'))
    baseline_rows = {
        row['query_id']: row for row in baseline['queries']
    }
    candidate_rows = {
        row['query_id']: row for row in candidate['queries']
    }
    if baseline_rows.keys() != candidate_rows.keys():
        raise RuntimeError('baseline and candidate query sets differ')
    rows = []
    for query_id, baseline_row in baseline_rows.items():
        candidate_row = candidate_rows[query_id]
        rows.append({
            'query_id': query_id,
            'o10': result_overlap(
                baseline_row['hits'],
                candidate_row['hits'],
                10,
            ),
            'o100': result_overlap(
                baseline_row['hits'],
                candidate_row['hits'],
                100,
            ),
            'baseline_latency_ms': statistics.median(
                baseline_row['latency_ms']
            ),
            'candidate_latency_ms': statistics.median(
                candidate_row['latency_ms']
            ),
        })
    baseline_summary = baseline['summary']
    candidate_summary = candidate['summary']
    summary = {
        'query_count': len(rows),
        'o10_mean': statistics.mean(row['o10'] for row in rows),
        'o10_min': min(row['o10'] for row in rows),
        'o100_mean': statistics.mean(row['o100'] for row in rows),
        'o100_min': min(row['o100'] for row in rows),
        'queries_faster': sum(
            row['candidate_latency_ms'] < row['baseline_latency_ms']
            for row in rows
        ),
        'index_size_fraction': (
            candidate['index_size_bytes'] / baseline['index_size_bytes']
        ),
        'latency_p50_fraction': (
            candidate_summary['latency_p50_ms']
            / baseline_summary['latency_p50_ms']
        ),
        'latency_p95_fraction': (
            candidate_summary['latency_p95_ms']
            / baseline_summary['latency_p95_ms']
        ),
        'baseline': baseline_summary,
        'candidate': candidate_summary,
    }
    output = {'summary': summary, 'queries': rows}
    write_json(args.output, output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return output


def run_all(args: argparse.Namespace) -> None:
    prepare(args)
    import_corpus(args)
    baseline = args.root / 'alpha-1.00.json'
    candidate = args.root / 'alpha-0.50.json'
    comparison = args.root / 'comparison.json'
    if not baseline.is_file():
        args.alpha = 1.0
        args.output = baseline
        build_profile(args)
    if not candidate.is_file():
        args.alpha = 0.5
        args.output = candidate
        build_profile(args)
    args.baseline = baseline
    args.candidate = candidate
    args.output = comparison
    compare_outputs(args)


def main() -> int:
    args = parse_args()
    validate_common_args(args)
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'import':
        import_corpus(args)
    elif args.command == 'build':
        build_profile(args)
    elif args.command == 'compare':
        compare_outputs(args)
    else:
        run_all(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
