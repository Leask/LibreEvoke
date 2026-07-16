#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import psycopg


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = Path(
    '/Volumes/Betty/Tmp/ii42-p2-beir15-native-v2/model-checkouts/'
    'ii42_p2_m1934_b1125_nfcorpus_full'
)
QUERY = 'rare zebra quantum flux capacitor'
T = TypeVar('T')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit real P2 mutable CRUD, recovery, and rebuild behavior in '
            'an isolated temporary PostgreSQL cluster.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--model-path',
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help='P2 model checkout containing manifest.json.',
    )
    parser.add_argument('--port', type=int, default=55437)
    parser.add_argument(
        '--soak-queries',
        type=int,
        default=0,
        help='Optional repeated product queries used to audit runtime-worker RSS.',
    )
    parser.add_argument('--output', type=Path)
    parser.add_argument(
        '--allow-known-failures',
        action='store_true',
        help='Write the audit report without failing on lifecycle gates.',
    )
    return parser.parse_args()


def run(
    cmd: list[str],
    *,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        input=input_text,
        text=True,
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


def load_manifest(model_path: Path) -> dict[str, Any]:
    manifest_path = model_path / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'P2 manifest does not exist: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('runtime_abi') != 'ii42_p2_unified_text_atoms_v1':
        raise ValueError(
            'model checkout is not a P2 unified posting runtime: '
            f'{manifest.get("runtime_abi")!r}'
        )
    return manifest


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def setup_sql(model_path: Path, manifest: dict[str, Any]) -> str:
    model_id = str(manifest['model_id'])
    compatibility = manifest['index_compatibility']
    atom_space = str(compatibility['atom_space'])
    scoring = str(compatibility['scoring'])
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA p2_mutable;
    SELECT ii42_model_create_table('p2_mutable', 'models');
    SELECT ii42_sae_generation_create_table(
        'p2_mutable',
        'generations'
    );
    SELECT ii42_model_mutable_overlay_create_table(
        'p2_mutable',
        'overlay'
    );
    SELECT ii42_model_semantic_debt_create_table(
        'p2_mutable',
        'debt'
    );
    SELECT ii42_model_mutable_identity_create_table(
        'p2_mutable',
        'identity'
    );
    SELECT ii42_model_register(
        'p2_mutable.models'::regclass,
        {sql_literal(model_id)},
        {sql_literal(str(model_path))},
        '{{"purpose":"p2-mutable-lifecycle-audit"}}'::jsonb
    );

    CREATE TABLE p2_mutable.docs (
        id text PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO p2_mutable.docs (id, body) VALUES
        (
            'base-target',
            'rare zebra quantum flux capacitor semantic retrieval'
        ),
        (
            'base-medical',
            'cardiovascular treatment and clinical trial evidence'
        ),
        (
            'base-db',
            'postgresql inverted index maintenance and recovery'
        ),
        (
            'base-space',
            'astronomy galaxy telescope observation'
        );

    CREATE INDEX docs_idx
    ON p2_mutable.docs
    USING ii42 (body)
    WITH (
        model = {sql_literal(model_id)},
        model_path = {sql_literal(str(model_path))},
        generation_table = 'p2_mutable.generations',
        generation_id = 'p2_mutable_v1',
        atom_space = {sql_literal(atom_space)},
        scoring_profile = {sql_literal(scoring)},
        model_only = true,
        semantic_overlay_table = 'p2_mutable.overlay',
        semantic_debt_table = 'p2_mutable.debt',
        document_id_column = 'id',
        document_identity_table = 'p2_mutable.identity',
        semantic_maintenance_max_rows = 32,
        auto_rebuild_semantic_pending_docs = 1,
        auto_rebuild_semantic_delta_bytes = 1,
        consistency = eventual
    );

    SELECT ii42_model_generation_build_from_text_table(
        'p2_mutable.docs_idx'::regclass,
        'p2_mutable.docs'::regclass,
        'id'::name,
        'body'::name,
        128,
        '{{
            "purpose":"p2-mutable-lifecycle-base",
            "base_doc_ids_authoritative":true
        }}'::jsonb
    );
    '''


def psql(
    psql_bin: Path,
    socket_dir: Path,
    port: int,
    sql: str,
) -> str:
    result = run(
        [
            str(psql_bin),
            '-X',
            '-q',
            '-t',
            '-A',
            '-h',
            str(socket_dir),
            '-p',
            str(port),
            '-d',
            'postgres',
            '-v',
            'ON_ERROR_STOP=1',
        ],
        input_text=sql,
    )
    return result.stdout.strip()


def timed(metrics: dict[str, float], name: str, action: Callable[[], T]) -> T:
    started = time.perf_counter()
    try:
        return action()
    finally:
        metrics[name] = round((time.perf_counter() - started) * 1000.0, 3)


def process_rss_kb(pid: int) -> int:
    result = run(['ps', '-o', 'rss=', '-p', str(pid)])
    return int(result.stdout.strip())


def sample_slope_kb(samples: list[dict[str, int]]) -> float:
    tail = samples[len(samples) // 2 :]
    if len(tail) < 2:
        return 0.0
    xs = [float(sample['iteration']) for sample in tail]
    ys = [float(sample['rss_kb']) for sample in tail]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    if denominator == 0.0:
        return 0.0
    return sum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(xs, ys, strict=True)
    ) / denominator


def connect(socket_dir: Path, port: int) -> psycopg.Connection[Any]:
    return psycopg.connect(
        host=str(socket_dir),
        port=port,
        dbname='postgres',
        autocommit=True,
    )


def query_hits(
    conn: psycopg.Connection[Any],
    query: str = QUERY,
) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            '''
            SELECT rank, doc_key, score, source_kind
            FROM ii42_model_mutable_query_text(
                'p2_mutable.docs_idx'::regclass,
                'p2_mutable.overlay'::regclass,
                %s,
                10,
                NULL
            )
            ORDER BY rank
            ''',
            (query,),
        )
        return [
            {
                'rank': int(row[0]),
                'doc_key': str(row[1]),
                'score': round(float(row[2]), 8),
                'source_kind': str(row[3]),
            }
            for row in cur.fetchall()
        ]


def query_digest(hits: list[dict[str, Any]]) -> list[tuple[str, float]]:
    return [
        (str(hit['doc_key']), round(float(hit['score']), 6))
        for hit in hits
    ]


def fetch_json(
    conn: psycopg.Connection[Any],
    statement: str,
    params: tuple[Any, ...] = (),
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(statement, params)
        row = cur.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'expected one JSON object from: {statement}')
    return row[0]


def fetch_scalar(
    conn: psycopg.Connection[Any],
    statement: str,
    params: tuple[Any, ...] = (),
) -> Any:
    with conn.cursor() as cur:
        cur.execute(statement, params)
        row = cur.fetchone()
    if row is None:
        raise AssertionError(f'expected one row from: {statement}')
    return row[0]


def preload(conn: psycopg.Connection[Any]) -> str:
    return str(
        fetch_scalar(
            conn,
            "SELECT ii42_generation_cache_preload("
            "'p2_mutable.docs_idx'::regclass)",
        )
    )


def maintain(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 10.0
    while True:
        result = fetch_json(
            conn,
            "SELECT ii42_model_semantic_debt_maintain("
            "'p2_mutable.docs_idx'::regclass, 64)",
        )
        if result.get('reason') != 'maintenance_lock_busy':
            return result
        if time.monotonic() >= deadline:
            raise TimeoutError(
                'semantic maintenance lock remained busy for 10 seconds'
            )
        time.sleep(0.05)


def semantic_delta_status(
    conn: psycopg.Connection[Any],
) -> dict[str, Any]:
    return fetch_json(
        conn,
        "SELECT ii42_model_mutable_semantic_delta_status("
        "'p2_mutable.docs_idx'::regclass)",
    )


def model_delta_matches_fallback(
    conn: psycopg.Connection[Any],
    status: dict[str, Any],
) -> bool:
    signature = status.get('model_delta_signature')
    if not isinstance(signature, str):
        return False
    return bool(
        fetch_scalar(
            conn,
            '''
            SELECT ii42_bytea_sha256(
                ii42_index_model_delta_load(
                    'p2_mutable.docs_idx'::regclass,
                    %s
                )
            ) = ii42_bytea_sha256(generation)
            FROM p2_mutable.generations
            WHERE generation_id =
                ii42_model_mutable_semantic_delta_generation_id(
                    'p2_mutable.docs_idx'::regclass
                )
            ''',
            (signature,),
        )
    )


def rotate_generation(
    conn: psycopg.Connection[Any],
    manifest: dict[str, Any],
    model_path: Path,
    old_generation: str,
    new_generation: str,
) -> dict[str, Any]:
    model_id = str(manifest['model_id'])
    compatibility = manifest['index_compatibility']
    atom_space = str(compatibility['atom_space'])
    scoring = str(compatibility['scoring'])
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute('DROP INDEX IF EXISTS p2_mutable.docs_rebuild_idx')
            cur.execute(
                f'''
                CREATE INDEX docs_rebuild_idx
                ON p2_mutable.docs
                USING ii42 (body)
                WITH (
                    model = {sql_literal(model_id)},
                    model_path = {sql_literal(str(model_path))},
                    generation_table = 'p2_mutable.generations',
                    generation_id = {sql_literal(new_generation)},
                    atom_space = {sql_literal(atom_space)},
                    scoring_profile = {sql_literal(scoring)},
                    model_only = true,
                    consistency = manual
                )
                '''
            )
            cur.execute(
                '''
                SELECT ii42_model_generation_build_from_text_table(
                    'p2_mutable.docs_rebuild_idx'::regclass,
                    'p2_mutable.docs'::regclass,
                    'id'::name,
                    'body'::name,
                    128,
                    jsonb_build_object(
                        'purpose', 'p2-mutable-rotated-base',
                        'base_doc_ids_authoritative', true
                    )
                )
                '''
            )
            cur.execute(
                f'''
                ALTER INDEX p2_mutable.docs_idx
                SET (generation_id = {sql_literal(new_generation)})
                '''
            )
            cur.execute(
                '''
                SELECT ii42_model_mutable_compaction_finalize(
                    'p2_mutable.docs_idx'::regclass,
                    %s,
                    jsonb_build_object('purpose', 'p2-mutable-rotation')
                )
                ''',
                (old_generation,),
            )
            finalize = cur.fetchone()[0]
            cur.execute('DROP INDEX p2_mutable.docs_rebuild_idx')
            cur.execute(
                '''
                SELECT ii42_sae_generation_delete(
                    'p2_mutable.generations'::regclass,
                    %s
                )
                ''',
                (old_generation,),
            )
    preload(conn)
    return finalize


def concurrent_read_write_probe(
    socket_dir: Path,
    port: int,
) -> dict[str, Any]:
    errors: list[str] = []

    def read_loop(worker_id: int) -> int:
        successful = 0
        try:
            with connect(socket_dir, port) as conn:
                for _ in range(6):
                    count = fetch_scalar(
                        conn,
                        '''
                        SELECT count(*)
                        FROM ii42_model_search(
                            'p2_mutable.docs_idx'::regclass,
                            %s,
                            10,
                            NULL
                        )
                        ''',
                        (QUERY,),
                    )
                    if int(count) <= 0:
                        raise AssertionError('reader returned no rows')
                    successful += 1
        except Exception as exc:  # pragma: no cover - integration reporting
            errors.append(f'reader-{worker_id}: {exc}')
        return successful

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        readers = [executor.submit(read_loop, worker_id) for worker_id in range(4)]
        with connect(socket_dir, port) as writer:
            with writer.cursor() as cur:
                cur.executemany(
                    '''
                    INSERT INTO p2_mutable.docs (id, body)
                    VALUES (%s, %s)
                    ''',
                    [
                        (
                            f'concurrent-{item}',
                            f'concurrent lifecycle document {item}',
                        )
                        for item in range(4)
                    ],
                )
            maintain(writer)
            preload(writer)
        successes = sum(future.result() for future in readers)

    return {
        'reader_queries': 24,
        'reader_successes': successes,
        'errors': errors,
    }


def stop_cluster(pg_ctl: Path, data_dir: Path, mode: str) -> None:
    run(
        [
            str(pg_ctl),
            '-D',
            str(data_dir),
            'stop',
            '-m',
            mode,
            '-w',
        ]
    )


def start_cluster(
    pg_ctl: Path,
    data_dir: Path,
    log_path: Path,
    socket_dir: Path,
    port: int,
) -> None:
    run(
        [
            str(pg_ctl),
            '-D',
            str(data_dir),
            '-l',
            str(log_path),
            '-o',
            f'-k {socket_dir} -p {port}',
            'start',
            '-w',
        ]
    )


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    manifest = load_manifest(args.model_path)
    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'
    metrics: dict[str, float] = {}
    gates: dict[str, bool] = {}
    evidence: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix='ii42_p2_mutable_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        tokenizer_fault_dir = root / 'tokenizer-fault-recovery'
        tokenizer_fault_dir.mkdir()
        vocabulary_source = (
            args.model_path
            / manifest['artifacts']['tokenizer_vocabulary']['path']
        )
        merges_source = (
            args.model_path
            / manifest['artifacts']['tokenizer_merges']['path']
        )
        vocabulary_retry_path = tokenizer_fault_dir / 'vocab.json'
        merges_retry_path = tokenizer_fault_dir / 'merges.txt'
        vocabulary_retry_path.write_text('{}\n', encoding='utf-8')
        shutil.copyfile(merges_source, merges_retry_path)
        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as handle:
            handle.write("\nshared_preload_libraries = 'ii42'\n")
            handle.write("ii42.shared_generation_cache_size = '256MB'\n")
            handle.write('ii42.onnxruntime_session_cache_size = 2\n')
            handle.write("ii42.maintenance_timer_interval_ms = '100ms'\n")
            handle.write("listen_addresses = ''\n")
            handle.write('max_worker_processes = 16\n')

        started = False
        try:
            timed(
                metrics,
                'cluster_start_ms',
                lambda: start_cluster(
                    pg_ctl,
                    data_dir,
                    log_path,
                    socket_dir,
                    args.port,
                ),
            )
            started = True
            timed(
                metrics,
                'setup_and_base_build_ms',
                lambda: psql(
                    psql_bin,
                    socket_dir,
                    args.port,
                    setup_sql(args.model_path, manifest),
                ),
            )

            with connect(socket_dir, args.port) as conn:
                preload(conn)
                tokenizer_failure_seen = False
                try:
                    fetch_json(
                        conn,
                        'SELECT ii42_p2_tokenize_debug(%s, %s, %s, 16)',
                        (
                            str(vocabulary_retry_path),
                            str(merges_retry_path),
                            QUERY,
                        ),
                    )
                except psycopg.Error:
                    tokenizer_failure_seen = True
                shutil.copyfile(vocabulary_source, vocabulary_retry_path)
                tokenizer_retry = fetch_json(
                    conn,
                    'SELECT ii42_p2_tokenize_debug(%s, %s, %s, 16)',
                    (
                        str(vocabulary_retry_path),
                        str(merges_retry_path),
                        QUERY,
                    ),
                )
                evidence['tokenizer_failure_seen'] = tokenizer_failure_seen
                evidence['tokenizer_retry_token_count'] = tokenizer_retry[
                    'token_count'
                ]
                gates['tokenizer_cache_failure_is_retryable'] = (
                    tokenizer_failure_seen
                    and int(tokenizer_retry['token_count']) > 2
                )
                with conn.transaction():
                    fetch_json(
                        conn,
                        '''
                        SELECT ii42_model_semantic_debt_record(
                            'p2_mutable.debt'::regclass,
                            'p2_mutable.docs_idx'::regclass,
                            'retry-probe',
                            'encode',
                            NULL,
                            'transient retry probe',
                            NULL,
                            '{"purpose":"retry-probe"}'::jsonb
                        )
                        ''',
                    )
                    retry_debt_id = int(
                        fetch_scalar(
                            conn,
                            '''
                            SELECT debt_id
                            FROM p2_mutable.debt
                            WHERE doc_key = 'retry-probe'
                            ''',
                        )
                    )
                    fetch_json(
                        conn,
                        '''
                        SELECT ii42_model_semantic_debt_resolve(
                            'p2_mutable.debt'::regclass,
                            'p2_mutable.docs_idx'::regclass,
                            'retry-probe',
                            'pending',
                            'synthetic transient runtime failure',
                            jsonb_build_object(
                                'expected_debt_id', %s,
                                'expected_operation', 'encode',
                                'retry_delay_seconds', 60
                            )
                        )
                        ''',
                        (retry_debt_id,),
                    )
                retry_row = fetch_json(
                    conn,
                    '''
                    SELECT jsonb_build_object(
                        'state', state,
                        'attempt_count', attempt_count,
                        'last_error', last_error,
                        'retry_delayed', updated_at > now()
                    )
                    FROM p2_mutable.debt
                    WHERE debt_id = %s
                    ''',
                    (retry_debt_id,),
                )
                retry_plan = fetch_json(
                    conn,
                    '''
                    SELECT ii42_model_semantic_maintenance_plan(
                        'p2_mutable.docs_idx'::regclass
                    )
                    ''',
                )
                evidence['semantic_debt_retry_row'] = retry_row
                evidence['semantic_debt_retry_plan'] = {
                    'maintenance_due': retry_plan['maintenance_due'],
                    'reason': retry_plan['reason'],
                    'pending_ready_tuples': retry_plan['semantic_debt'][
                        'pending_ready_tuples'
                    ],
                    'pending_retry_tuples': retry_plan['semantic_debt'][
                        'pending_retry_tuples'
                    ],
                }
                gates['semantic_debt_retry_is_bounded_and_deferred'] = (
                    retry_row['state'] == 'pending'
                    and int(retry_row['attempt_count']) == 1
                    and bool(retry_row['retry_delayed'])
                    and retry_plan['maintenance_due'] is False
                    and retry_plan['reason'] == 'semantic_retry_backoff'
                    and int(
                        retry_plan['semantic_debt']['pending_retry_tuples']
                    ) == 1
                )
                fetch_json(
                    conn,
                    '''
                    SELECT ii42_model_semantic_debt_resolve(
                        'p2_mutable.debt'::regclass,
                        'p2_mutable.docs_idx'::regclass,
                        'retry-probe',
                        'cleared',
                        NULL,
                        jsonb_build_object(
                            'expected_debt_id', %s,
                            'expected_operation', 'encode'
                        )
                    )
                    ''',
                    (retry_debt_id,),
                )
                batch_validation_seen = False
                try:
                    fetch_json(
                        conn,
                        '''
                        SELECT ii42_model_semantic_debt_record_index_batch(
                            'p2_mutable.docs_idx'::regclass,
                            ARRAY['invalid-batch-row']::text[],
                            'encode',
                            NULL,
                            ARRAY['']::text[],
                            NULL,
                            '{}'::jsonb
                        )
                        ''',
                    )
                except psycopg.Error:
                    batch_validation_seen = True
                gates['semantic_debt_batch_rejects_empty_text'] = (
                    batch_validation_seen
                    and int(
                        fetch_scalar(
                            conn,
                            '''
                            SELECT count(*)
                            FROM p2_mutable.debt
                            WHERE doc_key = 'invalid-batch-row'
                            ''',
                        )
                    ) == 0
                )
                base_hits = query_hits(conn)
                evidence['base_hits'] = base_hits
                gates['base_query_target_first'] = bool(
                    base_hits and base_hits[0]['doc_key'] == 'base-target'
                )
                if args.soak_queries > 0:
                    service_status = fetch_json(
                        conn,
                        'SELECT ii42_runtime_service_status()',
                    )
                    worker_pid = int(service_status['worker_pid'])
                    for _ in range(10):
                        query_hits(conn)
                    sample_every = max(1, args.soak_queries // 10)
                    query_latencies_ms: list[float] = []
                    rss_samples = [{
                        'iteration': 0,
                        'rss_kb': process_rss_kb(worker_pid),
                    }]
                    for iteration in range(1, args.soak_queries + 1):
                        query_started = time.perf_counter()
                        query_hits(conn)
                        query_latencies_ms.append(
                            (time.perf_counter() - query_started) * 1000.0
                        )
                        if (
                            iteration % sample_every == 0
                            or iteration == args.soak_queries
                        ):
                            rss_samples.append({
                                'iteration': iteration,
                                'rss_kb': process_rss_kb(worker_pid),
                            })
                    rss_growth_kb = (
                        rss_samples[-1]['rss_kb'] - rss_samples[0]['rss_kb']
                    )
                    rss_slope = sample_slope_kb(rss_samples)
                    sorted_latencies = sorted(query_latencies_ms)
                    p95_index = max(
                        0,
                        (95 * len(sorted_latencies) + 99) // 100 - 1,
                    )
                    evidence['runtime_worker_soak'] = {
                        'queries': args.soak_queries,
                        'worker_pid': worker_pid,
                        'growth_kb': rss_growth_kb,
                        'tail_slope_kb_per_query': round(rss_slope, 4),
                        'mean_query_ms': round(
                            sum(query_latencies_ms)
                            / len(query_latencies_ms),
                            4,
                        ),
                        'p95_query_ms': round(
                            sorted_latencies[p95_index],
                            4,
                        ),
                        'samples': rss_samples,
                    }
                    gates['runtime_worker_rss_is_bounded'] = (
                        rss_growth_kb <= 16384 and rss_slope <= 64.0
                    )

                rollback_digest_before = query_digest(base_hits)
                rollback_debt_before = int(
                    fetch_scalar(
                        conn,
                        'SELECT count(*) FROM p2_mutable.debt',
                    )
                )
                rollback_identity_before = int(
                    fetch_scalar(
                        conn,
                        'SELECT count(*) FROM p2_mutable.identity',
                    )
                )
                with conn.cursor() as cur:
                    cur.execute('BEGIN')
                    cur.execute(
                        '''
                        INSERT INTO p2_mutable.docs (id, body)
                        VALUES ('rollback-only', 'rolled back semantic row')
                        '''
                    )
                    cur.execute(
                        '''
                        UPDATE p2_mutable.docs
                        SET body = 'rolled back medical mutation'
                        WHERE id = 'base-medical'
                        '''
                    )
                    cur.execute(
                        "DELETE FROM p2_mutable.docs WHERE id = 'base-db'"
                    )
                    cur.execute('ROLLBACK')
                rollback_digest_after = query_digest(query_hits(conn))
                rollback_source_ok = bool(
                    fetch_scalar(
                        conn,
                        '''
                        SELECT
                            NOT EXISTS (
                                SELECT 1 FROM p2_mutable.docs
                                WHERE id = 'rollback-only'
                            )
                            AND EXISTS (
                                SELECT 1 FROM p2_mutable.docs
                                WHERE id = 'base-medical'
                                AND body =
                                    'cardiovascular treatment and clinical '
                                    'trial evidence'
                            )
                            AND EXISTS (
                                SELECT 1 FROM p2_mutable.docs
                                WHERE id = 'base-db'
                            )
                        ''',
                    )
                )
                rollback_debt_after = int(
                    fetch_scalar(
                        conn,
                        'SELECT count(*) FROM p2_mutable.debt',
                    )
                )
                rollback_identity_after = int(
                    fetch_scalar(
                        conn,
                        'SELECT count(*) FROM p2_mutable.identity',
                    )
                )
                evidence['rollback'] = {
                    'source_restored': rollback_source_ok,
                    'debt_before': rollback_debt_before,
                    'debt_after': rollback_debt_after,
                    'identity_before': rollback_identity_before,
                    'identity_after': rollback_identity_after,
                    'digest_before': rollback_digest_before,
                    'digest_after': rollback_digest_after,
                }
                gates['transaction_rollback_is_atomic'] = (
                    rollback_source_ok
                    and rollback_debt_before == rollback_debt_after
                    and rollback_identity_before == rollback_identity_after
                    and rollback_digest_before == rollback_digest_after
                )

                with conn.cursor() as cur:
                    cur.execute(
                        '''
                        INSERT INTO p2_mutable.docs (id, body)
                        VALUES (
                            'inserted-target',
                            'rare zebra quantum flux capacitor rare zebra '
                            'quantum flux capacitor'
                        )
                        '''
                    )
                inserted_key = str(
                    fetch_scalar(
                        conn,
                        '''
                        SELECT doc_key
                        FROM p2_mutable.debt
                        WHERE operation = 'encode' AND state = 'pending'
                        ORDER BY debt_id DESC
                        LIMIT 1
                        ''',
                    )
                )
                gates['insert_debt_uses_stable_id'] = (
                    inserted_key == 'inserted-target'
                )
                insert_maintain = timed(
                    metrics,
                    'insert_maintain_ms',
                    lambda: maintain(conn),
                )
                preload(conn)
                inserted_hits = query_hits(conn)
                evidence['insert_maintain'] = insert_maintain
                evidence['inserted_key'] = inserted_key
                evidence['inserted_hits'] = inserted_hits
                gates['insert_visible_after_maintenance'] = inserted_key in {
                    str(hit['doc_key']) for hit in inserted_hits
                }

                relation_status_before_online = semantic_delta_status(conn)
                relation_digest_before_online = query_digest(inserted_hits)
                relation_fallback_parity = model_delta_matches_fallback(
                    conn,
                    relation_status_before_online,
                )
                online_maintain = str(
                    fetch_scalar(
                        conn,
                        "SELECT ii42_index_try_maintain("
                        "'p2_mutable.docs_idx'::regclass)",
                    )
                )
                preload(conn)
                relation_status_after_online = semantic_delta_status(conn)
                relation_digest_after_online = query_digest(query_hits(conn))
                evidence['relation_model_delta_before_online'] = (
                    relation_status_before_online
                )
                evidence['relation_model_delta_fallback_parity'] = (
                    relation_fallback_parity
                )
                evidence['online_maintain'] = online_maintain
                evidence['relation_model_delta_after_online'] = (
                    relation_status_after_online
                )
                gates['relation_model_delta_is_primary_and_auditable'] = (
                    relation_status_before_online.get(
                        'relation_model_delta_current'
                    ) is True
                    and relation_status_before_online.get(
                        'foreground_semantic_delta_query_source'
                    ) == 'relation_model_delta'
                    and relation_fallback_parity
                )
                gates['online_maintenance_preserves_model_delta'] = (
                    relation_status_after_online.get(
                        'relation_model_delta_current'
                    ) is True
                    and relation_status_after_online.get(
                        'model_delta_signature'
                    )
                    == relation_status_before_online.get(
                        'model_delta_signature'
                    )
                    and relation_digest_after_online
                    == relation_digest_before_online
                )

                with conn.cursor() as cur:
                    cur.execute('REINDEX INDEX p2_mutable.docs_idx')
                relation_status_after_reindex = semantic_delta_status(conn)
                fallback_digest_after_reindex = query_digest(query_hits(conn))
                reindex_republish = maintain(conn)
                preload(conn)
                relation_status_after_republish = semantic_delta_status(conn)
                relation_digest_after_republish = query_digest(query_hits(conn))
                evidence['relation_model_delta_after_reindex'] = (
                    relation_status_after_reindex
                )
                evidence['reindex_fallback_digest'] = (
                    fallback_digest_after_reindex
                )
                evidence['reindex_republish'] = reindex_republish
                evidence['relation_model_delta_after_republish'] = (
                    relation_status_after_republish
                )
                gates['blocking_reindex_fallback_and_republish'] = (
                    relation_status_after_reindex.get(
                        'relation_model_delta_exists'
                    ) is False
                    and fallback_digest_after_reindex
                    == relation_digest_before_online
                    and relation_status_after_republish.get(
                        'relation_model_delta_current'
                    ) is True
                    and relation_status_after_republish.get(
                        'foreground_semantic_delta_query_source'
                    ) == 'relation_model_delta'
                    and relation_digest_after_republish
                    == relation_digest_before_online
                )

            timed(
                metrics,
                'crash_stop_ms',
                lambda: stop_cluster(pg_ctl, data_dir, 'immediate'),
            )
            started = False
            timed(
                metrics,
                'crash_recovery_start_ms',
                lambda: start_cluster(
                    pg_ctl,
                    data_dir,
                    log_path,
                    socket_dir,
                    args.port,
                ),
            )
            started = True

            with connect(socket_dir, args.port) as conn:
                preload(conn)
                recovered_hits = query_hits(conn)
                recovered_model_delta = semantic_delta_status(conn)
                evidence['recovered_delta_hits'] = recovered_hits
                evidence['recovered_model_delta'] = recovered_model_delta
                gates['crash_restart_preserves_delta'] = inserted_key in {
                    str(hit['doc_key']) for hit in recovered_hits
                }
                gates['crash_restart_preserves_relation_model_delta'] = (
                    recovered_model_delta.get(
                        'relation_model_delta_current'
                    ) is True
                    and recovered_model_delta.get(
                        'foreground_semantic_delta_query_source'
                    ) == 'relation_model_delta'
                )

                with conn.cursor() as cur:
                    cur.execute(
                        '''
                        UPDATE p2_mutable.docs
                        SET body = 'ordinary cooking recipe unrelated document'
                        WHERE id = 'inserted-target'
                        '''
                    )
                    cur.execute(
                        '''
                        UPDATE p2_mutable.docs
                        SET body = 'final repeated update lifecycle marker'
                        WHERE id = 'inserted-target'
                        '''
                    )
                new_key = str(
                    fetch_scalar(
                        conn,
                        '''
                        SELECT doc_key
                        FROM p2_mutable.debt
                        WHERE operation = 'encode' AND state = 'pending'
                        ORDER BY debt_id DESC
                        LIMIT 1
                        ''',
                    )
                )
                with conn.cursor() as cur:
                    cur.execute('VACUUM p2_mutable.docs')
                update_old_delete_debt = int(
                    fetch_scalar(
                        conn,
                        '''
                        SELECT count(*)
                        FROM p2_mutable.debt
                        WHERE doc_key = %s AND operation = 'delete'
                        ''',
                        (inserted_key,),
                    )
                )
                update_maintain = timed(
                    metrics,
                    'update_maintain_ms',
                    lambda: maintain(conn),
                )
                preload(conn)
                updated_hits = query_hits(conn)
                latest_update_hits = query_hits(
                    conn,
                    'final repeated update lifecycle marker',
                )
                latest_pending_input = str(
                    fetch_scalar(
                        conn,
                        '''
                        SELECT input_text
                        FROM p2_mutable.debt
                        WHERE doc_key = 'inserted-target'
                        ORDER BY debt_id DESC
                        LIMIT 1
                        ''',
                    )
                )
                update_identity_states = fetch_json(
                    conn,
                    '''
                    SELECT jsonb_build_object(
                        'current', count(*) FILTER (
                            WHERE state = 'current'
                        ),
                        'superseded', count(*) FILTER (
                            WHERE state = 'superseded'
                        ),
                        'deleted', count(*) FILTER (
                            WHERE state = 'deleted'
                        )
                    )
                    FROM p2_mutable.identity
                    WHERE index_oid = 'p2_mutable.docs_idx'::regclass::oid
                    AND doc_key = 'inserted-target'
                    ''',
                )
                evidence['updated_key'] = new_key
                evidence['update_old_delete_debt_rows'] = update_old_delete_debt
                evidence['update_maintain'] = update_maintain
                evidence['updated_hits'] = updated_hits
                evidence['latest_update_hits'] = latest_update_hits
                evidence['latest_pending_input'] = latest_pending_input
                evidence['update_identity_states'] = update_identity_states
                gates['update_old_version_hidden'] = inserted_key not in {
                    str(hit['doc_key']) for hit in updated_hits
                }
                gates['repeated_update_uses_latest_value'] = (
                    latest_pending_input
                    == 'final repeated update lifecycle marker'
                    and bool(latest_update_hits)
                    and latest_update_hits[0]['doc_key'] == 'inserted-target'
                    and latest_update_hits[0]['source_kind'] == 'delta'
                    and update_old_delete_debt == 0
                    and int(update_identity_states['current']) == 1
                    and int(update_identity_states['superseded']) == 2
                    and int(update_identity_states['deleted']) == 0
                )

                astronomy_query = 'astronomy galaxy telescope observation'
                astronomy_hits_before = query_hits(conn, astronomy_query)
                with conn.cursor() as cur:
                    cur.execute(
                        '''
                        UPDATE p2_mutable.docs
                        SET body = 'ordinary updated base document'
                        WHERE id = 'base-space'
                        '''
                    )
                base_update_maintain = timed(
                    metrics,
                    'base_update_maintain_ms',
                    lambda: maintain(conn),
                )
                preload(conn)
                astronomy_hits_after = query_hits(conn, astronomy_query)
                updated_base_hits = query_hits(
                    conn,
                    'ordinary updated base document',
                )
                evidence['astronomy_hits_before_base_update'] = (
                    astronomy_hits_before
                )
                evidence['base_update_maintain'] = base_update_maintain
                evidence['astronomy_hits_after_base_update'] = (
                    astronomy_hits_after
                )
                evidence['updated_base_hits'] = updated_base_hits
                astronomy_before_by_key = {
                    str(hit['doc_key']): hit
                    for hit in astronomy_hits_before
                }
                astronomy_after_by_key = {
                    str(hit['doc_key']): hit
                    for hit in astronomy_hits_after
                }
                gates['base_update_overrides_old_generation_row'] = (
                    astronomy_before_by_key.get('base-space', {}).get(
                        'source_kind'
                    ) == 'base'
                    and (
                        'base-space' not in astronomy_after_by_key
                        or (
                            astronomy_after_by_key['base-space'][
                                'source_kind'
                            ] == 'delta'
                            and astronomy_after_by_key['base-space']['score']
                            < astronomy_before_by_key['base-space']['score']
                        )
                    )
                    and bool(updated_base_hits)
                    and updated_base_hits[0]['doc_key'] == 'base-space'
                    and updated_base_hits[0]['source_kind'] == 'delta'
                )

                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM p2_mutable.docs WHERE id = 'base-target'"
                    )
                    cur.execute('VACUUM p2_mutable.docs')
                delete_maintain = timed(
                    metrics,
                    'delete_maintain_ms',
                    lambda: maintain(conn),
                )
                preload(conn)
                deleted_hits = query_hits(conn)
                evidence['delete_maintain'] = delete_maintain
                evidence['deleted_hits'] = deleted_hits
                gates['base_delete_hidden'] = 'base-target' not in {
                    str(hit['doc_key']) for hit in deleted_hits
                }

                with conn.cursor() as cur:
                    cur.execute(
                        '''
                        INSERT INTO p2_mutable.docs (id, body)
                        VALUES (
                            'roundtrip-target',
                            'roundtrip original lifecycle sentinel'
                        )
                        '''
                    )
                maintain(conn)
                preload(conn)
                roundtrip_insert_hits = query_hits(
                    conn,
                    'roundtrip original lifecycle sentinel',
                )
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM p2_mutable.docs "
                        "WHERE id = 'roundtrip-target'"
                    )
                    cur.execute('VACUUM p2_mutable.docs')
                roundtrip_delete_debt = fetch_scalar(
                    conn,
                    '''
                    SELECT COALESCE(
                        jsonb_agg(
                            jsonb_build_object(
                                'operation', operation,
                                'state', state,
                                'heap_tid', heap_tid::text
                            )
                            ORDER BY debt_id
                        ),
                        '[]'::jsonb
                    )
                    FROM p2_mutable.debt
                    WHERE doc_key = 'roundtrip-target'
                    ''',
                )
                roundtrip_delete_identity = fetch_scalar(
                    conn,
                    '''
                    SELECT COALESCE(
                        jsonb_agg(
                            jsonb_build_object(
                                'state', state,
                                'heap_tid', heap_tid::text
                            )
                            ORDER BY identity_id
                        ),
                        '[]'::jsonb
                    )
                    FROM p2_mutable.identity
                    WHERE index_oid =
                        'p2_mutable.docs_idx'::regclass::oid
                    AND doc_key = 'roundtrip-target'
                    ''',
                )
                roundtrip_delete_maintain = maintain(conn)
                preload(conn)
                roundtrip_deleted_hits = query_hits(
                    conn,
                    'roundtrip original lifecycle sentinel',
                )
                roundtrip_deleted_overlay = fetch_scalar(
                    conn,
                    '''
                    SELECT COALESCE(
                        jsonb_agg(
                            jsonb_build_object(
                                'operation', operation,
                                'heap_tid', heap_tid::text
                            )
                        ),
                        '[]'::jsonb
                    )
                    FROM p2_mutable.overlay
                    WHERE index_oid =
                        'p2_mutable.docs_idx'::regclass::oid
                    AND generation_id = 'p2_mutable_v1'
                    AND doc_key = 'roundtrip-target'
                    ''',
                )
                with conn.cursor() as cur:
                    cur.execute(
                        '''
                        INSERT INTO p2_mutable.docs (id, body)
                        VALUES (
                            'roundtrip-target',
                            'roundtrip restored replacement sentinel'
                        )
                        '''
                    )
                maintain(conn)
                preload(conn)
                roundtrip_restored_hits = query_hits(
                    conn,
                    'roundtrip restored replacement sentinel',
                )
                roundtrip_overlay_operation = str(
                    fetch_scalar(
                        conn,
                        '''
                        SELECT operation
                        FROM p2_mutable.overlay
                        WHERE index_oid =
                            'p2_mutable.docs_idx'::regclass::oid
                        AND generation_id = 'p2_mutable_v1'
                        AND doc_key = 'roundtrip-target'
                        ''',
                    )
                )
                evidence['roundtrip_insert_hits'] = roundtrip_insert_hits
                evidence['roundtrip_delete_debt'] = roundtrip_delete_debt
                evidence['roundtrip_delete_identity'] = (
                    roundtrip_delete_identity
                )
                evidence['roundtrip_delete_maintain'] = (
                    roundtrip_delete_maintain
                )
                evidence['roundtrip_deleted_hits'] = roundtrip_deleted_hits
                evidence['roundtrip_deleted_overlay'] = (
                    roundtrip_deleted_overlay
                )
                evidence['roundtrip_restored_hits'] = roundtrip_restored_hits
                evidence['roundtrip_overlay_operation'] = (
                    roundtrip_overlay_operation
                )
                gates['delete_reinsert_same_id_recovers'] = (
                    bool(roundtrip_insert_hits)
                    and roundtrip_insert_hits[0]['doc_key']
                    == 'roundtrip-target'
                    and 'roundtrip-target' not in {
                        str(hit['doc_key'])
                        for hit in roundtrip_deleted_hits
                    }
                    and bool(roundtrip_restored_hits)
                    and roundtrip_restored_hits[0]['doc_key']
                    == 'roundtrip-target'
                    and roundtrip_restored_hits[0]['source_kind'] == 'delta'
                    and roundtrip_overlay_operation == 'delta'
                )

                with conn.cursor() as cur:
                    cur.execute(
                        '''
                        ALTER INDEX p2_mutable.docs_idx SET (
                            auto_rebuild_threshold = 0,
                            auto_rebuild_delta_bytes = 0
                        )
                        '''
                    )
                    cur.execute(
                        '''
                        INSERT INTO p2_mutable.docs (id, body)
                        VALUES (
                            'threshold-zero-target',
                            'threshold disabled vacuum lifecycle sentinel'
                        )
                        '''
                    )
                maintain(conn)
                preload(conn)
                threshold_zero_insert_hits = query_hits(
                    conn,
                    'threshold disabled vacuum lifecycle sentinel',
                )
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM p2_mutable.docs "
                        "WHERE id = 'threshold-zero-target'"
                    )
                    cur.execute('VACUUM p2_mutable.docs')
                threshold_zero_delete_debt = int(
                    fetch_scalar(
                        conn,
                        '''
                        SELECT count(*)
                        FROM p2_mutable.debt
                        WHERE doc_key = 'threshold-zero-target'
                        AND operation = 'delete'
                        AND state = 'pending'
                        ''',
                    )
                )
                threshold_zero_delete_maintain = timed(
                    metrics,
                    'threshold_disabled_delete_maintain_ms',
                    lambda: maintain(conn),
                )
                preload(conn)
                threshold_zero_deleted_hits = query_hits(
                    conn,
                    'threshold disabled vacuum lifecycle sentinel',
                )
                evidence['threshold_zero_insert_hits'] = (
                    threshold_zero_insert_hits
                )
                evidence['threshold_zero_delete_debt'] = (
                    threshold_zero_delete_debt
                )
                evidence['threshold_zero_delete_maintain'] = (
                    threshold_zero_delete_maintain
                )
                evidence['threshold_zero_deleted_hits'] = (
                    threshold_zero_deleted_hits
                )
                gates['threshold_disabled_delete_converges'] = (
                    bool(threshold_zero_insert_hits)
                    and threshold_zero_insert_hits[0]['doc_key']
                    == 'threshold-zero-target'
                    and threshold_zero_delete_debt == 1
                    and 'threshold-zero-target' not in {
                        str(hit['doc_key'])
                        for hit in threshold_zero_deleted_hits
                    }
                )

                finalize_v2 = timed(
                    metrics,
                    'rotation_rebuild_v2_ms',
                    lambda: rotate_generation(
                        conn,
                        manifest,
                        args.model_path,
                        'p2_mutable_v1',
                        'p2_mutable_v2',
                    ),
                )
                rebuilt_hits = query_hits(conn)
                evidence['rotation_finalize_v2'] = finalize_v2
                evidence['rebuilt_hits'] = rebuilt_hits
                rebuilt_keys = {
                    str(hit['doc_key']) for hit in rebuilt_hits
                }
                gates['rotation_rebuild_restores_source_truth'] = (
                    'base-target' not in rebuilt_keys
                    and inserted_key not in rebuilt_keys
                )

            concurrency = timed(
                metrics,
                'concurrent_read_write_ms',
                lambda: concurrent_read_write_probe(socket_dir, args.port),
            )
            evidence['concurrency'] = concurrency
            gates['concurrent_read_write_stable'] = (
                not concurrency['errors']
                and concurrency['reader_successes']
                == concurrency['reader_queries']
            )

            with connect(socket_dir, args.port) as conn:
                rotate_generation(
                    conn,
                    manifest,
                    args.model_path,
                    'p2_mutable_v2',
                    'p2_mutable_v3',
                )
                digest_v3 = query_digest(query_hits(conn))
                timed(
                    metrics,
                    'rotation_rebuild_v4_ms',
                    lambda: rotate_generation(
                        conn,
                        manifest,
                        args.model_path,
                        'p2_mutable_v3',
                        'p2_mutable_v4',
                    ),
                )
                digest_v4 = query_digest(query_hits(conn))
                evidence['digest_v3'] = digest_v3
                evidence['digest_v4'] = digest_v4
                gates['repeated_rebuild_idempotent'] = digest_v3 == digest_v4

                timed(
                    metrics,
                    'reindex_ms',
                    lambda: conn.execute(
                        'REINDEX INDEX p2_mutable.docs_idx'
                    ),
                )
                preload(conn)
                digest_reindex = query_digest(query_hits(conn))
                evidence['digest_reindex'] = digest_reindex
                gates['reindex_preserves_results'] = digest_reindex == digest_v4

            stop_cluster(pg_ctl, data_dir, 'fast')
            started = False
            timed(
                metrics,
                'clean_restart_ms',
                lambda: start_cluster(
                    pg_ctl,
                    data_dir,
                    log_path,
                    socket_dir,
                    args.port,
                ),
            )
            started = True

            with connect(socket_dir, args.port) as conn:
                preload(conn)
                digest_restart = query_digest(query_hits(conn))
                evidence['digest_restart'] = digest_restart
                gates['restart_after_rebuild_preserves_results'] = (
                    digest_restart == digest_v4
                )
                debt_status = fetch_json(
                    conn,
                    '''
                    SELECT ii42_model_semantic_debt_status(
                        'p2_mutable.debt'::regclass,
                        'p2_mutable.docs_idx'::regclass
                    )
                    ''',
                )
                deployment = fetch_json(
                    conn,
                    "SELECT ii42_model_deployment_status("
                    "'p2_mutable.docs_idx'::regclass)",
                )
                overlay_rows = int(
                    fetch_scalar(
                        conn,
                        '''
                        SELECT count(*)
                        FROM p2_mutable.overlay
                        WHERE index_oid = 'p2_mutable.docs_idx'::regclass::oid
                        ''',
                    )
                )
                generation_ids = fetch_scalar(
                    conn,
                    '''
                    SELECT array_agg(generation_id ORDER BY generation_id)
                    FROM p2_mutable.generations
                    ''',
                )
                identity_status = fetch_json(
                    conn,
                    '''
                    SELECT jsonb_build_object(
                        'total', count(*),
                        'current', count(*) FILTER (
                            WHERE state = 'current'
                        ),
                        'non_current', count(*) FILTER (
                            WHERE state <> 'current'
                        ),
                        'source_rows', (
                            SELECT count(*) FROM p2_mutable.docs
                        ),
                        'missing_source_rows', (
                            SELECT count(*)
                            FROM p2_mutable.docs AS source
                            WHERE NOT EXISTS (
                                SELECT 1
                                FROM p2_mutable.identity AS identity
                                WHERE identity.index_oid =
                                    'p2_mutable.docs_idx'::regclass::oid
                                AND identity.doc_key = source.id
                                AND identity.heap_tid = source.ctid
                                AND identity.state = 'current'
                            )
                        )
                    )
                    FROM p2_mutable.identity
                    WHERE index_oid = 'p2_mutable.docs_idx'::regclass::oid
                    ''',
                )
                evidence['final_debt_status'] = debt_status
                evidence['final_deployment'] = {
                    'generation_ready': deployment.get('generation_ready'),
                    'runtime_ready': deployment.get('runtime_ready'),
                    'text_query_ready': deployment.get('text_query_ready'),
                }
                evidence['final_overlay_rows'] = overlay_rows
                evidence['final_generation_ids'] = generation_ids
                evidence['final_identity_status'] = identity_status
                gates['no_pending_semantic_debt'] = (
                    int(debt_status['pending_total_tuples']) == 0
                    and int(debt_status['failed_tuples']) == 0
                )
                gates['final_overlay_compacted'] = overlay_rows == 0
                gates['final_deployment_ready'] = (
                    deployment.get('text_query_ready') is True
                )
                gates['only_active_generation_remains'] = generation_ids == [
                    'p2_mutable_v4'
                ]
                gates['identity_map_matches_source'] = (
                    int(identity_status['total'])
                    == int(identity_status['source_rows'])
                    == int(identity_status['current'])
                    and int(identity_status['non_current']) == 0
                    and int(identity_status['missing_source_rows']) == 0
                )
        except Exception:
            if log_path.exists():
                print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
            raise
        finally:
            if started:
                run(
                    [
                        str(pg_ctl),
                        '-D',
                        str(data_dir),
                        'stop',
                        '-m',
                        'fast',
                    ],
                    check=False,
                )

    return {
        'route': 'P2.1 b1.125 real ONNX mutable lifecycle',
        'model_path': str(args.model_path),
        'model_id': manifest['model_id'],
        'runtime_abi': manifest['runtime_abi'],
        'query': QUERY,
        'gates': gates,
        'passed_gates': sum(gates.values()),
        'total_gates': len(gates),
        'all_gates_passed': all(gates.values()),
        'metrics_ms': metrics,
        'evidence': evidence,
    }


def main() -> None:
    args = parse_args()
    report = run_audit(args)
    rendered = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
    if not report['all_gates_passed'] and not args.allow_known_failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
