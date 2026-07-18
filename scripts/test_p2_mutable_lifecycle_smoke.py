#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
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
QUERY = 'obsidian hummingbird quantum relay exact sentinel'
T = TypeVar('T')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Validate the unified ii42 SAE index through CREATE, CRUD, '
            'VACUUM, REINDEX, restart, and DROP.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--port', type=int, default=55437)
    parser.add_argument('--soak-queries', type=int, default=0)
    parser.add_argument('--mixed-soak-cycles', type=int, default=0)
    parser.add_argument('--output', type=Path)
    parser.add_argument(
        '--allow-known-failures',
        action='store_true',
        help='Write the report without returning a failing exit code.',
    )
    return parser.parse_args()


def run(
    command: list[str],
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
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


def timed(metrics: dict[str, float], name: str, action: Callable[[], T]) -> T:
    started = time.perf_counter()
    try:
        return action()
    finally:
        metrics[name] = round((time.perf_counter() - started) * 1000.0, 3)


def load_manifest(model_path: Path) -> dict[str, Any]:
    manifest_path = model_path / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'model manifest does not exist: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('runtime_abi') != 'ii42_p2_unified_text_atoms_v1':
        raise ValueError(
            'model is not a P2 unified posting runtime: '
            f'{manifest.get("runtime_abi")!r}'
        )
    return manifest


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def connect(socket_dir: Path, port: int) -> psycopg.Connection[Any]:
    return psycopg.connect(
        dbname='postgres',
        user='postgres',
        host=str(socket_dir),
        port=port,
        autocommit=True,
    )


def fetch_json(
    connection: psycopg.Connection[Any],
    query: str,
    params: tuple[Any, ...] = (),
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(query, params)
        row = cursor.fetchone()
    if row is None:
        raise RuntimeError('expected one JSON result row')
    value = row[0]
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise TypeError(f'expected JSON object, got {type(value).__name__}')
    return value


def index_status(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    return fetch_json(
        connection,
        "SELECT ii42_index_status('p2_mutable.docs_idx'::regclass)",
    )


def generation_identity(status: dict[str, Any]) -> str:
    return str(status['generation']['generation_id'])


def semantic_records(status: dict[str, Any]) -> int:
    return int(status['generation']['semantic']['record_count'])


def unified_generation_ready(
    status: dict[str, Any],
    *,
    expected_records: int,
) -> bool:
    generation = status.get('generation')
    if not isinstance(generation, dict):
        return False
    lexical = generation.get('lexical')
    semantic = generation.get('semantic')
    if not isinstance(lexical, dict) or not isinstance(semantic, dict):
        return False
    return (
        status.get('query_ready') is True
        and generation.get('atomic') is True
        and generation.get('valid') is True
        and bool(generation.get('generation_id'))
        and int(generation.get('generation', 0)) > 0
        and int(lexical.get('pages', 0)) > 0
        and semantic.get('present') is True
        and semantic.get('valid') is True
        and semantic.get('active') is True
        and 'generation' not in semantic
        and int(semantic.get('record_count', -1)) == expected_records
    )


def lexical_generation_ready(
    status: dict[str, Any],
    *,
    expected_docs: int,
) -> bool:
    generation = status.get('generation')
    if not isinstance(generation, dict):
        return False
    lexical = generation.get('lexical')
    semantic = generation.get('semantic')
    if not isinstance(lexical, dict) or not isinstance(semantic, dict):
        return False
    return (
        status.get('query_ready') is True
        and status.get('sae_enabled') is False
        and generation.get('atomic') is True
        and generation.get('valid') is True
        and bool(generation.get('generation_id'))
        and int(generation.get('docs', -1)) == expected_docs
        and int(lexical.get('pages', 0)) > 0
        and semantic.get('present') is False
        and semantic.get('active') is False
        and int(semantic.get('record_count', -1)) == 0
    )


def query_hits(
    connection: psycopg.Connection[Any],
    query_text: str = QUERY,
) -> list[tuple[str, float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT source.id, hit.score::float8
            FROM ii42_search(
                'p2_mutable.docs_idx'::regclass,
                %s,
                20
            ) AS hit
            JOIN p2_mutable.docs AS source
              ON source.ctid = hit.ctid
            ORDER BY hit.score DESC, source.id
            """,
            (query_text,),
        )
        return [(str(row[0]), float(row[1])) for row in cursor.fetchall()]


def query_digest(hits: list[tuple[str, float]]) -> list[tuple[str, float]]:
    return [(doc_id, round(score, 5)) for doc_id, score in hits]


def eventual_status(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    return fetch_json(
        connection,
        "SELECT ii42_index_status('p2_eventual.docs_idx'::regclass)",
    )


def eventual_query_hits(
    connection: psycopg.Connection[Any],
) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT source.id
            FROM ii42_search(
                'p2_eventual.docs_idx'::regclass,
                %s,
                20
            ) AS hit
            JOIN p2_eventual.docs AS source
              ON source.ctid = hit.ctid
            ORDER BY hit.score DESC, source.id
            """,
            (QUERY,),
        )
        return [str(row[0]) for row in cursor.fetchall()]


def bm25_status(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    return fetch_json(
        connection,
        "SELECT ii42_index_status('p2_bm25.docs_idx'::regclass)",
    )


def bm25_query_hits(
    connection: psycopg.Connection[Any],
) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT source.id
            FROM ii42_search(
                'p2_bm25.docs_idx'::regclass,
                %s,
                20
            ) AS hit
            JOIN p2_bm25.docs AS source
              ON source.ctid = hit.ctid
            ORDER BY hit.score DESC, source.id
            """,
            (QUERY,),
        )
        return [str(row[0]) for row in cursor.fetchall()]


def relation_names(connection: psycopg.Connection[Any]) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT relation.relname
            FROM pg_catalog.pg_class AS relation
            JOIN pg_catalog.pg_namespace AS namespace
              ON namespace.oid = relation.relnamespace
            WHERE namespace.nspname = 'p2_mutable'
            ORDER BY relation.relname
            """
        )
        return [str(row[0]) for row in cursor.fetchall()]


def configure_cluster(data_dir: Path, socket_dir: Path, port: int) -> None:
    config = data_dir / 'postgresql.conf'
    with config.open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        handle.write("listen_addresses = ''\n")
        handle.write(f"unix_socket_directories = '{socket_dir}'\n")
        handle.write(f'port = {port}\n')
        handle.write('max_worker_processes = 16\n')
        handle.write("ii42.maintenance_timer_interval_ms = '100ms'\n")
        handle.write("ii42.shared_generation_cache_size = '256MB'\n")


def start_cluster(pg_ctl: Path, data_dir: Path, log_path: Path) -> None:
    run(
        [
            str(pg_ctl),
            '-D',
            str(data_dir),
            '-l',
            str(log_path),
            'start',
            '-w',
        ]
    )


def restart_cluster(pg_ctl: Path, data_dir: Path, log_path: Path) -> None:
    run(
        [
            str(pg_ctl),
            '-D',
            str(data_dir),
            '-l',
            str(log_path),
            'restart',
            '-m',
            'fast',
            '-w',
        ]
    )


def stop_cluster(pg_ctl: Path, data_dir: Path) -> None:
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


def setup(
    connection: psycopg.Connection[Any],
    model_path: Path,
) -> None:
    ddl = f"""
        CREATE EXTENSION ii42;
        CREATE SCHEMA p2_mutable;
        CREATE TABLE p2_mutable.docs (
            id text PRIMARY KEY,
            body text NOT NULL
        );
        INSERT INTO p2_mutable.docs VALUES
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
            sae = true,
            model_path = {sql_literal(str(model_path))},
            consistency = realtime
        );
    """
    with connection.cursor() as cursor:
        cursor.execute(ddl)


def setup_eventual(
    connection: psycopg.Connection[Any],
    model_path: Path,
) -> None:
    ddl = f"""
        CREATE SCHEMA p2_eventual;
        CREATE TABLE p2_eventual.docs (
            id text PRIMARY KEY,
            body text NOT NULL
        );
        INSERT INTO p2_eventual.docs VALUES
            ('eventual-base-a', 'database index maintenance'),
            ('eventual-base-b', 'semantic retrieval baseline');
        CREATE INDEX docs_idx
        ON p2_eventual.docs
        USING ii42 (body)
        WITH (
            sae = true,
            model_path = {sql_literal(str(model_path))},
            consistency = eventual,
            auto_rebuild_threshold = 1
        );
    """
    with connection.cursor() as cursor:
        cursor.execute(ddl)


def setup_bm25(connection: psycopg.Connection[Any]) -> None:
    ddl = """
        CREATE SCHEMA p2_bm25;
        CREATE TABLE p2_bm25.docs (
            id text PRIMARY KEY,
            body text NOT NULL
        );
        INSERT INTO p2_bm25.docs VALUES
            ('bm25-base-a', 'database index maintenance'),
            ('bm25-base-b', 'semantic retrieval baseline');
        CREATE INDEX docs_idx
        ON p2_bm25.docs
        USING ii42 (body)
        WITH (
            sae = false,
            consistency = realtime
        );
    """
    with connection.cursor() as cursor:
        cursor.execute(ddl)


def run_mixed_soak(
    connection: psycopg.Connection[Any],
    cycles: int,
) -> dict[str, Any]:
    for cycle in range(cycles):
        doc_id = f'soak-{cycle}'
        insert_text = f'{QUERY} cycle {cycle}'
        update_text = f'{QUERY} updated cycle {cycle}'
        with connection.cursor() as cursor:
            cursor.execute(
                'INSERT INTO p2_mutable.docs VALUES (%s, %s)',
                (doc_id, insert_text),
            )
        if doc_id not in {item[0] for item in query_hits(connection)}:
            raise RuntimeError(f'inserted soak document is not visible: {doc_id}')
        with connection.cursor() as cursor:
            cursor.execute(
                'UPDATE p2_mutable.docs SET body = %s WHERE id = %s',
                (update_text, doc_id),
            )
        if doc_id not in {item[0] for item in query_hits(connection)}:
            raise RuntimeError(f'updated soak document is not visible: {doc_id}')
        with connection.cursor() as cursor:
            cursor.execute(
                'DELETE FROM p2_mutable.docs WHERE id = %s',
                (doc_id,),
            )
            cursor.execute('VACUUM p2_mutable.docs')
        if doc_id in {item[0] for item in query_hits(connection)}:
            raise RuntimeError(f'deleted soak document remains visible: {doc_id}')

    status = index_status(connection)
    with connection.cursor() as cursor:
        cursor.execute('SELECT count(*) FROM p2_mutable.docs')
        table_rows = int(cursor.fetchone()[0])
    return {
        'cycles': cycles,
        'table_rows': table_rows,
        'semantic_records': semantic_records(status),
        'query_ready': bool(status['query_ready']),
    }


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    manifest = load_manifest(args.model_path)
    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'
    metrics: dict[str, float] = {}
    gates: dict[str, bool] = {}
    evidence: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix='ii42_unified_lifecycle_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()

        run([str(initdb), '-D', str(data_dir), '-A', 'trust', '-U', 'postgres'])
        configure_cluster(data_dir, socket_dir, args.port)
        started = False
        connection: psycopg.Connection[Any] | None = None
        try:
            timed(
                metrics,
                'cluster_start_ms',
                lambda: start_cluster(pg_ctl, data_dir, log_path),
            )
            started = True
            connection = connect(socket_dir, args.port)
            timed(
                metrics,
                'create_index_ms',
                lambda: setup(connection, args.model_path),
            )

            initial_status = index_status(connection)
            initial_relations = relation_names(connection)
            evidence['initial_status'] = initial_status
            evidence['initial_relations'] = initial_relations
            gates['create_index_builds_both_payloads'] = (
                unified_generation_ready(
                    initial_status,
                    expected_records=4,
                )
            )
            gates['no_generation_or_sidecar_relations'] = not any(
                marker in relation
                for relation in initial_relations
                for marker in (
                    'generation',
                    'overlay',
                    'debt',
                    'identity',
                    'model_registry',
                )
            )

            with connection.cursor() as cursor:
                cursor.execute('CREATE ROLE ii42_product_reader')
                cursor.execute(
                    'GRANT USAGE ON SCHEMA p2_mutable '
                    'TO ii42_product_reader'
                )
                cursor.execute(
                    'GRANT SELECT ON p2_mutable.docs '
                    'TO ii42_product_reader'
                )
                cursor.execute(
                    """
                    SELECT
                        count(*) FILTER (
                            WHERE pg_catalog.has_function_privilege(
                                'ii42_product_reader',
                                proc.oid,
                                'EXECUTE'
                            )
                        ),
                        count(*)
                    FROM pg_catalog.pg_proc AS proc
                    JOIN pg_catalog.pg_namespace AS namespace
                      ON namespace.oid = proc.pronamespace
                    JOIN pg_catalog.pg_extension AS extension
                      ON extension.extnamespace = namespace.oid
                    WHERE extension.extname = 'ii42'
                      AND (
                          left(proc.proname, 11) = 'ii42_model_'
                          OR left(proc.proname, 9) = 'ii42_sae_'
                          OR left(proc.proname, 17)
                              = 'ii42_index_model_'
                      )
                    """
                )
                legacy_executable, legacy_total = cursor.fetchone()
                cursor.execute('SET ROLE ii42_product_reader')
                cursor.execute(
                    "SELECT count(*) FROM ii42_search("
                    "'p2_mutable.docs_idx'::regclass, %s, 5)",
                    (QUERY,),
                )
                reader_hits = int(cursor.fetchone()[0])
                cursor.execute('RESET ROLE')
            evidence['legacy_function_count'] = int(legacy_total)
            evidence['legacy_executable_by_product_role'] = int(
                legacy_executable
            )
            evidence['product_reader_hits'] = reader_hits
            gates['legacy_split_api_is_not_public'] = (
                int(legacy_total) == 0
                and int(legacy_executable) == 0
            )
            gates['unified_search_is_available_to_product_role'] = (
                reader_hits > 0
            )

            with connection.cursor() as cursor:
                cursor.execute(
                    'INSERT INTO p2_mutable.docs VALUES (%s, %s)',
                    ('insert-target', QUERY),
                )
            inserted_status = index_status(connection)
            inserted_hits = query_hits(connection)
            evidence['insert_status'] = inserted_status
            evidence['insert_hits'] = inserted_hits
            gates['insert_advances_shared_generation'] = (
                generation_identity(inserted_status)
                != generation_identity(initial_status)
                and unified_generation_ready(
                    inserted_status,
                    expected_records=5,
                )
            )
            gates['insert_is_semantically_visible'] = (
                bool(inserted_hits)
                and inserted_hits[0][0] == 'insert-target'
            )

            update_query = 'ultraviolet narwhal database sentinel exact phrase'
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE p2_mutable.docs
                    SET body = %s
                    WHERE id = 'base-db'
                    """,
                    (update_query,),
                )
            updated_status = index_status(connection)
            updated_hits = query_hits(connection, update_query)
            evidence['update_status'] = updated_status
            evidence['update_hits'] = updated_hits
            gates['update_advances_shared_generation'] = (
                generation_identity(updated_status)
                != generation_identity(inserted_status)
                and unified_generation_ready(
                    updated_status,
                    expected_records=5,
                )
            )
            gates['update_is_semantically_visible'] = (
                bool(updated_hits)
                and updated_hits[0][0] == 'base-db'
            )

            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM p2_mutable.docs WHERE id = 'insert-target'"
                )
            deleted_hits = query_hits(connection)
            pre_vacuum_status = index_status(connection)
            evidence['delete_hits_before_vacuum'] = deleted_hits
            evidence['pre_vacuum_status'] = pre_vacuum_status
            gates['delete_is_immediately_hidden'] = (
                'insert-target' not in {item[0] for item in deleted_hits}
            )
            gates['delete_waits_for_physical_vacuum'] = (
                unified_generation_ready(
                    pre_vacuum_status,
                    expected_records=5,
                )
            )

            with connection.cursor() as cursor:
                cursor.execute('VACUUM p2_mutable.docs')
            vacuum_status = index_status(connection)
            evidence['vacuum_status'] = vacuum_status
            gates['vacuum_converges_both_payloads'] = (
                generation_identity(vacuum_status)
                != generation_identity(updated_status)
                and unified_generation_ready(
                    vacuum_status,
                    expected_records=4,
                )
            )

            digest_before_reindex = query_digest(
                query_hits(connection, update_query)
            )
            with connection.cursor() as cursor:
                cursor.execute('REINDEX INDEX p2_mutable.docs_idx')
            reindex_status = index_status(connection)
            digest_after_reindex = query_digest(
                query_hits(connection, update_query)
            )
            evidence['reindex_status'] = reindex_status
            evidence['digest_before_reindex'] = digest_before_reindex
            evidence['digest_after_reindex'] = digest_after_reindex
            gates['reindex_preserves_results'] = (
                digest_after_reindex == digest_before_reindex
                and unified_generation_ready(
                    reindex_status,
                    expected_records=4,
                )
            )

            before_failed_rebuild = index_status(connection)
            before_failed_digest = query_digest(
                query_hits(connection, update_query)
            )
            failed_rebuild_error: str | None = None
            missing_model = root / 'missing-model-checkout'
            with connection.cursor() as cursor:
                cursor.execute(
                    'ALTER INDEX p2_mutable.docs_idx SET '
                    f'(model_path = {sql_literal(str(missing_model))})'
                )
            try:
                with connection.cursor() as cursor:
                    cursor.execute('REINDEX INDEX p2_mutable.docs_idx')
            except psycopg.Error as error:
                failed_rebuild_error = str(error)
            finally:
                with connection.cursor() as cursor:
                    cursor.execute(
                        'ALTER INDEX p2_mutable.docs_idx SET '
                        f'(model_path = {sql_literal(str(args.model_path))})'
                    )
            after_failed_rebuild = index_status(connection)
            after_failed_digest = query_digest(
                query_hits(connection, update_query)
            )
            evidence['failed_rebuild_error'] = failed_rebuild_error
            evidence['status_before_failed_rebuild'] = (
                before_failed_rebuild
            )
            evidence['status_after_failed_rebuild'] = after_failed_rebuild
            gates['failed_rebuild_rolls_back_complete_generation'] = (
                failed_rebuild_error is not None
                and generation_identity(after_failed_rebuild)
                == generation_identity(before_failed_rebuild)
                and after_failed_digest == before_failed_digest
                and unified_generation_ready(
                    after_failed_rebuild,
                    expected_records=4,
                )
            )

            setup_eventual(connection, args.model_path)
            eventual_initial = eventual_status(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    'INSERT INTO p2_eventual.docs VALUES (%s, %s)',
                    ('eventual-target', QUERY),
                )
            eventual_before_maintain = eventual_status(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT ii42_index_maintain("
                    "'p2_eventual.docs_idx'::regclass)"
                )
                eventual_maintain_result = str(cursor.fetchone()[0])
            eventual_after_maintain = eventual_status(connection)
            eventual_hits = eventual_query_hits(connection)
            evidence['eventual_initial_status'] = eventual_initial
            evidence['eventual_before_maintain'] = (
                eventual_before_maintain
            )
            evidence['eventual_maintain_result'] = (
                eventual_maintain_result
            )
            evidence['eventual_after_maintain'] = eventual_after_maintain
            evidence['eventual_hits'] = eventual_hits
            gates['eventual_uses_one_pending_generation'] = (
                unified_generation_ready(
                    eventual_initial,
                    expected_records=2,
                )
                and unified_generation_ready(
                    eventual_before_maintain,
                    expected_records=2,
                )
            )
            gates['eventual_maintain_converges_both_payloads'] = (
                generation_identity(eventual_after_maintain)
                != generation_identity(eventual_before_maintain)
                and unified_generation_ready(
                    eventual_after_maintain,
                    expected_records=3,
                )
                and bool(eventual_hits)
                and eventual_hits[0] == 'eventual-target'
            )
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT ii42_index_drop("
                    "'p2_eventual.docs_idx'::regclass)"
                )

            setup_bm25(connection)
            bm25_initial = bm25_status(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    'INSERT INTO p2_bm25.docs VALUES (%s, %s)',
                    ('bm25-target', QUERY),
                )
            bm25_after_insert = bm25_status(connection)
            bm25_hits = bm25_query_hits(connection)
            evidence['bm25_initial_status'] = bm25_initial
            evidence['bm25_after_insert_status'] = bm25_after_insert
            evidence['bm25_hits'] = bm25_hits
            gates['bm25_uses_same_generation_without_semantic_section'] = (
                lexical_generation_ready(bm25_initial, expected_docs=2)
                and lexical_generation_ready(
                    bm25_after_insert,
                    expected_docs=3,
                )
                and generation_identity(bm25_after_insert)
                != generation_identity(bm25_initial)
                and bool(bm25_hits)
                and bm25_hits[0] == 'bm25-target'
            )

            if args.mixed_soak_cycles > 0:
                evidence['mixed_soak'] = run_mixed_soak(
                    connection,
                    args.mixed_soak_cycles,
                )
                gates['mixed_crud_soak_converges'] = (
                    evidence['mixed_soak']['table_rows']
                    == evidence['mixed_soak']['semantic_records']
                    and evidence['mixed_soak']['query_ready']
                )

            if args.soak_queries > 0:
                baseline = query_digest(query_hits(connection, update_query))
                soak_stable = True
                for _ in range(args.soak_queries):
                    if query_digest(
                        query_hits(connection, update_query)
                    ) != baseline:
                        soak_stable = False
                        break
                evidence['soak_queries'] = args.soak_queries
                gates['query_soak_is_stable'] = soak_stable

            connection.close()
            connection = None
            timed(
                metrics,
                'cold_restart_ms',
                lambda: restart_cluster(pg_ctl, data_dir, log_path),
            )
            connection = connect(socket_dir, args.port)
            restart_status = index_status(connection)
            digest_after_restart = query_digest(
                query_hits(connection, update_query)
            )
            evidence['restart_status'] = restart_status
            evidence['digest_after_restart'] = digest_after_restart
            bm25_restart_status = bm25_status(connection)
            bm25_restart_hits = bm25_query_hits(connection)
            evidence['bm25_restart_status'] = bm25_restart_status
            evidence['bm25_restart_hits'] = bm25_restart_hits
            gates['cold_restart_preserves_results'] = (
                digest_after_restart == digest_after_reindex
                and unified_generation_ready(
                    restart_status,
                    expected_records=4,
                )
            )
            gates['bm25_cold_restart_preserves_results'] = (
                lexical_generation_ready(
                    bm25_restart_status,
                    expected_docs=3,
                )
                and bm25_restart_hits == bm25_hits
            )

            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT ii42_index_drop("
                    "'p2_bm25.docs_idx'::regclass)"
                )
                cursor.execute(
                    "SELECT ii42_index_drop("
                    "'p2_mutable.docs_idx'::regclass)"
                )
                drop_result = cursor.fetchone()[0]
                cursor.execute(
                    """
                    SELECT to_regclass('p2_mutable.docs_idx'),
                           count(*)
                    FROM p2_mutable.docs
                    """
                )
                dropped_index, source_rows = cursor.fetchone()
            evidence['drop_result'] = drop_result
            evidence['relations_after_drop'] = relation_names(connection)
            gates['drop_removes_complete_index_only'] = (
                dropped_index is None
                and int(source_rows) == 4
                and bool(drop_result['index_dropped'])
            )
        except Exception:
            if log_path.exists():
                print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
            raise
        finally:
            if connection is not None:
                connection.close()
            if started:
                stop_cluster(pg_ctl, data_dir)

    return {
        'api_version': 'ii42_index_v1',
        'route': 'unified relation-owned P2 SAE index lifecycle',
        'model_path': str(args.model_path),
        'model_id': manifest['model_id'],
        'runtime_abi': manifest['runtime_abi'],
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
