#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import psycopg

from ii42_test_support import (
    create_short_socket_root,
    extension_control_root,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PG_BIN = Path('/opt/homebrew/opt/postgresql@18/bin')
TEXT_ROWS = (
    (1, 'blue bird flies over the river'),
    (2, 'red fox sleeps beside a tree'),
    (3, 'blue fox and blue bird share a forest'),
    (4, 'postgresql inverted index supports fast lexical search'),
    (5, 'semantic retrieval and lexical retrieval cooperate'),
    (6, 'bird migration follows the river valley'),
)
ID_ROWS = (
    (1, [0, 0, 1]),
    (2, [1, 2]),
    (3, [0, 2, 2]),
    (4, [3]),
)
TEXT_QUERIES = (
    'blue bird river',
    'lexical retrieval',
    'fox forest',
)
TOKEN_QUERIES = (
    ['blue', 'bird', 'river'],
    ['lexical', 'retrieval'],
)
ID_QUERIES = ([0, 2], [1, 3])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Validate opt-in v3 sealed-segment parity in isolated PG18.'
        ),
    )
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument('--extension-libdir', type=Path, required=True)
    parser.add_argument(
        '--extension-control-dir',
        type=Path,
        required=True,
        help=(
            'PostgreSQL share root containing extension/ii42.control, '
            'or the extension directory itself.'
        ),
    )
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        return int(listener.getsockname()[1])


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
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


def pg_config_value(pg_bin: Path, option: str) -> Path:
    result = run([str(pg_bin / 'pg_config'), option])
    return Path(result.stdout.strip()).resolve()


def quote_config(value: Path) -> str:
    return str(value).replace("'", "''")


def configure_cluster(
    data_dir: Path,
    socket_dir: Path,
    port: int,
    *,
    extension_libdir: Path,
    system_libdir: Path,
    extension_control_dir: Path,
    system_sharedir: Path,
) -> None:
    config = data_dir / 'postgresql.conf'
    with config.open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        handle.write("ii42.shared_generation_cache_size = '64MB'\n")
        handle.write("listen_addresses = ''\n")
        handle.write(
            f"unix_socket_directories = '{quote_config(socket_dir)}'\n"
        )
        handle.write(f'port = {port}\n')
        handle.write('max_worker_processes = 16\n')
        handle.write('max_prepared_transactions = 8\n')
        handle.write(
            "dynamic_library_path = '"
            f'{quote_config(extension_libdir)}:'
            f"{quote_config(system_libdir)}'\n"
        )
        handle.write(
            "extension_control_path = '"
            f'{quote_config(extension_control_dir)}:'
            f"{quote_config(system_sharedir)}'\n"
        )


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


def stop_cluster(pg_ctl: Path, data_dir: Path) -> None:
    command = [
        str(pg_ctl),
        '-D',
        str(data_dir),
        'stop',
        '-m',
        'fast',
        '-w',
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        result = None
    if result is not None and result.returncode == 0:
        return

    # A failed test backend must not leave an orphan cluster or block the gate.
    run(
        [
            str(pg_ctl),
            '-D',
            str(data_dir),
            'stop',
            '-m',
            'immediate',
            '-w',
        ],
        check=False,
    )


def crash_cluster(pg_ctl: Path, data_dir: Path) -> None:
    run(
        [
            str(pg_ctl),
            '-D',
            str(data_dir),
            'stop',
            '-m',
            'immediate',
            '-w',
        ],
        check=False,
    )


def connect(socket_dir: Path, port: int) -> psycopg.Connection[Any]:
    return psycopg.connect(
        dbname='postgres',
        user='postgres',
        host=str(socket_dir),
        port=port,
        autocommit=True,
    )


def restart_preserves_l0_frontier(
    before: dict[str, Any],
    after: dict[str, Any],
) -> bool:
    before_delta = before['generation']['delta']
    after_delta = after['generation']['delta']
    before_active = before_delta['active']
    before_pending = before_delta['pending']
    after_active = after_delta['active']
    after_pending = after_delta['pending']
    aggregate_fields = (
        'bytes',
        'pages',
        'records',
        'start_block',
    )
    segment_fields = (
        'bytes',
        'pages',
        'records',
        'segment_id',
    )

    return (
        before_pending['records'] == 0
        and all(
            after_delta[field] == before_delta[field]
            for field in aggregate_fields
        )
        and all(
            after_pending[field] == before_active[field]
            for field in segment_fields
        )
        and after_active['bytes'] == 0
        and after_active['pages'] == 0
        and after_active['records'] == 0
        and after_active['segment_id'] != 0
        and after_active['segment_id'] != before_active['segment_id']
    )


def l0_accepts_records_after_optional_pending_seal(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    new_upserts: int,
    new_retirements: int,
) -> bool:
    before_generation = before['generation']
    after_generation = after['generation']
    before_delta = before_generation['delta']
    after_delta = after_generation['delta']
    new_records = new_upserts + new_retirements
    expected_records = before_delta['records'] + new_records
    expected_upserts = before_delta['upserts'] + new_upserts
    expected_retirements = (
        before_delta['retirements'] + new_retirements
    )
    consumed_records = expected_records - after_delta['records']
    consumed_upserts = expected_upserts - after_delta['upserts']
    consumed_retirements = (
        expected_retirements - after_delta['retirements']
    )
    frontier_counts_are_exact = (
        after_delta['records']
        == (
            after_delta['active']['records']
            + after_delta['pending']['records']
        )
        and after_delta['records']
        == after_delta['upserts'] + after_delta['retirements']
    )
    no_publication = (
        consumed_records == 0
        and consumed_upserts == 0
        and consumed_retirements == 0
    )
    records_were_published = (
        consumed_records > 0
        and consumed_upserts >= 0
        and consumed_retirements >= 0
        and consumed_records
        == consumed_upserts + consumed_retirements
        and after_generation['primary']['published_block_high_watermark']
        > before_generation['primary']['published_block_high_watermark']
    )

    return (
        frontier_counts_are_exact
        and (no_publication or records_were_published)
    )


def setup(connection: psycopg.Connection[Any]) -> None:
    with connection.cursor() as cursor:
        cursor.execute('CREATE EXTENSION ii42')
        cursor.execute('CREATE SCHEMA parity')
        cursor.execute(
            'CREATE FUNCTION parity.test_term_cow_pages_write(regclass) '
            'RETURNS jsonb '
            "AS '$libdir/ii42', 'ii42_test_term_cow_pages_write' "
            'LANGUAGE C STRICT'
        )
        cursor.execute(
            'CREATE FUNCTION parity.test_term_cow_pages_read('
            'regclass, int4, int4, text, text, text, text, int4, int4) '
            'RETURNS jsonb '
            "AS '$libdir/ii42', 'ii42_test_term_cow_pages_read' "
            'LANGUAGE C STRICT'
        )
        cursor.execute(
            'CREATE FUNCTION parity.test_term_fold_publish(regclass) '
            'RETURNS jsonb '
            "AS '$libdir/ii42', 'ii42_test_term_fold_publish' "
            'LANGUAGE C STRICT'
        )
        cursor.execute(
            'CREATE FUNCTION parity.test_term_fold_state(regclass, int4) '
            'RETURNS jsonb '
            "AS '$libdir/ii42', 'ii42_test_term_fold_state' "
            'LANGUAGE C STRICT'
        )
        cursor.execute(
            'CREATE FUNCTION parity.test_unpublished_tail_append(regclass) '
            'RETURNS jsonb '
            "AS '$libdir/ii42', 'ii42_test_unpublished_tail_append' "
            'LANGUAGE C STRICT'
        )
        cursor.execute(
            'CREATE TABLE parity.docs_v2 ('
            'id int PRIMARY KEY, body text NOT NULL)'
        )
        cursor.execute(
            'CREATE TABLE parity.docs_v3 ('
            'id int PRIMARY KEY, body text NOT NULL)'
        )
        cursor.executemany(
            'INSERT INTO parity.docs_v2 VALUES (%s, %s)',
            TEXT_ROWS,
        )
        cursor.executemany(
            'INSERT INTO parity.docs_v3 VALUES (%s, %s)',
            TEXT_ROWS,
        )
        cursor.execute(
            'CREATE INDEX docs_v2_idx ON parity.docs_v2 '
            'USING ii42 (body) WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX docs_v3_idx ON parity.docs_v3 '
            'USING ii42 (body) WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

        cursor.execute(
            'CREATE TABLE parity.ids_v2 ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'CREATE TABLE parity.ids_v3 ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.executemany(
            'INSERT INTO parity.ids_v2 VALUES (%s, %s)',
            ID_ROWS,
        )
        cursor.executemany(
            'INSERT INTO parity.ids_v3 VALUES (%s, %s)',
            ID_ROWS,
        )
        cursor.execute(
            'CREATE INDEX ids_v2_idx ON parity.ids_v2 '
            'USING ii42 (tokens) WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX ids_v3_idx ON parity.ids_v3 '
            'USING ii42 (tokens) WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

        cursor.execute(
            'CREATE TABLE parity.empty_v3 ('
            'id int PRIMARY KEY, body text NOT NULL)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX empty_v3_idx ON parity.empty_v3 '
            'USING ii42 (body) WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

        cursor.execute(
            'CREATE TABLE parity.tail_v3 ('
            'id int PRIMARY KEY, body text NOT NULL)'
        )
        cursor.executemany(
            'INSERT INTO parity.tail_v3 VALUES (%s, %s)',
            TEXT_ROWS,
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX tail_v3_idx ON parity.tail_v3 '
            'USING ii42 (body) WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')


def fetch_search(
    connection: psycopg.Connection[Any],
    index_name: str,
    query: str,
) -> list[tuple[int, float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT doc_id, score::float8 '
            'FROM ii42_search(%s::regclass, %s, 100)',
            (index_name, query),
        )
        return [(int(row[0]), float(row[1])) for row in cursor.fetchall()]


def fetch_tokens(
    connection: psycopg.Connection[Any],
    index_name: str,
    query: list[str],
) -> list[tuple[int, float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT doc_id, score::float8 '
            'FROM ii42_query_tokens(%s::regclass, %s::text[], 100)',
            (index_name, query),
        )
        return [(int(row[0]), float(row[1])) for row in cursor.fetchall()]


def fetch_ids(
    connection: psycopg.Connection[Any],
    index_name: str,
    query: list[int],
) -> list[tuple[int, float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT doc_id, score::float8 '
            'FROM ii42_query_ids(%s::regclass, %s::int4[], 100)',
            (index_name, query),
        )
        return [(int(row[0]), float(row[1])) for row in cursor.fetchall()]


def fetch_ids_by_tid(
    connection: psycopg.Connection[Any],
    index_name: str,
    query: list[int],
) -> list[tuple[str, float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ctid::text, score::float8 '
            'FROM ii42_query_ids(%s::regclass, %s::int4[], 100)',
            (index_name, query),
        )
        return [(str(row[0]), float(row[1])) for row in cursor.fetchall()]


def fetch_ordered(
    connection: psycopg.Connection[Any],
    table_name: str,
    index_name: str,
    query: str,
) -> list[tuple[int, float]]:
    statement = (
        f'SELECT id, body <=> '
        f'ii42_order_tokens(%s::regclass, %s) AS distance '
        f'FROM {table_name} '
        f'ORDER BY body <=> ii42_order_tokens(%s::regclass, %s) '
        f'ASC LIMIT 100'
    )
    with connection.cursor() as cursor:
        cursor.execute(
            statement,
            (index_name, query, index_name, query),
        )
        return [(int(row[0]), float(row[1])) for row in cursor.fetchall()]


def fetch_ids_ordered(
    connection: psycopg.Connection[Any],
    table_name: str,
    query: list[int],
) -> list[tuple[int, float]]:
    statement = (
        f'SELECT id, tokens <=> %s::int4[] AS distance '
        f'FROM {table_name} '
        f'ORDER BY tokens <=> %s::int4[] ASC LIMIT 100'
    )
    with connection.cursor() as cursor:
        cursor.execute(statement, (query, query))
        return [(int(row[0]), float(row[1])) for row in cursor.fetchall()]


def fetch_status(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_status(%s::regclass)',
            (index_name,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'invalid status for {index_name}')
    return row[0]


def write_term_cow_probe(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT parity.test_term_cow_pages_write(%s::regclass)',
            (index_name,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'invalid COW page probe for {index_name}')
    return row[0]


def read_term_cow_probe(
    connection: psycopg.Connection[Any],
    index_name: str,
    root: dict[str, Any],
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT parity.test_term_cow_pages_read('
            '%s::regclass, %s, %s, %s, %s, %s, %s, %s, %s)',
            (
                index_name,
                root['start_block'],
                root['page_count'],
                str(root['object_id']),
                str(root['owner_manifest_id']),
                str(root['object_bytes']),
                str(root['blob_checksum']),
                root['vocab_size'],
                root['term_id'],
            ),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'invalid COW page lookup for {index_name}')
    return row[0]


def publish_term_fold_probe(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT parity.test_term_fold_publish(%s::regclass)',
            (index_name,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'invalid term fold probe for {index_name}')
    return row[0]


def fetch_term_fold_state(
    connection: psycopg.Connection[Any],
    index_name: str,
    term_id: int,
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT parity.test_term_fold_state(%s::regclass, %s)',
            (index_name, term_id),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(f'invalid term fold state for {index_name}')
    return row[0]


def append_unpublished_tail_probe(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT parity.test_unpublished_tail_append(%s::regclass)',
            (index_name,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise AssertionError(
            f'invalid unpublished-tail probe for {index_name}'
        )
    return row[0]


def term_cow_query_contract_identity(
    probe: dict[str, Any],
) -> tuple[int, int, str, str, str, str]:
    return (
        int(probe['query_contract_start_block']),
        int(probe['query_contract_page_count']),
        str(probe['query_contract_object_id']),
        str(probe['query_contract_owner_manifest_id']),
        str(probe['query_contract_object_bytes']),
        str(probe['query_contract_blob_checksum']),
    )


def term_cow_catalog_summary(
    probe: dict[str, Any],
) -> tuple[int, str, int, int, int, str, str, str, str]:
    return (
        int(probe['lexical_catalog_count']),
        str(probe['lexical_catalog_total_bytes']),
        int(probe['latest_lexical_catalog_term_count']),
        int(probe['latest_lexical_catalog_start_block']),
        int(probe['latest_lexical_catalog_page_count']),
        str(probe['latest_lexical_catalog_object_id']),
        str(probe['latest_lexical_catalog_owner_manifest_id']),
        str(probe['latest_lexical_catalog_object_bytes']),
        str(probe['latest_lexical_catalog_blob_checksum']),
    )


def fetch_generation_cache_state(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> str:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_generation_cache_state(%s::regclass)',
            (index_name,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], str):
        raise AssertionError(f'invalid cache state for {index_name}')
    return row[0]


def try_maintain(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> str:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_try_maintain(%s::regclass)',
            (index_name,),
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], str):
        raise AssertionError(f'invalid maintenance result for {index_name}')
    return row[0]


def acquire_maintenance_guard(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_try_maintenance_lock(%s::regclass)',
            (index_name,),
        )
        row = cursor.fetchone()
    if row is None or row[0] is not True:
        raise AssertionError(
            f'could not acquire maintenance guard for {index_name}'
        )


def maintenance_guard_is_held(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> bool:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_maintenance_lock_held(%s::regclass)',
            (index_name,),
        )
        row = cursor.fetchone()
    return row is not None and row[0] is True


def release_maintenance_guard(
    connection: psycopg.Connection[Any],
    index_name: str,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT ii42_index_maintenance_unlock(%s::regclass)',
            (index_name,),
        )


def maintenance_result_fields(result: str) -> dict[str, str]:
    match = re.fullmatch(r'ii42_maintenance_result\((.*)\)', result)
    if match is None:
        raise AssertionError(f'invalid maintenance result: {result}')
    fields: dict[str, str] = {}
    for item in match.group(1).split(', '):
        name, separator, value = item.partition('=')
        if not separator or not name or not value:
            raise AssertionError(f'invalid maintenance field: {item}')
        fields[name] = value
    return fields


def exercise_unpublished_tail_cleanup(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    index_name = 'parity.tail_v3_idx'
    baseline_hits = fetch_search(
        connection,
        index_name,
        TEXT_QUERIES[0],
    )
    baseline_ordered_hits = fetch_ordered(
        connection,
        'parity.tail_v3',
        index_name,
        TEXT_QUERIES[0],
    )
    baseline_status = fetch_status(connection, index_name)
    baseline_primary = baseline_status['generation']['primary']
    if (
        baseline_primary['trailing_unpublished_blocks'] != 0
        or baseline_primary['physical_blocks']
        != baseline_primary['published_block_high_watermark']
    ):
        raise AssertionError(
            'fresh tail-cleanup index has physical debt: '
            f'{baseline_status}'
        )

    probe = append_unpublished_tail_probe(connection, index_name)
    dirty_status = fetch_status(connection, index_name)
    dirty_primary = dirty_status['generation']['primary']
    if (
        dirty_primary['trailing_unpublished_blocks'] <= 0
        or dirty_primary['physical_blocks']
        != (
            dirty_primary['published_block_high_watermark']
            + dirty_primary['trailing_unpublished_blocks']
        )
        or dirty_primary['reachable_blocks']
        + dirty_primary['interior_unreachable_blocks']
        != dirty_primary['published_block_high_watermark']
    ):
        raise AssertionError(
            'unpublished tail was not classified exactly: '
            f'{dirty_status}, probe={probe}'
        )

    reader = psycopg.connect(connection.info.dsn, autocommit=False)
    reader_pid = reader.info.backend_pid
    try:
        with reader.cursor() as cursor:
            cursor.execute('SET LOCAL enable_seqscan = false')
        reader_hits = fetch_ordered(
            reader,
            'parity.tail_v3',
            index_name,
            TEXT_QUERIES[0],
        )
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT mode '
                'FROM pg_locks '
                'WHERE pid = %s '
                'AND relation = %s::regclass '
                'AND granted '
                'ORDER BY mode',
                (reader_pid, index_name),
            )
            reader_locks = [str(row[0]) for row in cursor.fetchall()]
        if 'AccessShareLock' not in reader_locks:
            raise AssertionError(
                'native reader did not retain an index lock: '
                f'{reader_locks}'
            )

        busy_result = try_maintain(connection, index_name)
        busy_fields = maintenance_result_fields(busy_result)
        if (
            busy_fields.get('maintained') != 'false'
            or busy_fields.get('reason') != 'reader_fence_busy'
            or busy_fields.get('mode') != 'segment_tail_cleanup'
            or int(busy_fields.get('truncated_blocks', '-1')) != 0
        ):
            raise AssertionError(
                'tail cleanup did not yield to an old reader: '
                f'{busy_result}'
            )
        busy_status = fetch_status(connection, index_name)
        if (
            busy_status['generation']['primary'][
                'trailing_unpublished_blocks'
            ]
            != dirty_primary['trailing_unpublished_blocks']
        ):
            raise AssertionError(
                'busy cleanup changed the unpublished tail: '
                f'{busy_status}'
            )
    finally:
        reader.rollback()
        reader.close()

    cleanup_result = try_maintain(connection, index_name)
    cleanup_fields = maintenance_result_fields(cleanup_result)
    cleaned_status = fetch_status(connection, index_name)
    cleaned_primary = cleaned_status['generation']['primary']
    cleaned_hits = fetch_search(
        connection,
        index_name,
        TEXT_QUERIES[0],
    )
    assert_rows_close(
        baseline_hits,
        cleaned_hits,
        label='unpublished tail cleanup',
    )
    if (
        cleanup_fields.get('maintained') != 'true'
        or cleanup_fields.get('reason')
        != 'unpublished_tail_truncated'
        or cleanup_fields.get('mode') != 'segment_tail_cleanup'
        or int(cleanup_fields.get('truncated_blocks', '0'))
        != dirty_primary['trailing_unpublished_blocks']
        or cleaned_primary['trailing_unpublished_blocks'] != 0
        or cleaned_primary['physical_blocks']
        != cleaned_primary['published_block_high_watermark']
        or cleaned_primary['reachable_blocks']
        != dirty_primary['reachable_blocks']
        or cleaned_primary['interior_unreachable_blocks']
        != dirty_primary['interior_unreachable_blocks']
    ):
        raise AssertionError(
            'unpublished tail cleanup was not exact: '
            f'result={cleanup_result}, dirty={dirty_status}, '
            f'cleaned={cleaned_status}'
        )
    assert_rows_close(
        sorted(baseline_ordered_hits),
        sorted(reader_hits),
        label='old reader during unpublished tail cleanup',
    )
    return {
        'probe': probe,
        'baseline_status': baseline_status,
        'dirty_status': dirty_status,
        'busy_result': busy_result,
        'busy_status': busy_status,
        'cleanup_result': cleanup_result,
        'cleaned_status': cleaned_status,
        'hits': cleaned_hits,
    }


def exercise_reader_fenced_page_reuse(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    index_name = 'parity.reuse_v3_idx'
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.reuse_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.reuse_docs VALUES (1, ARRAY[1, 2])'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX reuse_v3_idx '
            'ON parity.reuse_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    def append_row(row_id: int) -> None:
        with connection.cursor() as cursor:
            cursor.execute(
                "SET ii42.test_convergent_l0_rotation_records = '1'"
            )
            cursor.execute(
                'INSERT INTO parity.reuse_docs VALUES (%s, ARRAY[1, %s])',
                (row_id, row_id + 10),
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )

    def rotate_and_seal(
        row_id: int,
    ) -> tuple[list[str], dict[str, str]]:
        maintenance: list[str] = []
        for _ in range(12):
            result = try_maintain(connection, index_name)
            maintenance.append(result)
            fields = maintenance_result_fields(result)
            if (
                fields.get('mode') == 'segment_seal'
                and fields.get('maintained') == 'true'
            ):
                return maintenance, fields
            if fields.get('maintained') == 'true':
                continue
            if fields.get('reason') in {'lock_busy', 'xid_horizon'}:
                continue
            raise AssertionError(
                'page-reuse setup stopped before sealing: '
                f'{maintenance}'
            )
        raise AssertionError(
            f'page-reuse setup did not seal row {row_id}: {maintenance}'
        )

    def compact_until_published(
    ) -> tuple[list[str], dict[str, str]]:
        maintenance: list[str] = []

        for _ in range(16):
            result = try_maintain(connection, index_name)
            maintenance.append(result)
            fields = maintenance_result_fields(result)
            if (
                fields.get('mode') == 'segment_compaction'
                and fields.get('maintained') == 'true'
            ):
                return maintenance, fields
            if fields.get('maintained') == 'true':
                continue
            if fields.get('reason') in {'lock_busy', 'xid_horizon'}:
                continue
            raise AssertionError(
                'page-reuse setup stopped before compaction: '
                f'{maintenance}'
            )
        raise AssertionError(
            f'page-reuse setup did not compact: {maintenance}'
        )

    append_row(2)
    first_maintenance, first_seal = rotate_and_seal(2)
    first_status = fetch_status(connection, index_name)
    first_primary = first_status['generation']['primary']
    if (
        first_primary['retired_hint_blocks']
        != first_primary['interior_unreachable_blocks']
    ):
        raise AssertionError(
            'first successful COW transition did not retire every '
            f'unreachable block: {first_status}'
        )
    append_row(3)
    second_maintenance, second_seal = rotate_and_seal(3)
    append_row(4)
    third_maintenance, third_seal = rotate_and_seal(4)

    reader = psycopg.connect(connection.info.dsn, autocommit=False)
    reader_pid = reader.info.backend_pid
    try:
        with reader.cursor() as cursor:
            cursor.execute('SET LOCAL enable_seqscan = false')
        reader_hits = fetch_ids_ordered(
            reader,
            'parity.reuse_docs',
            [1],
        )
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT mode FROM pg_locks '
                'WHERE pid = %s AND relation = %s::regclass '
                'AND granted ORDER BY mode',
                (reader_pid, index_name),
            )
            reader_locks = [str(row[0]) for row in cursor.fetchall()]
        if 'AccessShareLock' not in reader_locks:
            raise AssertionError(
                'page-reuse reader did not retain its index lock: '
                f'{reader_locks}'
            )

        reader_compaction_maintenance, reader_compaction = (
            compact_until_published()
        )
        reader_compaction_status = fetch_status(connection, index_name)
        if (
            int(second_seal.get('reused_blocks', '-1')) != 0
            or int(third_seal.get('reused_blocks', '-1')) != 0
            or int(reader_compaction.get('reused_blocks', '-1')) != 0
            or first_status['generation']['primary'][
                'interior_unreachable_blocks'
            ]
            <= 0
            or reader_compaction_status['generation']['primary'][
                'interior_unreachable_blocks'
            ]
            <= 0
        ):
            raise AssertionError(
                'page reuse crossed an old-reader fence: '
                f'first={first_seal}, second={second_seal}, '
                f'third={third_seal}, '
                f'compaction={reader_compaction}, '
                f'first_status={first_status}, '
                f'compaction_status={reader_compaction_status}'
            )
    finally:
        reader.rollback()
        reader.close()

    post_reader_maintenance: list[list[str]] = []
    for row_id in range(5, 9):
        append_row(row_id)
        maintenance, _ = rotate_and_seal(row_id)
        post_reader_maintenance.append(maintenance)
    final_compaction_maintenance, final_compaction = (
        compact_until_published()
    )
    final_status = fetch_status(connection, index_name)
    final_primary = final_status['generation']['primary']
    final_hits = fetch_ids(connection, index_name, [1])
    if (
        int(final_compaction.get('reused_blocks', '0')) <= 0
        or not 0 < final_primary['retired_hint_ranges'] <= 64
        or not 0 < final_primary['retired_hint_blocks']
        or final_primary['retired_hint_blocks']
        + final_primary['recyclable_marker_blocks']
        != final_primary['interior_unreachable_blocks']
        or len(positive_result_ids(final_hits)) != 8
        or final_primary['trailing_unpublished_blocks'] != 0
        or final_primary['reachable_blocks']
        + final_primary['interior_unreachable_blocks']
        != final_primary['published_block_high_watermark']
    ):
        raise AssertionError(
            'reader-fenced page reuse did not converge exactly: '
            f'compaction={final_compaction}, status={final_status}, '
            f'hits={final_hits}'
        )
    return {
        'reader_hits': reader_hits,
        'reader_locks': reader_locks,
        'first_maintenance': first_maintenance,
        'first_seal': first_seal,
        'first_status': first_status,
        'second_maintenance': second_maintenance,
        'second_seal': second_seal,
        'third_maintenance': third_maintenance,
        'third_seal': third_seal,
        'reader_compaction_maintenance': reader_compaction_maintenance,
        'reader_compaction': reader_compaction,
        'reader_compaction_status': reader_compaction_status,
        'post_reader_maintenance': post_reader_maintenance,
        'final_compaction_maintenance': final_compaction_maintenance,
        'final_compaction': final_compaction,
        'final_status': final_status,
        'final_hits': final_hits,
    }


def exercise_fixed_live_set_churn(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    table_name = 'parity.fixed_churn_docs'
    v2_index = 'parity.fixed_churn_v2_idx'
    v3_index = 'parity.fixed_churn_v3_idx'
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.fixed_churn_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.fixed_churn_docs VALUES '
            '(1, ARRAY[1, 2]), (2, ARRAY[1, 3]), '
            '(3, ARRAY[1, 2]), (4, ARRAY[1, 3])'
        )
        cursor.execute(
            'CREATE INDEX fixed_churn_v2_idx '
            'ON parity.fixed_churn_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX fixed_churn_v3_idx '
            'ON parity.fixed_churn_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    timeline: list[dict[str, Any]] = []
    maintenance: list[str] = []
    compactions: list[dict[str, str]] = []
    try:
        for cycle in range(48):
            row_id = cycle % 4 + 1
            with connection.cursor() as cursor:
                cursor.execute(
                    "SET ii42.test_convergent_l0_rotation_records = '1'"
                )
                cursor.execute(
                    'UPDATE parity.fixed_churn_docs '
                    'SET tokens = CASE WHEN tokens = ARRAY[1, 2] '
                    'THEN ARRAY[1, 3] ELSE ARRAY[1, 2] END '
                    'WHERE id = %s',
                    (row_id,),
                )
                cursor.execute('VACUUM parity.fixed_churn_docs')

            for _ in range(32):
                result = try_maintain(connection, v3_index)
                maintenance.append(result)
                fields = maintenance_result_fields(result)
                status = fetch_status(connection, v3_index)
                if (
                    fields.get('mode') == 'segment_compaction'
                    and fields.get('maintained') == 'true'
                ):
                    compactions.append(fields)
                delta = status['generation']['delta']
                if (
                    delta['active']['records'] > 0
                    or delta['pending']['records'] > 0
                ):
                    continue
                if fields.get('maintained') == 'true':
                    continue
                if fields.get('reason') in {'lock_busy', 'xid_horizon'}:
                    continue
                break
            else:
                raise AssertionError(
                    'fixed-live-set maintenance did not converge: '
                    f'cycle={cycle}, results={maintenance[-32:]}'
                )

            v2_hits = fetch_ids_by_tid(connection, v2_index, [1, 2])
            try:
                v3_hits = fetch_ids_by_tid(
                    connection,
                    v3_index,
                    [1, 2],
                )
            except psycopg.Error as exc:
                raise AssertionError(
                    'fixed-live-set generation failed to attach: '
                    f'cycle={cycle}, status={status}, '
                    f'maintenance={maintenance[-8:]}'
                ) from exc
            assert_rows_close(
                v2_hits,
                v3_hits,
                label=f'fixed-live-set cycle {cycle}',
            )
            primary = status['generation']['primary']
            timeline.append(
                {
                    'cycle': cycle,
                    'published_blocks': primary[
                        'published_block_high_watermark'
                    ],
                    'reachable_blocks': primary['reachable_blocks'],
                    'unreachable_blocks': primary[
                        'interior_unreachable_blocks'
                    ],
                    'retired_hint_blocks': primary[
                        'retired_hint_blocks'
                    ],
                    'retired_hint_ranges': primary[
                        'retired_hint_ranges'
                    ],
                    'recyclable_marker_blocks': primary[
                        'recyclable_marker_blocks'
                    ],
                    'segment_count': primary['segment_count'],
                }
            )
    finally:
        with connection.cursor() as cursor:
            cursor.execute('RESET ii42.test_convergent_l0_rotation_records')

    return {
        'timeline': timeline,
        'maintenance': maintenance,
        'compactions': compactions,
        'final_status': fetch_status(connection, v3_index),
        'final_v2_hits': fetch_ids_by_tid(connection, v2_index, [1, 2]),
        'final_v3_hits': fetch_ids_by_tid(connection, v3_index, [1, 2]),
    }


def exercise_history_barrier_compaction(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    table_name = 'parity.history_barrier_docs'
    v2_index = 'parity.history_barrier_v2_idx'
    v3_index = 'parity.history_barrier_v3_idx'
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.history_barrier_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.history_barrier_docs VALUES '
            '(1, ARRAY[1, 11])'
        )
        cursor.execute(
            'CREATE INDEX history_barrier_v2_idx '
            'ON parity.history_barrier_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX history_barrier_v3_idx '
            'ON parity.history_barrier_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    maintenance: list[str] = []
    compaction: dict[str, str] | None = None
    try:
        for row_id in range(2, 5):
            with connection.cursor() as cursor:
                cursor.execute(
                    "SET ii42.test_convergent_l0_rotation_records = '1'"
                )
                cursor.execute(
                    'INSERT INTO parity.history_barrier_docs '
                    'VALUES (%s, ARRAY[1, %s])',
                    (row_id, row_id + 10),
                )
            for _ in range(16):
                result = try_maintain(connection, v3_index)
                maintenance.append(result)
                fields = maintenance_result_fields(result)
                if (
                    fields.get('mode') == 'segment_seal'
                    and fields.get('maintained') == 'true'
                ):
                    break
                if fields.get('maintained') == 'true':
                    continue
                if fields.get('reason') in {'lock_busy', 'xid_horizon'}:
                    continue
                raise AssertionError(
                    'history-barrier setup stopped before sealing: '
                    f'{maintenance[-16:]}'
                )
            else:
                raise AssertionError(
                    'history-barrier setup did not seal row '
                    f'{row_id}: {maintenance[-16:]}'
                )

        with connection.cursor() as cursor:
            cursor.execute('DELETE FROM parity.history_barrier_docs')
            cursor.execute('VACUUM parity.history_barrier_docs')

        for _ in range(64):
            result = try_maintain(connection, v3_index)
            maintenance.append(result)
            fields = maintenance_result_fields(result)
            if (
                fields.get('mode') == 'segment_compaction'
                and fields.get('maintained') == 'true'
                and int(fields.get('reclaimed_documents', '0')) > 0
            ):
                compaction = fields
                break
            if fields.get('maintained') == 'true':
                continue
            if fields.get('reason') in {'lock_busy', 'xid_horizon'}:
                continue
        if compaction is None:
            raise AssertionError(
                'history-barrier compaction did not reclaim an empty '
                f'range: {maintenance[-32:]}'
            )

        empty_v2_hits = fetch_ids_by_tid(connection, v2_index, [1])
        empty_v3_hits = fetch_ids_by_tid(connection, v3_index, [1])
        empty_status = fetch_status(connection, v3_index)
        assert_rows_close(
            empty_v2_hits,
            empty_v3_hits,
            label='history-barrier empty result',
        )
        if empty_v3_hits or empty_status['query_ready'] is not True:
            raise AssertionError(
                'history-barrier replacement is not query ready: '
                f'status={empty_status}, hits={empty_v3_hits}'
            )

        with connection.cursor() as cursor:
            cursor.execute(
                'INSERT INTO parity.history_barrier_docs VALUES '
                '(5, ARRAY[1, 15])'
            )
        active_v2_hits = fetch_ids_by_tid(connection, v2_index, [1])
        active_v3_hits = fetch_ids_by_tid(connection, v3_index, [1])
        assert_rows_close(
            active_v2_hits,
            active_v3_hits,
            label='history-barrier active L0 insert',
        )
        for _ in range(32):
            result = try_maintain(connection, v3_index)
            maintenance.append(result)
            fields = maintenance_result_fields(result)
            status = fetch_status(connection, v3_index)
            delta = status['generation']['delta']
            if (
                delta['active']['records'] == 0
                and delta['pending']['records'] == 0
                and fields.get('maintained') != 'true'
                and fields.get('reason') not in {'lock_busy', 'xid_horizon'}
            ):
                break
        else:
            raise AssertionError(
                'history-barrier post-insert maintenance did not '
                f'converge: {maintenance[-32:]}'
            )
        converged_v2_hits = fetch_ids_by_tid(connection, v2_index, [1])
        converged_v3_hits = fetch_ids_by_tid(connection, v3_index, [1])
        assert_rows_close(
            converged_v2_hits,
            converged_v3_hits,
            label='history-barrier converged insert',
        )
    finally:
        with connection.cursor() as cursor:
            cursor.execute('RESET ii42.test_convergent_l0_rotation_records')

    return {
        'maintenance': maintenance,
        'compaction': compaction,
        'empty_status': empty_status,
        'empty_hits': empty_v3_hits,
        'active_hits': active_v3_hits,
        'converged_hits': converged_v3_hits,
        'final_status': fetch_status(connection, v3_index),
    }


def exercise_extent_pressure(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.extent_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.extent_docs VALUES (1, ARRAY[1, 2])'
        )
        cursor.execute(
            'CREATE INDEX extent_v2_idx '
            'ON parity.extent_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX extent_v3_idx '
            'ON parity.extent_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    atom_counts = (16, 5000, 12000, 25000, 50000, 100000)
    next_term = 1000
    maintenance_results: list[str] = []
    compactions: list[dict[str, str]] = []
    max_segments = 1
    for row_offset, atom_count in enumerate(atom_counts):
        first_term = next_term
        last_term = first_term + atom_count - 1
        next_term = last_term + 1
        row_id = 100 + row_offset
        with connection.cursor() as cursor:
            cursor.execute(
                "SET ii42.test_convergent_l0_rotation_records = '1'"
            )
            cursor.execute(
                'INSERT INTO parity.extent_docs VALUES ('
                '%s, ARRAY[1] || ARRAY('
                'SELECT term_id FROM generate_series('
                '%s::int4, %s::int4) '
                'AS terms(term_id)))',
                (row_id, first_term, last_term),
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )

        for _ in range(16):
            result = try_maintain(
                connection,
                'parity.extent_v3_idx',
            )
            maintenance_results.append(result)
            fields = maintenance_result_fields(result)
            status = fetch_status(connection, 'parity.extent_v3_idx')
            max_segments = max(
                max_segments,
                status['generation']['primary']['segment_count'],
            )
            if fields.get('mode') == 'segment_compaction':
                if fields.get('maintained') != 'true':
                    raise AssertionError(
                        'extent-pressure compaction did not progress: '
                        f'{result}'
                    )
                if fields.get('reason') != 'extent_pressure':
                    raise AssertionError(
                        'non-uniform segments compacted for the wrong '
                        f'reason: {result}'
                    )
                if (
                    int(fields['segment_count']) > 8
                    or int(fields['input_bytes']) > 64 * 1024 * 1024
                ):
                    raise AssertionError(
                        'extent-pressure compaction exceeded budget: '
                        f'{result}'
                    )
                compactions.append(fields)
                continue
            if (
                status['generation']['delta']['pending']['records'] > 0
            ):
                continue
            if (
                fields.get('mode') == 'segment_seal'
                and fields.get('maintained') == 'true'
            ):
                continue
            break
        else:
            raise AssertionError(
                'extent-pressure maintenance did not drain after row '
                f'{row_id}: {maintenance_results[-16:]}'
            )

    status = fetch_status(connection, 'parity.extent_v3_idx')
    v2_hits = fetch_ids(connection, 'parity.extent_v2_idx', [1])
    v3_hits = fetch_ids(connection, 'parity.extent_v3_idx', [1])
    assert_rows_close(v2_hits, v3_hits, label='extent-pressure v2-v3')
    checks = {
        'all_rows_searchable': len(positive_result_ids(v3_hits)) == 7,
        'extent_compaction_exercised': len(compactions) >= 1,
        'active_debt_bounded': (
            0 <= status['details']['pending_writes'] <= 1
            and status['details']['pending_deletes'] == 0
            and status['details']['delta_records']
            == status['details']['pending_writes']
            and status['details']['delta_bytes']
            == status['generation']['delta']['bytes']
            and status['generation']['delta']['upserts']
            == status['details']['pending_writes']
            and status['generation']['delta']['retirements'] == 0
            and status['generation']['delta']['active']['records'] <= 1
        ),
        'pending_drained': (
            status['generation']['delta']['pending']['records'] == 0
        ),
        'fanout_bounded': (
            status['generation']['primary']['segment_count'] <= 5
            and max_segments <= 6
        ),
    }
    if not all(checks.values()):
        raise AssertionError(
            'extent-pressure convergence failed: '
            f'{checks}, status={status}, compactions={compactions}'
        )
    return {
        'atom_counts': atom_counts,
        'maintenance': maintenance_results,
        'compactions': compactions,
        'max_segments': max_segments,
        'status': status,
        'v2_hits': v2_hits,
        'v3_hits': v3_hits,
    }


def exercise_structural_term_fold(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.structural_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.structural_docs VALUES (1, ARRAY[1, 2])'
        )
        cursor.execute(
            'CREATE INDEX structural_v2_idx '
            'ON parity.structural_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX structural_v3_idx '
            'ON parity.structural_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')
        cursor.execute('SET ii42.test_force_structural_term_fold = true')

    maintenance: list[str] = []
    structural_folds: list[dict[str, str]] = []
    try:
        for row_offset in range(7):
            row_id = 200 + row_offset
            with connection.cursor() as cursor:
                cursor.execute(
                    "SET ii42.test_convergent_l0_rotation_records = '1'"
                )
                cursor.execute(
                    'INSERT INTO parity.structural_docs VALUES '
                    '(%s, ARRAY[1, %s])',
                    (row_id, 1000 + row_offset),
                )
                cursor.execute(
                    'RESET ii42.test_convergent_l0_rotation_records'
                )

            for _ in range(12):
                result = try_maintain(
                    connection,
                    'parity.structural_v3_idx',
                )
                maintenance.append(result)
                fields = maintenance_result_fields(result)
                status = fetch_status(
                    connection,
                    'parity.structural_v3_idx',
                )
                if fields.get('mode') == 'segment_compaction':
                    raise AssertionError(
                        'forced structural-fold setup compacted segments: '
                        f'{result}'
                    )
                if fields.get('mode') == 'term_structural_fold':
                    if fields.get('maintained') != 'true':
                        raise AssertionError(
                            'structural fold did not progress: '
                            f'{result}'
                        )
                    structural_folds.append(fields)
                    continue
                if (
                    status['generation']['delta']['pending']['records'] > 0
                ):
                    continue
                if (
                    fields.get('mode') == 'segment_seal'
                    and fields.get('maintained') == 'true'
                ):
                    continue
                break
            else:
                raise AssertionError(
                    'structural-fold setup did not drain: '
                    f'{maintenance[-12:]}'
                )
    finally:
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_force_structural_term_fold'
            )

    if not structural_folds:
        raise AssertionError(
            'forced structural-fold setup produced no structural fold'
        )
    for fold in structural_folds:
        if fold.get('reason') == 'geometric_fold_promotion':
            if (
                int(fold['segment_count']) != 0
                or int(fold['consumed_extents']) != 0
                or int(fold['input_bytes']) > 64 * 1024 * 1024
            ):
                raise AssertionError(
                    'structural fold promotion was not a bounded '
                    f'major/minor merge: {fold}'
                )
            continue
        if (
            int(fold['segment_count']) > 8
            or int(fold['input_bytes']) > 64 * 1024 * 1024
            or int(fold['consumed_extents']) < 1
            or int(fold['remaining_extents']) > 5
        ):
            raise AssertionError(
                f'structural fold violated its hard budget: {fold}'
            )

    with connection.cursor() as cursor:
        cursor.execute(
            "SET ii42.test_convergent_l0_rotation_records = '1'"
        )
        cursor.execute(
            'INSERT INTO parity.structural_docs VALUES '
            '(999, ARRAY[1, 2000])'
        )
        cursor.execute('RESET ii42.test_convergent_l0_rotation_records')
    tail_maintenance: list[str] = []
    for _ in range(12):
        result = try_maintain(
            connection,
            'parity.structural_v3_idx',
        )
        tail_maintenance.append(result)
        fields = maintenance_result_fields(result)
        status = fetch_status(connection, 'parity.structural_v3_idx')
        if (
            status['generation']['delta']['pending']['records'] == 0
            and fields.get('mode') == 'segment_seal'
            and fields.get('maintained') == 'true'
        ):
            break
        if status['generation']['delta']['pending']['records'] > 0:
            continue
        if fields.get('maintained') != 'true':
            break
    else:
        raise AssertionError(
            f'post-fold tail did not drain: {tail_maintenance}'
        )

    v2_hits = fetch_ids(connection, 'parity.structural_v2_idx', [1])
    v3_hits = fetch_ids(connection, 'parity.structural_v3_idx', [1])
    assert_rows_close(v2_hits, v3_hits, label='structural-fold v2-v3')
    status = fetch_status(connection, 'parity.structural_v3_idx')
    if (
        len(positive_result_ids(v3_hits)) != 9
        or status['generation']['delta']['pending']['records'] != 0
    ):
        raise AssertionError(
            'structural fold or its post-fold tail is incomplete: '
            f'{status}, hits={v3_hits}'
        )
    return {
        'maintenance': maintenance,
        'structural_folds': structural_folds,
        'tail_maintenance': tail_maintenance,
        'status': status,
        'v2_hits': v2_hits,
        'v3_hits': v3_hits,
    }


def exercise_unified_maintenance_scheduler(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    optional_index = 'parity.scheduler_optional_v3_idx'
    mandatory_index = 'parity.scheduler_mandatory_v3_idx'
    optional_guard_released = True
    mandatory_guard_released = True
    setup_maintenance: list[str] = []
    mandatory_maintenance: list[str] = []

    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.scheduler_optional_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.scheduler_optional_docs '
            'VALUES (1, ARRAY[1, 2])'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX scheduler_optional_v3_idx '
            'ON parity.scheduler_optional_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=eventual)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

        cursor.execute(
            'CREATE TABLE parity.scheduler_mandatory_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX scheduler_mandatory_v3_idx '
            'ON parity.scheduler_mandatory_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=eventual)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    acquire_maintenance_guard(connection, optional_index)
    optional_guard_released = False
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                'SET ii42.test_force_structural_term_fold = true'
            )
        for row_offset in range(2):
            with connection.cursor() as cursor:
                cursor.execute(
                    "SET ii42.test_convergent_l0_rotation_records = '1'"
                )
                cursor.execute(
                    'INSERT INTO parity.scheduler_optional_docs VALUES '
                    '(%s, ARRAY[1, %s])',
                    (100 + row_offset, 1000 + row_offset),
                )
                cursor.execute(
                    'RESET ii42.test_convergent_l0_rotation_records'
                )
            for _ in range(8):
                setup_maintenance.append(
                    try_maintain(connection, optional_index)
                )
                status = fetch_status(connection, optional_index)
                delta = status['generation']['delta']
                if (
                    delta['active']['records'] == 0
                    and delta['pending']['records'] == 0
                ):
                    break
            else:
                raise AssertionError(
                    'scheduler optional surface did not drain: '
                    f'{setup_maintenance}'
                )
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_force_structural_term_fold'
            )

        optional_before_hits = fetch_ids(
            connection,
            optional_index,
            [1],
        )
        optional_candidate_status = fetch_status(
            connection,
            optional_index,
        )
        for _batch_index in range(4):
            for _ in range(32):
                assert_rows_close(
                    optional_before_hits,
                    fetch_ids(connection, optional_index, [1]),
                    label='unified scheduler heat admission',
                )
            optional_candidate_status = fetch_status(
                connection,
                optional_index,
            )
            if optional_candidate_status['generation'][
                'workload_fold'
            ]['candidate'] is True:
                break
        optional_candidate = optional_candidate_status['generation'][
            'workload_fold'
        ]
        if (
            optional_candidate['candidate'] is not True
            or optional_candidate['extents'] < 2
        ):
            raise AssertionError(
                'scheduler optional heat was not admitted: '
                f'{optional_candidate}'
            )

        acquire_maintenance_guard(connection, mandatory_index)
        mandatory_guard_released = False
        with connection.cursor() as cursor:
            cursor.execute(
                'INSERT INTO parity.scheduler_mandatory_docs '
                'VALUES (1, ARRAY[10, 20])'
            )
            cursor.execute(
                'SELECT index_oid::oid, result '
                'FROM ii42_index_maintain_due(1)'
            )
            first_due = cursor.fetchone()
            cursor.execute(
                'SELECT %s::regclass::oid',
                (mandatory_index,),
            )
            mandatory_oid = int(cursor.fetchone()[0])
        if first_due is None or int(first_due[0]) != mandatory_oid:
            raise AssertionError(
                'public scheduler did not prioritize mandatory work: '
                f'row={first_due}, expected_oid={mandatory_oid}'
            )
        first_fields = maintenance_result_fields(str(first_due[1]))
        optional_still_due = fetch_status(connection, optional_index)
        if (
            first_fields.get('mode') != 'segment_rotation'
            or optional_still_due['generation']['workload_fold'][
                'candidate'
            ]
            is not True
        ):
            raise AssertionError(
                'mandatory scheduling consumed or bypassed optional work: '
                f'first={first_due[1]}, optional={optional_still_due}'
            )

        for _ in range(8):
            mandatory_status = fetch_status(connection, mandatory_index)
            mandatory_delta = mandatory_status['generation']['delta']
            if (
                mandatory_delta['active']['records'] == 0
                and mandatory_delta['pending']['records'] == 0
            ):
                break
            mandatory_maintenance.append(
                try_maintain(connection, mandatory_index)
            )
        else:
            raise AssertionError(
                'mandatory scheduler surface did not converge: '
                f'{mandatory_maintenance}'
            )

        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT index_oid::oid, result '
                'FROM ii42_index_maintain_due(1)'
            )
            second_due = cursor.fetchone()
            cursor.execute(
                'SELECT %s::regclass::oid',
                (optional_index,),
            )
            optional_oid = int(cursor.fetchone()[0])
        if second_due is None or int(second_due[0]) != optional_oid:
            raise AssertionError(
                'public scheduler did not discover optional heat work: '
                f'row={second_due}, expected_oid={optional_oid}'
            )
        second_fields = maintenance_result_fields(str(second_due[1]))
        optional_after_status = fetch_status(connection, optional_index)
        optional_after_hits = fetch_ids(connection, optional_index, [1])
        assert_rows_close(
            optional_before_hits,
            optional_after_hits,
            label='public scheduler workload fold',
        )
        if (
            second_fields.get('mode') != 'term_workload_fold'
            or optional_after_status['generation']['generation']
            == optional_candidate_status['generation']['generation']
            or optional_after_status['generation']['workload_fold'][
                'candidate'
            ]
            is True
        ):
            raise AssertionError(
                'public scheduler did not publish exact optional fold: '
                f'second={second_due[1]}, status={optional_after_status}'
            )

        release_maintenance_guard(connection, mandatory_index)
        mandatory_guard_released = True
        release_maintenance_guard(connection, optional_index)
        optional_guard_released = True
    finally:
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_force_structural_term_fold'
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        if (
            not mandatory_guard_released
            and maintenance_guard_is_held(connection, mandatory_index)
        ):
            release_maintenance_guard(connection, mandatory_index)
        if (
            not optional_guard_released
            and maintenance_guard_is_held(connection, optional_index)
        ):
            release_maintenance_guard(connection, optional_index)
        with connection.cursor() as cursor:
            cursor.execute(
                'DROP TABLE IF EXISTS parity.scheduler_mandatory_docs'
            )
            cursor.execute(
                'DROP TABLE IF EXISTS parity.scheduler_optional_docs'
            )

    return {
        'setup_maintenance': setup_maintenance,
        'optional_candidate_status': optional_candidate_status,
        'first_due_result': str(first_due[1]),
        'mandatory_maintenance': mandatory_maintenance,
        'second_due_result': str(second_due[1]),
        'optional_after_status': optional_after_status,
        'before_hits': optional_before_hits,
        'after_hits': optional_after_hits,
    }


def exercise_workload_term_fold(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    index_name = 'parity.workload_v3_idx'
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.workload_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.workload_docs VALUES (1, ARRAY[1, 2])'
        )
        cursor.execute(
            'CREATE INDEX workload_v2_idx '
            'ON parity.workload_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX workload_v3_idx '
            'ON parity.workload_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    acquire_maintenance_guard(connection, index_name)
    setup_maintenance: list[str] = []
    guard_released = False
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                'SET ii42.test_force_structural_term_fold = true'
            )
        for row_offset in range(2):
            with connection.cursor() as cursor:
                cursor.execute(
                    "SET ii42.test_convergent_l0_rotation_records = '1'"
                )
                cursor.execute(
                    'INSERT INTO parity.workload_docs VALUES '
                    '(%s, ARRAY[1, %s])',
                    (300 + row_offset, 3000 + row_offset),
                )
                cursor.execute(
                    'RESET ii42.test_convergent_l0_rotation_records'
                )

            for _ in range(8):
                result = try_maintain(connection, index_name)
                setup_maintenance.append(result)
                fields = maintenance_result_fields(result)
                status = fetch_status(connection, index_name)
                if fields.get('mode') == 'segment_compaction':
                    raise AssertionError(
                        'workload-fold setup compacted segments: '
                        f'{result}'
                    )
                if (
                    status['generation']['delta']['active']['records'] == 0
                    and status['generation']['delta']['pending']['records']
                    == 0
                ):
                    break
            else:
                raise AssertionError(
                    'workload-fold setup did not drain: '
                    f'{setup_maintenance[-8:]}'
                )
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_force_structural_term_fold'
            )

        setup_status = fetch_status(connection, index_name)
        if (
            setup_status['generation']['primary']['segment_count'] < 3
            or not maintenance_guard_is_held(connection, index_name)
        ):
            raise AssertionError(
                'workload-fold setup did not preserve fragmented surfaces: '
                f'{setup_status}'
            )

        before_hits = fetch_ids(connection, index_name, [1])
        for _ in range(31):
            assert_rows_close(
                before_hits,
                fetch_ids(connection, index_name, [1]),
                label='workload heat first batch',
            )
        first_batch_status = fetch_status(connection, index_name)
        first_heat = first_batch_status['generation']['workload_fold']
        if first_heat['candidate'] is not False:
            raise AssertionError(
                'workload fold admitted before its heat threshold: '
                f'{first_heat}'
            )

        candidate_status = first_batch_status
        candidate = first_heat
        for batch_index in range(3):
            for _ in range(32):
                assert_rows_close(
                    before_hits,
                    fetch_ids(connection, index_name, [1]),
                    label='workload heat admission batch',
                )
            candidate_status = fetch_status(connection, index_name)
            candidate = candidate_status['generation']['workload_fold']
            if candidate['candidate'] is True:
                break
            if candidate['query_heat'] >= 64:
                raise AssertionError(
                    'eligible workload heat was not admitted: '
                    f'batch={batch_index}, candidate={candidate}'
                )
        if (
            candidate['candidate'] is not True
            or candidate['query_heat'] < 64
            or candidate['root_heat'] < 32
            or candidate['extents'] < 2
        ):
            raise AssertionError(
                'workload fold did not admit a hot fragmented term: '
                f'{candidate}'
            )

        release_maintenance_guard(connection, index_name)
        guard_released = True
        with connection.cursor() as cursor:
            cursor.execute('SELECT ii42_index_touch_maintenance()')
            touch_result = str(cursor.fetchone()[0])

        fold_statuses: list[dict[str, Any]] = []
        deadline = time.monotonic() + 15.0
        while True:
            observed = fetch_status(connection, index_name)
            fold_statuses.append(observed)
            if (
                observed['generation']['generation']
                != candidate_status['generation']['generation']
                and observed['generation']['workload_fold']['candidate']
                is False
            ):
                break
            if time.monotonic() >= deadline:
                raise AssertionError(
                    'background worker did not publish workload fold: '
                    f'touch={touch_result}, statuses={fold_statuses}'
                )
            time.sleep(0.05)

        after_hits = fetch_ids(connection, index_name, [1])
        assert_rows_close(
            before_hits,
            after_hits,
            label='workload fold publication',
        )
        after_status = fetch_status(connection, index_name)
        if (
            after_status['generation']['generation']
            == candidate_status['generation']['generation']
            or after_status['generation']['workload_fold']['candidate']
            is True
        ):
            raise AssertionError(
                'workload fold did not advance and clear root-local heat: '
                f'{after_status}'
            )

        repeat_result = try_maintain(connection, index_name)
        repeat_fields = maintenance_result_fields(repeat_result)
        if repeat_fields.get('mode') == 'term_workload_fold':
            raise AssertionError(
                'workload fold repeated without new-root observations: '
                f'{repeat_result}'
            )
    finally:
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_force_structural_term_fold'
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        if not guard_released and maintenance_guard_is_held(
            connection,
            index_name,
        ):
            release_maintenance_guard(connection, index_name)

    geometric_maintenance: list[str] = []
    acquire_maintenance_guard(connection, index_name)
    geometric_guard_released = False
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                'SET ii42.test_force_structural_term_fold = true'
            )

        def append_and_seal(
            rows: list[tuple[int, list[int]]],
        ) -> None:
            with connection.cursor() as cursor:
                cursor.execute(
                    'SELECT set_config('
                    "'ii42.test_convergent_l0_rotation_records', "
                    '%s, false)',
                    (str(len(rows)),),
                )
                cursor.executemany(
                    'INSERT INTO parity.workload_docs '
                    'VALUES (%s, %s::int4[])',
                    rows,
                )
                cursor.execute(
                    'RESET ii42.test_convergent_l0_rotation_records'
                )
            for _ in range(12):
                result = try_maintain(connection, index_name)
                geometric_maintenance.append(result)
                status = fetch_status(connection, index_name)
                delta = status['generation']['delta']
                if (
                    delta['active']['records'] == 0
                    and delta['pending']['records'] == 0
                ):
                    return
            raise AssertionError(
                'geometric workload setup did not drain: '
                f'{geometric_maintenance[-12:]}'
            )

        def observe_workload_candidate(
            label: str,
        ) -> dict[str, Any]:
            expected = fetch_ids(connection, index_name, [1])
            for _ in range(96):
                assert_rows_close(
                    expected,
                    fetch_ids(connection, index_name, [1]),
                    label=label,
                )
            return fetch_status(
                connection,
                index_name,
            )['generation']['workload_fold']

        def publish_workload_fold(
            label: str,
        ) -> dict[str, str]:
            result = try_maintain(connection, index_name)
            geometric_maintenance.append(result)
            fields = maintenance_result_fields(result)
            if (
                fields.get('mode') != 'term_workload_fold'
                or fields.get('maintained') != 'true'
            ):
                state = fetch_term_fold_state(
                    connection,
                    index_name,
                    1,
                )
                raise AssertionError(
                    f'{label} did not publish a workload fold: '
                    f'result={result}, state={state}'
                )
            return fields

        append_and_seal([(400, [1, 4000])])
        append_and_seal([(401, [1, 4001])])
        minor_candidate = observe_workload_candidate(
            'workload geometric initial minor',
        )
        if minor_candidate['candidate'] is not True:
            raise AssertionError(
                'workload geometric setup did not admit its first minor: '
                f'{minor_candidate}'
            )
        minor_action = publish_workload_fold(
            'workload geometric initial minor',
        )
        initial_minor_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if minor_action.get('reason') != 'workload_heat':
            raise AssertionError(
                'workload geometric setup used the wrong action: '
                f'{minor_action}'
            )
        if initial_minor_state['minor'] is not True:
            raise AssertionError(
                'workload geometric setup did not publish a minor: '
                f'{initial_minor_state}'
            )

        bootstrap_promotion_candidate = observe_workload_candidate(
            'workload geometric bootstrap promotion',
        )
        if bootstrap_promotion_candidate['candidate'] is not True:
            raise AssertionError(
                'initial minor did not become promotable: '
                f'{bootstrap_promotion_candidate}'
            )
        bootstrap_promotion_action = publish_workload_fold(
            'workload geometric bootstrap promotion',
        )
        bootstrap_promotion_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            bootstrap_promotion_action.get('reason')
            != 'workload_fold_promotion'
            or bootstrap_promotion_state['minor'] is not False
        ):
            raise AssertionError(
                'initial major/minor promotion used the wrong action: '
                f'action={bootstrap_promotion_action}, '
                f'state={bootstrap_promotion_state}'
            )

        bootstrap_rows = [
            (500 + offset, [1, 5000 + offset])
            for offset in range(40)
        ]
        append_and_seal([(450, [1, 4500])])
        append_and_seal(bootstrap_rows)
        large_tail_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        large_minor_candidate = observe_workload_candidate(
            'workload geometric large minor',
        )
        if large_minor_candidate['candidate'] is not True:
            raise AssertionError(
                'large bootstrap tail did not admit a minor: '
                f'{large_minor_candidate}'
            )
        large_minor_action = publish_workload_fold(
            'workload geometric large minor',
        )
        large_minor_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            large_minor_action.get('reason') != 'workload_heat'
            or int(large_minor_action.get('posting_bytes', '0')) < 320
            or large_minor_state['minor'] is not True
        ):
            raise AssertionError(
                'large bootstrap tail did not become a minor: '
                f'action={large_minor_action}, '
                f'before={large_tail_state}, after={large_minor_state}'
            )
        large_promotion_candidate = observe_workload_candidate(
            'workload geometric large promotion',
        )
        if large_promotion_candidate['candidate'] is not True:
            raise AssertionError(
                'large bootstrap minor did not become promotable: '
                f'{large_promotion_candidate}'
            )
        large_promotion_action = publish_workload_fold(
            'workload geometric large promotion',
        )
        large_promotion_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            large_promotion_action.get('reason')
            != 'workload_fold_promotion'
            or large_promotion_state['minor'] is not False
        ):
            raise AssertionError(
                'large bootstrap promotion used the wrong action: '
                f'action={large_promotion_action}, '
                f'state={large_promotion_state}'
            )

        append_and_seal([(600, [1, 6000])])
        append_and_seal([(601, [1, 6001])])
        small_minor_candidate = observe_workload_candidate(
            'workload geometric small minor',
        )
        if small_minor_candidate['candidate'] is not True:
            raise AssertionError(
                'two small raw surfaces did not admit a minor: '
                f'{small_minor_candidate}'
            )
        small_minor_action = publish_workload_fold(
            'workload geometric small minor',
        )
        small_minor_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            small_minor_action.get('reason') != 'workload_heat'
            or small_minor_state['minor'] is not True
        ):
            raise AssertionError(
                'small minor used the wrong action: '
                f'action={small_minor_action}, '
                f'state={small_minor_state}'
            )

        append_and_seal([(602, [1, 6002])])
        deferred_candidate = observe_workload_candidate(
            'workload geometric small tail',
        )
        deferred_before = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        deferred_result = try_maintain(connection, index_name)
        geometric_maintenance.append(deferred_result)
        deferred_fields = maintenance_result_fields(deferred_result)
        deferred_after = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            deferred_fields.get('mode') == 'term_workload_fold'
            or deferred_before != deferred_after
        ):
            raise AssertionError(
                'small tail rewrote an existing minor before geometric '
                'parity: '
                f'candidate={deferred_candidate}, '
                f'result={deferred_result}, '
                f'before={deferred_before}, after={deferred_after}'
            )

        large_rows = [
            (700 + offset, [1, 7000 + offset])
            for offset in range(40)
        ]
        append_and_seal(large_rows)
        carry_candidate = observe_workload_candidate(
            'workload geometric carry',
        )
        if carry_candidate['candidate'] is not True:
            raise AssertionError(
                'comparable tail did not admit geometric minor carry: '
                f'{carry_candidate}'
            )
        carry_action = publish_workload_fold(
            'workload geometric carry',
        )
        carry_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        carry_posting_bytes = int(
            carry_action.get('posting_bytes', '0')
        )
        if (
            carry_action.get('reason') != 'workload_heat'
            or carry_posting_bytes < 320
            or carry_posting_bytes < deferred_before['minor_bytes']
            or carry_state['minor'] is not True
            or carry_state['minor_bytes'] <= deferred_before['minor_bytes']
        ):
            raise AssertionError(
                'geometric minor carry did not consume the comparable '
                f'tail: action={carry_action}, '
                f'before={deferred_before}, after={carry_state}'
            )

        promotion_candidate = observe_workload_candidate(
            'workload geometric promotion',
        )
        if promotion_candidate['candidate'] is not True:
            raise AssertionError(
                'geometric minor did not become promotable: '
                f'{promotion_candidate}'
            )
        promotion_action = publish_workload_fold(
            'workload geometric promotion',
        )
        promotion_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            promotion_action.get('reason')
            != 'workload_fold_promotion'
            or int(promotion_action.get('consumed_extents', '-1')) != 0
            or int(promotion_action.get('segment_count', '-1')) != 0
            or carry_state['minor_bytes'] * 2
            < carry_state['major_bytes']
            or promotion_state['minor'] is not False
            or promotion_state['extent_count'] != 0
            or promotion_state['major_coverage']
            != carry_state['minor_coverage']
        ):
            raise AssertionError(
                'major/minor promotion was not an exact metadata-only '
                f'carry: action={promotion_action}, '
                f'before={carry_state}, after={promotion_state}'
            )
    finally:
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_force_structural_term_fold'
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        if (
            not geometric_guard_released
            and maintenance_guard_is_held(connection, index_name)
        ):
            release_maintenance_guard(connection, index_name)
            geometric_guard_released = True

    v2_hits = fetch_ids(
        connection,
        'parity.workload_v2_idx',
        [1],
    )
    v3_hits = fetch_ids(connection, index_name, [1])
    assert_rows_close(v2_hits, v3_hits, label='workload-fold v2-v3')
    final_status = fetch_status(connection, index_name)
    return {
        'setup_maintenance': setup_maintenance,
        'setup_status': setup_status,
        'first_batch_status': first_batch_status,
        'candidate_status': candidate_status,
        'touch_result': touch_result,
        'fold_statuses': fold_statuses,
        'repeat_result': repeat_result,
        'after_status': after_status,
        'geometric_maintenance': geometric_maintenance,
        'minor_action': minor_action,
        'initial_minor_state': initial_minor_state,
        'bootstrap_promotion_action': bootstrap_promotion_action,
        'bootstrap_promotion_state': bootstrap_promotion_state,
        'large_minor_action': large_minor_action,
        'large_minor_state': large_minor_state,
        'large_promotion_action': large_promotion_action,
        'large_promotion_state': large_promotion_state,
        'small_minor_action': small_minor_action,
        'small_minor_state': small_minor_state,
        'deferred_candidate': deferred_candidate,
        'deferred_result': deferred_result,
        'deferred_before': deferred_before,
        'deferred_after': deferred_after,
        'carry_action': carry_action,
        'carry_state': carry_state,
        'promotion_action': promotion_action,
        'promotion_state': promotion_state,
        'write_amplification': {
            'deferred_raw_postings': deferred_before[
                'raw_posting_count'
            ],
            'minor_bytes_before_carry': deferred_before['minor_bytes'],
            'new_posting_bytes_in_carry': carry_posting_bytes,
            'minor_bytes_after_carry': carry_state['minor_bytes'],
            'major_bytes_before_promotion': carry_state['major_bytes'],
            'minor_bytes_before_promotion': carry_state['minor_bytes'],
            'major_bytes_after_promotion': promotion_state[
                'major_bytes'
            ],
            'promotion_consumed_extents': int(
                promotion_action['consumed_extents']
            ),
        },
        'final_status': final_status,
        'v2_hits': v2_hits,
        'v3_hits': v3_hits,
    }


def exercise_impact_specialization(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    index_name = 'parity.workload_v3_idx'
    v2_index_name = 'parity.workload_v2_idx'
    maintenance: list[str] = []
    guard_released = False

    def assert_query_parity(label: str) -> list[tuple[int, float]]:
        expected_by_tid = fetch_ids_by_tid(
            connection,
            v2_index_name,
            [1],
        )
        actual_by_tid = fetch_ids_by_tid(
            connection,
            index_name,
            [1],
        )
        assert_rows_close(expected_by_tid, actual_by_tid, label=label)
        return fetch_ids(connection, index_name, [1])

    def observe_candidate(label: str) -> dict[str, Any]:
        expected = fetch_ids_by_tid(connection, v2_index_name, [1])
        for _ in range(96):
            assert_rows_close(
                expected,
                fetch_ids_by_tid(connection, index_name, [1]),
                label=label,
            )
        candidate = fetch_status(
            connection,
            index_name,
        )['generation']['workload_fold']
        if candidate['candidate'] is not True:
            raise AssertionError(
                f'{label} did not admit its hot term: {candidate}'
            )
        return candidate

    def drain_l0(label: str) -> None:
        for _ in range(12):
            result = try_maintain(connection, index_name)
            maintenance.append(result)
            status = fetch_status(connection, index_name)
            delta = status['generation']['delta']
            if (
                delta['active']['records'] == 0
                and delta['pending']['records'] == 0
            ):
                return
        raise AssertionError(
            f'{label} did not drain its L0: {maintenance[-12:]}'
        )

    def converge_to_impact(
        label: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        for action_index in range(8):
            candidate = observe_candidate(
                f'{label} heat {action_index}'
            )
            result = try_maintain(connection, index_name)
            maintenance.append(result)
            fields = maintenance_result_fields(result)
            state = fetch_term_fold_state(
                connection,
                index_name,
                1,
            )
            actions.append(
                {
                    'candidate': candidate,
                    'result': result,
                    'state': state,
                }
            )
            assert_query_parity(f'{label} action {action_index}')
            if (
                fields.get('mode') == 'term_impact_specialization'
                and fields.get('maintained') == 'true'
            ):
                return actions, state
            if (
                fields.get('mode') != 'term_workload_fold'
                or fields.get('maintained') != 'true'
            ):
                raise AssertionError(
                    f'{label} used an unexpected maintenance action: '
                    f'{result}, state={state}'
                )
        raise AssertionError(
            f'{label} did not converge to impact specialization: '
            f'{actions}'
        )

    acquire_maintenance_guard(connection, index_name)
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                'SET ii42.test_force_structural_term_fold = true'
            )

        initial_actions, initial_state = converge_to_impact(
            'initial impact specialization',
        )
        initial_coverage = (
            initial_state['minor_coverage']
            if initial_state['minor']
            else initial_state['major_coverage']
        )
        if (
            initial_state['impact'] is not True
            or initial_state['impact_selected'] is not True
            or initial_state['impact_sparse_eligible'] is not True
            or initial_state['impact_coverage'] != initial_coverage
            or initial_state['impact_statistics_epoch']
            != initial_state['statistics_epoch']
            or initial_state['active_l0_records'] != 0
            or initial_state['pending_l0_records'] != 0
        ):
            raise AssertionError(
                'impact specialization was not exact and selectable: '
                f'{initial_state}'
            )

        with connection.cursor() as cursor:
            cursor.execute('SELECT ii42_generation_cache_clear()')
            cache_clear_count = int(cursor.fetchone()[0])
        cache_cold_hits = assert_query_parity(
            'impact specialization cache clear',
        )
        cache_cold_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            cache_cold_state['impact_selected'] is not True
            or cache_cold_state['impact_sparse_eligible'] is not True
        ):
            raise AssertionError(
                'cache clear did not reload the impact specialization: '
                f'{cache_cold_state}'
            )

        with connection.cursor() as cursor:
            cursor.execute(
                "SET ii42.test_convergent_l0_rotation_records = '1'"
            )
            cursor.execute(
                'INSERT INTO parity.workload_docs '
                'VALUES (900, ARRAY[1, 9000])'
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        invalidated_hits = assert_query_parity(
            'impact specialization active L0 invalidation',
        )
        invalidated_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            invalidated_state['impact'] is not True
            or invalidated_state['impact_selected'] is not False
            or invalidated_state['impact_sparse_eligible'] is not False
            or invalidated_state['active_l0_records'] == 0
        ):
            raise AssertionError(
                'active L0 did not invalidate the impact read image: '
                f'{invalidated_state}'
            )
        drain_l0('first impact invalidation')

        with connection.cursor() as cursor:
            cursor.execute(
                "SET ii42.test_convergent_l0_rotation_records = '1'"
            )
            cursor.execute(
                'INSERT INTO parity.workload_docs '
                'VALUES (901, ARRAY[1, 9001])'
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        assert_query_parity('second impact invalidation')
        drain_l0('second impact invalidation')
        stale_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            stale_state['impact'] is not True
            or stale_state['impact_selected'] is not False
            or stale_state['impact_sparse_eligible'] is not False
            or stale_state['active_l0_records'] != 0
            or stale_state['pending_l0_records'] != 0
        ):
            raise AssertionError(
                'sealed lexical changes selected a stale impact image: '
                f'{stale_state}'
            )

        rebuild_actions, rebuilt_state = converge_to_impact(
            'rebuilt impact specialization',
        )
        rebuilt_coverage = (
            rebuilt_state['minor_coverage']
            if rebuilt_state['minor']
            else rebuilt_state['major_coverage']
        )
        if (
            rebuilt_state['impact_selected'] is not True
            or rebuilt_state['impact_sparse_eligible'] is not True
            or rebuilt_state['impact_coverage'] != rebuilt_coverage
            or rebuilt_state['impact_statistics_epoch']
            != rebuilt_state['statistics_epoch']
            or rebuilt_state['impact_statistics_epoch']
            == initial_state['impact_statistics_epoch']
        ):
            raise AssertionError(
                'impact specialization did not rebuild for the new epoch: '
                f'initial={initial_state}, rebuilt={rebuilt_state}'
            )
        rebuilt_hits = assert_query_parity(
            'rebuilt impact specialization',
        )

        with connection.cursor() as cursor:
            cursor.execute(
                "SET ii42.test_convergent_l0_rotation_records = '1'"
            )
            cursor.execute(
                'DELETE FROM parity.workload_docs WHERE id = 1'
            )
            cursor.execute(
                'VACUUM (INDEX_CLEANUP ON) parity.workload_docs'
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        retirement_invalidated_hits = assert_query_parity(
            'impact specialization retirement invalidation',
        )
        retirement_invalidated_state = fetch_term_fold_state(
            connection,
            index_name,
            1,
        )
        if (
            retirement_invalidated_state['impact'] is not True
            or retirement_invalidated_state['impact_selected'] is not False
            or retirement_invalidated_state[
                'impact_sparse_eligible'
            ] is not False
            or retirement_invalidated_state['active_l0_records'] == 0
        ):
            raise AssertionError(
                'retirement did not invalidate the impact read image: '
                f'{retirement_invalidated_state}'
            )
        drain_l0('impact retirement invalidation')
        retirement_actions, retirement_state = converge_to_impact(
            'retirement-aware impact specialization',
        )
        retirement_coverage = (
            retirement_state['minor_coverage']
            if retirement_state['minor']
            else retirement_state['major_coverage']
        )
        if (
            retirement_state['impact_selected'] is not True
            or retirement_state['impact_sparse_eligible'] is not True
            or retirement_state['retired_documents'] < 1
            or retirement_state['impact_coverage'] != retirement_coverage
            or retirement_state['impact_statistics_epoch']
            != retirement_state['statistics_epoch']
        ):
            raise AssertionError(
                'retirement-aware impact specialization was not exact: '
                f'{retirement_state}'
            )
        final_hits = assert_query_parity(
            'retirement-aware impact specialization',
        )
        final_status = fetch_status(connection, index_name)
    finally:
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_force_structural_term_fold'
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        if (
            not guard_released
            and maintenance_guard_is_held(connection, index_name)
        ):
            release_maintenance_guard(connection, index_name)
            guard_released = True

    return {
        'initial_actions': initial_actions,
        'initial_state': initial_state,
        'cache_clear_count': cache_clear_count,
        'cache_cold_hits': cache_cold_hits,
        'cache_cold_state': cache_cold_state,
        'invalidated_hits': invalidated_hits,
        'invalidated_state': invalidated_state,
        'stale_state': stale_state,
        'rebuild_actions': rebuild_actions,
        'rebuilt_state': rebuilt_state,
        'rebuilt_hits': rebuilt_hits,
        'retirement_invalidated_hits': retirement_invalidated_hits,
        'retirement_invalidated_state': retirement_invalidated_state,
        'retirement_actions': retirement_actions,
        'retirement_state': retirement_state,
        'maintenance': maintenance,
        'final_hits': final_hits,
        'final_status': final_status,
    }


def exercise_pending_l0_headroom(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    index_name = 'parity.headroom_v3_idx'
    rows = [
        (row_id, [1, 1000 + row_id])
        for row_id in range(1, 6)
    ]
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.headroom_v2 '
            '(id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'CREATE TABLE parity.headroom_v3 '
            '(id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'CREATE INDEX headroom_v2_idx '
            'ON parity.headroom_v2 USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX headroom_v3_idx '
            'ON parity.headroom_v3 USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')
        cursor.executemany(
            'INSERT INTO parity.headroom_v2 VALUES (%s, %s::int4[])',
            rows,
        )

    acquire_maintenance_guard(connection, index_name)
    guard_released = False
    maintenance: list[str] = []
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SET ii42.test_convergent_l0_rotation_records = '2'"
            )
            cursor.executemany(
                'INSERT INTO parity.headroom_v3 VALUES (%s, %s::int4[])',
                rows[:2],
            )

        rotation = try_maintain(connection, index_name)
        rotation_fields = maintenance_result_fields(rotation)
        rotated_status = fetch_status(connection, index_name)
        rotated_delta = rotated_status['generation']['delta']
        if (
            rotation_fields.get('mode') != 'segment_rotation'
            or rotated_delta['pending']['records'] != 2
            or rotated_delta['active']['records'] != 0
        ):
            raise AssertionError(
                'headroom setup did not preserve one pending L0: '
                f'result={rotation}, status={rotated_status}'
            )

        with connection.cursor() as cursor:
            cursor.executemany(
                'INSERT INTO parity.headroom_v3 VALUES (%s, %s::int4[])',
                rows[2:],
            )
        headroom_status = fetch_status(connection, index_name)
        headroom_delta = headroom_status['generation']['delta']
        if (
            headroom_delta['pending']['records'] != 2
            or headroom_delta['active']['records'] != 3
            or headroom_delta['records'] != 5
        ):
            raise AssertionError(
                'active L0 did not use reserved headroom: '
                f'{headroom_status}'
            )

        v2_hits = fetch_ids(
            connection,
            'parity.headroom_v2_idx',
            [1],
        )
        before_hits = fetch_ids(connection, index_name, [1])
        assert_rows_close(
            v2_hits,
            before_hits,
            label='pending-L0 headroom v2-v3',
        )

        for _ in range(16):
            status = fetch_status(connection, index_name)
            delta = status['generation']['delta']
            if (
                delta['active']['records'] == 0
                and delta['pending']['records'] == 0
            ):
                break
            maintenance.append(try_maintain(connection, index_name))
        else:
            raise AssertionError(
                'reserved active headroom did not converge: '
                f'status={status}, maintenance={maintenance}'
            )

        converged_status = fetch_status(connection, index_name)
        after_hits = fetch_ids(connection, index_name, [1])
        assert_rows_close(
            v2_hits,
            after_hits,
            label='pending-L0 headroom convergence',
        )
        release_maintenance_guard(connection, index_name)
        guard_released = True
    finally:
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        if not guard_released and maintenance_guard_is_held(
            connection,
            index_name,
        ):
            release_maintenance_guard(connection, index_name)

    return {
        'rotation': rotation,
        'rotated_status': rotated_status,
        'headroom_status': headroom_status,
        'maintenance': maintenance,
        'converged_status': converged_status,
        'v2_hits': v2_hits,
        'v3_hits': after_hits,
    }


def exercise_posting_heat_query_batching(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    index_name = 'parity.heat_batch_v3_idx'
    tokens = list(range(128))
    query = list(range(70))
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.heat_batch_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.heat_batch_docs VALUES (1, %s::int4[])',
            (tokens,),
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX heat_batch_v3_idx '
            'ON parity.heat_batch_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    before = fetch_status(connection, index_name)
    before_heat = before['generation']['workload_fold']
    fresh = psycopg.connect(connection.info.dsn, autocommit=True)
    try:
        expected = fetch_ids(fresh, index_name, query)
        after_one = fetch_status(connection, index_name)
        for _ in range(30):
            assert_rows_close(
                expected,
                fetch_ids(fresh, index_name, query),
                label='posting heat local batching',
            )
        after_thirty_one = fetch_status(connection, index_name)
        assert_rows_close(
            expected,
            fetch_ids(fresh, index_name, query),
            label='posting heat batch flush',
        )
        after_thirty_two = fetch_status(connection, index_name)
    finally:
        fresh.close()

    after_one_heat = after_one['generation']['workload_fold']
    after_thirty_one_heat = (
        after_thirty_one['generation']['workload_fold']
    )
    after_thirty_two_heat = (
        after_thirty_two['generation']['workload_fold']
    )
    initial_flushes = int(before_heat['shared_flushes'])
    if (
        int(after_one_heat['shared_flushes']) != initial_flushes
        or int(after_thirty_one_heat['shared_flushes']) != initial_flushes
    ):
        raise AssertionError(
            'wide query flushed posting heat before the query batch: '
            f'before={before_heat}, one={after_one_heat}, '
            f'thirty_one={after_thirty_one_heat}'
        )
    if (
        int(after_thirty_two_heat['shared_flushes'])
        != initial_flushes + 1
    ):
        raise AssertionError(
            'posting heat did not perform one batched shared flush: '
            f'before={before_heat}, after={after_thirty_two_heat}'
        )
    observation_delta = (
        int(after_thirty_two_heat['shared_query_observations'])
        - int(before_heat['shared_query_observations'])
    )
    if observation_delta != 64 * 32:
        raise AssertionError(
            'wide-query posting heat was not bounded to the local capacity: '
            f'observation_delta={observation_delta}, '
            f'after={after_thirty_two_heat}'
        )
    eviction_delta = (
        int(after_thirty_two_heat['shared_evictions'])
        - int(before_heat['shared_evictions'])
    )
    entry_delta = (
        int(after_thirty_two_heat['entries'])
        - int(before_heat['entries'])
    )
    if (
        eviction_delta < 0
        or entry_delta < 0
        or entry_delta + eviction_delta != 64
    ):
        raise AssertionError(
            'posting-heat set admission was not bounded to 64 keys: '
            f'before={before_heat}, after={after_thirty_two_heat}'
        )
    return {
        'before': before,
        'after_one': after_one,
        'after_thirty_one': after_thirty_one,
        'after_thirty_two': after_thirty_two,
        'query_width': len(query),
        'retained_width': 64,
        'observation_delta': observation_delta,
        'entry_delta': entry_delta,
        'eviction_delta': eviction_delta,
        'hits': expected,
    }


def exercise_fold_safe_compaction(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.fold_compaction_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.fold_compaction_docs '
            'VALUES (1, ARRAY[1, 2])'
        )
        cursor.execute(
            'CREATE INDEX fold_compaction_v2_idx '
            'ON parity.fold_compaction_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX fold_compaction_v3_idx '
            'ON parity.fold_compaction_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    fold_probe = publish_term_fold_probe(
        connection,
        'parity.fold_compaction_v3_idx',
    )
    maintenance: list[str] = []
    compaction: dict[str, str] | None = None
    for row_offset in range(4):
        with connection.cursor() as cursor:
            cursor.execute(
                "SET ii42.test_convergent_l0_rotation_records = '1'"
            )
            cursor.execute(
                'INSERT INTO parity.fold_compaction_docs VALUES '
                '(%s, ARRAY[1, 2])',
                (10 + row_offset,),
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
        for _ in range(12):
            result = try_maintain(
                connection,
                'parity.fold_compaction_v3_idx',
            )
            maintenance.append(result)
            fields = maintenance_result_fields(result)
            status = fetch_status(
                connection,
                'parity.fold_compaction_v3_idx',
            )
            if fields.get('mode') == 'segment_compaction':
                compaction = fields
                break
            if (
                status['generation']['delta']['pending']['records'] > 0
            ):
                continue
            if (
                fields.get('mode') == 'segment_seal'
                and fields.get('maintained') == 'true'
            ):
                continue
            break
        else:
            raise AssertionError(
                'fold-safe compaction maintenance did not drain: '
                f'{maintenance[-12:]}'
            )

    if compaction is None:
        for _ in range(8):
            result = try_maintain(
                connection,
                'parity.fold_compaction_v3_idx',
            )
            maintenance.append(result)
            fields = maintenance_result_fields(result)
            if fields.get('mode') == 'segment_compaction':
                compaction = fields
                break
            if fields.get('maintained') != 'true':
                break
    if (
        compaction is None
        or compaction.get('maintained') != 'true'
        or compaction.get('reason') != 'tier_pressure'
        or int(compaction['segment_count']) >= 4
        or int(compaction['segment_count']) < 2
    ):
        raise AssertionError(
            'fold-straddling tier range was not safely refined: '
            f'{compaction}, maintenance={maintenance}'
        )

    v2_hits = fetch_ids(
        connection,
        'parity.fold_compaction_v2_idx',
        [1],
    )
    v3_hits = fetch_ids(
        connection,
        'parity.fold_compaction_v3_idx',
        [1],
    )
    assert_rows_close(v2_hits, v3_hits, label='fold-safe compaction')
    status = fetch_status(
        connection,
        'parity.fold_compaction_v3_idx',
    )
    if (
        len(positive_result_ids(v3_hits)) != 5
        or status['generation']['delta']['pending']['records'] != 0
    ):
        raise AssertionError(
            'fold-safe compaction left incomplete state: '
            f'{status}, hits={v3_hits}'
        )
    return {
        'fold_probe': fold_probe,
        'maintenance': maintenance,
        'compaction': compaction,
        'status': status,
        'v2_hits': v2_hits,
        'v3_hits': v3_hits,
    }


def exercise_fold_forward_compaction(
    connection: psycopg.Connection[Any],
) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            'CREATE TABLE parity.fold_forward_docs ('
            'id int PRIMARY KEY, tokens int4[] NOT NULL)'
        )
        cursor.execute(
            'INSERT INTO parity.fold_forward_docs '
            'VALUES (1, ARRAY[1, 2])'
        )
        cursor.execute(
            'CREATE INDEX fold_forward_v2_idx '
            'ON parity.fold_forward_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('SET ii42.test_convergent_segment_build = true')
        cursor.execute(
            'CREATE INDEX fold_forward_v3_idx '
            'ON parity.fold_forward_docs USING ii42 (tokens) '
            'WITH (sae=false, consistency=realtime)'
        )
        cursor.execute('RESET ii42.test_convergent_segment_build')

    fold_probe = publish_term_fold_probe(
        connection,
        'parity.fold_forward_v3_idx',
    )
    with connection.cursor() as cursor:
        cursor.execute(
            "SET ii42.test_convergent_l0_rotation_records = '1'"
        )
        cursor.execute(
            'INSERT INTO parity.fold_forward_docs '
            'VALUES (2, ARRAY[1, 2]), (3, ARRAY[1, 2])'
        )
        cursor.execute('RESET ii42.test_convergent_l0_rotation_records')
        cursor.execute(
            'SET ii42.test_force_fold_conflict_compaction = true'
        )

    maintenance: list[str] = []
    fold_forward: dict[str, str] | None = None
    compaction: dict[str, str] | None = None
    try:
        for _ in range(16):
            result = try_maintain(
                connection,
                'parity.fold_forward_v3_idx',
            )
            maintenance.append(result)
            fields = maintenance_result_fields(result)
            if fields.get('mode') == 'term_fold_forward':
                fold_forward = fields
            if fields.get('mode') == 'segment_compaction':
                compaction = fields
            status = fetch_status(
                connection,
                'parity.fold_forward_v3_idx',
            )
            if (
                compaction is not None
                and compaction.get('maintained') == 'true'
                and status['generation']['primary']['segment_count'] == 1
                and status['generation']['delta']['pending']['records'] == 0
                and status['generation']['delta']['active']['records'] <= 1
            ):
                break
        else:
            raise AssertionError(
                'fold-forward compaction did not converge: '
                f'{maintenance}'
            )
    finally:
        with connection.cursor() as cursor:
            cursor.execute(
                'RESET ii42.test_force_fold_conflict_compaction'
            )

    if (
        fold_forward is None
        or fold_forward.get('maintained') != 'true'
        or fold_forward.get('reason') != 'fold_watermark'
        or int(fold_forward['segment_count']) > 8
        or int(fold_forward['input_bytes']) > 64 * 1024 * 1024
        or int(fold_forward['consumed_extents']) < 1
        or fold_forward.get('compaction_segment_count') != '2'
    ):
        raise AssertionError(
            'fold watermark did not trigger bounded fold-forward: '
            f'{fold_forward}, maintenance={maintenance}'
        )
    if (
        compaction is None
        or compaction.get('maintained') != 'true'
        or compaction.get('reason') != 'tier_pressure'
        or compaction.get('segment_count') != '2'
    ):
        raise AssertionError(
            'compaction did not resume after fold-forward: '
            f'{compaction}, maintenance={maintenance}'
        )

    v2_hits = fetch_ids(
        connection,
        'parity.fold_forward_v2_idx',
        [1],
    )
    v3_hits = fetch_ids(
        connection,
        'parity.fold_forward_v3_idx',
        [1],
    )
    assert_rows_close(v2_hits, v3_hits, label='fold-forward compaction')
    status = fetch_status(
        connection,
        'parity.fold_forward_v3_idx',
    )
    if (
        len(positive_result_ids(v3_hits)) != 3
        or status['generation']['delta']['pending']['records'] != 0
        or status['generation']['delta']['active']['records'] > 1
        or status['generation']['primary']['segment_count'] != 1
    ):
        raise AssertionError(
            'fold-forward compaction left incomplete state: '
            f'{status}, hits={v3_hits}, maintenance={maintenance}'
        )
    return {
        'fold_probe': fold_probe,
        'maintenance': maintenance,
        'fold_forward': fold_forward,
        'compaction': compaction,
        'status': status,
        'v2_hits': v2_hits,
        'v3_hits': v3_hits,
    }


def plan_uses_index(
    connection: psycopg.Connection[Any],
    table_name: str,
    index_name: str,
    query: str,
) -> bool:
    statement = (
        f'EXPLAIN (FORMAT JSON, COSTS OFF) '
        f'SELECT id FROM {table_name} '
        f'ORDER BY body <=> ii42_order_tokens(%s::regclass, %s) '
        f'ASC LIMIT 3'
    )
    with connection.cursor() as cursor:
        cursor.execute('SET enable_seqscan = false')
        cursor.execute(statement, (index_name, query))
        plan = cursor.fetchone()
        cursor.execute('RESET enable_seqscan')
    return plan is not None and index_name.split('.')[-1] in json.dumps(plan[0])


def assert_rows_close(
    left: list[tuple[int | str, float]],
    right: list[tuple[int | str, float]],
    *,
    label: str,
) -> None:
    if len(left) != len(right):
        raise AssertionError(
            f'{label}: row count differs: {len(left)} != {len(right)}'
        )
    for rank, (left_row, right_row) in enumerate(zip(left, right)):
        if left_row[0] != right_row[0]:
            raise AssertionError(
                f'{label}: rank {rank} id differs: '
                f'{left_row[0]} != {right_row[0]}'
            )
        if not math.isclose(
            left_row[1],
            right_row[1],
            rel_tol=2e-6,
            abs_tol=2e-6,
        ):
            raise AssertionError(
                f'{label}: rank {rank} score differs: '
                f'{left_row[1]} != {right_row[1]}'
            )


def collect_surfaces(
    connection: psycopg.Connection[Any],
    *,
    version: str,
) -> dict[str, list[list[float | int]]]:
    text_index = f'parity.docs_{version}_idx'
    id_index = f'parity.ids_{version}_idx'
    table_name = f'parity.docs_{version}'
    surfaces: dict[str, list[list[float | int]]] = {}
    for query in TEXT_QUERIES:
        surfaces[f'search:{query}'] = [
            [doc_id, score]
            for doc_id, score in fetch_search(
                connection,
                text_index,
                query,
            )
        ]
        surfaces[f'ordered:{query}'] = [
            [doc_id, score]
            for doc_id, score in fetch_ordered(
                connection,
                table_name,
                text_index,
                query,
            )
        ]
    for query in TOKEN_QUERIES:
        surfaces[f'tokens:{" ".join(query)}'] = [
            [doc_id, score]
            for doc_id, score in fetch_tokens(
                connection,
                text_index,
                query,
            )
        ]
    for query in ID_QUERIES:
        surfaces[f'ids:{query}'] = [
            [doc_id, score]
            for doc_id, score in fetch_ids(
                connection,
                id_index,
                list(query),
            )
        ]
    return surfaces


def assert_surface_maps_close(
    left: dict[str, list[list[float | int]]],
    right: dict[str, list[list[float | int]]],
    *,
    label: str,
) -> None:
    if left.keys() != right.keys():
        raise AssertionError(f'{label}: surface names differ')
    for name in left:
        assert_rows_close(
            [(int(row[0]), float(row[1])) for row in left[name]],
            [(int(row[0]), float(row[1])) for row in right[name]],
            label=f'{label}:{name}',
        )


def positive_result_ids(
    rows: list[tuple[int, float]],
) -> set[int]:
    return {document_id for document_id, score in rows if score > 0.0}


def expect_error(
    action: Callable[[], None],
    expected_text: str,
) -> str:
    try:
        action()
    except psycopg.Error as exc:
        message = str(exc)
        if expected_text not in message:
            raise AssertionError(
                f'expected error containing {expected_text!r}, got {message!r}'
            ) from exc
        return message.splitlines()[0]
    raise AssertionError(f'expected error containing {expected_text!r}')


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    extension_libdir = args.extension_libdir.expanduser().resolve()
    extension_control_dir = extension_control_root(
        args.extension_control_dir
    )
    extension_libraries = [
        extension_libdir / name for name in ('ii42.so', 'ii42.dylib')
    ]
    if not any(path.is_file() for path in extension_libraries):
        raise FileNotFoundError(
            f'ii42 library is missing from {extension_libdir}'
        )

    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'
    system_libdir = pg_config_value(args.pg_bin, '--pkglibdir')
    system_sharedir = pg_config_value(args.pg_bin, '--sharedir')
    root = create_short_socket_root('ii42-v3-read-')
    data_dir = root / 'data'
    socket_dir = root / 's'
    log_path = root / 'postgres.log'
    port = reserve_port()
    socket_dir.mkdir()
    gates: dict[str, bool] = {}
    evidence: dict[str, Any] = {}
    started = False
    connection: psycopg.Connection[Any] | None = None

    try:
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
            port,
            extension_libdir=extension_libdir,
            system_libdir=system_libdir,
            extension_control_dir=extension_control_dir,
            system_sharedir=system_sharedir,
        )
        start_cluster(pg_ctl, data_dir, log_path)
        started = True
        connection = connect(socket_dir, port)
        setup(connection)

        v2_surfaces = collect_surfaces(connection, version='v2')
        v3_surfaces = collect_surfaces(connection, version='v3')
        assert_surface_maps_close(
            v2_surfaces,
            v3_surfaces,
            label='v2-v3 parity',
        )
        gates['v2_v3_rank_and_score_parity'] = True
        evidence['v3_surfaces'] = v3_surfaces

        status = fetch_status(connection, 'parity.docs_v3_idx')
        generation = status['generation']
        gates['v3_status_is_query_ready'] = (
            status['query_ready'] is True
            and status['runtime_signature_matches'] is True
            and generation['valid'] is True
            and generation['layout']['storage'] == 'convergent_segments'
            and generation['primary']['segment_count'] == 1
            and generation['primary']['fragmented'] is True
            and generation['primary']['start_block'] == 0
            and generation['primary']['pages'] == 0
            and generation['primary']['manifest_start_block'] > 0
            and generation['primary']['manifest_pages'] > 0
            and generation['primary']['published_block_high_watermark'] > 1
            and status['details']['index_bytes'] > 0
        )
        if not gates['v3_status_is_query_ready']:
            raise AssertionError(f'invalid v3 status: {status}')
        gates['native_ordered_scan_uses_v3_index'] = plan_uses_index(
            connection,
            'parity.docs_v3',
            'parity.docs_v3_idx',
            TEXT_QUERIES[0],
        )
        if not gates['native_ordered_scan_uses_v3_index']:
            raise AssertionError('v3 ORDER BY did not use the ii42 index')

        empty_status = fetch_status(connection, 'parity.empty_v3_idx')
        empty_hits = fetch_search(
            connection,
            'parity.empty_v3_idx',
            'anything',
        )
        gates['empty_v3_index_is_query_ready'] = (
            empty_status['query_ready'] is True
            and empty_status['generation']['docs'] == 0
            and empty_hits == []
        )
        if not gates['empty_v3_index_is_query_ready']:
            raise AssertionError(
                f'empty v3 index failed: {empty_status}, {empty_hits}'
            )

        tail_cleanup = exercise_unpublished_tail_cleanup(connection)
        gates['unpublished_tail_cleanup_respects_old_readers'] = True
        evidence['unpublished_tail_cleanup'] = tail_cleanup

        page_reuse = exercise_reader_fenced_page_reuse(connection)
        gates['interior_page_reuse_respects_old_readers'] = True
        gates['bounded_retirement_hints_drive_routine_reuse'] = True
        gates['successful_transition_retirement_is_exact'] = True
        evidence['interior_page_reuse'] = page_reuse

        cow_probe = write_term_cow_probe(
            connection,
            'parity.docs_v3_idx',
        )
        cow_lookup = read_term_cow_probe(
            connection,
            'parity.docs_v3_idx',
            cow_probe,
        )
        gates['physical_cow_term_lookup_matches_flat_directory'] = (
            cow_probe['start_block'] > 0
            and cow_probe['page_count'] > 0
            and cow_probe['object_count'] > 1
            and cow_lookup['term_id'] == cow_probe['term_id']
            and cow_lookup['raw_document_frequency']
            == cow_probe['raw_document_frequency']
            and cow_lookup['extent_count'] == cow_probe['extent_count']
        )
        if not gates['physical_cow_term_lookup_matches_flat_directory']:
            raise AssertionError(
                f'physical COW lookup differs: {cow_probe}, {cow_lookup}'
            )
        evidence['physical_cow_probe'] = cow_probe

        fold_probe = publish_term_fold_probe(
            connection,
            'parity.docs_v3_idx',
        )
        folded_surfaces = collect_surfaces(connection, version='v3')
        assert_surface_maps_close(
            v3_surfaces,
            folded_surfaces,
            label='term fold publication',
        )
        gates['term_fold_publication_is_exact'] = (
            fold_probe['unreachable_root_unchanged'] is True
            and fold_probe['l0_frontiers_unchanged'] is True
            and fold_probe['old_root_id'] != fold_probe['new_root_id']
            and fold_probe['old_segment_count']
            == fold_probe['new_segment_count']
            and fold_probe['fold_run_count'] > 0
            and int(fold_probe['fold_posting_count']) > 0
            and fold_probe['source_extent_count'] == 0
        )
        if not gates['term_fold_publication_is_exact']:
            raise AssertionError(
                f'invalid term fold publication: {fold_probe}'
            )
        interior_status = fetch_status(
            connection,
            'parity.docs_v3_idx',
        )
        interior_primary = interior_status['generation']['primary']
        gates['interior_orphans_are_accounted_not_reclaimed'] = (
            interior_primary['interior_unreachable_blocks'] > 0
            and interior_primary['trailing_unpublished_blocks'] == 0
            and interior_primary['physical_blocks']
            == interior_primary['published_block_high_watermark']
            and interior_primary['reachable_blocks']
            + interior_primary['interior_unreachable_blocks']
            == interior_primary['published_block_high_watermark']
        )
        if not gates['interior_orphans_are_accounted_not_reclaimed']:
            raise AssertionError(
                'interior physical debt was not classified exactly: '
                f'{interior_status}'
            )
        evidence['term_fold_probe'] = fold_probe
        evidence['interior_orphan_status'] = interior_status
        posting_heat_batching = exercise_posting_heat_query_batching(
            connection,
        )
        gates['posting_heat_shared_lock_is_query_batched'] = True
        evidence['posting_heat_query_batching'] = posting_heat_batching
        scheduler = exercise_unified_maintenance_scheduler(connection)
        gates['public_and_worker_scheduler_share_action_priority'] = True
        evidence['unified_maintenance_scheduler'] = scheduler
        structural_fold = exercise_structural_term_fold(connection)
        gates['hard_extent_pressure_uses_bounded_structural_fold'] = True
        evidence['structural_term_fold'] = structural_fold
        workload_fold = exercise_workload_term_fold(connection)
        gates['workload_heat_drives_background_cow_fold'] = True
        gates['geometric_term_folds_bound_write_amplification'] = True
        evidence['workload_term_fold'] = workload_fold
        impact_specialization = exercise_impact_specialization(connection)
        gates['epoch_bound_impact_specialization_is_exact'] = True
        gates['l0_invalidates_impact_specialization_immediately'] = True
        gates['maintenance_rebuilds_impact_after_convergence'] = True
        gates['cache_clear_reloads_impact_specialization'] = True
        gates['retirement_aware_impact_sparse_path_is_exact'] = True
        evidence['impact_specialization'] = impact_specialization
        pending_headroom = exercise_pending_l0_headroom(connection)
        gates['pending_l0_retains_reserved_active_headroom'] = True
        evidence['pending_l0_headroom'] = pending_headroom
        fold_safe_compaction = exercise_fold_safe_compaction(connection)
        gates['fold_straddling_compaction_is_safely_refined'] = True
        evidence['fold_safe_compaction'] = fold_safe_compaction
        fold_forward_compaction = exercise_fold_forward_compaction(
            connection,
        )
        gates['fold_conflict_converges_through_fold_forward'] = True
        evidence['fold_forward_compaction'] = fold_forward_compaction
        history_barrier = exercise_history_barrier_compaction(connection)
        gates['empty_compaction_history_barrier_is_query_ready'] = True
        evidence['history_barrier_compaction'] = history_barrier

        connection.close()
        connection = None
        crash_cluster(pg_ctl, data_dir)
        started = False
        start_cluster(pg_ctl, data_dir, log_path)
        started = True
        connection = connect(socket_dir, port)
        restarted_surfaces = collect_surfaces(connection, version='v3')
        assert_surface_maps_close(
            folded_surfaces,
            restarted_surfaces,
            label='v3 restart',
        )
        restarted_history_barrier_hits = fetch_ids_by_tid(
            connection,
            'parity.history_barrier_v3_idx',
            [1],
        )
        assert_rows_close(
            history_barrier['converged_hits'],
            restarted_history_barrier_hits,
            label='history-barrier restart',
        )
        gates['restart_preserves_history_barrier_replacement'] = True
        evidence['restarted_history_barrier_hits'] = (
            restarted_history_barrier_hits
        )
        gates['restart_preserves_v3_surfaces'] = True
        restarted_tail_status = fetch_status(
            connection,
            'parity.tail_v3_idx',
        )
        restarted_tail_hits = fetch_search(
            connection,
            'parity.tail_v3_idx',
            TEXT_QUERIES[0],
        )
        assert_rows_close(
            tail_cleanup['hits'],
            restarted_tail_hits,
            label='unpublished tail cleanup restart',
        )
        restarted_tail_primary = (
            restarted_tail_status['generation']['primary']
        )
        gates['restart_preserves_tail_cleanup'] = (
            restarted_tail_primary['trailing_unpublished_blocks'] == 0
            and restarted_tail_primary['physical_blocks']
            == restarted_tail_primary['published_block_high_watermark']
        )
        if not gates['restart_preserves_tail_cleanup']:
            raise AssertionError(
                'restart restored unpublished tail debt: '
                f'{restarted_tail_status}'
            )
        evidence['restarted_tail_cleanup_status'] = (
            restarted_tail_status
        )
        restarted_reuse_hits = fetch_ids(
            connection,
            'parity.reuse_v3_idx',
            [1],
        )
        restarted_reuse_status = fetch_status(
            connection,
            'parity.reuse_v3_idx',
        )
        restarted_reuse_primary = (
            restarted_reuse_status['generation']['primary']
        )
        assert_rows_close(
            page_reuse['final_hits'],
            restarted_reuse_hits,
            label='reader-fenced page reuse restart',
        )
        gates['restart_preserves_reader_fenced_page_reuse'] = (
            restarted_reuse_primary['trailing_unpublished_blocks'] == 0
            and restarted_reuse_primary['reachable_blocks']
            + restarted_reuse_primary['interior_unreachable_blocks']
            == restarted_reuse_primary['published_block_high_watermark']
        )
        if not gates['restart_preserves_reader_fenced_page_reuse']:
            raise AssertionError(
                'restart changed reader-fenced page reuse closure: '
                f'{restarted_reuse_status}'
            )
        evidence['restarted_reader_fenced_page_reuse'] = {
            'status': restarted_reuse_status,
            'hits': restarted_reuse_hits,
        }
        restarted_cow_lookup = read_term_cow_probe(
            connection,
            'parity.docs_v3_idx',
            cow_probe,
        )
        gates['restart_preserves_physical_cow_term_lookup'] = (
            restarted_cow_lookup == cow_lookup
        )
        if not gates['restart_preserves_physical_cow_term_lookup']:
            raise AssertionError(
                'restart changed physical COW lookup: '
                f'{cow_lookup} != {restarted_cow_lookup}'
            )
        restarted_structural_hits = fetch_ids(
            connection,
            'parity.structural_v3_idx',
            [1],
        )
        assert_rows_close(
            structural_fold['v3_hits'],
            restarted_structural_hits,
            label='structural-fold restart',
        )
        gates['restart_preserves_structural_fold_and_tail'] = True
        restarted_workload_hits = fetch_ids(
            connection,
            'parity.workload_v3_idx',
            [1],
        )
        assert_rows_close(
            impact_specialization['final_hits'],
            restarted_workload_hits,
            label='workload-fold restart',
        )
        restarted_workload_status = fetch_status(
            connection,
            'parity.workload_v3_idx',
        )
        if (
            restarted_workload_status['generation']['generation']
            != impact_specialization['final_status']['generation'][
                'generation'
            ]
            or restarted_workload_status['generation']['workload_fold'][
                'candidate'
            ]
            is True
        ):
            raise AssertionError(
                'restart changed workload fold or restored stale heat: '
                f'{restarted_workload_status}'
        )
        gates['restart_preserves_workload_fold'] = True
        evidence['restarted_workload_status'] = (
            restarted_workload_status
        )
        restarted_impact_hits = fetch_ids(
            connection,
            'parity.workload_v3_idx',
            [1],
        )
        assert_rows_close(
            impact_specialization['final_hits'],
            restarted_impact_hits,
            label='impact-specialization restart',
        )
        restarted_impact_state = fetch_term_fold_state(
            connection,
            'parity.workload_v3_idx',
            1,
        )
        if (
            restarted_impact_state['impact_selected'] is not True
            or restarted_impact_state['impact_sparse_eligible'] is not True
            or restarted_impact_state['retired_documents'] < 1
            or restarted_impact_state['impact_statistics_epoch']
            != restarted_impact_state['statistics_epoch']
        ):
            raise AssertionError(
                'restart did not restore the exact impact read image: '
                f'{restarted_impact_state}'
            )
        gates['restart_preserves_impact_specialization'] = True
        evidence['restarted_impact_specialization'] = {
            'hits': restarted_impact_hits,
            'state': restarted_impact_state,
        }
        restarted_fold_safe_hits = fetch_ids(
            connection,
            'parity.fold_compaction_v3_idx',
            [1],
        )
        assert_rows_close(
            fold_safe_compaction['v3_hits'],
            restarted_fold_safe_hits,
            label='fold-safe compaction restart',
        )
        gates['restart_preserves_fold_safe_compaction'] = True
        restarted_fold_forward_hits = fetch_ids(
            connection,
            'parity.fold_forward_v3_idx',
            [1],
        )
        assert_rows_close(
            fold_forward_compaction['v3_hits'],
            restarted_fold_forward_hits,
            label='fold-forward compaction restart',
        )
        gates['restart_preserves_fold_forward_compaction'] = True

        with connection.cursor() as cursor:
            cursor.execute('ALTER INDEX parity.docs_v3_idx SET (k1 = 2.0)')
        contract_error = expect_error(
            lambda: fetch_search(
                connection,
                'parity.docs_v3_idx',
                TEXT_QUERIES[0],
            ),
            'does not match the configured index options',
        )
        mismatch_status = fetch_status(connection, 'parity.docs_v3_idx')
        gates['contract_drift_fails_closed'] = (
            mismatch_status['query_ready'] is False
            and mismatch_status['runtime_signature_matches'] is False
            and mismatch_status['blocker'] == 'runtime_generation_mismatch'
            and mismatch_status['generation']['valid'] is True
            and mismatch_status['generation']['runtime_contract_matches']
            is False
        )
        if not gates['contract_drift_fails_closed']:
            raise AssertionError(
                f'contract drift was not reported: {mismatch_status}'
            )
        evidence['contract_error'] = contract_error

        with connection.cursor() as cursor:
            cursor.execute('ALTER INDEX parity.docs_v3_idx RESET (k1)')
            cursor.execute('SET ii42.test_convergent_segment_build = true')
            cursor.execute('REINDEX INDEX parity.docs_v3_idx')
            cursor.execute('RESET ii42.test_convergent_segment_build')
        rebuilt_surfaces = collect_surfaces(connection, version='v3')
        assert_surface_maps_close(
            v2_surfaces,
            rebuilt_surfaces,
            label='v3 reindex',
        )
        gates['reindex_restores_v3_contract_and_parity'] = True

        with connection.cursor() as cursor:
            cursor.execute(
                'INSERT INTO parity.docs_v3 VALUES '
                "(7, 'new incremental lexical document')"
            )
            cursor.execute(
                'INSERT INTO parity.docs_v3 '
                "SELECT 8, string_agg('l0_unique_' || term_id::text, ' ') "
                'FROM generate_series(1, 2000) AS terms(term_id)'
            )
            docs_large_l0_status = fetch_status(
                connection,
                'parity.docs_v3_idx',
            )
            cursor.execute(
                'INSERT INTO parity.docs_v3 VALUES '
                "(9, 'small inline tail record')"
            )
            cursor.execute(
                'INSERT INTO parity.ids_v3 VALUES (5, ARRAY[4, 4, 8])'
            )
            cursor.execute('SELECT count(*) FROM parity.docs_v3')
            v3_count = int(cursor.fetchone()[0])
            cursor.execute('SELECT count(*) FROM parity.ids_v3')
            v3_id_count = int(cursor.fetchone()[0])
            cursor.execute(
                'INSERT INTO parity.docs_v2 VALUES '
                "(7, 'new incremental lexical document')"
            )
            cursor.execute(
                'INSERT INTO parity.docs_v2 '
                "SELECT 8, string_agg('l0_unique_' || term_id::text, ' ') "
                'FROM generate_series(1, 2000) AS terms(term_id)'
            )
            cursor.execute(
                'INSERT INTO parity.docs_v2 VALUES '
                "(9, 'small inline tail record')"
            )
            cursor.execute(
                'INSERT INTO parity.ids_v2 VALUES (5, ARRAY[4, 4, 8])'
            )
            cursor.execute('SELECT count(*) FROM parity.docs_v2')
            v2_count = int(cursor.fetchone()[0])
            cursor.execute('SELECT count(*) FROM parity.ids_v2')
            v2_id_count = int(cursor.fetchone()[0])
        v2_incremental_hits = fetch_search(
            connection,
            'parity.docs_v2_idx',
            'incremental lexical',
        )
        docs_l0_status = fetch_status(connection, 'parity.docs_v3_idx')
        ids_l0_status = fetch_status(connection, 'parity.ids_v3_idx')
        docs_l0_cache_state = fetch_generation_cache_state(
            connection,
            'parity.docs_v3_idx',
        )
        connection.close()
        connection = None
        stop_cluster(pg_ctl, data_dir)
        started = False
        start_cluster(pg_ctl, data_dir, log_path)
        started = True
        connection = connect(socket_dir, port)
        restarted_docs_l0_status = fetch_status(
            connection,
            'parity.docs_v3_idx',
        )
        restarted_ids_l0_status = fetch_status(
            connection,
            'parity.ids_v3_idx',
        )
        v3_incremental_hits = fetch_search(
            connection,
            'parity.docs_v3_idx',
            'incremental lexical',
        )
        v3_large_hits = fetch_search(
            connection,
            'parity.docs_v3_idx',
            'l0_unique_1999',
        )
        v3_inline_hits = fetch_search(
            connection,
            'parity.docs_v3_idx',
            'small inline tail',
        )
        v3_id_hits = fetch_ids(
            connection,
            'parity.ids_v3_idx',
            [4, 8],
        )
        assert_rows_close(
            v2_incremental_hits,
            v3_incremental_hits,
            label='v2-v3 incremental text',
        )
        assert_rows_close(
            fetch_search(
                connection,
                'parity.docs_v2_idx',
                'l0_unique_1999',
            ),
            v3_large_hits,
            label='v2-v3 oversized text',
        )
        assert_rows_close(
            fetch_search(
                connection,
                'parity.docs_v2_idx',
                'small inline tail',
            ),
            v3_inline_hits,
            label='v2-v3 inline text',
        )
        assert_rows_close(
            fetch_ids(connection, 'parity.ids_v2_idx', [4, 8]),
            v3_id_hits,
            label='v2-v3 incremental ids',
        )
        l0_checks = {
            'document_count': v3_count == 9,
            'numeric_count': v3_id_count == 5,
            'text_records': (
                docs_l0_status['generation']['delta']['records'] == 3
            ),
            'cross_page_record': (
                docs_l0_status['generation']['delta']['pages'] > 3
            ),
            'large_record_frontier': (
                docs_large_l0_status['generation']['delta']['records'] == 2
            ),
            'tail_page_reused': (
                docs_l0_status['generation']['delta']['pages']
                == docs_large_l0_status['generation']['delta']['pages']
            ),
            'numeric_records': (
                ids_l0_status['generation']['delta']['records'] == 1
            ),
            'numeric_pages': (
                ids_l0_status['generation']['delta']['pages'] == 1
            ),
            'text_debt_exact': (
                docs_l0_status['details']['pending_writes'] == 3
                and docs_l0_status['details']['pending_deletes'] == 0
                and docs_l0_status['details']['delta_records'] == 3
                and docs_l0_status['details']['delta_bytes']
                == docs_l0_status['generation']['delta']['bytes']
                and docs_l0_status['generation']['delta']['upserts'] == 3
                and docs_l0_status['generation']['delta'][
                    'retirements'
                ]
                == 0
            ),
            'numeric_debt_exact': (
                ids_l0_status['details']['pending_writes'] == 1
                and ids_l0_status['details']['pending_deletes'] == 0
                and ids_l0_status['details']['delta_records'] == 1
                and ids_l0_status['details']['delta_bytes']
                == ids_l0_status['generation']['delta']['bytes']
                and ids_l0_status['generation']['delta']['upserts'] == 1
                and ids_l0_status['generation']['delta'][
                    'retirements'
                ]
                == 0
            ),
            'sealed_docs_are_explicit': (
                docs_l0_status['generation']['docs_scope']
                == 'sealed_generation'
                and docs_l0_status['generation']['sealed_docs']
                == docs_l0_status['generation']['docs']
            ),
            'raw_debt_exact': (
                'pending_writes=3' in docs_l0_cache_state
                and 'pending_deletes=0' in docs_l0_cache_state
                and 'delta_records=3' in docs_l0_cache_state
                and (
                    f"delta_bytes={docs_l0_status['generation']['delta']['bytes']}"
                    in docs_l0_cache_state
                )
            ),
            'query_ready': docs_l0_status['query_ready'] is True,
            'no_blocker': docs_l0_status['blocker'] == 'none',
            'healthy': (
                docs_l0_status['generation']['health_reason'] == 'ok'
            ),
            'restart_frontier': restart_preserves_l0_frontier(
                docs_l0_status,
                restarted_docs_l0_status,
            ),
            'text_query': len(v3_incremental_hits) > 0,
            'large_query': len(v3_large_hits) > 0,
            'inline_query': len(v3_inline_hits) > 0,
            'numeric_query': len(v3_id_hits) > 0,
        }
        gates['v3_mutation_publishes_linked_l0'] = all(
            l0_checks.values()
        )
        gates['v2_mutation_path_remains_available'] = (
            v2_count == 9
            and v2_id_count == 5
            and len(v2_incremental_hits) > 0
        )
        if not all(
            (
                gates['v3_mutation_publishes_linked_l0'],
                gates['v2_mutation_path_remains_available'],
            )
        ):
            raise AssertionError(
                'mutation isolation failed: '
                f'v2={v2_count}, v3={v3_count}, '
                f'v2_ids={v2_id_count}, v3_ids={v3_id_count}, '
                f'l0_checks={l0_checks}, '
                f'docs_status={docs_l0_status}, '
                f'restarted_docs_status={restarted_docs_l0_status}, '
                f'ids_status={ids_l0_status}'
            )

        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE parity.docs_v2 SET body = "
                "'replacement lexical generation' WHERE id = 7"
            )
            cursor.execute(
                "UPDATE parity.docs_v3 SET body = "
                "'replacement lexical generation' WHERE id = 7"
            )
            cursor.execute('DELETE FROM parity.docs_v2 WHERE id = 8')
            cursor.execute('DELETE FROM parity.docs_v3 WHERE id = 8')
            cursor.execute(
                'UPDATE parity.ids_v2 SET tokens = ARRAY[7, 7, 8] '
                'WHERE id = 5'
            )
            cursor.execute(
                'UPDATE parity.ids_v3 SET tokens = ARRAY[7, 7, 8] '
                'WHERE id = 5'
            )
            cursor.execute('DELETE FROM parity.ids_v2 WHERE id = 2')
            cursor.execute('DELETE FROM parity.ids_v3 WHERE id = 2')
            cursor.execute('VACUUM (INDEX_CLEANUP ON) parity.docs_v2')
            cursor.execute('VACUUM (INDEX_CLEANUP ON) parity.docs_v3')
            cursor.execute('VACUUM (INDEX_CLEANUP ON) parity.ids_v2')
            cursor.execute('VACUUM (INDEX_CLEANUP ON) parity.ids_v3')

        crud_text_queries = (
            'replacement lexical',
            'incremental lexical',
            'l0_unique_1999',
            'blue bird river',
        )
        crud_id_queries = ([7, 8], [1, 2], [0, 2])
        crud_text_hits: dict[str, list[tuple[int, float]]] = {}
        crud_id_hits: dict[str, list[tuple[int, float]]] = {}
        for query in crud_text_queries:
            v2_hits = fetch_ordered(
                connection,
                'parity.docs_v2',
                'parity.docs_v2_idx',
                query,
            )
            v3_hits = fetch_ordered(
                connection,
                'parity.docs_v3',
                'parity.docs_v3_idx',
                query,
            )
            assert_rows_close(
                v2_hits,
                v3_hits,
                label=f'v2-v3 CRUD text:{query}',
            )
            crud_text_hits[query] = v3_hits
        for query in crud_id_queries:
            v2_hits = fetch_ids_ordered(
                connection,
                'parity.ids_v2',
                query,
            )
            v3_hits = fetch_ids_ordered(
                connection,
                'parity.ids_v3',
                query,
            )
            assert_rows_close(
                v2_hits,
                v3_hits,
                label=f'v2-v3 CRUD ids:{query}',
            )
            crud_id_hits[str(query)] = v3_hits

        docs_crud_status = fetch_status(
            connection,
            'parity.docs_v3_idx',
        )
        ids_crud_status = fetch_status(
            connection,
            'parity.ids_v3_idx',
        )
        connection.close()
        connection = None
        stop_cluster(pg_ctl, data_dir)
        started = False
        start_cluster(pg_ctl, data_dir, log_path)
        started = True
        connection = connect(socket_dir, port)
        for query in crud_text_queries:
            assert_rows_close(
                crud_text_hits[query],
                fetch_ordered(
                    connection,
                    'parity.docs_v3',
                    'parity.docs_v3_idx',
                    query,
                ),
                label=f'v3 CRUD restart text:{query}',
            )
        for query in crud_id_queries:
            assert_rows_close(
                crud_id_hits[str(query)],
                fetch_ids_ordered(
                    connection,
                    'parity.ids_v3',
                    query,
                ),
                label=f'v3 CRUD restart ids:{query}',
            )
        restarted_docs_crud_status = fetch_status(
            connection,
            'parity.docs_v3_idx',
        )
        gates['v3_crud_retirement_matches_v2'] = (
            docs_crud_status['query_ready'] is True
            and ids_crud_status['query_ready'] is True
            and l0_accepts_records_after_optional_pending_seal(
                restarted_docs_l0_status,
                docs_crud_status,
                new_upserts=1,
                new_retirements=2,
            )
            and l0_accepts_records_after_optional_pending_seal(
                restarted_ids_l0_status,
                ids_crud_status,
                new_upserts=1,
                new_retirements=2,
            )
            and restarted_docs_crud_status['generation']['delta']
            == docs_crud_status['generation']['delta']
        )
        if not gates['v3_crud_retirement_matches_v2']:
            raise AssertionError(
                'v3 retirement closure failed: '
                f'docs={docs_crud_status}, ids={ids_crud_status}, '
                f'restarted={restarted_docs_crud_status}'
            )

        second_vacuum_records = docs_crud_status['generation']['delta'][
            'records'
        ]
        with connection.cursor() as cursor:
            cursor.execute('VACUUM (INDEX_CLEANUP ON) parity.docs_v3')
        second_vacuum_status = fetch_status(
            connection,
            'parity.docs_v3_idx',
        )
        if (
            second_vacuum_status['generation']['delta']['records']
            != second_vacuum_records
        ):
            raise AssertionError(
                'repeat VACUUM appended duplicate retirement records'
            )

        transaction_connection = connect(socket_dir, port)
        transaction_connection.autocommit = False
        observer_connection = connect(socket_dir, port)
        try:
            with transaction_connection.cursor() as cursor:
                cursor.execute(
                    'INSERT INTO parity.docs_v3 VALUES '
                    "(20, 'ii42txcurrentmarker')"
                )
            current_hits = fetch_search(
                transaction_connection,
                'parity.docs_v3_idx',
                'ii42txcurrentmarker',
            )
            unresolved_hits = fetch_search(
                observer_connection,
                'parity.docs_v3_idx',
                'ii42txcurrentmarker',
            )
            current_ids = positive_result_ids(current_hits)
            if len(current_ids) != 1:
                raise AssertionError(
                    'current transaction L0 row was not searchable: '
                    f'{current_hits}'
                )
            if positive_result_ids(unresolved_hits):
                raise AssertionError(
                    'unresolved transaction L0 row leaked to observer: '
                    f'{unresolved_hits}'
                )
            transaction_connection.commit()
            committed_hits = fetch_search(
                observer_connection,
                'parity.docs_v3_idx',
                'ii42txcurrentmarker',
            )
            if positive_result_ids(committed_hits) != current_ids:
                raise AssertionError(
                    'committed transaction did not become searchable'
                )

            with transaction_connection.cursor() as cursor:
                cursor.execute(
                    'INSERT INTO parity.docs_v3 VALUES '
                    "(21, 'ii42txabortedmarker')"
                )
            aborted_current_ids = positive_result_ids(
                fetch_search(
                    transaction_connection,
                    'parity.docs_v3_idx',
                    'ii42txabortedmarker',
                )
            )
            if len(aborted_current_ids) != 1:
                raise AssertionError(
                    'aborted test row was not visible before rollback'
                )
            transaction_connection.rollback()
            if positive_result_ids(
                fetch_search(
                    observer_connection,
                    'parity.docs_v3_idx',
                    'ii42txabortedmarker',
                )
            ):
                raise AssertionError('aborted transaction remained searchable')

            with transaction_connection.cursor() as cursor:
                cursor.execute('SAVEPOINT ii42_l0_savepoint')
                cursor.execute(
                    'INSERT INTO parity.docs_v3 VALUES '
                    "(22, 'ii42txsavepointmarker')"
                )
            savepoint_current_ids = positive_result_ids(
                fetch_search(
                    transaction_connection,
                    'parity.docs_v3_idx',
                    'ii42txsavepointmarker',
                )
            )
            if len(savepoint_current_ids) != 1:
                raise AssertionError(
                    'savepoint row was not visible before rollback'
                )
            with transaction_connection.cursor() as cursor:
                cursor.execute('ROLLBACK TO SAVEPOINT ii42_l0_savepoint')
            if positive_result_ids(
                fetch_search(
                    transaction_connection,
                    'parity.docs_v3_idx',
                    'ii42txsavepointmarker',
                )
            ):
                raise AssertionError(
                    'rolled-back savepoint row remained searchable'
                )
            transaction_connection.commit()

            with transaction_connection.cursor() as cursor:
                cursor.execute(
                    'INSERT INTO parity.docs_v3 VALUES '
                    "(23, 'ii42txpreparedmarker')"
                )
                cursor.execute(
                    "PREPARE TRANSACTION 'ii42_v3_l0_prepared'"
                )
            if positive_result_ids(
                fetch_search(
                    observer_connection,
                    'parity.docs_v3_idx',
                    'ii42txpreparedmarker',
                )
            ):
                raise AssertionError(
                    'prepared transaction became visible before commit'
                )
            with observer_connection.cursor() as cursor:
                cursor.execute(
                    "COMMIT PREPARED 'ii42_v3_l0_prepared'"
                )
            if len(
                positive_result_ids(
                    fetch_search(
                        observer_connection,
                        'parity.docs_v3_idx',
                        'ii42txpreparedmarker',
                    )
                )
            ) != 1:
                raise AssertionError(
                    'committed prepared transaction was not searchable'
                )

            old_snapshot_connection = connect(socket_dir, port)
            old_snapshot_connection.autocommit = False
            try:
                with old_snapshot_connection.cursor() as cursor:
                    cursor.execute(
                        'SET TRANSACTION ISOLATION LEVEL REPEATABLE READ'
                    )
                    cursor.execute('SELECT count(*) FROM parity.docs_v3')
                    cursor.fetchone()
                with observer_connection.cursor() as cursor:
                    cursor.execute(
                        'INSERT INTO parity.docs_v3 VALUES '
                        "(24, 'ii42oldsnapshotmarker')"
                    )
                old_snapshot_hits = fetch_search(
                    old_snapshot_connection,
                    'parity.docs_v3_idx',
                    'ii42oldsnapshotmarker',
                )
                observer_snapshot_hits = fetch_search(
                    observer_connection,
                    'parity.docs_v3_idx',
                    'ii42oldsnapshotmarker',
                )
                snapshot_rotation = maintenance_result_fields(
                    try_maintain(
                        observer_connection,
                        'parity.docs_v3_idx',
                    )
                )
                snapshot_deferred = maintenance_result_fields(
                    try_maintain(
                        observer_connection,
                        'parity.docs_v3_idx',
                    )
                )
                deferred_snapshot_status = fetch_status(
                    observer_connection,
                    'parity.docs_v3_idx',
                )
                old_snapshot_checks = {
                    'old_reader_hides_new_tid': (
                        len(positive_result_ids(old_snapshot_hits)) == 0
                    ),
                    'new_reader_sees_committed_tid': (
                        len(
                            positive_result_ids(observer_snapshot_hits)
                        )
                        == 1
                    ),
                    'worker_rotates_committed_frontier': (
                        snapshot_rotation.get('maintained') == 'true'
                        and snapshot_rotation.get('mode')
                        == 'segment_rotation'
                    ),
                    'seal_waits_for_safe_xid_horizon': (
                        snapshot_deferred.get('maintained') == 'false'
                        and snapshot_deferred.get('reason')
                        == 'xid_horizon'
                        and deferred_snapshot_status['generation']['delta'][
                            'pending'
                        ]['records'] > 0
                    ),
                }
                if not all(old_snapshot_checks.values()):
                    raise AssertionError(
                        'old-snapshot seal fence failed: '
                        f'{old_snapshot_checks}, '
                        f'rotation={snapshot_rotation}, '
                        f'deferred={snapshot_deferred}, '
                        f'status={deferred_snapshot_status}'
                    )
                old_snapshot_connection.commit()
                snapshot_seal = maintenance_result_fields(
                    try_maintain(
                        observer_connection,
                        'parity.docs_v3_idx',
                    )
                )
                converged_snapshot_status = fetch_status(
                    observer_connection,
                    'parity.docs_v3_idx',
                )
                old_snapshot_checks[
                    'seal_resumes_after_old_reader'
                ] = (
                    snapshot_seal.get('maintained') == 'true'
                    and snapshot_seal.get('mode') == 'segment_seal'
                    and converged_snapshot_status['generation']['delta'][
                        'pending'
                    ]['records'] == 0
                )
                if not old_snapshot_checks[
                    'seal_resumes_after_old_reader'
                ]:
                    raise AssertionError(
                        'safe-horizon seal did not resume: '
                        f'{snapshot_seal}, {converged_snapshot_status}'
                    )
                with observer_connection.cursor() as cursor:
                    cursor.execute(
                        'INSERT INTO parity.docs_v3 VALUES '
                        "(25, 'ii42rotationseed')"
                    )
            finally:
                old_snapshot_connection.close()
        finally:
            transaction_connection.close()
            observer_connection.close()

        pre_rotation_maintenance: list[dict[str, str]] = []
        for _ in range(8):
            transaction_status = fetch_status(
                connection,
                'parity.docs_v3_idx',
            )
            if (
                transaction_status['generation']['delta']['pending'][
                    'records'
                ]
                == 0
            ):
                break
            pre_rotation_maintenance.append(
                maintenance_result_fields(
                    try_maintain(connection, 'parity.docs_v3_idx')
                )
            )
        else:
            raise AssertionError(
                'pending L0 did not seal before rotation test: '
                f'{transaction_status}, '
                f'maintenance={pre_rotation_maintenance}'
            )
        pre_rotation_records = transaction_status['generation']['delta'][
            'active'
        ]['records']
        with connection.cursor() as cursor:
            cursor.execute(
                "SET ii42.test_convergent_l0_rotation_records = '1'"
            )
            cursor.execute(
                'INSERT INTO parity.docs_v3 VALUES '
                "(30, 'ii42rotationactiveone')"
            )
            cursor.execute(
                'RESET ii42.test_convergent_l0_rotation_records'
            )
            cursor.execute(
                'INSERT INTO parity.docs_v3 VALUES '
                "(31, 'ii42rotationactivetwo')"
            )
        rotation_status = fetch_status(
            connection,
            'parity.docs_v3_idx',
        )
        rotation_delta = rotation_status['generation']['delta']
        pending_preserves_old_active = (
            rotation_delta['pending']['records']
            == pre_rotation_records
            and rotation_delta['pending']['segment_id']
            == transaction_status['generation']['delta']['active'][
                'segment_id'
            ]
        )
        rotated_frontier_was_sealed = (
            rotation_delta['pending']['records'] == 0
            and rotation_delta['pending']['segment_id'] == 0
            and rotation_status['generation']['primary'][
                'published_block_high_watermark'
            ]
            > transaction_status['generation']['primary'][
                'published_block_high_watermark'
            ]
        )
        rotation_checks = {
            'pending_preserves_old_active': (
                pending_preserves_old_active
                or rotated_frontier_was_sealed
            ),
            'new_active_accepts_writes': (
                rotation_delta['active']['records'] == 2
            ),
            'segment_identity_advanced': (
                rotation_delta['active']['segment_id']
                != transaction_status['generation']['delta']['active'][
                    'segment_id'
                ]
                and (
                    rotated_frontier_was_sealed
                    or rotation_delta['pending']['segment_id']
                    != rotation_delta['active']['segment_id']
                )
            ),
            'pending_query_visible': (
                len(
                    positive_result_ids(
                        fetch_search(
                            connection,
                            'parity.docs_v3_idx',
                            'ii42txpreparedmarker',
                        )
                    )
                )
                == 1
            ),
            'new_active_queries_visible': (
                len(
                    positive_result_ids(
                        fetch_search(
                            connection,
                            'parity.docs_v3_idx',
                            'ii42rotationactiveone',
                        )
                    )
                )
                == 1
                and len(
                    positive_result_ids(
                        fetch_search(
                            connection,
                            'parity.docs_v3_idx',
                            'ii42rotationactivetwo',
                        )
                    )
                )
                == 1
            ),
        }
        if not all(rotation_checks.values()):
            raise AssertionError(
                'active-to-pending L0 rotation failed: '
                f'{rotation_checks}, status={rotation_status}, '
                f'pre_maintenance={pre_rotation_maintenance}'
            )

        connection.close()
        connection = None
        stop_cluster(pg_ctl, data_dir)
        started = False
        start_cluster(pg_ctl, data_dir, log_path)
        started = True
        connection = connect(socket_dir, port)
        restarted_rotation_status = fetch_status(
            connection,
            'parity.docs_v3_idx',
        )
        restarted_delta = restarted_rotation_status['generation']['delta']
        pending_remains = restarted_delta == rotation_delta
        active_rotated_on_restart = restart_preserves_l0_frontier(
            rotation_status,
            restarted_rotation_status,
        )
        pending_was_sealed = (
            restarted_delta['pending']['segment_id'] == 0
            and restarted_delta['pending']['records'] == 0
            and restarted_delta['pending']['bytes'] == 0
            and restarted_delta['pending']['pages'] == 0
            and restarted_delta['active'] == rotation_delta['active']
            and (
                restarted_rotation_status['generation']['primary'][
                    'segment_count'
                ]
                == rotation_status['generation']['primary']['segment_count']
                + 1
            )
            and (
                restarted_rotation_status['generation']['primary'][
                    'published_block_high_watermark'
                ]
                >= rotation_status['generation']['primary'][
                    'published_block_high_watermark'
                ]
            )
        )
        pending_sealed_and_active_rotated = (
            restarted_delta['pending'] == rotation_delta['active']
            and restarted_delta['active']['records'] == 0
            and restarted_delta['active']['bytes'] == 0
            and restarted_delta['active']['pages'] == 0
            and (
                restarted_rotation_status['generation']['primary'][
                    'segment_count'
                ]
                == rotation_status['generation']['primary']['segment_count']
                + 1
            )
            and (
                restarted_rotation_status['generation']['primary'][
                    'published_block_high_watermark'
                ]
                >= rotation_status['generation']['primary'][
                    'published_block_high_watermark'
                ]
            )
        )
        restarted_rotation_checks = {
            'frontiers_or_sealed_manifest': (
                pending_remains
                or active_rotated_on_restart
                or pending_was_sealed
                or pending_sealed_and_active_rotated
            ),
            'pending_query': (
                len(
                    positive_result_ids(
                        fetch_search(
                            connection,
                            'parity.docs_v3_idx',
                            'ii42txpreparedmarker',
                        )
                    )
                )
                == 1
            ),
            'active_query': (
                len(
                    positive_result_ids(
                        fetch_search(
                            connection,
                            'parity.docs_v3_idx',
                            'ii42rotationactivetwo',
                        )
                    )
                )
                == 1
            ),
        }
        if not all(restarted_rotation_checks.values()):
            raise AssertionError(
                'rotated L0 restart closure failed: '
                f'{restarted_rotation_checks}, '
                f'before={rotation_status}, '
                f'status={restarted_rotation_status}'
            )

        compaction_maintenance_results: list[str] = []
        compaction_status = restarted_rotation_status
        for _ in range(8):
            if (
                compaction_status['generation']['delta']['pending'][
                    'records'
                ]
                == 0
            ):
                break
            compaction_maintenance_results.append(
                try_maintain(connection, 'parity.docs_v3_idx')
            )
            compaction_status = fetch_status(
                connection,
                'parity.docs_v3_idx',
            )
        else:
            raise AssertionError(
                'pending L0 did not seal before compaction test: '
                f'{compaction_maintenance_results}'
            )
        post_seal_cow_probe = write_term_cow_probe(
            connection,
            'parity.docs_v3_idx',
        )
        gates['new_terms_append_catalog_without_contract_rewrite'] = (
            term_cow_query_contract_identity(post_seal_cow_probe)
            == term_cow_query_contract_identity(cow_probe)
            and post_seal_cow_probe['vocab_size']
            > cow_probe['vocab_size']
            and post_seal_cow_probe['lexical_catalog_count']
            > cow_probe['lexical_catalog_count']
            and post_seal_cow_probe[
                'latest_lexical_catalog_term_count'
            ]
            > 0
            and post_seal_cow_probe[
                'latest_lexical_catalog_term_count'
            ]
            <= (
                post_seal_cow_probe['vocab_size']
                - cow_probe['vocab_size']
            )
        )
        if not gates['new_terms_append_catalog_without_contract_rewrite']:
            raise AssertionError(
                'new-term seal rewrote stable metadata or catalog ranges: '
                f'before={cow_probe}, after={post_seal_cow_probe}'
            )
        evidence['post_seal_cow_probe'] = post_seal_cow_probe

        compact_marker = 0
        while compact_marker < 4:
            marker = f'ii42compactmarker{compact_marker}'
            previous_segment_count = compaction_status['generation'][
                'primary'
            ]['segment_count']
            previous_active_records = compaction_status['generation'][
                'delta'
            ]['active']['records']
            with connection.cursor() as cursor:
                cursor.execute(
                    "SET ii42.test_convergent_l0_rotation_records = '1'"
                )
                cursor.execute(
                    'INSERT INTO parity.docs_v3 VALUES (%s, %s)',
                    (40 + compact_marker, marker),
                )
                cursor.execute(
                    'RESET ii42.test_convergent_l0_rotation_records'
                )
            compaction_status = fetch_status(
                connection,
                'parity.docs_v3_idx',
            )
            pending_records = compaction_status['generation']['delta'][
                'pending'
            ]['records']
            current_segment_count = compaction_status['generation'][
                'primary'
            ]['segment_count']
            current_active_records = compaction_status['generation'][
                'delta'
            ]['active']['records']
            if (
                pending_records == 0
                and current_segment_count == previous_segment_count
                and current_active_records <= previous_active_records
            ):
                raise AssertionError(
                    'compaction setup made no observable progress: '
                    f'{compaction_status}'
                )
            if pending_records > 0:
                for _ in range(8):
                    compaction_maintenance_results.append(
                        try_maintain(connection, 'parity.docs_v3_idx')
                    )
                    compaction_status = fetch_status(
                        connection,
                        'parity.docs_v3_idx',
                    )
                    if (
                        compaction_status['generation']['delta']['pending'][
                            'records'
                        ]
                        == 0
                    ):
                        break
                else:
                    raise AssertionError(
                        'pending L0 did not seal during compaction setup: '
                        f'{compaction_maintenance_results}'
                    )
            compact_marker += 1

        if (
            compaction_status['generation']['primary']['segment_count']
            < 4
        ):
            raise AssertionError(
                'compaction setup did not reach four sealed segments: '
                f'{compaction_status}, '
                f'maintenance={compaction_maintenance_results}'
            )
        pre_compaction_segment_count = compaction_status['generation'][
            'primary'
        ]['segment_count']
        compaction_queries = (
            'blue bird river',
            'ii42rotationactiveone',
            'ii42compactmarker0',
            f'ii42compactmarker{compact_marker - 1}',
        )
        for _ in range(16):
            compaction_status = fetch_status(
                connection,
                'parity.docs_v3_idx',
            )
            pre_compaction_segment_count = compaction_status['generation'][
                'primary'
            ]['segment_count']
            pre_compaction_hits = {
                query: fetch_search(
                    connection,
                    'parity.docs_v3_idx',
                    query,
                )
                for query in compaction_queries
            }
            pre_compaction_delta = compaction_status['generation']['delta']
            pre_compaction_docs = compaction_status['generation']['docs']
            pre_compaction_cow_probe = write_term_cow_probe(
                connection,
                'parity.docs_v3_idx',
            )
            compaction_result = try_maintain(
                connection,
                'parity.docs_v3_idx',
            )
            compacted_status = fetch_status(
                connection,
                'parity.docs_v3_idx',
            )
            post_compaction_hits = {
                query: fetch_search(
                    connection,
                    'parity.docs_v3_idx',
                    query,
                )
                for query in compaction_queries
            }
            post_compaction_cow_probe = write_term_cow_probe(
                connection,
                'parity.docs_v3_idx',
            )
            compaction_fields = maintenance_result_fields(
                compaction_result
            )
            if (
                compaction_fields.get('mode') == 'segment_compaction'
                and compaction_fields.get('maintained') == 'true'
            ):
                break
            compaction_maintenance_results.append(compaction_result)
        else:
            raise AssertionError(
                'maintenance did not reach selective compaction: '
                f'{compaction_maintenance_results}, '
                f'status={compacted_status}'
            )
        compaction_checks = {
            'bounded_tier_selected': (
                'maintained=true' in compaction_result
                and 'mode=segment_compaction' in compaction_result
                and 'reason=tier_pressure' in compaction_result
                and 'segment_count=4' in compaction_result
            ),
            'four_segments_replaced_by_one': (
                compacted_status['generation']['primary'][
                    'segment_count'
                ]
                == pre_compaction_segment_count - 3
            ),
            'frontiers_preserved': (
                compacted_status['generation']['delta']
                == pre_compaction_delta
            ),
            'logical_statistics_preserved': (
                compacted_status['generation']['docs']
                == pre_compaction_docs
            ),
            'query_results_exact': (
                post_compaction_hits == pre_compaction_hits
            ),
            'publication_advanced': (
                compacted_status['generation']['generation']
                > compaction_status['generation']['generation']
                and compacted_status['generation']['primary'][
                    'manifest_start_block'
                ]
                != compaction_status['generation']['primary'][
                    'manifest_start_block'
                ]
            ),
            'stable_contract_and_catalogs_preserved': (
                term_cow_query_contract_identity(
                    post_compaction_cow_probe
                )
                == term_cow_query_contract_identity(
                    pre_compaction_cow_probe
                )
                and term_cow_catalog_summary(
                    post_compaction_cow_probe
                )
                == term_cow_catalog_summary(
                    pre_compaction_cow_probe
                )
            ),
        }
        if not all(compaction_checks.values()):
            raise AssertionError(
                'selective segment compaction failed: '
                f'{compaction_checks}, result={compaction_result}, '
                f'before={compaction_status}, after={compacted_status}'
            )
        gates['v3_compaction_preserves_lexical_catalogs'] = True
        evidence['pre_compaction_cow_probe'] = pre_compaction_cow_probe
        evidence['post_compaction_cow_probe'] = post_compaction_cow_probe

        connection.close()
        connection = None
        stop_cluster(pg_ctl, data_dir)
        started = False
        start_cluster(pg_ctl, data_dir, log_path)
        started = True
        connection = connect(socket_dir, port)
        restarted_compaction_status = fetch_status(
            connection,
            'parity.docs_v3_idx',
        )
        restarted_compaction_hits = {
            query: fetch_search(
                connection,
                'parity.docs_v3_idx',
                query,
            )
            for query in compaction_queries
        }
        if (
            restarted_compaction_status['generation']['primary'][
                'segment_count'
            ]
            != pre_compaction_segment_count - 3
            or restarted_compaction_status['generation']['delta']
            != pre_compaction_delta
            or restarted_compaction_hits != pre_compaction_hits
        ):
            raise AssertionError(
                'compacted generation changed after restart: '
                f'{restarted_compaction_status}'
            )

        with connection.cursor() as cursor:
            cursor.execute(
                'CREATE TABLE parity.sustained_docs ('
                'id int PRIMARY KEY, body text NOT NULL)'
            )
            cursor.execute(
                "INSERT INTO parity.sustained_docs VALUES "
                "(1, 'ii42sustainedcommon ii42sustainedbase')"
            )
            cursor.execute(
                'CREATE INDEX sustained_v2_idx '
                'ON parity.sustained_docs USING ii42 (body) '
                'WITH (sae=false, consistency=realtime)'
            )
            cursor.execute(
                'SET ii42.test_convergent_segment_build = true'
            )
            cursor.execute(
                'CREATE INDEX sustained_v3_idx '
                'ON parity.sustained_docs USING ii42 (body) '
                'WITH (sae=false, consistency=realtime)'
            )
            cursor.execute(
                'RESET ii42.test_convergent_segment_build'
            )

        sustained_maintenance: list[str] = []
        sustained_compactions: list[dict[str, str]] = []
        sustained_max_segments = 1
        for marker_index in range(32):
            with connection.cursor() as cursor:
                cursor.execute(
                    "SET ii42.test_convergent_l0_rotation_records = '1'"
                )
                cursor.execute(
                    'INSERT INTO parity.sustained_docs VALUES (%s, %s)',
                    (
                        100 + marker_index,
                        (
                            'ii42sustainedcommon '
                            f'ii42sustainedmarker{marker_index:02d}'
                        ),
                    ),
                )
                cursor.execute(
                    'RESET ii42.test_convergent_l0_rotation_records'
                )

            for maintenance_pass in range(12):
                maintenance_result = try_maintain(
                    connection,
                    'parity.sustained_v3_idx',
                )
                sustained_maintenance.append(maintenance_result)
                fields = maintenance_result_fields(maintenance_result)
                sustained_status = fetch_status(
                    connection,
                    'parity.sustained_v3_idx',
                )
                segment_count = sustained_status['generation']['primary'][
                    'segment_count'
                ]
                sustained_max_segments = max(
                    sustained_max_segments,
                    segment_count,
                )
                if fields.get('mode') == 'segment_compaction':
                    if fields.get('maintained') != 'true':
                        raise AssertionError(
                            'sustained compaction did not make progress: '
                            f'{maintenance_result}'
                        )
                    if (
                        int(fields['segment_count']) > 8
                        or int(fields['input_bytes']) > 64 * 1024 * 1024
                    ):
                        raise AssertionError(
                            'sustained compaction exceeded its budget: '
                            f'{maintenance_result}'
                        )
                    sustained_compactions.append(fields)
                    continue
                if (
                    sustained_status['generation']['delta']['pending'][
                        'records'
                    ]
                    > 0
                ):
                    continue
                if (
                    fields.get('mode') == 'segment_seal'
                    and fields.get('maintained') == 'true'
                ):
                    continue
                break
            else:
                raise AssertionError(
                    'sustained maintenance did not drain after marker '
                    f'{marker_index}: {sustained_maintenance[-12:]}'
                )

        sustained_status = fetch_status(
            connection,
            'parity.sustained_v3_idx',
        )
        sustained_v2_hits = fetch_search(
            connection,
            'parity.sustained_v2_idx',
            'ii42sustainedcommon',
        )
        sustained_v3_hits = fetch_search(
            connection,
            'parity.sustained_v3_idx',
            'ii42sustainedcommon',
        )
        assert_rows_close(
            sustained_v2_hits,
            sustained_v3_hits,
            label='sustained v2-v3 parity',
        )
        sustained_checks = {
            'all_rows_searchable': (
                len(positive_result_ids(sustained_v3_hits)) == 33
            ),
            'active_debt_bounded': (
                sustained_status['details']['pending_writes'] <= 1
                and sustained_status['details']['pending_deletes'] == 0
                and sustained_status['details']['delta_records']
                == sustained_status['details']['pending_writes']
                and sustained_status['details']['delta_bytes']
                == sustained_status['generation']['delta']['bytes']
                and sustained_status['generation']['delta']['upserts']
                == sustained_status['details']['pending_writes']
                and sustained_status['generation']['delta'][
                    'retirements'
                ]
                == 0
                and sustained_status['generation']['delta']['active'][
                    'records'
                ]
                <= 1
            ),
            'pending_drained': (
                sustained_status['generation']['delta']['pending'][
                    'records'
                ]
                == 0
            ),
            'geometric_segment_bound': (
                sustained_status['generation']['primary'][
                    'segment_count'
                ]
                <= 8
                and sustained_max_segments <= 8
            ),
            'compaction_exercised': len(sustained_compactions) >= 8,
        }
        if not all(sustained_checks.values()):
            raise AssertionError(
                'sustained segment convergence failed: '
                f'{sustained_checks}, status={sustained_status}, '
                f'compactions={sustained_compactions}'
            )

        extent_evidence = exercise_extent_pressure(connection)
        connection.close()
        connection = None
        stop_cluster(pg_ctl, data_dir)
        started = False
        start_cluster(pg_ctl, data_dir, log_path)
        started = True
        connection = connect(socket_dir, port)
        restarted_sustained_status = fetch_status(
            connection,
            'parity.sustained_v3_idx',
        )
        restarted_sustained_hits = fetch_search(
            connection,
            'parity.sustained_v3_idx',
            'ii42sustainedcommon',
        )
        assert_rows_close(
            sustained_v2_hits,
            restarted_sustained_hits,
            label='sustained v3 restart',
        )
        restarted_extent_status = fetch_status(
            connection,
            'parity.extent_v3_idx',
        )
        restarted_extent_hits = fetch_ids(
            connection,
            'parity.extent_v3_idx',
            [1],
        )
        assert_rows_close(
            extent_evidence['v2_hits'],
            restarted_extent_hits,
            label='extent-pressure v3 restart',
        )
        if (
            restarted_sustained_status['generation']['primary'][
                'segment_count'
            ]
            != sustained_status['generation']['primary']['segment_count']
            or restarted_sustained_status['generation']['delta']
            != sustained_status['generation']['delta']
        ):
            raise AssertionError(
                'sustained generation changed after restart: '
                f'{restarted_sustained_status}'
            )
        if (
            restarted_extent_status['generation']['primary'][
                'segment_count'
            ]
            != extent_evidence['status']['generation']['primary'][
                'segment_count'
            ]
            or restarted_extent_status['generation']['delta']
            != extent_evidence['status']['generation']['delta']
        ):
            raise AssertionError(
                'extent-pressure generation changed after restart: '
                f'{restarted_extent_status}'
            )
        fixed_churn = exercise_fixed_live_set_churn(connection)
        gates['fixed_live_set_churn_remains_query_exact'] = True
        evidence['fixed_live_set_churn'] = fixed_churn
        gates['v3_l0_transaction_boundaries_are_exact'] = True
        gates['v3_seal_respects_old_snapshot_horizon'] = all(
            old_snapshot_checks.values()
        )
        gates['v3_repeat_vacuum_is_idempotent'] = True
        gates['v3_l0_rotation_keeps_reads_and_writes_live'] = True
        gates['v3_selective_compaction_is_exact'] = True
        gates['v3_sustained_writes_converge_geometrically'] = True
        gates['v3_extent_pressure_converges_without_tier_match'] = True
        evidence['v3_incremental_hits'] = v3_incremental_hits
        evidence['v3_large_hits'] = v3_large_hits
        evidence['v3_inline_hits'] = v3_inline_hits
        evidence['v3_id_hits'] = v3_id_hits
        evidence['crud_text_hits'] = crud_text_hits
        evidence['crud_id_hits'] = crud_id_hits
        evidence['docs_crud_status'] = docs_crud_status
        evidence['ids_crud_status'] = ids_crud_status
        evidence['restarted_docs_crud_status'] = (
            restarted_docs_crud_status
        )
        evidence['second_vacuum_status'] = second_vacuum_status
        evidence['transaction_status'] = transaction_status
        evidence['old_snapshot_checks'] = old_snapshot_checks
        evidence['old_snapshot_deferred_status'] = (
            deferred_snapshot_status
        )
        evidence['old_snapshot_converged_status'] = (
            converged_snapshot_status
        )
        evidence['rotation_status'] = rotation_status
        evidence['restarted_rotation_status'] = (
            restarted_rotation_status
        )
        evidence['pending_was_sealed_after_restart'] = pending_was_sealed
        evidence['compaction_maintenance_results'] = (
            compaction_maintenance_results
        )
        evidence['compaction_result'] = compaction_result
        evidence['pre_compaction_status'] = compaction_status
        evidence['compacted_status'] = compacted_status
        evidence['restarted_compaction_status'] = (
            restarted_compaction_status
        )
        evidence['sustained_maintenance'] = sustained_maintenance
        evidence['sustained_compactions'] = sustained_compactions
        evidence['sustained_max_segments'] = sustained_max_segments
        evidence['sustained_status'] = sustained_status
        evidence['restarted_sustained_status'] = (
            restarted_sustained_status
        )
        evidence['extent_pressure'] = extent_evidence
        evidence['restarted_extent_status'] = restarted_extent_status
        evidence['docs_l0_status'] = docs_l0_status
        evidence['docs_l0_cache_state'] = docs_l0_cache_state
        evidence['docs_large_l0_status'] = docs_large_l0_status
        evidence['restarted_docs_l0_status'] = restarted_docs_l0_status
        evidence['ids_l0_status'] = ids_l0_status
        evidence['v3_status'] = status
    except Exception:
        if log_path.is_file():
            print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
        raise
    finally:
        if connection is not None:
            connection.close()
        if started:
            stop_cluster(pg_ctl, data_dir)
        shutil.rmtree(root, ignore_errors=True)

    return {
        'api_version': 'ii42_index_v1',
        'route': 'opt-in convergent segment v3 read parity',
        'gates': gates,
        'passed_gates': sum(gates.values()),
        'total_gates': len(gates),
        'all_gates_passed': all(gates.values()),
        'evidence': evidence,
    }


def main() -> None:
    args = parse_args()
    if args.output is not None:
        args.output.unlink(missing_ok=True)
    report = run_smoke(args)
    rendered = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
    if not report['all_gates_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
