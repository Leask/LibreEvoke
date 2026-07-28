#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg

from test_onnxruntime_smoke import REPO_ROOT
from test_runtime_service_temp_pg import runtime_service_sql, run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the II-42 shared runtime-service restart smoke.',
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=55435,
        help='Temporary PostgreSQL port.',
    )
    parser.add_argument(
        '--model-path',
        type=Path,
        required=True,
        help='Production model checkout using the current runtime contract.',
    )
    parser.add_argument(
        '--restart-wait-seconds',
        type=float,
        default=15.0,
        help=(
            'Maximum time to wait for PostgreSQL to restart the worker '
            'after its five-second restart interval.'
        ),
    )
    return parser.parse_args()


def fetch_status(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute('SELECT ii42_runtime_service_status()')
        row = cur.fetchone()
    if row is None:
        raise AssertionError('runtime status returned no row')
    return dict(row[0])


def setup_runtime_cluster(
    pg_bin: Path,
    data_dir: Path,
    socket_dir: Path,
    port: int,
    log_path: Path,
    model_path: Path,
) -> None:
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'

    run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
    escaped_model_path = str(model_path).replace("'", "''")
    with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as handle:
        handle.write("\nshared_preload_libraries = 'ii42'\n")
        handle.write("ii42.shared_generation_cache_size = '64MB'\n")
        handle.write(f"ii42.sae_model_path = '{escaped_model_path}'\n")
        handle.write("listen_addresses = ''\n")
        handle.write('max_worker_processes = 16\n')
        handle.write("ii42.maintenance_timer_interval_ms = '1000ms'\n")

    run([
        str(pg_ctl),
        '-D',
        str(data_dir),
        '-l',
        str(log_path),
        '-o',
        f'-k {socket_dir} -p {port}',
        'start',
        '-w',
    ])


def terminate_worker(conn: psycopg.Connection[Any], worker_pid: int) -> bool:
    with conn.cursor() as cur:
        cur.execute('SELECT pg_terminate_backend(%s)', (worker_pid,))
        row = cur.fetchone()
    if row is None:
        raise AssertionError('pg_terminate_backend returned no row')
    return bool(row[0])


def wait_for_restarted_worker(
    conn: psycopg.Connection[Any],
    old_pid: int,
    wait_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + wait_seconds
    last_status: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        time.sleep(1.0)
        last_status = fetch_status(conn)
        new_pid = int(last_status.get('worker_pid', 0))
        if (
            new_pid > 0
            and new_pid != old_pid
            and last_status.get('worker_ready') is True
            and last_status.get('ready_for_text_encoding') is True
        ):
            return last_status
    raise AssertionError(
        'runtime worker did not restart before timeout: '
        f'old_pid={old_pid}, last_status={last_status}',
    )


def wait_for_unavailable_worker(
    conn: psycopg.Connection[Any],
    old_pid: int,
) -> dict[str, Any]:
    deadline = time.monotonic() + 4.0
    last_status: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        time.sleep(0.1)
        last_status = fetch_status(conn)
        if (
            int(last_status.get('worker_pid', 0)) == 0
            and last_status.get('worker_ready') is False
        ):
            return last_status
    raise AssertionError(
        'terminated runtime worker remained ready: '
        f'old_pid={old_pid}, last_status={last_status}',
    )


def product_query_rows(
    conn: psycopg.Connection[Any],
) -> list[int]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_id
            FROM ii42_search(
                'docs_body_idx'::regclass,
                'alpha semantic optimization runtime restart',
                3
            ) WITH ORDINALITY AS hit(ctid, doc_id, score, ordinality)
            ORDER BY ordinality
            """,
        )
        rows = cur.fetchall()
    actual = [int(row[0]) for row in rows]
    return actual


def main() -> None:
    args = parse_args()
    pg_bin = Path(args.pg_bin)
    pg_ctl = pg_bin / 'pg_ctl'

    with tempfile.TemporaryDirectory(prefix='ii42_runtime_restart_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        model_path = args.model_path.expanduser().resolve()
        if not (model_path / 'manifest.json').is_file():
            raise FileNotFoundError(
                f'model manifest was not found: {model_path}'
            )
        manifest = json.loads(
            (model_path / 'manifest.json').read_text(encoding='utf-8')
        )
        if (
            manifest.get('schema_version') != 1
            or manifest.get('api_version') != 'ii42_model_v1'
            or manifest.get('runtime_abi')
            != 'ii42_p2_unified_text_atoms_v2'
        ):
            raise ValueError(
                '--model-path must use the current II-42 model contract'
            )

        started = False
        try:
            setup_runtime_cluster(
                pg_bin,
                data_dir,
                socket_dir,
                args.port,
                log_path,
                model_path,
            )
            started = True
            dsn = (
                f'host={socket_dir} port={args.port} dbname=postgres'
            )
            with psycopg.connect(dsn, autocommit=True) as conn:
                with conn.cursor() as cur:
                    cur.execute(runtime_service_sql(model_path))

                before = fetch_status(conn)
                old_pid = int(before.get('worker_pid', 0))
                if old_pid <= 0:
                    raise AssertionError(
                        f'runtime worker pid missing before restart: {before}',
                    )
                query_rows_before = product_query_rows(conn)
                if len(query_rows_before) != 3:
                    raise AssertionError(
                        'product query returned an incomplete baseline: '
                        f'{query_rows_before}'
                    )
                if not terminate_worker(conn, old_pid):
                    raise AssertionError(
                        f'pg_terminate_backend({old_pid}) returned false',
                    )
                unavailable = wait_for_unavailable_worker(conn, old_pid)
                try:
                    product_query_rows(conn)
                except psycopg.Error as exc:
                    if 'runtime worker is not ready' not in str(exc):
                        raise AssertionError(
                            'unavailable worker returned an unexpected '
                            f'query error: {exc}'
                        ) from exc
                else:
                    raise AssertionError(
                        'query succeeded while runtime worker was unavailable: '
                        f'{unavailable}'
                    )

                after_restart = wait_for_restarted_worker(
                    conn,
                    old_pid,
                    args.restart_wait_seconds,
                )
                if int(after_restart.get('worker_recoveries', 0)) <= int(
                    before.get('worker_recoveries', 0)
                ):
                    raise AssertionError(
                        'runtime worker restart did not increment recovery '
                        f'count: before={before}, after={after_restart}'
                    )
                query_rows = product_query_rows(conn)
                if query_rows != query_rows_before:
                    raise AssertionError(
                        'product query changed across runtime restart: '
                        f'before={query_rows_before}, after={query_rows}'
                    )
                after_query = fetch_status(conn)
                if after_query.get('backend_model_loading_allowed') is not False:
                    raise AssertionError(
                        'caller backend model loading became allowed after '
                        f'restart: {after_query}',
                    )
                if int(after_query.get('successes', 0)) <= int(
                    before.get('successes', 0)
                ):
                    raise AssertionError(
                        'post-restart product query did not reach runtime '
                        f'service: before={before}, after={after_query}',
                    )
        except Exception:
            if log_path.exists():
                print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
            raise
        finally:
            if started:
                subprocess.run(
                    [str(pg_ctl), '-D', str(data_dir), 'stop', '-m', 'fast'],
                    text=True,
                    cwd=REPO_ROOT,
                    check=False,
                    capture_output=True,
                )

    print(json.dumps({
        'old_worker_pid': old_pid,
        'new_worker_pid': int(after_restart['worker_pid']),
        'query_rows': query_rows,
        'result': 'runtime service restart smoke passed',
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
