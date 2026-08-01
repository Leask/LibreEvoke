#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import selectors
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import psycopg

from ii42_test_support import extension_control_root


REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Exercise shared-preload generation rollout with a live scan.'
    )
    parser.add_argument(
        '--bindir',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='PostgreSQL bin directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument('--row-count', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=500)
    parser.add_argument('--cache-mb', type=int, default=64)
    parser.add_argument('--timeout', type=int, default=30)
    parser.add_argument('--idle-connections', type=int, default=3)
    parser.add_argument('--holder-connections', type=int, default=2)
    parser.add_argument('--keep', action='store_true')
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument(
        '--extension-control-dir',
        type=Path,
        help=(
            'PostgreSQL share directory containing extension/ii42.control, '
            'or the extension directory itself.'
        ),
    )
    return parser.parse_args()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def run(
    cmd: list[str],
    *,
    input_sql: str | None = None,
    cwd: Path = REPO_ROOT,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_sql,
        text=True,
        cwd=cwd,
        timeout=timeout,
        check=True,
        capture_output=True,
    )


def psql_cmd(args: argparse.Namespace, pgdata: Path, port: int) -> list[str]:
    return [
        str(Path(args.bindir) / 'psql'),
        '-X',
        '-Atq',
        '-h',
        str(pgdata),
        '-p',
        str(port),
        '-d',
        'postgres',
        '-v',
        'ON_ERROR_STOP=1',
    ]


def conninfo(pgdata: Path, port: int) -> str:
    return f'host={pgdata} port={port} dbname=postgres'


def psql(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    sql: str,
    *,
    timeout: int | None = None,
) -> str:
    result = run(
        psql_cmd(args, pgdata, port),
        input_sql=sql,
        timeout=timeout,
    )
    return result.stdout.strip()


def init_cluster(args: argparse.Namespace, pgdata: Path, port: int) -> None:
    bindir = Path(args.bindir)

    run([
        str(bindir / 'initdb'),
        '-D',
        str(pgdata),
        '-A',
        'trust',
        '-U',
        os.environ.get('USER', 'postgres'),
    ])
    with (pgdata / 'postgresql.conf').open('a', encoding='utf-8') as conf:
        conf.write("\nlisten_addresses = ''\n")
        if args.extension_libdir is not None:
            libdir = str(args.extension_libdir).replace("'", "''")
            conf.write(
                "dynamic_library_path = '"
                f'{libdir}:$libdir'
                "'\n"
            )
        if args.extension_control_dir is not None:
            control_dir = str(
                args.extension_control_dir
            ).replace("'", "''")
            conf.write(
                "extension_control_path = '"
                f'{control_dir}:$system'
                "'\n"
            )
        conf.write(f"unix_socket_directories = '{pgdata}'\n")
        conf.write(f'port = {port}\n')
        conf.write("shared_preload_libraries = 'ii42'\n")
        conf.write(
            f"ii42.shared_generation_cache_size = '{args.cache_mb}MB'\n"
        )
        conf.write('ii42.maintenance_worker_limit = 1\n')
        conf.write("ii42.preload_timer_interval_ms = '1h'\n")
        conf.write("ii42.maintenance_timer_interval_ms = '1h'\n")

    run([
        str(bindir / 'pg_ctl'),
        '-D',
        str(pgdata),
        '-l',
        str(pgdata / 'postgres.log'),
        '-w',
        'start',
    ])


def stop_cluster(args: argparse.Namespace, pgdata: Path) -> None:
    subprocess.run(
        [
            str(Path(args.bindir) / 'pg_ctl'),
            '-D',
            str(pgdata),
            '-m',
            'fast',
            '-w',
            'stop',
        ],
        text=True,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
    )


def parse_state(raw: str) -> dict[str, str]:
    return {
        match.group(1): match.group(2)
        for match in re.finditer(r'([a-z_]+)=([^,)]*)', raw)
    }


def state(args: argparse.Namespace, pgdata: Path, port: int) -> dict[str, str]:
    raw = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_state('docs_bm25_idx');",
    )
    return parse_state(raw)


def setup(args: argparse.Namespace, pgdata: Path, port: int) -> None:
    psql(
        args,
        pgdata,
        port,
        f"""
        CREATE EXTENSION ii42;
        CREATE TABLE docs (
            id int primary key,
            tokens text[] not null
        );

        INSERT INTO docs
        SELECT
            g,
            ARRAY[
                'rollout',
                'base',
                'term' || (g % 101)::text,
                'topic' || (g % 997)::text
            ]
        FROM generate_series(1, {args.row_count}) g;

        SET ii42.test_legacy_v2_build = true;
        CREATE INDEX docs_bm25_idx
            ON docs USING ii42 (tokens)
            WITH (
                consistency = 'eventual',
                auto_rebuild_threshold = 1,
                auto_preload = 1
            );
        RESET ii42.test_legacy_v2_build;

        SELECT public.ii42_generation_cache_preload('docs_bm25_idx');
        """,
    )


def require_value(
    parsed: dict[str, str],
    key: str,
    expected: str,
    label: str,
) -> None:
    actual = parsed.get(key)
    if actual != expected:
        raise AssertionError(
            f'{label}: expected {key}={expected}, got {actual}; state={parsed}'
        )


def read_line_with_timeout(
    proc: subprocess.Popen[str],
    timeout: int,
) -> str:
    selector = selectors.DefaultSelector()
    assert proc.stdout is not None
    selector.register(proc.stdout, selectors.EVENT_READ)
    events = selector.select(timeout)
    selector.close()
    if not events:
        raise AssertionError('timed out waiting for hold cursor output')
    line = proc.stdout.readline()
    if line == '':
        stderr = proc.stderr.read() if proc.stderr is not None else ''
        raise AssertionError(f'hold cursor exited early: {stderr}')
    return line.strip()


def start_holding_cursor(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        psql_cmd(args, pgdata, port),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.stdin is not None
    proc.stdin.write(
        """
        BEGIN;
        SET enable_seqscan = off;
        DECLARE rollout_hold NO SCROLL CURSOR FOR
            SELECT id
            FROM docs
            WHERE tokens @@@ public.ii42_prepared_query(
                'docs_bm25_idx'::regclass,
                'rollout'
            )
            ORDER BY tokens <=> public.ii42_order_tokens(
                'docs_bm25_idx'::regclass,
                'rollout'
            ) ASC
            LIMIT 1000;
        FETCH 1 FROM rollout_hold;
        """
    )
    proc.stdin.flush()
    first_row = read_line_with_timeout(proc, args.timeout)
    if first_row == '':
        raise AssertionError('hold cursor did not return a first row')
    return proc


def fetch_more_and_close(
    proc: subprocess.Popen[str],
    args: argparse.Namespace,
) -> tuple[list[str], int]:
    assert proc.stdin is not None
    proc.stdin.write(
        f"""
        FETCH 5 FROM rollout_hold;
        CLOSE rollout_hold;
        COMMIT;
        SELECT count(*)
        FROM public.ii42_query_tokens(
            'docs_bm25_idx'::regclass,
            ARRAY['newgen'],
            20,
            NULL
        ) h
        JOIN docs d ON d.ctid = h.ctid
        WHERE d.id > {args.row_count};
        \\q
        """
    )
    proc.stdin.flush()
    rows: list[str] = []
    for _ in range(5):
        rows.append(read_line_with_timeout(proc, args.timeout))
    newgen_hits = int(read_line_with_timeout(proc, args.timeout))
    proc.wait(timeout=args.timeout)
    if proc.returncode != 0:
        stderr = proc.stderr.read() if proc.stderr is not None else ''
        raise AssertionError(f'hold cursor close failed: {stderr}')
    return rows, newgen_hits


def warm_idle_connection(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*)
            FROM public.ii42_query_tokens(
                'docs_bm25_idx'::regclass,
                ARRAY['rollout'],
                20,
                NULL
            ) h
            WHERE h.score > 0;
            """
        )
        hits = int(cur.fetchone()[0])
    if hits <= 0:
        raise AssertionError('idle connection failed to query old generation')


def assert_connection_tracks_new_generation(
    conn: psycopg.Connection,
    row_count: int,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*)
            FROM public.ii42_query_tokens(
                'docs_bm25_idx'::regclass,
                ARRAY['newgen'],
                20,
                NULL
            ) h
            JOIN docs d ON d.ctid = h.ctid
            WHERE d.id > {row_count};
            """
        )
        hits = int(cur.fetchone()[0])
    if hits <= 0:
        raise AssertionError('existing connection did not track new generation')


def wait_state(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    predicate,
    label: str,
) -> dict[str, str]:
    deadline = time.monotonic() + args.timeout
    last: dict[str, str] = {}

    while time.monotonic() < deadline:
        last = state(args, pgdata, port)
        if predicate(last):
            return last
        time.sleep(0.2)
    raise AssertionError(f'timed out waiting for {label}: {last}')


def insert_and_rollout(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        f"""
        INSERT INTO docs
        SELECT
            {args.row_count} + g,
            ARRAY['rollout', 'newgen', 'fresh', g::text]
        FROM generate_series(1, {args.batch_size}) g;

        SELECT public.ii42_index_try_maintain(
            'docs_bm25_idx'::regclass
        );
        """,
        timeout=args.timeout,
    )


def assert_new_generation_searchable(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> None:
    hits = int(psql(
        args,
        pgdata,
        port,
        f"""
        SELECT count(*)
        FROM public.ii42_query_tokens(
            'docs_bm25_idx'::regclass,
            ARRAY['newgen'],
            20,
            NULL
        ) h
        JOIN docs d ON d.ctid = h.ctid
        WHERE d.id > {args.row_count};
        """,
    ))
    if hits <= 0:
        raise AssertionError('new generation rows are not searchable')


def run_smoke(args: argparse.Namespace, pgdata: Path, port: int) -> None:
    setup(args, pgdata, port)
    idle_conns: list[psycopg.Connection] = []
    hold_procs: list[subprocess.Popen[str]] = []
    initial = state(args, pgdata, port)
    require_value(initial, 'cache_epoch', '1', 'initial preload')
    require_value(initial, 'shared_preload_resident', 'true', 'initial preload')
    require_value(initial, 'shared_preload_obsolete_entries', '0', 'initial preload')
    require_value(initial, 'shared_preload_refcounted_entries', '0', 'initial preload')

    try:
        idle_conns = [
            psycopg.connect(conninfo(pgdata, port))
            for _ in range(args.idle_connections)
        ]
        for conn in idle_conns:
            warm_idle_connection(conn)
        warmed_idle = state(args, pgdata, port)
        require_value(
            warmed_idle,
            'shared_preload_refcounted_entries',
            '0',
            'idle connection warmup',
        )

        hold_procs = [
            start_holding_cursor(args, pgdata, port)
            for _ in range(args.holder_connections)
        ]
        pinned = wait_state(
            args,
            pgdata,
            port,
            lambda parsed: parsed.get('shared_preload_refcounted_entries') == '1',
            'old generation refcount',
        )
        require_value(pinned, 'cache_epoch', '1', 'pinned old generation')

        result = insert_and_rollout(args, pgdata, port)
        if 'maintained=true' not in result:
            raise AssertionError(f'generation rollout did not maintain: {result}')
        if 'shared_preload_published=true' not in result:
            raise AssertionError(f'generation rollout did not publish shared: {result}')

        rolled = wait_state(
            args,
            pgdata,
            port,
            lambda parsed: (
                parsed.get('cache_epoch') == '2' and
                parsed.get('shared_preload_resident') == 'true' and
                parsed.get('shared_preload_obsolete_entries') == '1' and
                parsed.get('shared_preload_refcounted_entries') == '1' and
                parsed.get('payload_health') == 'ok'
            ),
            'new resident generation with old obsolete ref',
        )
        assert_new_generation_searchable(args, pgdata, port)
        for conn in idle_conns:
            assert_connection_tracks_new_generation(conn, args.row_count)

        holder_rows: list[list[str]] = []
        for proc in hold_procs:
            rows, newgen_hits = fetch_more_and_close(proc, args)
            holder_rows.append(rows)
            if len([row for row in rows if row]) != 5:
                raise AssertionError(
                    f'old cursor did not remain readable: {rows}'
                )
            if newgen_hits <= 0:
                raise AssertionError(
                    'holder connection did not track new generation after '
                    'closing its old cursor'
                )

        released = wait_state(
            args,
            pgdata,
            port,
            lambda parsed: (
                parsed.get('cache_epoch') == '2' and
                parsed.get('shared_preload_resident') == 'true' and
                parsed.get('shared_preload_obsolete_entries') == '0' and
                parsed.get('shared_preload_refcounted_entries') == '0' and
                parsed.get('payload_health') == 'ok'
            ),
            'obsolete generation release',
        )
    finally:
        for proc in hold_procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        for conn in idle_conns:
            conn.close()

    print('initial_state=' + str(initial))
    print('warmed_idle_state=' + str(warmed_idle))
    print('pinned_state=' + str(pinned))
    print('rollout_result=' + result)
    print('rolled_state=' + str(rolled))
    print('holder_rows=' + str(holder_rows))
    print('released_state=' + str(released))
    print('shared preload generation rollout smoke passed')


def main() -> None:
    args = parse_args()
    if (args.extension_libdir is None) != (
        args.extension_control_dir is None
    ):
        raise ValueError(
            '--extension-libdir and --extension-control-dir must be '
            'provided together'
        )
    if args.extension_libdir is not None:
        args.extension_libdir = args.extension_libdir.resolve()
    if args.extension_control_dir is not None:
        args.extension_control_dir = extension_control_root(
            args.extension_control_dir
        )

    tmpdir = tempfile.mkdtemp(
        prefix='ii42_generation_rollout_',
        dir='/tmp',
    )
    pgdata = Path(tmpdir) / 'pgdata'
    port = free_port()

    try:
        init_cluster(args, pgdata, port)
        run_smoke(args, pgdata, port)
    finally:
        stop_cluster(args, pgdata)
        if args.keep:
            print(f'kept cluster at {pgdata}')
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == '__main__':
    main()
