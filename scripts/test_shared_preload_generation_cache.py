#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import selectors
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from ii42_test_support import extension_control_root


REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run shared-preload generation cache smoke checks.'
    )
    parser.add_argument(
        '--bindir',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='PostgreSQL bin directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--cache-mb',
        type=int,
        default=8,
        help='Main shared-memory generation cache size for the temp cluster.',
    )
    parser.add_argument(
        '--keep',
        action='store_true',
        help='Keep the temporary cluster for debugging.',
    )
    parser.add_argument(
        '--timeout',
        type=int,
        default=30,
        help='Seconds to wait for concurrent cache-state transitions.',
    )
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
    env: dict[str, str] | None = None,
    cwd: Path = REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_sql,
        text=True,
        cwd=cwd,
        env=env,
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


def psql(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    sql: str,
) -> str:
    result = run(psql_cmd(args, pgdata, port), input_sql=sql)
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
    bindir = Path(args.bindir)

    subprocess.run(
        [
            str(bindir / 'pg_ctl'),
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


def require_state_value(state: str, key: str, expected: str) -> None:
    marker = f'{key}={expected}'

    if marker not in state:
        raise AssertionError(f'missing {marker} in state: {state}')


def parse_size(state: str, key: str) -> int:
    match = re.search(rf'{re.escape(key)}=([0-9]+)', state)

    if match is None:
        raise AssertionError(f'missing {key} in state: {state}')
    return int(match.group(1))


def state_value(state: str, key: str) -> str:
    match = re.search(rf'{re.escape(key)}=([^,)]*)', state)

    if match is None:
        raise AssertionError(f'missing {key} in state: {state}')
    return match.group(1)


def json_state(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    index_name: str,
) -> dict[str, object]:
    payload = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_state_json("
        f"'{index_name}'::regclass);",
    )

    return json.loads(payload)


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


def start_pressure_hold_cursor(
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
        DECLARE pressure_hold NO SCROLL CURSOR FOR
            SELECT id
            FROM pressure_a
            WHERE tokens @@@ public.ii42_prepared_query(
                'pressure_a_bm25_idx'::regclass,
                'alpha'
            )
            ORDER BY tokens <=> public.ii42_order_tokens(
                'pressure_a_bm25_idx'::regclass,
                'alpha'
            ) ASC
            LIMIT 1000;
        FETCH 1 FROM pressure_hold;
        """
    )
    proc.stdin.flush()
    first_row = read_line_with_timeout(proc, args.timeout)
    if first_row == '':
        raise AssertionError('hold cursor did not return a first row')
    return proc


def close_pressure_hold_cursor(proc: subprocess.Popen[str]) -> None:
    assert proc.stdin is not None
    proc.stdin.write(
        """
        CLOSE pressure_hold;
        COMMIT;
        \\q
        """
    )
    proc.stdin.flush()
    proc.wait(timeout=10)
    if proc.returncode != 0:
        stderr = proc.stderr.read() if proc.stderr is not None else ''
        raise AssertionError(f'hold cursor failed on close: {stderr}')


def run_smoke(args: argparse.Namespace, pgdata: Path, port: int) -> None:
    psql(
        args,
        pgdata,
        port,
        '''
        CREATE EXTENSION ii42;
        CREATE TABLE docs (
            id int primary key,
            tokens text[] not null
        );
        INSERT INTO docs
        SELECT gs, ARRAY['shared', 'preload', 'generation', gs::text]
        FROM generate_series(1, 1000) gs;
        SET ii42.test_legacy_v2_build = true;
        CREATE INDEX docs_bm25_idx
            ON docs USING ii42 (tokens);
        RESET ii42.test_legacy_v2_build;
        ''',
    )

    configured = psql(
        args,
        pgdata,
        port,
        'SHOW ii42.shared_generation_cache_size;',
    )
    if configured != f'{args.cache_mb}MB':
        raise AssertionError(
            'shared preload GUC was not applied: '
            f'configured={configured!r}'
        )

    preload_state = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_preload('docs_bm25_idx');",
    )
    if 'tier=shared_preload' not in preload_state:
        raise AssertionError(
            'preload did not warm shared-preload tier: '
            f'{preload_state}'
        )

    first_hits = psql(
        args,
        pgdata,
        port,
        '''
        SELECT count(*)
        FROM public.ii42_query(
            'docs_bm25_idx'::regclass,
            'shared',
            10,
            NULL,
            true,
            NULL,
            false,
            false
        ) h
        WHERE h.score > 0;
        ''',
    )
    if first_hits != '10':
        raise AssertionError(f'unexpected first backend hits: {first_hits}')

    state = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_state('docs_bm25_idx');",
    )
    require_state_value(state, 'share_required', 'false')
    require_state_value(state, 'shared_preload_available', 'true')
    require_state_value(state, 'shared_preload_entries', '1')
    require_state_value(state, 'shared_preload_ready_entries', '1')
    require_state_value(state, 'shared_preload_refcounted_entries', '0')
    if parse_size(state, 'shared_preload_used') <= 0:
        raise AssertionError(f'shared preload arena was not used: {state}')

    state_json = json_state(args, pgdata, port, 'docs_bm25_idx')
    shared_preload = state_json['shared_preload']
    generation = state_json['generation']
    if shared_preload['admission_state'] != 'resident':
        raise AssertionError(
            'resident index did not report resident admission state: '
            f'{state_json}'
        )
    if shared_preload['candidate_bytes'] <= 0:
        raise AssertionError(f'missing candidate byte state: {state_json}')
    if shared_preload['free_bytes'] < 0:
        raise AssertionError(f'invalid free byte state: {state_json}')
    if shared_preload['access_clock'] <= 0:
        raise AssertionError(f'access clock did not advance: {state_json}')
    if generation['auto_preload_priority'] != 0:
        raise AssertionError(
            'default index unexpectedly reports auto_preload priority: '
            f'{state_json}'
        )

    cleared = psql(
        args,
        pgdata,
        port,
        'SELECT public.ii42_generation_cache_clear();',
    )
    if int(cleared) <= 0:
        raise AssertionError(f'cache clear did not clear anything: {cleared}')

    cleared_state = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_state('docs_bm25_idx');",
    )
    require_state_value(cleared_state, 'shared_preload_entries', '0')
    require_state_value(cleared_state, 'shared_preload_ready_entries', '0')
    require_state_value(cleared_state, 'shared_preload_used', '0')

    reloaded_state = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_preload('docs_bm25_idx');",
    )
    if 'tier=shared_preload' not in reloaded_state:
        raise AssertionError(
            'preload after clear did not reuse the shared-preload arena: '
            f'{reloaded_state}'
        )

    second_hits = psql(
        args,
        pgdata,
        port,
        '''
        SELECT count(*)
        FROM public.ii42_query(
            'docs_bm25_idx'::regclass,
            'preload',
            10,
            NULL,
            true,
            NULL,
            false,
            false
        ) h
        WHERE h.score > 0;
        ''',
    )
    if second_hits != '10':
        raise AssertionError(f'unexpected second backend hits: {second_hits}')

    final_state = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_state('docs_bm25_idx');",
    )
    require_state_value(final_state, 'shared_preload_refcounted_entries', '0')


def run_pressure_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> None:
    psql(
        args,
        pgdata,
        port,
        'SELECT public.ii42_generation_cache_clear();',
    )
    psql(
        args,
        pgdata,
        port,
        '''
        CREATE TABLE pressure_a (
            id int primary key,
            tokens text[] not null
        );
        CREATE TABLE pressure_b (LIKE pressure_a INCLUDING ALL);
        CREATE TABLE pressure_c (LIKE pressure_a INCLUDING ALL);
        CREATE TABLE pressure_small (LIKE pressure_a INCLUDING ALL);

        INSERT INTO pressure_a
        SELECT gs, ARRAY[
            'pressure', 'arena', 'alpha', 'token_' || gs::text,
            'x_' || (gs % 1000)::text,
            'y_' || (gs % 2000)::text,
            'z_' || (gs % 3000)::text,
            'w_' || (gs % 4000)::text
        ]
        FROM generate_series(1, 30000) gs;
        INSERT INTO pressure_b
        SELECT gs, ARRAY[
            'pressure', 'arena', 'beta', 'token_' || gs::text,
            'x_' || (gs % 1000)::text,
            'y_' || (gs % 2000)::text,
            'z_' || (gs % 3000)::text,
            'w_' || (gs % 4000)::text
        ]
        FROM generate_series(1, 30000) gs;
        INSERT INTO pressure_c
        SELECT gs, ARRAY[
            'pressure', 'arena', 'gamma', 'token_' || gs::text,
            'x_' || (gs % 1000)::text,
            'y_' || (gs % 2000)::text,
            'z_' || (gs % 3000)::text,
            'w_' || (gs % 4000)::text
        ]
        FROM generate_series(1, 30000) gs;
        INSERT INTO pressure_small
        SELECT gs, ARRAY['pressure', 'arena', 'small', gs::text]
        FROM generate_series(1, 1000) gs;

        SET ii42.test_legacy_v2_build = true;
        CREATE INDEX pressure_a_bm25_idx
            ON pressure_a USING ii42 (tokens);
        CREATE INDEX pressure_b_bm25_idx
            ON pressure_b USING ii42 (tokens);
        CREATE INDEX pressure_c_bm25_idx
            ON pressure_c USING ii42 (tokens);
        CREATE INDEX pressure_small_bm25_idx
            ON pressure_small USING ii42 (tokens);
        RESET ii42.test_legacy_v2_build;
        ''',
    )

    for index_name, table_name, term in (
        ('pressure_a_bm25_idx', 'pressure_a', 'alpha'),
        ('pressure_b_bm25_idx', 'pressure_b', 'beta'),
        ('pressure_c_bm25_idx', 'pressure_c', 'gamma'),
        ('pressure_small_bm25_idx', 'pressure_small', 'small'),
    ):
        hits = psql(
            args,
            pgdata,
            port,
            f'''
            SELECT count(*)
            FROM public.ii42_query(
                '{index_name}'::regclass,
                '{term}',
                5,
                NULL,
                true,
                NULL,
                false,
                false
            ) h
            JOIN {table_name} d ON d.ctid = h.ctid
            WHERE h.score > 0;
            ''',
        )
        if hits != '5':
            raise AssertionError(
                f'unexpected pressure hits for {index_name}: {hits}'
            )

    pressure_state = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_state('pressure_small_bm25_idx');",
    )
    require_state_value(pressure_state, 'share_eligible', 'false')
    require_state_value(pressure_state, 'share_required', 'false')
    require_state_value(pressure_state, 'shared_preload_available', 'true')
    if parse_size(pressure_state, 'shared_preload_used') <= 0:
        raise AssertionError(
            'pressure run did not exercise shared-preload arena: '
            f'{pressure_state}'
        )
    if parse_size(pressure_state, 'shared_preload_access_clock') <= 0:
        raise AssertionError(
            'pressure run did not advance shared-preload access clock: '
            f'{pressure_state}'
        )

    pressure_json = json_state(args, pgdata, port, 'pressure_small_bm25_idx')
    pressure_shared = pressure_json['shared_preload']
    if pressure_shared['admission_state'] not in (
        'admissible',
        'resident',
        'blocked_no_space',
        'blocked_no_slot',
    ):
        raise AssertionError(
            'unexpected pressure admission state: '
            f'{pressure_json}'
        )
    if pressure_shared['relation_entry_evictions'] <= 0:
        raise AssertionError(
            'pressure run did not record relation-entry evictions: '
            f'{pressure_json}'
        )


def run_refcount_pressure_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> None:
    psql(
        args,
        pgdata,
        port,
        'SELECT public.ii42_generation_cache_clear();',
    )
    holder = start_pressure_hold_cursor(args, pgdata, port)

    try:
        deadline = time.monotonic() + args.timeout
        held_state = ''
        while time.monotonic() < deadline:
            held_state = psql(
                args,
                pgdata,
                port,
                "SELECT public.ii42_generation_cache_state("
                "'pressure_a_bm25_idx');",
            )
            if state_value(
                held_state,
                'shared_preload_refcounted_entries',
            ) == '1':
                break
            time.sleep(0.25)
        else:
            raise AssertionError(
                'pressure hold did not pin shared-preload resident: '
                f'{held_state}'
            )

        for index_name, table_name, term in (
            ('pressure_b_bm25_idx', 'pressure_b', 'beta'),
            ('pressure_c_bm25_idx', 'pressure_c', 'gamma'),
            ('pressure_small_bm25_idx', 'pressure_small', 'small'),
        ):
            hits = psql(
                args,
                pgdata,
                port,
                f'''
                SELECT count(*)
                FROM public.ii42_query(
                    '{index_name}'::regclass,
                    '{term}',
                    5,
                    NULL,
                    true,
                    NULL,
                    false,
                    false
                ) h
                JOIN {table_name} d ON d.ctid = h.ctid
                WHERE h.score > 0;
                ''',
            )
            if hits != '5':
                raise AssertionError(
                    f'unexpected concurrent pressure hits for '
                    f'{index_name}: {hits}'
                )

        held_after_pressure = psql(
            args,
            pgdata,
            port,
            "SELECT public.ii42_generation_cache_state("
            "'pressure_a_bm25_idx');",
        )
        require_state_value(
            held_after_pressure,
            'shared_preload_resident',
            'true',
        )
        require_state_value(
            held_after_pressure,
            'shared_preload_refcounted_entries',
            '1',
        )
        if parse_size(held_after_pressure, 'shared_preload_access_clock') <= 0:
            raise AssertionError(
                'refcount pressure did not update access clock: '
                f'{held_after_pressure}'
            )
    finally:
        close_pressure_hold_cursor(holder)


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

    workdir = Path(tempfile.mkdtemp(
        prefix='ii42_shared_preload_',
        dir='/tmp',
    ))
    pgdata = workdir / 'pgdata'
    port = free_port()

    try:
        init_cluster(args, pgdata, port)
        run_smoke(args, pgdata, port)
        run_pressure_smoke(args, pgdata, port)
        run_refcount_pressure_smoke(args, pgdata, port)
        print('shared preload generation cache smoke passed')
    finally:
        stop_cluster(args, pgdata)
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            print(f'kept temporary cluster at {workdir}')


if __name__ == '__main__':
    main()
