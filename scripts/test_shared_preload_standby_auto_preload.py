#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run shared-preload standby auto-preload smoke checks.'
    )
    parser.add_argument(
        '--bindir',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='PostgreSQL bin directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--timeout',
        type=int,
        default=45,
        help='Seconds to wait for standby replay and auto preload.',
    )
    parser.add_argument(
        '--keep',
        action='store_true',
        help='Keep the temporary clusters for debugging.',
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
    check: bool = True,
    cwd: Path = REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_sql,
        text=True,
        cwd=cwd,
        check=check,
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


def psql(args: argparse.Namespace, pgdata: Path, port: int, sql: str) -> str:
    result = run(psql_cmd(args, pgdata, port), input_sql=sql)
    return result.stdout.strip()


def init_primary(args: argparse.Namespace, pgdata: Path, port: int) -> None:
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
        conf.write(f"unix_socket_directories = '{pgdata}'\n")
        conf.write(f'port = {port}\n')
        conf.write('wal_level = replica\n')
        conf.write('max_wal_senders = 5\n')
        conf.write('max_replication_slots = 5\n')
        conf.write('hot_standby = on\n')
        conf.write("shared_preload_libraries = 'ii42'\n")
        conf.write("ii42.shared_generation_cache_size = '64MB'\n")
        conf.write('ii42.maintenance_worker_limit = 1\n')
        conf.write("ii42.maintenance_timer_interval_ms = '1000ms'\n")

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


def setup_primary(args: argparse.Namespace, pgdata: Path, port: int) -> None:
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
        SELECT gs, ARRAY['standby', 'preload', gs::text]
        FROM generate_series(1, 2000) gs;
        CREATE INDEX docs_bm25_idx
            ON docs USING ii42 (tokens)
            WITH (
                consistency = 'eventual',
                auto_rebuild_threshold = 1000000,
                auto_preload = 1
            );
        INSERT INTO docs
        VALUES
            (2001, ARRAY['standby', 'freshdelta', 'replay']),
            (2002, ARRAY['standby', 'doomeddelta', 'replay']);
        DELETE FROM docs WHERE id = 2002;
        VACUUM docs;
        CHECKPOINT;
        ''',
    )


def start_standby(
    args: argparse.Namespace,
    primary_pgdata: Path,
    primary_port: int,
    standby_pgdata: Path,
    standby_port: int,
) -> None:
    bindir = Path(args.bindir)

    run([
        str(bindir / 'pg_basebackup'),
        '-D',
        str(standby_pgdata),
        '-h',
        str(primary_pgdata),
        '-p',
        str(primary_port),
        '-U',
        os.environ.get('USER', 'postgres'),
        '-X',
        'stream',
        '-R',
    ])
    with (standby_pgdata / 'postgresql.conf').open('a', encoding='utf-8') as conf:
        conf.write(f"\nport = {standby_port}\n")
        conf.write(f"unix_socket_directories = '{standby_pgdata}'\n")
        conf.write('hot_standby = on\n')
        conf.write('ii42.maintenance_worker_limit = 1\n')
        conf.write("ii42.maintenance_timer_interval_ms = '1000ms'\n")

    run([
        str(bindir / 'pg_ctl'),
        '-D',
        str(standby_pgdata),
        '-l',
        str(standby_pgdata / 'postgres.log'),
        '-w',
        'start',
    ])


def state_value(cache_state: str, key: str) -> str:
    match = re.search(rf'{re.escape(key)}=([^,)]*)', cache_state)
    if match is None:
        raise AssertionError(f'missing {key} in state: {cache_state}')
    return match.group(1)


def cache_state(args: argparse.Namespace, pgdata: Path, port: int) -> str:
    return psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_state('docs_bm25_idx');",
    )


def wait_for_standby_resident(
    args: argparse.Namespace,
    standby_pgdata: Path,
    standby_port: int,
    expected_epoch: int,
) -> str:
    deadline = time.monotonic() + args.timeout
    last_state = ''

    while time.monotonic() < deadline:
        try:
            last_state = cache_state(args, standby_pgdata, standby_port)
            epoch = int(state_value(last_state, 'cache_epoch'))
            resident = state_value(last_state, 'shared_preload_resident')
            obsolete = state_value(last_state, 'shared_preload_obsolete_entries')
            if epoch >= expected_epoch and resident == 'true' and obsolete == '0':
                return last_state
        except subprocess.CalledProcessError:
            pass
        time.sleep(0.5)

    raise AssertionError(
        'standby did not auto-preload the expected generation: '
        f'expected_epoch={expected_epoch} last_state={last_state}'
    )


def wait_for_standby_shared_delta(
    args: argparse.Namespace,
    standby_pgdata: Path,
    standby_port: int,
) -> str:
    deadline = time.monotonic() + args.timeout
    last_state = ''

    while time.monotonic() < deadline:
        try:
            last_state = cache_state(args, standby_pgdata, standby_port)
            lexical_cache_current = state_value(
                last_state,
                'shared_lexical_delta_cache_current',
            )
            tombstone_current = state_value(
                last_state,
                'shared_tombstone_current',
            )
            if (
                lexical_cache_current == 'true'
                and tombstone_current == 'true'
            ):
                return last_state
        except subprocess.CalledProcessError:
            pass

        psql(
            args,
            standby_pgdata,
            standby_port,
            "SELECT public.ii42_generation_cache_preload('docs_bm25_idx');",
        )
        time.sleep(0.5)

    raise AssertionError(
        'standby did not publish shared delta/tombstone generations: '
        f'last_state={last_state}'
    )


def verify_standby_shared_delta_query(
    args: argparse.Namespace,
    standby_pgdata: Path,
    standby_port: int,
) -> str:
    result = psql(
        args,
        standby_pgdata,
        standby_port,
        '''
        SELECT coalesce(array_agg(d.id ORDER BY h.score DESC, d.id), '{}')
        FROM public.ii42_query_tokens(
            'docs_bm25_idx'::regclass,
            ARRAY['freshdelta'],
            10,
            NULL
        ) AS h
        JOIN docs AS d ON d.ctid = h.ctid;
        SELECT coalesce(array_agg(d.id ORDER BY h.score DESC, d.id), '{}')
        FROM public.ii42_query_tokens(
            'docs_bm25_idx'::regclass,
            ARRAY['doomeddelta'],
            10,
            NULL
        ) AS h
        JOIN docs AS d ON d.ctid = h.ctid;
        ''',
    ).splitlines()

    if '2001' not in result[0].strip('{}').split(','):
        raise AssertionError(
            'standby shared lexical delta cache did not return fresh row: '
            f'{result}'
        )
    if '2002' in result[1].strip('{}').split(','):
        raise AssertionError(
            'standby shared tombstone did not suppress deleted row: '
            f'{result}'
        )
    return '|'.join(result)


def primary_epoch(args: argparse.Namespace, pgdata: Path, port: int) -> int:
    return int(state_value(cache_state(args, pgdata, port), 'cache_epoch'))


def verify_standby_maintenance_noops(
    args: argparse.Namespace,
    standby_pgdata: Path,
    standby_port: int,
) -> str:
    result = psql(
        args,
        standby_pgdata,
        standby_port,
        '''
        SELECT pg_is_in_recovery();
        SELECT public.ii42_index_try_maintain('docs_bm25_idx');
        SELECT public.ii42_index_maintain('docs_bm25_idx');
        SELECT public.ii42_index_refresh('docs_bm25_idx');
        SELECT count(*) FROM public.ii42_index_maintain_due(10);
        ''',
    ).splitlines()

    if result[0] != 't':
        raise AssertionError(f'standby is not in recovery: {result}')
    for line in result[1:4]:
        if 'reason=recovery' not in line:
            raise AssertionError(
                'standby maintenance did not no-op with recovery reason: '
                f'{result}'
            )
    if result[4] != '0':
        raise AssertionError(
            'standby maintain_due returned maintenance rows: '
            f'{result}'
        )
    return '|'.join(result[1:])


def rebuild_on_primary(args: argparse.Namespace, pgdata: Path, port: int) -> int:
    psql(
        args,
        pgdata,
        port,
        '''
        ALTER INDEX docs_bm25_idx SET (auto_rebuild_threshold = 1);
        INSERT INTO docs VALUES (3001, ARRAY['standby','preload','updated']);
        SELECT public.ii42_index_maintain('docs_bm25_idx');
        CHECKPOINT;
        ''',
    )
    return primary_epoch(args, pgdata, port)


def main() -> None:
    args = parse_args()
    workdir = Path(tempfile.mkdtemp(
        prefix='ii42_shared_standby_',
        dir='/tmp',
    ))
    primary_pgdata = workdir / 'primary'
    standby_pgdata = workdir / 'standby'
    primary_port = free_port()
    standby_port = free_port()

    try:
        init_primary(args, primary_pgdata, primary_port)
        setup_primary(args, primary_pgdata, primary_port)
        start_standby(
            args,
            primary_pgdata,
            primary_port,
            standby_pgdata,
            standby_port,
        )
        initial_epoch = primary_epoch(args, primary_pgdata, primary_port)
        initial_state = wait_for_standby_resident(
            args,
            standby_pgdata,
            standby_port,
            initial_epoch,
        )
        initial_delta_state = wait_for_standby_shared_delta(
            args,
            standby_pgdata,
            standby_port,
        )
        initial_delta_query = verify_standby_shared_delta_query(
            args,
            standby_pgdata,
            standby_port,
        )
        standby_noop_state = verify_standby_maintenance_noops(
            args,
            standby_pgdata,
            standby_port,
        )
        updated_epoch = rebuild_on_primary(args, primary_pgdata, primary_port)
        updated_state = wait_for_standby_resident(
            args,
            standby_pgdata,
            standby_port,
            updated_epoch,
        )
        print('initial_standby_state=' + initial_state)
        print('initial_standby_delta_state=' + initial_delta_state)
        print('initial_standby_delta_query=' + initial_delta_query)
        print('standby_maintenance_noops=' + standby_noop_state)
        print('updated_standby_state=' + updated_state)
        print('shared preload standby auto_preload smoke passed')
    finally:
        stop_cluster(args, standby_pgdata)
        stop_cluster(args, primary_pgdata)
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            print(f'kept temporary clusters at {workdir}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
