#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA = 'bm25_segmented_generation_bloat'
STATE_RE = re.compile(r'([a-z_]+)=([^,)]*)')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Stress segmented generation publish and disk reuse.'
    )
    parser.add_argument(
        '--bindir',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='PostgreSQL bin directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument('--row-count', type=int, default=50000)
    parser.add_argument('--batch-size', type=int, default=1000)
    parser.add_argument('--cycles', type=int, default=6)
    parser.add_argument('--cache-mb', type=int, default=256)
    parser.add_argument('--keep', action='store_true')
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
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_sql,
        text=True,
        cwd=cwd,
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
        conf.write(f"unix_socket_directories = '{pgdata}'\n")
        conf.write(f'port = {port}\n')
        conf.write("shared_preload_libraries = 'psql_bm25s'\n")
        conf.write(
            f"psql_bm25s.shared_generation_cache_size = '{args.cache_mb}MB'\n"
        )
        conf.write('psql_bm25s.maintenance_worker_limit = 1\n')
        conf.write("psql_bm25s.preload_timer_interval_ms = '1000ms'\n")
        conf.write("psql_bm25s.maintenance_timer_interval_ms = '1000ms'\n")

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
    return {match.group(1): match.group(2) for match in STATE_RE.finditer(raw)}


def state(args: argparse.Namespace, pgdata: Path, port: int) -> dict[str, str]:
    raw = psql(
        args,
        pgdata,
        port,
        f"""
        SELECT public.psql_bm25s_generation_cache_state(
            '{SCHEMA}.docs_bm25_idx'::regclass
        );
        """,
    )
    return parse_state(raw)


def setup(args: argparse.Namespace, pgdata: Path, port: int) -> None:
    psql(
        args,
        pgdata,
        port,
        f"""
        CREATE EXTENSION IF NOT EXISTS psql_bm25s;
        DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
        CREATE SCHEMA {SCHEMA};

        CREATE TABLE {SCHEMA}.docs (
            id int primary key,
            tokens text[] not null
        );

        INSERT INTO {SCHEMA}.docs (id, tokens)
        SELECT
            g,
            ARRAY[
                'segstress',
                'base',
                'term' || (g % 101)::text,
                'topic' || (g % 997)::text
            ]
        FROM generate_series(1, {args.row_count}) g;

        CREATE INDEX docs_bm25_idx
            ON {SCHEMA}.docs USING psql_bm25s (tokens)
            WITH (
                consistency = 'eventual',
                auto_rebuild_threshold = 1,
                auto_preload = 1
            );
        """,
    )


def insert_batch(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    cycle: int,
) -> None:
    base_id = args.row_count + (cycle - 1) * args.batch_size
    psql(
        args,
        pgdata,
        port,
        f"""
        INSERT INTO {SCHEMA}.docs (id, tokens)
        SELECT
            {base_id} + g,
            ARRAY[
                'segstress',
                'cycle{cycle}',
                'term' || (g % 101)::text,
                'topic' || (g % 997)::text
            ]
        FROM generate_series(1, {args.batch_size}) g;
        """,
    )


def maintain(args: argparse.Namespace, pgdata: Path, port: int) -> str:
    return psql(
        args,
        pgdata,
        port,
        f"""
        SELECT public.psql_bm25s_index_try_maintain(
            '{SCHEMA}.docs_bm25_idx'::regclass
        );
        """,
    )


def preload(args: argparse.Namespace, pgdata: Path, port: int) -> None:
    psql(
        args,
        pgdata,
        port,
        f"""
        SELECT public.psql_bm25s_generation_cache_preload(
            '{SCHEMA}.docs_bm25_idx'::regclass
        );
        """,
    )


def assert_cycle_searchable(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    cycle: int,
) -> None:
    count = int(psql(
        args,
        pgdata,
        port,
        f"""
        SELECT count(*)
        FROM public.psql_bm25s_query_tokens(
            '{SCHEMA}.docs_bm25_idx'::regclass,
            ARRAY['cycle{cycle}'],
            20,
            NULL
        ) h
        JOIN {SCHEMA}.docs d ON d.ctid = h.ctid
        WHERE d.id > {args.row_count};
        """,
    ))
    if count <= 0:
        raise AssertionError(f'cycle {cycle} rows are not searchable')


def assert_state_ok(parsed: dict[str, str], cycle: int) -> None:
    if parsed.get('payload_health') != 'ok':
        raise AssertionError(f'cycle {cycle} payload health is not ok: {parsed}')
    if parsed.get('shared_preload_resident') != 'true':
        raise AssertionError(
            f'cycle {cycle} shared-preload is not resident: {parsed}'
        )
    active_pages = int(parsed['active_data_pages'])
    relation_blocks = int(parsed['relation_blocks'])
    delta_pages = int(parsed['delta_data_pages'])
    budget = max(active_pages * 3 + delta_pages + 16, 64)
    if relation_blocks > budget:
        raise AssertionError(
            f'cycle {cycle} relation bloat exceeded bound: '
            f'relation_blocks={relation_blocks}, active_pages={active_pages}, '
            f'delta_pages={delta_pages}, budget={budget}'
        )


def main() -> None:
    args = parse_args()
    tmpdir = tempfile.mkdtemp(
        prefix='psql_bm25s_segmented_bloat_',
        dir='/tmp',
    )
    pgdata = Path(tmpdir) / 'pgdata'
    port = free_port()
    summaries: list[str] = []
    saw_reuse = False
    saw_truncate = False

    try:
        init_cluster(args, pgdata, port)
        setup(args, pgdata, port)
        preload(args, pgdata, port)
        assert_state_ok(state(args, pgdata, port), 0)

        for cycle in range(1, args.cycles + 1):
            insert_batch(args, pgdata, port, cycle)
            result = maintain(args, pgdata, port)
            preload(args, pgdata, port)
            assert_cycle_searchable(args, pgdata, port, cycle)
            parsed = state(args, pgdata, port)
            assert_state_ok(parsed, cycle)
            saw_reuse = saw_reuse or 'segment_reused=true' in result
            saw_truncate = saw_truncate or 'retired_tail_truncated=true' in result
            summaries.append(
                f"cycle={cycle} blocks={parsed['relation_blocks']} "
                f"active={parsed['active_data_pages']} "
                f"delta_pages={parsed['delta_data_pages']} result={result}"
            )

        if not saw_reuse:
            raise AssertionError('segmented storage did not reuse any segment')
        if not saw_truncate:
            raise AssertionError('segmented storage did not truncate any tail')

        print('segmented generation bloat smoke passed')
        for summary in summaries:
            print(summary)
    finally:
        stop_cluster(args, pgdata)
        if args.keep:
            print(f'kept cluster at {pgdata}')
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == '__main__':
    main()
