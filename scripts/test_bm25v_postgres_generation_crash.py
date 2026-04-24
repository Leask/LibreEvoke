#!/usr/bin/env python3

from __future__ import annotations

import argparse
import getpass
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import psycopg
import test_bm25v_postgres_generation_mvcc as mvcc


DEFAULT_PG_CONFIG = (
    os.environ.get('PG_CONFIG') or
    '/opt/homebrew/opt/postgresql@18/bin/pg_config'
)
DEFAULT_DOCS = 128
DEFAULT_K = 10
DEFAULT_SEED = 20260424


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Smoke-test BM25v generation publish recovery in an isolated '
            'temporary PostgreSQL cluster.'
        ),
    )
    parser.add_argument(
        '--pg-config',
        default=DEFAULT_PG_CONFIG,
        help='pg_config for the PostgreSQL version under test.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=DEFAULT_DOCS,
        help='Synthetic document count.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=DEFAULT_K,
        help='Top-k gate target.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help='Synthetic fixture seed.',
    )
    parser.add_argument(
        '--keep-cluster',
        action='store_true',
        help='Leave the temporary cluster directory in place for debugging.',
    )
    return parser.parse_args()


def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        check=True,
        text=True,
        capture_output=True,
        **kwargs,
    )


def pg_bindir(pg_config: str) -> Path:
    completed = run([pg_config, '--bindir'])
    bindir = Path(completed.stdout.strip())
    for binary in ('initdb', 'pg_ctl'):
        path = bindir / binary
        if not path.exists():
            raise FileNotFoundError(f'missing PostgreSQL binary: {path}')
    return bindir


def dsn(socket_dir: Path, port: int, database: str = 'postgres') -> str:
    return (
        f'host={socket_dir} port={port} dbname={database} '
        f'user={getpass.getuser()}'
    )


class TemporaryCluster:
    def __init__(self, bindir: Path, root: Path) -> None:
        self.bindir = bindir
        self.root = root
        self.data_dir = root / 'data'
        self.socket_dir = root / 'socket'
        self.log_path = root / 'postgres.log'
        self.port = random.randint(20000, 59999)
        self.running = False

    def initdb(self) -> None:
        self.socket_dir.mkdir(parents=True, exist_ok=True)
        run([
            str(self.bindir / 'initdb'),
            '-A',
            'trust',
            '-E',
            'UTF8',
            '-D',
            str(self.data_dir),
        ])

    def start(self) -> None:
        options = (
            f'-k {self.socket_dir} '
            f'-p {self.port} '
            "-c listen_addresses='' "
            '-c shared_buffers=128MB '
            '-c fsync=on '
            '-c synchronous_commit=on'
        )
        run([
            str(self.bindir / 'pg_ctl'),
            '-D',
            str(self.data_dir),
            '-l',
            str(self.log_path),
            '-o',
            options,
            '-w',
            'start',
        ])
        self.running = True

    def stop(self, mode: str) -> None:
        if not self.running:
            return
        run([
            str(self.bindir / 'pg_ctl'),
            '-D',
            str(self.data_dir),
            '-m',
            mode,
            '-w',
            'stop',
        ])
        self.running = False

    def crash(self) -> None:
        self.stop('immediate')

    def cleanup(self) -> None:
        self.stop('immediate')


def connect(cluster: TemporaryCluster) -> psycopg.Connection[Any]:
    return psycopg.connect(dsn(cluster.socket_dir, cluster.port))


def assert_active(
    cluster: TemporaryCluster,
    query: tuple[float, ...],
    k: int,
    generation_id: int,
) -> None:
    with connect(cluster) as conn:
        with conn.cursor() as cur:
            mvcc.assert_active_generation(cur, query, k, generation_id)


def run_crash_check(
    cluster: TemporaryCluster,
    generation_segments: dict[int, bytes],
    query: tuple[float, ...],
    k: int,
) -> None:
    cluster.initdb()
    cluster.start()

    with connect(cluster) as conn:
        with conn.cursor() as cur:
            mvcc.create_generation_table(cur)
            mvcc.publish_generation(cur, 1, generation_segments[1])
        conn.commit()

    assert_active(cluster, query, k, 1)
    cluster.crash()
    cluster.start()
    assert_active(cluster, query, k, 1)

    writer = connect(cluster)
    try:
        with writer.cursor() as cur:
            mvcc.publish_generation(cur, 2, generation_segments[2])
        cluster.crash()
    finally:
        writer.close()

    cluster.start()
    assert_active(cluster, query, k, 1)

    with connect(cluster) as conn:
        with conn.cursor() as cur:
            mvcc.publish_generation(cur, 2, generation_segments[2])
        conn.commit()

    assert_active(cluster, query, k, 2)
    cluster.crash()
    cluster.start()
    assert_active(cluster, query, k, 2)


def main() -> int:
    args = parse_args()
    bindir = pg_bindir(args.pg_config)

    with tempfile.TemporaryDirectory(prefix='bm25v-pg-crash-') as temp_dir:
        root = Path(temp_dir)
        cluster = TemporaryCluster(bindir, root)
        segment_root = root / 'segments'
        segment_root.mkdir()
        generation_segments = {
            generation_id: mvcc.build_segment_bytes(
                segment_root,
                generation_id,
                args.docs,
                args.seed,
            )
            for generation_id in (1, 2)
        }
        try:
            run_crash_check(
                cluster,
                generation_segments,
                mvcc.make_query(args.k),
                args.k,
            )
        finally:
            cluster.cleanup()
            if args.keep_cluster:
                kept = Path.cwd() / 'bm25v-postgres-crash-cluster'
                if kept.exists():
                    shutil.rmtree(kept)
                shutil.copytree(root, kept)
                print(f'kept temporary cluster at {kept}')

    print('BM25v PostgreSQL generation crash smoke passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
