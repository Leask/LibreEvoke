#!/usr/bin/env python3

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import test_bm25v_postgres_generation_crash as crash
import test_bm25v_postgres_generation_mvcc as mvcc
import test_bm25v_postgres_index_relation as indexrel


DEFAULT_PG_CONFIG = crash.DEFAULT_PG_CONFIG
DEFAULT_DOCS = 128
DEFAULT_K = 10
DEFAULT_SEED = 20260424


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Smoke-test BM25v index-relation publish recovery in an isolated '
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


def assert_visible_generation(
    cluster: crash.TemporaryCluster,
    query: tuple[float, ...],
    k: int,
    generation_id: int,
) -> None:
    with crash.connect(cluster) as conn:
        with conn.cursor() as cur:
            indexrel.assert_index_generation(cur, query, k, generation_id)


def run_crash_check(
    cluster: crash.TemporaryCluster,
    generation_segments: dict[int, bytes],
    query: tuple[float, ...],
    k: int,
) -> None:
    cluster.initdb()
    cluster.start()

    with crash.connect(cluster) as conn:
        with conn.cursor() as cur:
            indexrel.create_index_storage(cur)
            indexrel.publish_generation(cur, 1, generation_segments[1])
        conn.commit()

    assert_visible_generation(cluster, query, k, 1)
    cluster.crash()
    cluster.start()
    assert_visible_generation(cluster, query, k, 1)

    writer = crash.connect(cluster)
    try:
        with writer.cursor() as cur:
            indexrel.publish_generation(cur, 2, generation_segments[2])
        cluster.crash()
    finally:
        writer.close()

    cluster.start()
    assert_visible_generation(cluster, query, k, 1)

    with crash.connect(cluster) as conn:
        with conn.cursor() as cur:
            indexrel.publish_generation(cur, 2, generation_segments[2])
        conn.commit()

    assert_visible_generation(cluster, query, k, 2)
    with crash.connect(cluster) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT psql_bm25s_bm25v_index_compact(
                    'bm25v_index_storage_idx'::regclass
                )
                """
            )
            if int(cur.fetchone()[0]) <= 0:
                raise AssertionError('compaction did not reclaim pages')
        conn.commit()

    assert_visible_generation(cluster, query, k, 2)
    cluster.crash()
    cluster.start()
    assert_visible_generation(cluster, query, k, 2)


def main() -> int:
    args = parse_args()
    bindir = crash.pg_bindir(args.pg_config)

    with tempfile.TemporaryDirectory(prefix='bm25v-pg-index-crash-') as temp:
        root = Path(temp)
        cluster = crash.TemporaryCluster(bindir, root)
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
                kept = Path.cwd() / 'bm25v-postgres-index-crash-cluster'
                if kept.exists():
                    shutil.rmtree(kept)
                shutil.copytree(root, kept)
                print(f'kept temporary cluster at {kept}')

    print('BM25v PostgreSQL index-relation crash smoke passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
