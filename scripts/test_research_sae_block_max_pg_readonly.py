#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import socket
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import BinaryIO

import psycopg
from psycopg import sql

from test_research_sae_block_max_sql_sidecar import make_records


MAGIC = b'SBMXP001'
VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a PostgreSQL read-only SAE block-max payload smoke.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--keep-output', action='store_true')
    parser.add_argument('--schema', default='sae_research_pg_readonly_smoke')
    parser.add_argument('--library', type=Path)
    parser.add_argument(
        '--temp-postgres',
        action='store_true',
        help='Start an isolated PostgreSQL server without shared preload.',
    )
    parser.add_argument(
        '--shared-preload',
        action='store_true',
        help='Load ii42 in shared_preload_libraries for holder-path checks.',
    )
    return parser.parse_args()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def pg_bin(name: str) -> str:
    homebrew_path = Path('/opt/homebrew/opt/postgresql@18/bin') / name
    if homebrew_path.exists():
        return str(homebrew_path)
    return name


class TempPostgres:
    def __init__(self, base: Path, shared_preload: bool = False) -> None:
        self.base = base
        self.data_dir = base / 'pgdata'
        self.log_path = base / 'postgres.log'
        self.port = find_free_port()
        self.started = False
        self.shared_preload = shared_preload

    @property
    def dsn(self) -> str:
        return (
            f'host=127.0.0.1 port={self.port} dbname=postgres '
            f'user={os.environ.get("USER", "postgres")}'
        )

    def start(self) -> None:
        subprocess.run(
            [
                pg_bin('initdb'),
                '-D',
                str(self.data_dir),
                '-A',
                'trust',
                '-U',
                os.environ.get('USER', 'postgres'),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with (self.data_dir / 'postgresql.conf').open(
            'a',
            encoding='utf-8',
        ) as handle:
            if self.shared_preload:
                handle.write("\nshared_preload_libraries = 'ii42'\n")
                handle.write("ii42.shared_generation_cache_size = '32MB'\n")
            else:
                handle.write('\nshared_preload_libraries = \'\'\n')
            handle.write(f'port = {self.port}\n')
            handle.write('listen_addresses = \'127.0.0.1\'\n')
        subprocess.run(
            [
                pg_bin('pg_ctl'),
                '-D',
                str(self.data_dir),
                '-l',
                str(self.log_path),
                '-w',
                'start',
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        self.started = True

    def stop(self) -> None:
        if not self.started:
            return
        subprocess.run(
            [
                pg_bin('pg_ctl'),
                '-D',
                str(self.data_dir),
                '-m',
                'fast',
                '-w',
                'stop',
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.started = False


def read_u32(handle: BinaryIO) -> int:
    return struct.unpack('<I', handle.read(4))[0]


def read_u64(handle: BinaryIO) -> int:
    return struct.unpack('<Q', handle.read(8))[0]


def read_f32(handle: BinaryIO) -> float:
    return struct.unpack('<f', handle.read(4))[0]


def read_string(handle: BinaryIO) -> str:
    length = read_u32(handle)
    return handle.read(length).decode('utf-8')


def read_payload_expectations(
    payload_path: Path,
) -> tuple[
    list[tuple[int, str]],
    dict[str, list[str]],
    dict[str, tuple[list[int], list[float], list[int]]],
]:
    with payload_path.open('rb') as handle:
        magic = handle.read(len(MAGIC))
        if magic != MAGIC:
            raise ValueError('unexpected payload magic')
        version = read_u32(handle)
        if version != VERSION:
            raise ValueError(f'unexpected payload version: {version}')
        _top_k = read_u32(handle)
        doc_count = read_u32(handle)
        block_count = read_u32(handle)
        dimension_count = read_u32(handle)
        block_entry_count = read_u32(handle)
        posting_count = read_u32(handle)
        _query_dim_count = read_u32(handle)
        query_count = read_u32(handle)
        _expected_count = read_u32(handle)

        docs_by_ord: dict[int, str] = {}
        for _ in range(doc_count):
            doc_ord = read_u32(handle)
            _block_id = read_u32(handle)
            docs_by_ord[doc_ord] = read_string(handle)

        for _ in range(block_count):
            _block_id = read_u32(handle)
            _first_doc_ord = read_u32(handle)
            _doc_count = read_u32(handle)

        for _ in range(dimension_count):
            _global_dim_id = read_u32(handle)
            _source_dim_id = read_u32(handle)
            _doc_freq = read_u32(handle)
            _posting_count = read_u32(handle)
            _block_entry_count = read_u32(handle)

        for _ in range(block_entry_count):
            _global_dim_id = read_u32(handle)
            _block_id = read_u32(handle)
            _max_impact = read_f32(handle)
            _posting_start = read_u64(handle)
            _posting_count = read_u32(handle)

        for _ in range(posting_count):
            _global_dim_id = read_u32(handle)
            _block_id = read_u32(handle)
            _doc_ord = read_u32(handle)
            _impact = read_f32(handle)
            _posting_ord = read_u64(handle)

        expected_by_query: dict[str, list[str]] = {}
        query_vectors: dict[str, tuple[list[int], list[float], list[int]]] = {}
        for _ in range(query_count):
            query_id = read_string(handle)
            dim_count = read_u32(handle)
            expected_count = read_u32(handle)
            dims: list[int] = []
            weights: list[float] = []
            for _ in range(dim_count):
                dims.append(read_u32(handle))
                weights.append(read_f32(handle))
            expected = []
            expected_ords: list[int] = []
            for _ in range(expected_count):
                doc_ord = read_u32(handle)
                _score = read_f32(handle)
                expected_ords.append(doc_ord)
                expected.append(docs_by_ord[doc_ord])
            expected_by_query[query_id] = expected
            query_vectors[query_id] = (dims, weights, expected_ords)

    docs = sorted(docs_by_ord.items())
    return docs, expected_by_query, query_vectors


def register_function(conn: psycopg.Connection, schema: str, library: Path) -> None:
    conn.execute(sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
        sql.Identifier(schema),
    ))
    conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_sae_block_max_query(
                payload bytea,
                query_filter text DEFAULT NULL,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                query_id text,
                rank int4,
                ctid tid,
                doc_ord int4,
                document_id text,
                score float8,
                opened_blocks int4,
                opened_docs int4,
                scored_docs int4,
                block_entry_visits int8,
                block_entry_binary_steps int8,
                posting_slice_hits int8,
                decoded_postings int8,
                memory_bytes int8
            )
            AS {}, 'ii42_sae_block_max_query'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_sae_block_max_query_generation_by_id(
                generation_table regclass,
                generation_id text,
                query_dims int4[],
                query_weights real[],
                k int4 DEFAULT 100,
                doc_tids tid[] DEFAULT NULL
            )
            RETURNS TABLE(
                rank int4,
                ctid tid,
                doc_ord int4,
                score float8,
                opened_blocks int4,
                opened_docs int4,
                scored_docs int4,
                block_entry_visits int8,
                block_entry_binary_steps int8,
                posting_slice_hits int8,
                decoded_postings int8,
                memory_bytes int8
            )
            AS {}, 'ii42_sae_block_max_query_generation_by_id'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_sae_generation_publish_shared(
                generation_table regclass,
                generation_id text,
                payload_kind text
            )
            RETURNS boolean
            AS {}, 'ii42_sae_generation_publish_shared'
            LANGUAGE C VOLATILE PARALLEL UNSAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_sae_generation_shared_resident(
                generation_table regclass,
                generation_id text,
                payload_kind text
            )
            RETURNS boolean
            AS {}, 'ii42_sae_generation_shared_resident'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )
    conn.execute(
        sql.SQL(
            """
            CREATE FUNCTION {}.ii42_sae_shared_resident_available()
            RETURNS boolean
            AS {}, 'ii42_sae_shared_resident_available'
            LANGUAGE C STABLE PARALLEL SAFE
            """
        ).format(sql.Identifier(schema), sql.Literal(str(library)))
    )


def fetch_rankings(
    conn: psycopg.Connection,
    schema: str,
    payload_bytes: bytes,
    query_filter: str | None = None,
) -> dict[str, list[str]]:
    rows = conn.execute(
        sql.SQL(
            """
            SELECT query_id, document_id
            FROM {}.ii42_sae_block_max_query(%s, %s, NULL)
            ORDER BY query_id, rank
            """
        ).format(sql.Identifier(schema)),
        (payload_bytes, query_filter),
    ).fetchall()
    rankings: dict[str, list[str]] = defaultdict(list)
    for query_id, document_id in rows:
        rankings[query_id].append(document_id)
    return dict(rankings)


def fetch_generation_rankings(
    conn: psycopg.Connection,
    schema: str,
    generation_table: str,
    generation_id: str,
    docs: list[tuple[int, str]],
    query_vectors: dict[str, tuple[list[int], list[float], list[int]]],
) -> dict[str, list[str]]:
    docs_by_ord = dict(docs)
    rankings: dict[str, list[str]] = {}
    for query_id, (dims, weights, expected_ords) in query_vectors.items():
        rows = conn.execute(
            sql.SQL(
                """
                SELECT doc_ord, score
                FROM {}.ii42_sae_block_max_query_generation_by_id(
                    %s::regclass,
                    %s,
                    %s::int4[],
                    %s::real[],
                    %s::int4,
                    NULL
                )
                ORDER BY rank
                """
            ).format(sql.Identifier(schema)),
            (generation_table, generation_id, dims, weights, len(expected_ords)),
        ).fetchall()
        if not rows:
            raise AssertionError(f'expected generation rows for {query_id}')
        if any(row[1] <= 0 for row in rows):
            raise AssertionError(
                f'expected positive generation scores for {query_id}: {rows}'
            )
        rankings[query_id] = [docs_by_ord[int(row[0])] for row in rows]
    return rankings


def assert_tid_mapping(
    conn: psycopg.Connection,
    schema: str,
    payload_bytes: bytes,
    docs: list[tuple[int, str]],
) -> None:
    conn.execute('DROP TABLE IF EXISTS sae_pg_docs')
    conn.execute(
        'CREATE TEMP TABLE sae_pg_docs('
        'doc_ord int PRIMARY KEY, document_id text NOT NULL)'
    )
    with conn.cursor() as cur:
        cur.executemany(
            'INSERT INTO sae_pg_docs(doc_ord, document_id) VALUES (%s, %s)',
            docs,
        )
    rows = conn.execute(
        sql.SQL(
            """
            WITH doc_tids AS (
                SELECT array_agg(ctid ORDER BY doc_ord) AS tids
                FROM sae_pg_docs
            )
            SELECT rank, ctid::text, document_id, score, opened_docs
            FROM doc_tids,
                 {}.ii42_sae_block_max_query(
                     %s,
                     'query-alpha',
                     doc_tids.tids
                 )
            ORDER BY rank
            """
        ).format(sql.Identifier(schema)),
        (payload_bytes,),
    ).fetchall()
    if not rows:
        raise AssertionError('expected TID-mapped rows')
    if any(row[1] is None for row in rows):
        raise AssertionError(f'expected non-null TIDs: {rows}')
    if any(row[4] <= 0 for row in rows):
        raise AssertionError(f'expected diagnostics to be populated: {rows}')


def run_smoke(
    base: Path,
    repo_root: Path,
    args: argparse.Namespace,
    dsn: str,
) -> None:
    (
        documents_path,
        queries_path,
        doc_latents_path,
        query_latents_path,
        output_dir,
    ) = make_records(base)
    payload_path = output_dir / 'payload.bin'
    generation_path = output_dir / 'generation.bin'
    summary_path = output_dir / 'payload_summary.json'
    generation_summary_path = output_dir / 'generation_summary.json'
    output_dir.mkdir(parents=True, exist_ok=True)
    exporter = repo_root / 'scripts' / 'research_sae_block_max_export_payload.py'
    generation_exporter = (
        repo_root / 'scripts' / 'research_sae_block_max_export_generation.py'
    )
    subprocess.run(
        [
            sys.executable,
            str(exporter),
            '--run-id',
            'pg-readonly-smoke',
            '--documents',
            str(documents_path),
            '--queries',
            str(queries_path),
            '--doc-latents',
            str(doc_latents_path),
            '--query-latents',
            str(query_latents_path),
            '--payload',
            str(payload_path),
            '--summary',
            str(summary_path),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            '3',
            '--layout',
            'sae_tree',
            '--block-size',
            '2',
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(generation_exporter),
            '--run-id',
            'pg-readonly-smoke',
            '--documents',
            str(documents_path),
            '--queries',
            str(queries_path),
            '--doc-latents',
            str(doc_latents_path),
            '--query-latents',
            str(query_latents_path),
            '--generation',
            str(generation_path),
            '--summary',
            str(generation_summary_path),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            '3',
            '--layout',
            'sae_tree',
            '--block-size',
            '2',
        ],
        check=True,
    )

    library = args.library or repo_root / 'ii42.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')
    payload_bytes = payload_path.read_bytes()
    generation_bytes = generation_path.read_bytes()
    docs, expected_by_query, query_vectors = read_payload_expectations(
        payload_path,
    )

    with psycopg.connect(dsn, autocommit=True) as conn:
        if args.shared_preload:
            conn.execute('CREATE EXTENSION IF NOT EXISTS ii42')
            conn.execute(sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
                sql.Identifier(args.schema),
            ))
            conn.execute(
                sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(args.schema))
            )
            function_schema = 'public'
        else:
            register_function(conn, args.schema, library.resolve())
            function_schema = args.schema
        generation_table = f'{args.schema}.sae_generations'
        conn.execute(
            sql.SQL(
                """
                CREATE TABLE {}.sae_generations(
                    generation_id text PRIMARY KEY,
                    generation bytea NOT NULL
                )
                """
            ).format(sql.Identifier(args.schema))
        )
        conn.execute(
            sql.SQL(
                """
                INSERT INTO {}.sae_generations(generation_id, generation)
                VALUES ('smoke', %s)
                """
            ).format(sql.Identifier(args.schema)),
            (generation_bytes,),
        )
        conn.execute(
            sql.SQL(
                """
                INSERT INTO {}.sae_generations(generation_id, generation)
                VALUES ('autoload', %s)
                """
            ).format(sql.Identifier(args.schema)),
            (generation_bytes,),
        )
        conn.execute(
            sql.SQL(
                """
                INSERT INTO {}.sae_generations(generation_id, generation)
                VALUES ('corrupt', %s)
                """
            ).format(sql.Identifier(args.schema)),
            (b'not-a-valid-generation',),
        )
        published = conn.execute(
            sql.SQL(
                """
                SELECT {}.ii42_sae_generation_publish_shared(
                    %s::regclass,
                    'smoke',
                    'block_max'
                )
                """
            ).format(sql.Identifier(function_schema)),
            (generation_table,),
        ).fetchone()[0]
        if published:
            resident = conn.execute(
                sql.SQL(
                    """
                    SELECT {}.ii42_sae_generation_shared_resident(
                        %s::regclass,
                        'smoke',
                        'block_max'
                    )
                    """
                ).format(sql.Identifier(function_schema)),
                (generation_table,),
            ).fetchone()[0]
            if not resident:
                raise AssertionError('published block_max generation is absent')

        actual_by_query = fetch_rankings(conn, function_schema, payload_bytes)
        if actual_by_query != expected_by_query:
            raise AssertionError(
                f'PostgreSQL rankings diverged:\n'
                f'expected={expected_by_query}\nactual={actual_by_query}'
            )

        filtered = fetch_rankings(
            conn,
            function_schema,
            payload_bytes,
            query_filter='query-beta',
        )
        if filtered != {'query-beta': expected_by_query['query-beta']}:
            raise AssertionError(f'query_filter failed: {filtered}')

        assert_tid_mapping(conn, function_schema, payload_bytes, docs)
        generation_rankings = fetch_generation_rankings(
            conn,
            function_schema,
            generation_table,
            'smoke',
            docs,
            query_vectors,
        )
        if generation_rankings != expected_by_query:
            raise AssertionError(
                f'by-id generation rankings diverged:\n'
                f'expected={expected_by_query}\nactual={generation_rankings}'
            )
        if conn.execute(
            sql.SQL(
                """
                SELECT {}.ii42_sae_generation_shared_resident(
                    %s::regclass,
                    'autoload',
                    'block_max'
                )
                """
            ).format(sql.Identifier(function_schema)),
            (generation_table,),
        ).fetchone()[0]:
            raise AssertionError('autoload generation was resident before load')
        autoload_rankings = fetch_generation_rankings(
            conn,
            function_schema,
            generation_table,
            'autoload',
            docs,
            query_vectors,
        )
        if autoload_rankings != expected_by_query:
            raise AssertionError(
                f'autoload generation rankings diverged:\n'
                f'expected={expected_by_query}\nactual={autoload_rankings}'
            )
        holder_available = conn.execute(
            sql.SQL('SELECT {}.ii42_sae_shared_resident_available()').format(
                sql.Identifier(function_schema),
            )
        ).fetchone()[0]
        if args.shared_preload and not holder_available:
            raise AssertionError('shared-preload smoke did not initialize holder')
        if holder_available:
            corrupt_published = conn.execute(
                sql.SQL(
                    """
                    SELECT {}.ii42_sae_generation_publish_shared(
                        %s::regclass,
                        'corrupt',
                        'block_max'
                    )
                    """
                ).format(sql.Identifier(function_schema)),
                (generation_table,),
            ).fetchone()[0]
            if corrupt_published:
                raise AssertionError('corrupt block_max generation published')
            corrupt_resident = conn.execute(
                sql.SQL(
                    """
                    SELECT {}.ii42_sae_generation_shared_resident(
                        %s::regclass,
                        'corrupt',
                        'block_max'
                    )
                    """
                ).format(sql.Identifier(function_schema)),
                (generation_table,),
            ).fetchone()[0]
            if corrupt_resident:
                raise AssertionError('corrupt block_max generation is resident')
            autoload_resident = conn.execute(
                sql.SQL(
                    """
                    SELECT {}.ii42_sae_generation_shared_resident(
                        %s::regclass,
                        'autoload',
                        'block_max'
                    )
                    """
                ).format(sql.Identifier(function_schema)),
                (generation_table,),
            ).fetchone()[0]
            if not autoload_resident:
                raise AssertionError(
                    'block_max fallback load did not publish shared resident'
                )

    print('block-max PostgreSQL read-only payload smoke passed')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_block_max_pg_'))
        print(f'keeping smoke output in {base}')
        temp_pg = (
            TempPostgres(base, args.shared_preload)
            if args.temp_postgres else None
        )
        try:
            if temp_pg is not None:
                temp_pg.start()
            run_smoke(base, repo_root, args, temp_pg.dsn if temp_pg else args.dsn)
        finally:
            if temp_pg is not None:
                temp_pg.stop()
        return 0
    with tempfile.TemporaryDirectory(prefix='sae_block_max_pg_') as tmp:
        base = Path(tmp)
        temp_pg = (
            TempPostgres(base, args.shared_preload)
            if args.temp_postgres else None
        )
        try:
            if temp_pg is not None:
                temp_pg.start()
            run_smoke(base, repo_root, args, temp_pg.dsn if temp_pg else args.dsn)
        finally:
            if temp_pg is not None:
                temp_pg.stop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
