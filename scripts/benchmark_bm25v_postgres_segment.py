#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import bm25v_segment_format as segment_format
import test_bm25v_postgres_diagnostic as pgdiag
import psycopg


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_segment_scan_bench.c'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-postgres-segment-current.json'
)
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_postgres_segment')
DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_segment_bench'


@dataclass(frozen=True)
class QueryVector:
    query_vector: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v SQL diagnostics against native scan.',
    )
    parser.add_argument(
        '--admin-dsn',
        default=DEFAULT_ADMIN_DSN,
        help='PostgreSQL DSN used to create the isolated benchmark database.',
    )
    parser.add_argument(
        '--database',
        default=DEFAULT_DATABASE,
        help='Temporary database name. It is dropped and recreated.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=4096,
        help='Synthetic base vector count.',
    )
    parser.add_argument(
        '--dimensions',
        type=int,
        default=64,
        help='Synthetic vector dimensions.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=10,
        help='Top-k gate target.',
    )
    parser.add_argument(
        '--warmup',
        type=int,
        default=2,
        help='Native scanner warmup iterations.',
    )
    parser.add_argument(
        '--repeats',
        type=int,
        default=5,
        help='Repeated timing runs.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=20260424,
        help='Deterministic synthetic vector seed.',
    )
    parser.add_argument(
        '--cc',
        default='cc',
        help='C compiler command for the native scanner.',
    )
    parser.add_argument(
        '--cflags',
        default='-O3 -std=c11 -Wall -Wextra -pedantic',
        help='Compiler flags used for the native scanner.',
    )
    parser.add_argument(
        '--build-dir',
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help='Directory for temporary native scanner artifacts.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the isolated database in place after the run.',
    )
    return parser.parse_args()


def run(args: list[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    )


def git_text(args: list[str]) -> str:
    try:
        completed = run(['git', *args])
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ''
    return completed.stdout.strip()


def compile_native(args: argparse.Namespace, build_dir: Path) -> Path:
    binary = build_dir / 'bm25v_segment_scan_bench'
    build_dir.mkdir(parents=True, exist_ok=True)
    run(
        [
            args.cc,
            *args.cflags.split(),
            str(SOURCE),
            '-o',
            str(binary),
            '-lm',
        ]
    )
    return binary


def make_documents(
    docs: int,
    dimensions: int,
    seed: int,
) -> list[oracle.Document]:
    if docs <= 0:
        raise ValueError('--docs must be positive')
    if dimensions <= 0:
        raise ValueError('--dimensions must be positive')

    documents: list[oracle.Document] = []
    for doc_id in range(1, docs + 1):
        vector = tuple(
            ((doc_id * 17 + dim * 31 + seed * 13) % 997) / 997.0
            for dim in range(dimensions)
        )
        documents.append(
            oracle.Document(doc_id, (), (), vector, 2024, 'segment-bench')
        )
    return documents


def make_query(dimensions: int, seed: int) -> tuple[float, ...]:
    return tuple(
        ((dim * 29 + seed * 7 + 11) % 997) / 997.0
        for dim in range(dimensions)
    )


def write_segment_and_query(
    root: Path,
    docs: int,
    dimensions: int,
    seed: int,
) -> tuple[Path, Path, tuple[float, ...]]:
    generation = oracle.build_quantized_vector_generation(
        make_documents(docs, dimensions, seed),
        [],
        levels=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        generation_id=1,
    )
    query = make_query(dimensions, seed)
    segment_path = root / 'generation.bm25vseg'
    query_path = root / 'query.f32'

    segment_format.write_generation_segment(generation, segment_path)
    segment_format.write_query_vector(QueryVector(query), query_path)
    return segment_path, query_path, query


def run_native(
    binary: Path,
    segment_path: Path,
    query_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    completed = run(
        [
            str(binary),
            str(segment_path),
            str(query_path),
            str(args.k),
            str(args.warmup),
            str(args.repeats),
        ]
    )
    return json.loads(completed.stdout)


def run_sql(
    target: str,
    segment_path: Path,
    query: tuple[float, ...],
    args: argparse.Namespace,
) -> dict[str, Any]:
    timings: list[float] = []
    bytea_timings: list[float] = []
    last_rows: list[tuple[Any, ...]] = []
    last_bytea_rows: list[tuple[Any, ...]] = []
    segment_bytes = segment_path.read_bytes()

    with psycopg.connect(target) as conn:
        with conn.cursor() as cur:
            cur.execute('CREATE EXTENSION psql_bm25s')
            cur.execute(
                """
                CREATE TABLE bm25v_generations (
                    generation_id bigint PRIMARY KEY,
                    active boolean NOT NULL,
                    segment bytea NOT NULL,
                    created_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                """
                INSERT INTO bm25v_generations
                    (generation_id, active, segment)
                VALUES (%s, true, %s)
                """,
                (1, segment_bytes),
            )
            conn.commit()

            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_segment_inspect(%s)
                """,
                (str(segment_path),),
            )
            inspect = cur.fetchone()
            cur.execute(
                """
                SELECT s.*
                FROM bm25v_generations AS g
                CROSS JOIN LATERAL
                    psql_bm25s_bm25v_segment_inspect_bytes(g.segment) AS s
                WHERE g.active
                """,
            )
            bytea_inspect = cur.fetchone()

            for _ in range(args.repeats):
                started = time.perf_counter()
                cur.execute(
                    """
                    SELECT doc_id, rank, lower_bound, gate, generation_id
                    FROM psql_bm25s_bm25v_segment_query_l2(
                        %s,
                        %s::real[],
                        %s
                    )
                    """,
                    (str(segment_path), list(query), args.k),
                )
                last_rows = cur.fetchall()
                timings.append((time.perf_counter() - started) * 1000.0)

            for _ in range(args.repeats):
                started = time.perf_counter()
                cur.execute(
                    """
                    SELECT
                        q.doc_id,
                        q.rank,
                        q.lower_bound,
                        q.gate,
                        q.generation_id
                    FROM bm25v_generations AS g
                    CROSS JOIN LATERAL
                        psql_bm25s_bm25v_segment_query_l2_bytes(
                            g.segment,
                            %s::real[],
                            %s
                        ) AS q
                    WHERE g.active
                    """,
                    (list(query), args.k),
                )
                last_bytea_rows = cur.fetchall()
                bytea_timings.append(
                    (time.perf_counter() - started) * 1000.0
                )

            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_segment_query_l2_explain(
                    %s,
                    %s::real[],
                    %s
                )
                """,
                (str(segment_path), list(query), args.k),
            )
            explain = cur.fetchone()
            cur.execute(
                """
                SELECT e.*
                FROM bm25v_generations AS g
                CROSS JOIN LATERAL
                    psql_bm25s_bm25v_segment_query_l2_explain_bytes(
                        g.segment,
                        %s::real[],
                        %s
                    ) AS e
                WHERE g.active
                """,
                (list(query), args.k),
            )
            bytea_explain = cur.fetchone()

    return {
        'bytea': {
            'candidate_count': len(last_bytea_rows),
            'doc_ids': [row[0] for row in last_bytea_rows],
            'explain': list(bytea_explain) if bytea_explain else None,
            'inspect': list(bytea_inspect) if bytea_inspect else None,
            'mean_ms': (
                sum(bytea_timings) / len(bytea_timings)
                if bytea_timings else 0.0
            ),
            'timings_ms': bytea_timings,
        },
        'file': {
            'candidate_count': len(last_rows),
            'doc_ids': [row[0] for row in last_rows],
            'explain': list(explain) if explain else None,
            'inspect': list(inspect) if inspect else None,
            'mean_ms': sum(timings) / len(timings) if timings else 0.0,
            'timings_ms': timings,
        },
        'repeats': args.repeats,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    target = pgdiag.target_dsn(args.admin_dsn, args.database)
    binary = compile_native(args, args.build_dir)
    pgdiag.create_database(args.admin_dsn, args.database)

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            segment_path, query_path, query = write_segment_and_query(
                Path(temp_dir),
                args.docs,
                args.dimensions,
                args.seed,
            )
            expected, gate = pgdiag.expected_candidates(
                segment_path,
                query,
                args.k,
            )
            native = run_native(binary, segment_path, query_path, args)
            sql_result = run_sql(target, segment_path, query, args)
    finally:
        if not args.keep_database:
            pgdiag.cleanup_database(args.admin_dsn, args.database)

    expected_doc_ids = [doc_id for doc_id, _ in expected]
    sql_file_doc_ids = sql_result['file']['doc_ids']
    sql_bytea_doc_ids = sql_result['bytea']['doc_ids']
    native_candidates = native['scalar']['mean_candidates']
    success = (
        sql_file_doc_ids == expected_doc_ids and
        sql_bytea_doc_ids == expected_doc_ids and
        abs(native_candidates - float(len(expected))) < 0.0001
    )
    payload = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'git_branch': git_text(['branch', '--show-current']),
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'parameters': {
            'dimensions': args.dimensions,
            'docs': args.docs,
            'k': args.k,
            'repeats': args.repeats,
            'seed': args.seed,
            'warmup': args.warmup,
        },
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python': platform.python_version(),
            'release': platform.release(),
            'system': platform.system(),
        },
        'python_oracle': {
            'candidate_count': len(expected),
            'gate': gate,
        },
        'native': native,
        'sql': sql_result,
        'success': success,
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
