#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

import benchmark_bm25v_oracle as oracle
from benchmark_beir_official import download_and_unpack_dataset
from benchmark_beir_official import merge_cqadupstack
from prepare_bm25v_standard_datasets import BEIR_STANDARD_DATASETS
from prepare_bm25v_standard_datasets import DEFAULT_BEIR_DIR
from prepare_bm25v_standard_datasets import DEFAULT_EMBEDDING_DIM
from prepare_bm25v_standard_datasets import DEFAULT_EMBEDDING_MODEL
from prepare_bm25v_standard_datasets import DEFAULT_QUERY_PREFIX
from prepare_bm25v_standard_datasets import encode_texts
from prepare_bm25v_standard_datasets import load_embedding_backend
from prepare_bm25v_standard_datasets import maybe_truncate_text
from prepare_bm25v_standard_datasets import parse_tei_max_batch_sizes
from prepare_bm25v_standard_datasets import parse_tei_worker_counts
from prepare_bm25v_standard_datasets import read_beir_qrels


DEFAULT_DATABASE = 'bm25v_snowflake_full'
DEFAULT_SCHEMA = 'bm25v'
DEFAULT_TEI_URLS = (
    'http://100.86.174.112:38080,'
    'http://100.86.174.112:38081,'
    'http://100.79.155.97:38081,'
    'http://100.123.2.95:38081,'
    'http://192.168.1.132:38082,'
    'http://127.0.0.1:38083'
)
DEFAULT_TEI_MAX_BATCH_SIZE = '256,256,256,256,64,64'
DEFAULT_TEI_WORKERS_PER_ENDPOINT = '2,2,2,2,1,1'
DEFAULT_TEI_SCHEDULER_WAVES = 3
VECTOR_DIM = DEFAULT_EMBEDDING_DIM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Stream full BEIR corpora and queries into PostgreSQL with '
            'Snowflake-256 vector/rabitq8 embeddings.'
        )
    )
    parser.add_argument(
        '--admin-dsn',
        default=os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres'),
        help='Admin DSN used to create/connect the target database.',
    )
    parser.add_argument(
        '--database',
        default=DEFAULT_DATABASE,
        help='Target local PostgreSQL database.',
    )
    parser.add_argument(
        '--schema',
        default=DEFAULT_SCHEMA,
        help='Target schema.',
    )
    parser.add_argument(
        '--beir-dir',
        type=Path,
        default=DEFAULT_BEIR_DIR,
        help='BEIR dataset cache directory.',
    )
    parser.add_argument(
        '--datasets',
        default=','.join(BEIR_STANDARD_DATASETS),
        help='Comma-separated BEIR datasets to load.',
    )
    parser.add_argument(
        '--start-at',
        default='',
        help='Skip selected datasets before this dataset name.',
    )
    parser.add_argument(
        '--tei-url',
        default=os.environ.get(
            'BM25V_TEI_URLS',
            os.environ.get('BM25V_TEI_URL', DEFAULT_TEI_URLS),
        ),
        help='Comma-separated TEI endpoint roots or /embed URLs.',
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=0,
        help=(
            'Rows per embedding/insert batch across all TEI endpoints. '
            '0 auto-sizes to sum(TEI max batch sizes) * workers * waves.'
        ),
    )
    parser.add_argument(
        '--tei-workers-per-endpoint',
        default=os.environ.get(
            'BM25V_TEI_WORKERS_PER_ENDPOINT',
            DEFAULT_TEI_WORKERS_PER_ENDPOINT,
        ),
        help=(
            'Concurrent TEI requests per endpoint. Use one integer for all '
            'endpoints, or a comma-separated list matching --tei-url.'
        ),
    )
    parser.add_argument(
        '--tei-max-batch-size',
        default=os.environ.get(
            'BM25V_TEI_MAX_BATCH_SIZE',
            DEFAULT_TEI_MAX_BATCH_SIZE,
        ),
        help=(
            'Maximum TEI request batch size. Use one integer for all '
            'endpoints, or a comma-separated list matching --tei-url.'
        ),
    )
    parser.add_argument(
        '--tei-scheduler-waves',
        type=int,
        default=int(os.environ.get(
            'BM25V_TEI_SCHEDULER_WAVES',
            str(DEFAULT_TEI_SCHEDULER_WAVES),
        )),
        help=(
            'Auto batch-size multiplier. Values above 1 leave enough queued '
            'work for faster TEI workers to pull additional dynamic slots.'
        ),
    )
    parser.add_argument(
        '--max-text-chars',
        type=int,
        default=1536,
        help='Character cap before embedding. 0 keeps full text.',
    )
    parser.add_argument(
        '--progress-every-batches',
        type=int,
        default=20,
        help='Print progress every N committed batches.',
    )
    parser.add_argument(
        '--reset-schema',
        action='store_true',
        help='Drop and recreate the schema before loading.',
    )
    parser.add_argument(
        '--restart-profile',
        action='append',
        default=[],
        help='Profile name or BEIR dataset to delete and reload from scratch.',
    )
    parser.add_argument(
        '--skip-completed',
        action='store_true',
        default=True,
        help='Skip dataset profiles marked completed.',
    )
    parser.add_argument(
        '--max-docs',
        type=int,
        default=0,
        help='Smoke-test cap for corpus rows. 0 means full corpus.',
    )
    parser.add_argument(
        '--max-queries',
        type=int,
        default=0,
        help='Smoke-test cap for query rows. 0 means full queries.',
    )
    return parser.parse_args()


def split_tei_urls(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def resolve_auto_batch_size(args: argparse.Namespace) -> None:
    if args.batch_size > 0:
        return
    if args.tei_scheduler_waves <= 0:
        raise ValueError('--tei-scheduler-waves must be positive')
    urls = split_tei_urls(args.tei_url)
    max_batch_sizes = parse_tei_max_batch_sizes(
        args.tei_max_batch_size,
        len(urls),
    )
    worker_counts = parse_tei_worker_counts(
        args.tei_workers_per_endpoint,
        len(urls),
    )
    args.batch_size = (
        sum(
            max_batch_size * worker_count
            for max_batch_size, worker_count in zip(
                max_batch_sizes,
                worker_counts,
            )
        ) *
        args.tei_scheduler_waves
    )
    print(
        json.dumps({
            'event': 'auto_batch_size',
            'batch_size': args.batch_size,
            'tei_max_batch_sizes': max_batch_sizes,
            'tei_worker_counts': worker_counts,
            'tei_scheduler_waves': args.tei_scheduler_waves,
        }),
        flush=True,
    )


def selected_datasets(datasets_arg: str, start_at: str) -> list[str]:
    datasets = [item.strip() for item in datasets_arg.split(',') if item.strip()]
    unknown = sorted(set(datasets) - set(BEIR_STANDARD_DATASETS))
    if unknown:
        raise ValueError(f'Unknown dataset names: {unknown}')
    if not start_at:
        return datasets
    if start_at not in datasets:
        raise ValueError(f'--start-at dataset not selected: {start_at}')
    return datasets[datasets.index(start_at):]


def target_dsn(admin_dsn: str, database: str) -> str:
    parts = psycopg.conninfo.conninfo_to_dict(admin_dsn)
    parts['dbname'] = database
    return psycopg.conninfo.make_conninfo(**parts)


def ensure_database(admin_dsn: str, database: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                'SELECT 1 FROM pg_database WHERE datname = %s',
                (database,),
            )
            if cur.fetchone():
                return
            statement = sql.SQL(
                'CREATE DATABASE {} TEMPLATE template0'
            ).format(sql.Identifier(database))
            for attempt in range(6):
                try:
                    cur.execute(statement)
                    return
                except psycopg.errors.ObjectInUse:
                    if attempt >= 5:
                        raise
                    time.sleep(0.5 * (attempt + 1))


def ensure_schema(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    *,
    reset_schema: bool,
) -> None:
    cur.execute('CREATE EXTENSION IF NOT EXISTS vector')
    cur.execute('CREATE EXTENSION IF NOT EXISTS vchord CASCADE')
    if reset_schema:
        cur.execute(
            sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
                sql.Identifier(schema_name),
            )
        )
    cur.execute(
        sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
            sql.Identifier(schema_name),
        )
    )
    cur.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {}.datasets (
                dataset_id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                profile text NOT NULL UNIQUE,
                beir_dataset text NOT NULL,
                model_slug text NOT NULL,
                load_kind text NOT NULL,
                status text NOT NULL,
                metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                documents integer NOT NULL DEFAULT 0,
                queries integer NOT NULL DEFAULT 0,
                qrels integer NOT NULL DEFAULT 0,
                vector_dim integer NOT NULL,
                source_vector_dim integer NOT NULL DEFAULT 0,
                started_at timestamptz NOT NULL DEFAULT now(),
                completed_at timestamptz,
                updated_at timestamptz NOT NULL DEFAULT now()
            )
            """
        ).format(sql.Identifier(schema_name))
    )
    cur.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {}.documents (
                dataset_id bigint NOT NULL REFERENCES {}.datasets
                    ON DELETE CASCADE,
                doc_id integer NOT NULL,
                source_doc_id text,
                title text,
                body text,
                year integer,
                category text,
                deleted boolean NOT NULL DEFAULT false,
                embedding vector(256) NOT NULL,
                embedding_rabitq8 rabitq8(256) NOT NULL,
                PRIMARY KEY (dataset_id, doc_id)
            )
            """
        ).format(sql.Identifier(schema_name), sql.Identifier(schema_name))
    )
    cur.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {}.queries (
                dataset_id bigint NOT NULL REFERENCES {}.datasets
                    ON DELETE CASCADE,
                query_id integer NOT NULL,
                name text,
                source_query_id text,
                query_text text,
                embedding vector(256) NOT NULL,
                embedding_rabitq8 rabitq8(256) NOT NULL,
                PRIMARY KEY (dataset_id, query_id)
            )
            """
        ).format(sql.Identifier(schema_name), sql.Identifier(schema_name))
    )
    cur.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {}.qrels (
                dataset_id bigint NOT NULL REFERENCES {}.datasets
                    ON DELETE CASCADE,
                source_query_id text NOT NULL,
                source_doc_id text NOT NULL,
                score real NOT NULL,
                PRIMARY KEY (dataset_id, source_query_id, source_doc_id)
            )
            """
        ).format(sql.Identifier(schema_name), sql.Identifier(schema_name))
    )
    cur.execute(
        sql.SQL(
            """
            CREATE INDEX IF NOT EXISTS bm25v_documents_source_doc_id_idx
            ON {}.documents (dataset_id, source_doc_id)
            """
        ).format(sql.Identifier(schema_name))
    )
    cur.execute(
        sql.SQL(
            """
            CREATE INDEX IF NOT EXISTS bm25v_queries_source_query_id_idx
            ON {}.queries (dataset_id, source_query_id)
            """
        ).format(sql.Identifier(schema_name))
    )


def create_temp_tables(cur: psycopg.Cursor[Any]) -> None:
    cur.execute(
        """
        CREATE TEMP TABLE IF NOT EXISTS bm25v_documents_stage (
            dataset_id bigint,
            doc_id integer,
            source_doc_id text,
            title text,
            body text,
            year integer,
            category text,
            deleted boolean,
            embedding_text text
        ) ON COMMIT PRESERVE ROWS
        """
    )
    cur.execute(
        """
        CREATE TEMP TABLE IF NOT EXISTS bm25v_queries_stage (
            dataset_id bigint,
            query_id integer,
            name text,
            source_query_id text,
            query_text text,
            embedding_text text
        ) ON COMMIT PRESERVE ROWS
        """
    )


def vector_literal(values: list[float]) -> str:
    if len(values) != VECTOR_DIM:
        raise ValueError(
            f'expected vector dimension {VECTOR_DIM}, got {len(values)}'
        )
    return '[' + ','.join(format(float(value), '.9g') for value in values) + ']'


def pg_text(value: Any) -> str:
    if value is None:
        return ''
    return str(value).replace('\x00', '')


def profile_name(dataset: str) -> str:
    return f'beir-{dataset}-snowflake-256-full'


def ensure_dataset_row(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    dataset: str,
) -> tuple[int, str]:
    profile = profile_name(dataset)
    cur.execute(
        sql.SQL(
            """
            INSERT INTO {}.datasets (
                profile,
                beir_dataset,
                model_slug,
                load_kind,
                status,
                vector_dim
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (profile) DO UPDATE
            SET updated_at = now()
            RETURNING dataset_id, status
            """
        ).format(sql.Identifier(schema_name)),
        (
            profile,
            dataset,
            'snowflake-256',
            'full',
            'loading',
            VECTOR_DIM,
        ),
    )
    row = cur.fetchone()
    assert row is not None
    return int(row[0]), str(row[1])


def delete_profile(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    dataset: str,
) -> None:
    cur.execute(
        sql.SQL('DELETE FROM {}.datasets WHERE profile = %s').format(
            sql.Identifier(schema_name),
        ),
        (profile_name(dataset),),
    )


def max_id(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    table: str,
    dataset_id: int,
    id_column: str,
) -> int:
    cur.execute(
        sql.SQL('SELECT coalesce(max({}), 0) FROM {}.{} WHERE dataset_id = %s')
        .format(
            sql.Identifier(id_column),
            sql.Identifier(schema_name),
            sql.Identifier(table),
        ),
        (dataset_id,),
    )
    row = cur.fetchone()
    return int(row[0]) if row else 0


def update_dataset_counts(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    dataset_id: int,
    *,
    documents: int | None = None,
    queries: int | None = None,
    qrels: int | None = None,
    source_vector_dim: int | None = None,
    status: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    assignments = ['updated_at = now()']
    params: list[Any] = []
    if documents is not None:
        assignments.append('documents = %s')
        params.append(documents)
    if queries is not None:
        assignments.append('queries = %s')
        params.append(queries)
    if qrels is not None:
        assignments.append('qrels = %s')
        params.append(qrels)
    if source_vector_dim is not None:
        assignments.append('source_vector_dim = %s')
        params.append(source_vector_dim)
    if status is not None:
        assignments.append('status = %s')
        params.append(status)
        if status == 'completed':
            assignments.append('completed_at = now()')
    if metadata is not None:
        assignments.append('metadata = %s::jsonb')
        params.append(json.dumps(metadata))
    params.append(dataset_id)
    cur.execute(
        sql.SQL('UPDATE {}.datasets SET ' + ', '.join(assignments) +
                ' WHERE dataset_id = %s').format(sql.Identifier(schema_name)),
        params,
    )


def count_existing_qrels(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    dataset_id: int,
) -> int:
    cur.execute(
        sql.SQL('SELECT count(*) FROM {}.qrels WHERE dataset_id = %s').format(
            sql.Identifier(schema_name),
        ),
        (dataset_id,),
    )
    row = cur.fetchone()
    return int(row[0]) if row else 0


def load_qrels(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    dataset_id: int,
    dataset_dir: Path,
) -> int:
    if count_existing_qrels(cur, schema_name, dataset_id) > 0:
        return count_existing_qrels(cur, schema_name, dataset_id)
    qrels = read_beir_qrels(dataset_dir, 'test')
    rows = [
        (dataset_id, pg_text(query_id), pg_text(corpus_id), float(score))
        for query_id, corpus_scores in qrels.items()
        for corpus_id, score in corpus_scores.items()
    ]
    cur.executemany(
        sql.SQL(
            """
            INSERT INTO {}.qrels (
                dataset_id,
                source_query_id,
                source_doc_id,
                score
            )
            VALUES (%s, %s, %s, %s)
            ON CONFLICT DO NOTHING
            """
        ).format(sql.Identifier(schema_name)),
        rows,
    )
    return len(rows)


def copy_stage(
    cur: psycopg.Cursor[Any],
    table_name: str,
    columns: list[str],
    rows: list[tuple[Any, ...]],
) -> None:
    cur.execute(sql.SQL('TRUNCATE {}').format(sql.Identifier(table_name)))
    if not rows:
        return
    statement = sql.SQL('COPY {} ({}) FROM STDIN').format(
        sql.Identifier(table_name),
        sql.SQL(', ').join(sql.Identifier(column) for column in columns),
    )
    with cur.copy(statement) as copy:
        for row in rows:
            copy.write_row(row)


def insert_document_stage(
    cur: psycopg.Cursor[Any],
    schema_name: str,
) -> None:
    cur.execute(
        sql.SQL(
            """
            INSERT INTO {}.documents (
                dataset_id,
                doc_id,
                source_doc_id,
                title,
                body,
                year,
                category,
                deleted,
                embedding,
                embedding_rabitq8
            )
            SELECT
                dataset_id,
                doc_id,
                source_doc_id,
                title,
                body,
                year,
                category,
                deleted,
                embedding_text::vector,
                quantize_to_rabitq8(embedding_text::vector)
            FROM bm25v_documents_stage
            ON CONFLICT DO NOTHING
            """
        ).format(sql.Identifier(schema_name))
    )


def insert_query_stage(
    cur: psycopg.Cursor[Any],
    schema_name: str,
) -> None:
    cur.execute(
        sql.SQL(
            """
            INSERT INTO {}.queries (
                dataset_id,
                query_id,
                name,
                source_query_id,
                query_text,
                embedding,
                embedding_rabitq8
            )
            SELECT
                dataset_id,
                query_id,
                name,
                source_query_id,
                query_text,
                embedding_text::vector,
                quantize_to_rabitq8(embedding_text::vector)
            FROM bm25v_queries_stage
            ON CONFLICT DO NOTHING
            """
        ).format(sql.Identifier(schema_name))
    )


def iter_jsonl_rows(
    path: Path,
    *,
    skip_rows: int,
    max_rows: int,
) -> Any:
    with path.open('r', encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            if max_rows > 0 and line_no > max_rows:
                break
            if line_no <= skip_rows:
                continue
            if not line.strip():
                continue
            yield line_no, json.loads(line)


def load_documents(
    conn: psycopg.Connection[Any],
    schema_name: str,
    dataset_id: int,
    dataset: str,
    dataset_dir: Path,
    model: Any,
    args: argparse.Namespace,
) -> int:
    with conn.cursor() as cur:
        start_doc_id = max_id(
            cur,
            schema_name,
            'documents',
            dataset_id,
            'doc_id',
        )
    path = dataset_dir / 'corpus.jsonl'
    batch_rows: list[tuple[int, dict[str, Any], str, str]] = []
    batch_texts: list[str] = []
    batches = 0
    docs_done = start_doc_id

    def submit_current(
        encoder: ThreadPoolExecutor,
    ) -> tuple[
        list[tuple[int, dict[str, Any], str, str]],
        Future[list[list[float]]],
    ]:
        nonlocal batch_rows, batch_texts
        rows = batch_rows
        texts = batch_texts
        batch_rows = []
        batch_texts = []
        return (
            rows,
            encoder.submit(
                encode_texts,
                model,
                texts,
                args.batch_size,
                VECTOR_DIM,
            ),
        )

    def commit_encoded(
        rows: list[tuple[int, dict[str, Any], str, str]],
        future: Future[list[list[float]]],
    ) -> None:
        nonlocal batches, docs_done
        if not rows:
            return
        vectors = future.result()
        stage_rows = []
        for (doc_id, row, title, body), vector in zip(rows, vectors):
            stage_rows.append(
                (
                    dataset_id,
                    doc_id,
                    pg_text(row.get('_id')),
                    pg_text(title),
                    pg_text(body),
                    2020 + (doc_id % 5),
                    f'beir:{dataset}',
                    False,
                    vector_literal(vector),
                )
            )
        with conn.cursor() as cur:
            copy_stage(
                cur,
                'bm25v_documents_stage',
                [
                    'dataset_id',
                    'doc_id',
                    'source_doc_id',
                    'title',
                    'body',
                    'year',
                    'category',
                    'deleted',
                    'embedding_text',
                ],
                stage_rows,
            )
            insert_document_stage(cur, schema_name)
            docs_done = max(docs_done, rows[-1][0])
            update_dataset_counts(
                cur,
                schema_name,
                dataset_id,
                documents=docs_done,
                source_vector_dim=getattr(model, 'source_vector_dim', 0),
            )
        conn.commit()
        batches += 1
        if args.progress_every_batches and (
            batches % args.progress_every_batches == 0
        ):
            print(
                f'{dataset}: documents committed through doc_id={docs_done}',
                file=sys.stderr,
                flush=True,
            )

    pending: tuple[
        list[tuple[int, dict[str, Any], str, str]],
        Future[list[list[float]]],
    ] | None = None

    with ThreadPoolExecutor(max_workers=1) as encoder:
        for doc_id, row in iter_jsonl_rows(
            path,
            skip_rows=start_doc_id,
            max_rows=args.max_docs,
        ):
            title, body = oracle.combine_beir_text(row)
            text = maybe_truncate_text(
                f'{title}\n{body}'.strip(),
                args.max_text_chars,
            )
            batch_rows.append((doc_id, row, title, body))
            batch_texts.append(text)
            if len(batch_rows) < args.batch_size:
                continue
            if pending is None:
                pending = submit_current(encoder)
                continue
            previous = pending
            pending = submit_current(encoder)
            commit_encoded(*previous)
        if batch_rows:
            if pending is None:
                pending = submit_current(encoder)
            else:
                previous = pending
                pending = submit_current(encoder)
                commit_encoded(*previous)
        if pending is not None:
            commit_encoded(*pending)
    return docs_done


def load_queries(
    conn: psycopg.Connection[Any],
    schema_name: str,
    dataset_id: int,
    dataset: str,
    dataset_dir: Path,
    model: Any,
    args: argparse.Namespace,
) -> int:
    with conn.cursor() as cur:
        start_query_id = max_id(
            cur,
            schema_name,
            'queries',
            dataset_id,
            'query_id',
        )
    path = dataset_dir / 'queries.jsonl'
    batch_rows: list[tuple[int, dict[str, Any], str]] = []
    batch_texts: list[str] = []
    batches = 0
    queries_done = start_query_id

    def submit_current(
        encoder: ThreadPoolExecutor,
    ) -> tuple[list[tuple[int, dict[str, Any], str]], Future[list[list[float]]]]:
        nonlocal batch_rows, batch_texts
        rows = batch_rows
        texts = batch_texts
        batch_rows = []
        batch_texts = []
        return (
            rows,
            encoder.submit(
                encode_texts,
                model,
                texts,
                args.batch_size,
                VECTOR_DIM,
            ),
        )

    def commit_encoded(
        rows: list[tuple[int, dict[str, Any], str]],
        future: Future[list[list[float]]],
    ) -> None:
        nonlocal batches, queries_done
        if not rows:
            return
        vectors = future.result()
        stage_rows = []
        for (query_id, row, text), vector in zip(rows, vectors):
            stage_rows.append(
                (
                    dataset_id,
                    query_id,
                    f'beir_{dataset}_{query_id}',
                    pg_text(row.get('_id')),
                    pg_text(text),
                    vector_literal(vector),
                )
            )
        with conn.cursor() as cur:
            copy_stage(
                cur,
                'bm25v_queries_stage',
                [
                    'dataset_id',
                    'query_id',
                    'name',
                    'source_query_id',
                    'query_text',
                    'embedding_text',
                ],
                stage_rows,
            )
            insert_query_stage(cur, schema_name)
            queries_done = max(queries_done, rows[-1][0])
            update_dataset_counts(
                cur,
                schema_name,
                dataset_id,
                queries=queries_done,
                source_vector_dim=getattr(model, 'source_vector_dim', 0),
            )
        conn.commit()
        batches += 1
        if args.progress_every_batches and (
            batches % args.progress_every_batches == 0
        ):
            print(
                f'{dataset}: queries committed through query_id={queries_done}',
                file=sys.stderr,
                flush=True,
            )

    pending: tuple[
        list[tuple[int, dict[str, Any], str]],
        Future[list[list[float]]],
    ] | None = None

    with ThreadPoolExecutor(max_workers=1) as encoder:
        for query_id, row in iter_jsonl_rows(
            path,
            skip_rows=start_query_id,
            max_rows=args.max_queries,
        ):
            text = maybe_truncate_text(
                str(row.get('text') or '').strip(),
                args.max_text_chars,
            )
            batch_rows.append((query_id, row, text))
            batch_texts.append(f'{DEFAULT_QUERY_PREFIX}{text}')
            if len(batch_rows) < args.batch_size:
                continue
            if pending is None:
                pending = submit_current(encoder)
                continue
            previous = pending
            pending = submit_current(encoder)
            commit_encoded(*previous)
        if batch_rows:
            if pending is None:
                pending = submit_current(encoder)
            else:
                previous = pending
                pending = submit_current(encoder)
                commit_encoded(*previous)
        if pending is not None:
            commit_encoded(*pending)
    return queries_done


def build_model(args: argparse.Namespace) -> Any:
    backend_args = argparse.Namespace(
        embedding_backend='tei',
        tei_url=args.tei_url,
        tei_timeout_seconds=120.0,
        tei_retries=5,
        tei_workers_per_endpoint=args.tei_workers_per_endpoint,
        tei_max_batch_size=args.tei_max_batch_size,
    )
    return load_embedding_backend(
        backend_args,
        DEFAULT_EMBEDDING_MODEL,
        'cpu',
    )


def run_dataset(
    conn: psycopg.Connection[Any],
    schema_name: str,
    dataset: str,
    args: argparse.Namespace,
) -> None:
    started = time.perf_counter()
    dataset_dir = download_and_unpack_dataset(dataset, args.beir_dir)
    if dataset == 'cqadupstack':
        merge_cqadupstack(dataset_dir)
    with conn.cursor() as cur:
        if dataset in args.restart_profile or profile_name(dataset) in args.restart_profile:
            delete_profile(cur, schema_name, dataset)
            conn.commit()
        dataset_id, status = ensure_dataset_row(cur, schema_name, dataset)
        create_temp_tables(cur)
        conn.commit()
        if args.skip_completed and status == 'completed':
            print(f'{dataset}: skip completed profile', flush=True)
            return
        qrels_count = load_qrels(cur, schema_name, dataset_id, dataset_dir)
        update_dataset_counts(cur, schema_name, dataset_id, qrels=qrels_count)
        conn.commit()

    model = build_model(args)
    print(f'{dataset}: loading documents', flush=True)
    doc_count = load_documents(
        conn,
        schema_name,
        dataset_id,
        dataset,
        dataset_dir,
        model,
        args,
    )
    print(f'{dataset}: loading queries', flush=True)
    query_count = load_queries(
        conn,
        schema_name,
        dataset_id,
        dataset,
        dataset_dir,
        model,
        args,
    )
    metadata = {
        'embedding_backend': 'tei',
        'embedding_model': DEFAULT_EMBEDDING_MODEL,
        'embedding_dim': VECTOR_DIM,
        'source_vector_dim': getattr(model, 'source_vector_dim', 0),
        'tei_url': args.tei_url,
        'document_prefix': '',
        'query_prefix': DEFAULT_QUERY_PREFIX,
        'max_text_chars': args.max_text_chars,
        'beir_dir': str(dataset_dir),
        'max_docs': args.max_docs,
        'max_queries': args.max_queries,
    }
    with conn.cursor() as cur:
        update_dataset_counts(
            cur,
            schema_name,
            dataset_id,
            documents=doc_count,
            queries=query_count,
            source_vector_dim=getattr(model, 'source_vector_dim', 0),
            status='completed',
            metadata=metadata,
        )
    conn.commit()
    elapsed = time.perf_counter() - started
    print(
        json.dumps({
            'dataset': dataset,
            'profile': profile_name(dataset),
            'documents': doc_count,
            'queries': query_count,
            'elapsed_seconds': round(elapsed, 1),
        }),
        flush=True,
    )


def main() -> None:
    args = parse_args()
    resolve_auto_batch_size(args)
    ensure_database(args.admin_dsn, args.database)
    dsn = target_dsn(args.admin_dsn, args.database)
    datasets = selected_datasets(args.datasets, args.start_at)
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            ensure_schema(cur, args.schema, reset_schema=args.reset_schema)
        conn.commit()
        for dataset in datasets:
            print(f'=== {dataset} ===', flush=True)
            run_dataset(conn, args.schema, dataset, args)


if __name__ == '__main__':
    main()
