#!/usr/bin/env python3
"""Export BM25v Snowflake fixtures from the local PostgreSQL full store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import psycopg


DEFAULT_DSN = 'dbname=bm25v_snowflake_full'
DEFAULT_SCHEMA = 'bm25v'
DEFAULT_OUTPUT_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/'
    'bm25v_snowflake_pg_export',
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export qrels-aware BM25v fixtures from PostgreSQL.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--schema', default=DEFAULT_SCHEMA)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--docs-limit', type=int, default=5000)
    parser.add_argument('--query-limit', type=int, default=100)
    parser.add_argument(
        '--top-k',
        type=int,
        default=10,
        help='Top-k value written into exported query rows.',
    )
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument(
        '--allow-loading',
        action='store_true',
        help='Allow exporting datasets that are still loading.',
    )
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def vector_values(value: str) -> list[float]:
    return [float(item) for item in json.loads(value)]


def write_jsonl_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, separators=(',', ':')) + '\n')


def profile_name(dataset: str) -> str:
    return f'beir-{dataset}-snowflake-256-full'


def fixture_name(dataset: str) -> str:
    return f'beir-{dataset}-snowflake-256'


def dataset_row(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset: str,
    allow_loading: bool,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT dataset_id, status, documents, queries, qrels,
                   vector_dim, source_vector_dim
            FROM {schema}.datasets
            WHERE profile = %s
            """,
            (profile_name(dataset),),
        )
        row = cur.fetchone()
    if row is None:
        raise ValueError(f'missing dataset profile: {profile_name(dataset)}')
    status = str(row[1])
    if status != 'completed' and not allow_loading:
        raise ValueError(
            f'{profile_name(dataset)} status is {status}; pass '
            '--allow-loading to export it anyway'
        )
    return {
        'dataset_id': int(row[0]),
        'status': status,
        'documents': int(row[2]),
        'queries': int(row[3]),
        'qrels': int(row[4]),
        'vector_dim': int(row[5]),
        'source_vector_dim': int(row[6]),
    }


def selected_queries(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset_id: int,
    query_limit: int,
    top_k: int,
) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT q.query_id, q.name, q.source_query_id, q.query_text,
                   q.embedding::text
            FROM {schema}.queries q
            WHERE q.dataset_id = %s
              AND EXISTS (
                  SELECT 1
                  FROM {schema}.qrels r
                  WHERE r.dataset_id = q.dataset_id
                    AND r.source_query_id = q.source_query_id
                    AND r.score > 0
              )
            ORDER BY query_id
            LIMIT %s
            """,
            (dataset_id, query_limit),
        )
        rows = cur.fetchall()
    return [
        {
            'query_id': int(row[0]),
            'name': str(row[1]),
            'source_query_id': str(row[2]),
            'query_text': str(row[3] or ''),
            'query_vector': vector_values(str(row[4])),
            'title_weight': 1.5,
            'body_weight': 1.0,
            'bm25_weight': 1.0,
            'vector_weight': 1.0,
            'k': top_k,
        }
        for row in rows
    ]


def positive_doc_ids(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset_id: int,
    query_ids: list[str],
) -> list[str]:
    if not query_ids:
        return []
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT DISTINCT source_doc_id
            FROM {schema}.qrels
            WHERE dataset_id = %s
              AND source_query_id = ANY(%s)
              AND score > 0
            ORDER BY source_doc_id
            """,
            (dataset_id, query_ids),
        )
        return [str(row[0]) for row in cur.fetchall()]


def selected_documents(
    conn: psycopg.Connection[Any],
    schema: str,
    dataset_id: int,
    positive_ids: list[str],
    docs_limit: int,
) -> list[dict[str, Any]]:
    rows: list[Any] = []
    if positive_ids:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT doc_id, source_doc_id, title, body, embedding::text,
                       year, category, deleted
                FROM {schema}.documents
                WHERE dataset_id = %s
                  AND source_doc_id = ANY(%s)
                ORDER BY doc_id
                """,
                (dataset_id, positive_ids),
            )
            rows.extend(cur.fetchall())
    remaining = max(0, docs_limit - len(rows))
    if remaining > 0:
        with conn.cursor() as cur:
            if positive_ids:
                cur.execute(
                    f"""
                    SELECT doc_id, source_doc_id, title, body, embedding::text,
                           year, category, deleted
                    FROM {schema}.documents
                    WHERE dataset_id = %s
                      AND NOT (source_doc_id = ANY(%s))
                    ORDER BY doc_id
                    LIMIT %s
                    """,
                    (dataset_id, positive_ids, remaining),
                )
            else:
                cur.execute(
                    f"""
                    SELECT doc_id, source_doc_id, title, body, embedding::text,
                           year, category, deleted
                    FROM {schema}.documents
                    WHERE dataset_id = %s
                    ORDER BY doc_id
                    LIMIT %s
                    """,
                    (dataset_id, remaining),
                )
            rows.extend(cur.fetchall())
    rows = rows[:docs_limit]
    return [
        {
            'doc_id': index,
            'source_doc_id': str(row[1]),
            'title': str(row[2] or ''),
            'body': str(row[3] or ''),
            'vector': vector_values(str(row[4])),
            'year': int(row[5]) if row[5] is not None else 2020,
            'category': str(row[6] or ''),
            'deleted': bool(row[7]),
        }
        for index, row in enumerate(rows, start=1)
    ]


def export_dataset(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    dataset_info = dataset_row(conn, args.schema, dataset, args.allow_loading)
    queries = selected_queries(
        conn,
        args.schema,
        dataset_info['dataset_id'],
        args.query_limit,
        args.top_k,
    )
    source_query_ids = [row['source_query_id'] for row in queries]
    positive_ids = positive_doc_ids(
        conn,
        args.schema,
        dataset_info['dataset_id'],
        source_query_ids,
    )
    docs = selected_documents(
        conn,
        args.schema,
        dataset_info['dataset_id'],
        positive_ids,
        args.docs_limit,
    )

    output_dir = args.output_root / fixture_name(dataset)
    docs_path = output_dir / 'docs.jsonl'
    queries_path = output_dir / 'queries.jsonl'
    metadata_path = output_dir / 'metadata.json'
    if not args.overwrite and (
        docs_path.exists() or queries_path.exists() or metadata_path.exists()
    ):
        raise FileExistsError(
            f'{output_dir} already exists; pass --overwrite to replace it'
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    with docs_path.open('w', encoding='utf-8') as handle:
        for row in docs:
            write_jsonl_row(handle, row)
    with queries_path.open('w', encoding='utf-8') as handle:
        for row in queries:
            write_jsonl_row(handle, row)
    metadata = {
        'profile': {
            'name': fixture_name(dataset),
            'family': 'beir-hybrid',
            'beir_dataset': dataset,
            'embedding_model': 'Snowflake/snowflake-arctic-embed-m-v2.0',
            'embedding_dim': 256,
            'document_prefix': '',
            'query_prefix': 'query: ',
        },
        'prepared_at_source': args.dsn,
        'embedding_backend': 'postgresql-full-store',
        'embedding_model': 'Snowflake/snowflake-arctic-embed-m-v2.0',
        'embedding_dim': 256,
        'source_vector_dim': dataset_info['source_vector_dim'],
        'document_prefix': '',
        'query_prefix': 'query: ',
        'qrels_aware': True,
        'qrels_coverage': {
            'full_corpus_documents': dataset_info['documents'],
            'full_queries': dataset_info['queries'],
            'selected_positive_documents': len(positive_ids),
            'selected_queries': len(queries),
            'selected_documents': len(docs),
            'requested_documents': args.docs_limit,
            'requested_queries': args.query_limit,
        },
        'documents': len(docs),
        'queries': len(queries),
        'vector_dim': 256,
        'vector_metric': 'cosine',
        'docs_path': str(docs_path),
        'queries_path': str(queries_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', 'utf-8')
    return metadata


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    results = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in split_csv(args.datasets):
            metadata = export_dataset(conn, args, dataset)
            results.append({
                'dataset': dataset,
                'documents': metadata['documents'],
                'queries': metadata['queries'],
            })
            print(json.dumps(results[-1]), flush=True)
    print(json.dumps({'exported': results}, indent=2))


if __name__ == '__main__':
    main()
