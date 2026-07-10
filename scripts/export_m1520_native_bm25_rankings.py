#!/usr/bin/env python3
"""Export ordered BM25 candidates from the existing II42 native index."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ii42_plain_query import plain_text_to_raw_terms  # noqa: E402


SCHEMA = 'm1520_native_bm25_rankings_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--query-limit', type=int, default=0)
    return parser.parse_args()


def qident(value: str) -> sql.Identifier:
    return sql.Identifier(value)


def dataset_relations(
    conn: psycopg.Connection[Any],
    base_schema: str,
    datasets: list[str],
) -> dict[str, tuple[str, str]]:
    rows = conn.execute(
        sql.SQL("""
            SELECT dataset, table_name
            FROM {}.dataset_manifest
            WHERE dataset = ANY(%s)
              AND status = 'indexed'
        """).format(qident(base_schema)),
        (datasets,),
    ).fetchall()
    result = {
        str(dataset): (
            str(table_name),
            f'{table_name}_bm25_idx',
        )
        for dataset, table_name in rows
    }
    missing = sorted(set(datasets) - set(result))
    if missing:
        raise ValueError(f'datasets are not indexed: {missing}')
    return result


def load_queries(
    conn: psycopg.Connection[Any],
    base_schema: str,
    dataset: str,
    limit: int,
) -> list[tuple[str, str]]:
    limit_clause = sql.SQL(' LIMIT %s') if limit > 0 else sql.SQL('')
    parameters: tuple[Any, ...] = (dataset, limit) if limit > 0 else (dataset,)
    rows = conn.execute(
        sql.SQL("""
            SELECT query_id, text_content
            FROM {}.queries
            WHERE dataset = %s
            ORDER BY query_id
        """).format(qident(base_schema))
        + limit_clause,
        parameters,
    ).fetchall()
    return [(str(query_id), str(text)) for query_id, text in rows]


def query_bm25(
    conn: psycopg.Connection[Any],
    *,
    base_schema: str,
    doc_table: str,
    index_name: str,
    query_text: str,
    candidate_k: int,
) -> tuple[list[str], list[float]]:
    rows = conn.execute(
        sql.SQL("""
            SELECT d.doc_id, c.raw_value
            FROM ii42_hybrid_bm25_candidates(
                'bm25',
                {}::regclass,
                %s,
                1.0,
                %s,
                'identity'
            ) AS c
            JOIN {}.{} AS d ON d.ctid = c.ctid
            WHERE c.raw_value > 0.0
            ORDER BY c.source_rank
        """).format(
            sql.Literal(f'{base_schema}.{index_name}'),
            qident(base_schema),
            qident(doc_table),
        ),
        (plain_text_to_raw_terms(query_text), candidate_k),
    ).fetchall()
    return (
        [str(doc_id) for doc_id, _score in rows],
        [float(score) for _doc_id, score in rows],
    )


def ranking_payload(
    query_id: str,
    doc_ids: list[str],
    scores: list[float],
) -> dict[str, Any]:
    if len(doc_ids) != len(scores):
        raise ValueError('doc_ids and scores length mismatch')
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError(f'duplicate BM25 candidates for {query_id}')
    return {
        'query_id': query_id,
        'doc_ids': doc_ids,
        'scores': scores,
    }


def relation_signature(
    conn: psycopg.Connection[Any],
    relation: str,
) -> dict[str, Any]:
    row = conn.execute(
        """
            SELECT c.oid, c.relfilenode, c.reltuples::bigint
            FROM pg_class AS c
            WHERE c.oid = %s::regclass
        """,
        (relation,),
    ).fetchone()
    if row is None:
        raise ValueError(f'missing relation: {relation}')
    return {
        'relation': relation,
        'oid': int(row[0]),
        'relfilenode': int(row[1]),
        'estimated_rows': int(row[2]),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def export_dataset(
    conn: psycopg.Connection[Any],
    *,
    base_schema: str,
    dataset: str,
    doc_table: str,
    index_name: str,
    output_root: Path,
    candidate_k: int,
    query_limit: int,
) -> dict[str, Any]:
    started = time.monotonic()
    queries = load_queries(conn, base_schema, dataset, query_limit)
    output_dir = output_root / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / 'bm25_rankings.jsonl'
    temporary = output.with_suffix('.jsonl.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        for query_id, query_text in queries:
            doc_ids, scores = query_bm25(
                conn,
                base_schema=base_schema,
                doc_table=doc_table,
                index_name=index_name,
                query_text=query_text,
                candidate_k=candidate_k,
            )
            handle.write(
                json.dumps(
                    ranking_payload(query_id, doc_ids, scores),
                    sort_keys=True,
                )
                + '\n'
            )
    temporary.replace(output)
    manifest = {
        'schema': SCHEMA,
        'dataset': dataset,
        'base_schema': base_schema,
        'candidate_k': candidate_k,
        'query_count': len(queries),
        'query_limit': query_limit,
        'qrels_used': False,
        'elapsed_seconds': time.monotonic() - started,
        'documents': relation_signature(
            conn,
            f'{base_schema}.{doc_table}',
        ),
        'index': relation_signature(
            conn,
            f'{base_schema}.{index_name}',
        ),
        'output': {
            'path': str(output.resolve()),
            'size': output.stat().st_size,
            'sha256': sha256(output),
        },
    }
    manifest_path = output_dir / 'bm25_rankings.manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return manifest


def main() -> None:
    args = parse_args()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    with psycopg.connect(args.dsn) as conn:
        relations = dataset_relations(
            conn,
            args.base_schema,
            args.datasets,
        )
        manifests = [
            export_dataset(
                conn,
                base_schema=args.base_schema,
                dataset=dataset,
                doc_table=relations[dataset][0],
                index_name=relations[dataset][1],
                output_root=args.output_root,
                candidate_k=args.candidate_k,
                query_limit=args.query_limit,
            )
            for dataset in args.datasets
        ]
    print(json.dumps(manifests, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
