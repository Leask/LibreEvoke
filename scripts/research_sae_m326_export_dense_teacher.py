#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    load_qrels,
    load_rows,
)
from research_sae_m1030_direct_posting_objective import split_query_ids
from research_sae_m1050_broad_atom_posting_terms import normalize_qrel_doc_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Export exact dense teacher top-k rankings from the local '
            'ii42_beir15 PostgreSQL schema for the M323/M326 heldout split.'
        ),
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='ii42_beir15')
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1050)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--split', choices=('heldout', 'train', 'all'),
                        default='heldout')
    parser.add_argument('--top-k', type=int, default=300)
    return parser.parse_args()


def table_suffix(dataset: str) -> str:
    return dataset.replace('-', '_')


def normalize_doc_id(dataset: str, doc_id: Any) -> str:
    value = str(doc_id)
    prefix = f'beir15:{dataset}:d:'
    if value.startswith(prefix):
        return value[len(prefix):]
    return value


def db_query_id_candidates(dataset: str, query_id: str) -> list[str]:
    prefix = f'beir15:{dataset}:q:'
    if query_id.startswith(prefix):
        return [query_id, query_id[len(prefix):]]
    return [f'{prefix}{query_id}', query_id]


def load_split_query_ids(
    dataset: str,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    root = args.datasets_root / dataset
    doc_rows = load_rows(root / 'documents.input.jsonl')
    qrels = normalize_qrel_doc_ids(load_qrels(root / 'quality_qrels.json'),
                                  doc_rows)
    query_rows_all = load_rows(root / 'queries.input.jsonl')
    query_rows = [
        row for row in query_rows_all
        if str(row.get('id')) in set(qrels)
    ]
    query_ids = [str(row.get('id')) for row in query_rows]
    train_ids, heldout_ids = split_query_ids(
        query_ids,
        fraction=args.train_query_fraction,
        seed=args.seed + len(dataset),
    )
    if args.split == 'heldout':
        selected = heldout_ids
    elif args.split == 'train':
        selected = train_ids
    else:
        selected = query_ids
    return {
        'query_ids': selected,
        'all_query_count': len(query_ids),
        'train_query_count': len(train_ids),
        'heldout_query_count': len(heldout_ids),
        'doc_count': len(doc_rows),
    }


def disable_approximate_paths(cur: psycopg.Cursor[Any]) -> None:
    # Dense teacher labels must be exact. Previous diagnostics showed local
    # VectorChord halfvec index results can diverge from exact scan results on
    # this surface, so teacher export deliberately disables index paths.
    cur.execute('set enable_indexscan = off')
    cur.execute('set enable_bitmapscan = off')
    cur.execute('set enable_indexonlyscan = off')
    cur.execute('set max_parallel_workers_per_gather = 0')


def dense_query_sql(schema: str, dataset: str) -> sql.Composed:
    table_name = f'docs_{table_suffix(dataset)}'
    return sql.SQL(
        '''
        with q as (
            select embedding
            from {schema}.queries
            where dataset = %s and query_id = %s
        )
        select
            d.doc_id,
            (1.0 - (d.embedding <=> q.embedding))::float8 as score
        from {schema}.{docs_table} as d
        cross join q
        where d.embedding is not null
        order by d.embedding <=> q.embedding, d.doc_id
        limit %s
        '''
    ).format(
        schema=sql.Identifier(schema),
        docs_table=sql.Identifier(table_name),
    )


def export_dataset(
    conn: psycopg.Connection[Any],
    dataset: str,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    split = load_split_query_ids(dataset, args=args)
    query_ids = list(split['query_ids'])
    rankings: dict[str, list[dict[str, float | int | str]]] = {}
    query = dense_query_sql(args.schema, dataset)
    lookup_misses = 0
    with conn.cursor() as cur:
        disable_approximate_paths(cur)
        for index, query_id in enumerate(query_ids, start=1):
            rows = []
            for db_query_id in db_query_id_candidates(dataset, query_id):
                cur.execute(query, (dataset, db_query_id, args.top_k))
                rows = cur.fetchall()
                if rows:
                    break
            if not rows:
                lookup_misses += 1
            rankings[query_id] = [
                {
                    'doc_id': normalize_doc_id(dataset, doc_id),
                    'rank': rank,
                    'score': float(score),
                }
                for rank, (doc_id, score) in enumerate(rows, start=1)
            ]
            if index % 50 == 0 or index == len(query_ids):
                print(
                    f'[m326-export] {dataset} {index}/{len(query_ids)}',
                    flush=True,
                )
    return {
        'doc_count': split['doc_count'],
        'all_query_count': split['all_query_count'],
        'train_query_count': split['train_query_count'],
        'heldout_query_count': split['heldout_query_count'],
        'exported_query_count': len(query_ids),
        'db_query_lookup_misses': lookup_misses,
        'rankings': rankings,
    }


def main() -> int:
    args = parse_args()
    payload: dict[str, Any] = {
        'schema': 'ii42_m326_dense_teacher_rankings_v1',
        'config': {
            'dsn': args.dsn,
            'schema': args.schema,
            'datasets_root': str(args.datasets_root),
            'datasets': list(args.dataset),
            'seed': args.seed,
            'train_query_fraction': args.train_query_fraction,
            'split': args.split,
            'top_k': args.top_k,
            'exact_scan': True,
        },
        'datasets': {},
    }
    with psycopg.connect(args.dsn, autocommit=True) as conn:
        for dataset in args.dataset:
            payload['datasets'][dataset] = export_dataset(
                conn,
                dataset,
                args=args,
            )
    write_json(args.output_json, payload)
    print(f'[m326-export] wrote {args.output_json}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
