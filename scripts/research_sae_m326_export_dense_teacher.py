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
            'Export dense top-k rankings from the local ii42_beir15 '
            'PostgreSQL schema for M323/M326 surfaces. exact-teacher mode '
            'is ground truth; ann-candidate mode is fast VectorChord cache.'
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
    parser.add_argument(
        '--mode',
        choices=('exact-teacher', 'ann-candidate'),
        default='exact-teacher',
        help=(
            'exact-teacher disables approximate index paths and exports exact '
            'labels. ann-candidate uses VectorChord KNN index paths and is '
            'suitable only for fast candidate/baseline caches.'
        ),
    )
    parser.add_argument(
        '--vector-probes',
        type=int,
        default=None,
        help=(
            'Override vchordrq.probes for ann-candidate mode. By default the '
            'dataset_manifest value is used when present; otherwise probes is '
            'reset, which is required for small no-list VectorChord indexes.'
        ),
    )
    parser.add_argument(
        '--skip-plan-guard',
        action='store_true',
        help='Do not verify that ann-candidate mode uses the VectorChord index.',
    )
    parser.add_argument(
        '--force-ann-without-probes',
        action='store_true',
        help=(
            'Force VectorChord usage even when dataset_manifest has no '
            'vector_probes. This is for debugging only; small no-list '
            'VectorChord indexes have shown poor exact-overlap locally.'
        ),
    )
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


def enable_ann_paths(cur: psycopg.Cursor[Any]) -> None:
    cur.execute('reset enable_indexscan')
    cur.execute('reset enable_bitmapscan')
    cur.execute('reset enable_indexonlyscan')
    cur.execute('reset enable_seqscan')
    cur.execute('reset max_parallel_workers_per_gather')


def dataset_vector_probes(
    cur: psycopg.Cursor[Any],
    schema: str,
    dataset: str,
) -> int | None:
    manifest = f'{schema}.dataset_manifest'
    cur.execute('select to_regclass(%s)', (manifest,))
    if cur.fetchone()[0] is None:
        return None
    cur.execute(
        sql.SQL('select vector_probes from {}.dataset_manifest '
                'where dataset = %s').format(sql.Identifier(schema)),
        (dataset,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    return row[0]


def resolve_vector_probes(
    cur: psycopg.Cursor[Any],
    dataset: str,
    *,
    args: argparse.Namespace,
) -> int | None:
    probes = args.vector_probes
    if probes is None:
        probes = dataset_vector_probes(cur, args.schema, dataset)
    return probes


def set_vector_probes(
    cur: psycopg.Cursor[Any],
    probes: int | None,
) -> None:
    if probes is None:
        cur.execute('reset vchordrq.probes')
    else:
        cur.execute('select set_config(%s, %s, false)',
                    ('vchordrq.probes', str(probes)))


def configure_ann_paths(
    cur: psycopg.Cursor[Any],
    dataset: str,
    *,
    args: argparse.Namespace,
) -> int | None:
    enable_ann_paths(cur)
    probes = resolve_vector_probes(cur, dataset, args=args)
    set_vector_probes(cur, probes)
    return probes


def should_use_ann_index(
    *,
    args: argparse.Namespace,
    vector_probes: int | None,
) -> bool:
    if args.mode != 'ann-candidate':
        return False
    return vector_probes is not None or args.force_ann_without_probes


def query_embedding_sql(schema: str) -> sql.Composed:
    return sql.SQL(
        '''
        select embedding::text
        from {schema}.queries
        where dataset = %s and query_id = %s
        limit 1
        '''
    ).format(schema=sql.Identifier(schema))


def exact_dense_query_sql(schema: str, dataset: str) -> sql.Composed:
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


def ann_dense_query_sql(schema: str, dataset: str) -> sql.Composed:
    table_name = f'docs_{table_suffix(dataset)}'
    return sql.SQL(
        '''
        select
            d.doc_id,
            (1.0 - (d.embedding <=> %s::halfvec))::float8 as score
        from {schema}.{docs_table} as d
        where d.embedding is not null
        order by d.embedding <=> %s::halfvec, d.doc_id
        limit %s
        '''
    ).format(
        schema=sql.Identifier(schema),
        docs_table=sql.Identifier(table_name),
    )


def ann_plan_sql(schema: str, dataset: str) -> sql.Composed:
    table_name = f'docs_{table_suffix(dataset)}'
    return sql.SQL(
        '''
        explain (costs off, verbose)
        select d.doc_id
        from {schema}.{docs_table} as d
        where d.embedding is not null
        order by d.embedding <=> %s::halfvec, d.doc_id
        limit %s
        '''
    ).format(
        schema=sql.Identifier(schema),
        docs_table=sql.Identifier(table_name),
    )


def fetch_query_embedding(
    cur: psycopg.Cursor[Any],
    query_sql: sql.Composed,
    dataset: str,
    query_id: str,
) -> str | None:
    for db_query_id in db_query_id_candidates(dataset, query_id):
        cur.execute(query_sql, (dataset, db_query_id))
        row = cur.fetchone()
        if row is not None:
            return str(row[0])
    return None


def assert_ann_plan_uses_vector_index(
    cur: psycopg.Cursor[Any],
    dataset: str,
    query_id: str,
    query_embedding: str,
    *,
    args: argparse.Namespace,
) -> None:
    index_name = f'docs_{table_suffix(dataset)}_embedding_vchord_idx'
    cur.execute(ann_plan_sql(args.schema, dataset),
                (query_embedding, min(args.top_k, 20)))
    plan_text = '\n'.join(row[0] for row in cur.fetchall())
    if index_name not in plan_text:
        raise RuntimeError(
            f'{dataset}: ann-candidate query did not use {index_name} '
            f'for query_id={query_id}:\n{plan_text}'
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
    exact_query = exact_dense_query_sql(args.schema, dataset)
    embedding_query = query_embedding_sql(args.schema)
    ann_query = ann_dense_query_sql(args.schema, dataset)
    lookup_misses = 0
    plan_guard_checked = False
    vector_probes = None
    actual_path = 'exact_scan'
    with conn.cursor() as cur:
        if args.mode == 'exact-teacher':
            vector_probes = resolve_vector_probes(cur, dataset, args=args)
            # Some VectorChord list indexes require a nonzero probes setting
            # for halfvec distance evaluation even when index scans are
            # disabled. This does not make exact-teacher use ANN paths.
            set_vector_probes(cur, vector_probes)
            disable_approximate_paths(cur)
        else:
            vector_probes = configure_ann_paths(cur, dataset, args=args)
            if should_use_ann_index(args=args, vector_probes=vector_probes):
                actual_path = 'ann_vector_index'
            else:
                # Small no-list VectorChord indexes are cheap to exact scan
                # and can have poor ANN/exact overlap. Keep ann-candidate
                # output trustworthy by falling back to exact scan for them.
                actual_path = 'exact_small_no_probes'
                disable_approximate_paths(cur)
        for index, query_id in enumerate(query_ids, start=1):
            rows = []
            if actual_path != 'ann_vector_index':
                for db_query_id in db_query_id_candidates(dataset, query_id):
                    cur.execute(exact_query, (dataset, db_query_id, args.top_k))
                    rows = cur.fetchall()
                    if rows:
                        break
            else:
                query_embedding = fetch_query_embedding(
                    cur,
                    embedding_query,
                    dataset,
                    query_id,
                )
                if query_embedding is not None:
                    if not plan_guard_checked and not args.skip_plan_guard:
                        assert_ann_plan_uses_vector_index(
                            cur,
                            dataset,
                            query_id,
                            query_embedding,
                            args=args,
                        )
                        plan_guard_checked = True
                    cur.execute(ann_query, (
                        query_embedding,
                        query_embedding,
                        args.top_k,
                    ))
                    rows = cur.fetchall()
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
        'mode': args.mode,
        'actual_path': actual_path,
        'exact_scan': actual_path != 'ann_vector_index',
        'vector_index_required': actual_path == 'ann_vector_index',
        'vector_probes': vector_probes,
        'plan_guard_checked': plan_guard_checked,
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
            'mode': args.mode,
            'exact_scan': args.mode == 'exact-teacher',
            'vector_probes_override': args.vector_probes,
            'skip_plan_guard': args.skip_plan_guard,
            'force_ann_without_probes': args.force_ann_without_probes,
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
