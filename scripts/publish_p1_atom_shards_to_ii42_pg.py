#!/usr/bin/env python3
"""Publish a large P1 atom table as shard-sized II-42 generations."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import psycopg
from psycopg import sql


DEFAULT_DSN = 'dbname=postgres'
DEFAULT_GENERATION_TABLE = 'ii42_p1.generations'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Publish a P1 atom table as multiple native generations.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--source-table', required=True)
    parser.add_argument('--generation-table', default=DEFAULT_GENERATION_TABLE)
    parser.add_argument('--generation-prefix', required=True)
    parser.add_argument('--order-table', default='')
    parser.add_argument('--shard-table-prefix', default='')
    parser.add_argument('--shard-size', type=int, default=100000)
    parser.add_argument('--start-shard', type=int, default=0)
    parser.add_argument('--max-shards', type=int, default=0)
    parser.add_argument('--impact-head-size', type=int, default=128)
    parser.add_argument('--model-id', default='ii42_p1_m549u_a000')
    parser.add_argument(
        '--atom-space',
        default='p1_m549u_signed_coordinate_v1',
    )
    parser.add_argument('--scoring-profile', default='bm25sae_v1')
    parser.add_argument('--tablespace', default='')
    parser.add_argument('--reuse-order-table', action='store_true')
    parser.add_argument('--reuse-existing-generations', action='store_true')
    parser.add_argument('--drop-shard-tables', action='store_true')
    parser.add_argument('--output', default='')
    return parser.parse_args()


def parse_relation(name: str) -> tuple[str, str]:
    parts = name.split('.')
    if len(parts) != 2 or not all(parts):
        raise ValueError(f'relation must be schema.table: {name}')
    return parts[0], parts[1]


def qident(*names: str) -> sql.Identifier:
    return sql.Identifier(*names)


def default_order_table(source_table: str) -> str:
    schema, table = parse_relation(source_table)
    return f'{schema}.{table[:45]}_ord'


def default_shard_prefix(source_table: str) -> str:
    schema, table = parse_relation(source_table)
    return f'{schema}.{table[:39]}_shard'


def ensure_generation_table(
    conn: psycopg.Connection[Any],
    relation: str,
) -> None:
    schema, table = parse_relation(relation)
    with conn.transaction():
        conn.execute(
            'SELECT ii42_sae_generation_create_table(%s, %s)',
            (schema, table),
        )


def ensure_order_table(
    conn: psycopg.Connection[Any],
    *,
    order_table: str,
    reuse: bool,
    source_table: str,
    tablespace: str,
) -> int:
    order_schema, order_name = parse_relation(order_table)
    source_schema, source_name = parse_relation(source_table)
    exists = conn.execute(
        'SELECT to_regclass(%s) IS NOT NULL',
        (order_table,),
    ).fetchone()
    if exists is not None and bool(exists[0]) and reuse:
        row = conn.execute(
            sql.SQL('SELECT count(*) FROM {}.{}').format(
                qident(order_schema),
                qident(order_name),
            ),
        ).fetchone()
        conn.commit()
        return int(row[0])

    table_space_sql = (
        sql.SQL(' TABLESPACE {}').format(qident(tablespace))
        if tablespace else sql.SQL('')
    )
    index_space_sql = table_space_sql
    with conn.transaction():
        conn.execute(
            sql.SQL('DROP TABLE IF EXISTS {}.{}').format(
                qident(order_schema),
                qident(order_name),
            ),
        )
        conn.execute(
            sql.SQL("""
                CREATE UNLOGGED TABLE {}.{}{}
                AS
                SELECT
                    row_number() OVER (ORDER BY doc_id)::int4 - 1 AS doc_ord,
                    doc_id::text AS doc_id
                FROM {}.{}
                ORDER BY doc_id
            """).format(
                qident(order_schema),
                qident(order_name),
                table_space_sql,
                qident(source_schema),
                qident(source_name),
            ),
        )
        conn.execute(
            sql.SQL('CREATE UNIQUE INDEX ON {}.{} (doc_ord){}').format(
                qident(order_schema),
                qident(order_name),
                index_space_sql,
            ),
        )
        conn.execute(
            sql.SQL('CREATE UNIQUE INDEX ON {}.{} (doc_id){}').format(
                qident(order_schema),
                qident(order_name),
                index_space_sql,
            ),
        )
        conn.execute(
            sql.SQL('ANALYZE {}.{}').format(
                qident(order_schema),
                qident(order_name),
            ),
        )
        row = conn.execute(
            sql.SQL('SELECT count(*) FROM {}.{}').format(
                qident(order_schema),
                qident(order_name),
            ),
        ).fetchone()
    return int(row[0])


def generation_exists(
    conn: psycopg.Connection[Any],
    *,
    generation_id: str,
    generation_table: str,
) -> bool:
    schema, table = parse_relation(generation_table)
    row = conn.execute(
        sql.SQL("""
            SELECT EXISTS (
                SELECT 1
                FROM {}.{}
                WHERE generation_id = %s
            )
        """).format(qident(schema), qident(table)),
        (generation_id,),
    ).fetchone()
    conn.commit()
    return bool(row[0])


def create_shard_table(
    conn: psycopg.Connection[Any],
    *,
    end_ord: int,
    order_table: str,
    shard_table: str,
    source_table: str,
    start_ord: int,
    tablespace: str,
) -> int:
    order_schema, order_name = parse_relation(order_table)
    shard_schema, shard_name = parse_relation(shard_table)
    source_schema, source_name = parse_relation(source_table)
    table_space_sql = (
        sql.SQL(' TABLESPACE {}').format(qident(tablespace))
        if tablespace else sql.SQL('')
    )
    index_space_sql = table_space_sql
    doc_id_index = f'{shard_name[:48]}_doc_id_idx'
    with conn.transaction():
        conn.execute(
            sql.SQL('DROP TABLE IF EXISTS {}.{}').format(
                qident(shard_schema),
                qident(shard_name),
            ),
        )
        conn.execute(
            sql.SQL("""
                CREATE UNLOGGED TABLE {}.{}{}
                AS
                SELECT
                    s.doc_id,
                    s.atom_ids,
                    s.atom_impacts,
                    s.atom_sources,
                    s.metadata
                FROM {}.{} o
                JOIN {}.{} s ON s.doc_id = o.doc_id
                WHERE o.doc_ord >= %s
                  AND o.doc_ord < %s
                ORDER BY o.doc_ord
            """).format(
                qident(shard_schema),
                qident(shard_name),
                table_space_sql,
                qident(order_schema),
                qident(order_name),
                qident(source_schema),
                qident(source_name),
            ),
            (start_ord, end_ord),
        )
        conn.execute(
            sql.SQL('CREATE UNIQUE INDEX {} ON {}.{} (doc_id){}').format(
                qident(doc_id_index),
                qident(shard_schema),
                qident(shard_name),
                index_space_sql,
            ),
        )
        conn.execute(
            sql.SQL('ANALYZE {}.{}').format(
                qident(shard_schema),
                qident(shard_name),
            ),
        )
        row = conn.execute(
            sql.SQL('SELECT count(*) FROM {}.{}').format(
                qident(shard_schema),
                qident(shard_name),
            ),
        ).fetchone()
    return int(row[0])


def publish_generation(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    end_ord: int,
    generation_id: str,
    row_count: int,
    shard_index: int,
    shard_table: str,
    start_ord: int,
) -> None:
    metadata = {
        'atom_space': args.atom_space,
        'dataset_shard': shard_index,
        'impact_head_size': args.impact_head_size,
        'model': args.model_id,
        'purpose': 'm603-native-generation-shards',
        'scoring_profile': args.scoring_profile,
        'shard_end_ord': end_ord,
        'shard_rows': row_count,
        'shard_start_ord': start_ord,
        'source_table': args.source_table,
    }
    with conn.transaction():
        conn.execute(
            sql.SQL("""
                SELECT ii42_sae_generation_upsert(
                    {}::regclass,
                    %s,
                    ii42_evidence_atom_build_generation_from_table(
                        {}::regclass,
                        'doc_id'::name,
                        'atom_ids'::name,
                        'atom_impacts'::name,
                        %s,
                        'atom_sources'::name
                    ),
                    %s::jsonb
                )
            """).format(
                sql.Literal(args.generation_table),
                sql.Literal(shard_table),
            ),
            (
                generation_id,
                args.impact_head_size,
                json.dumps(metadata, sort_keys=True),
            ),
        )


def drop_relation(conn: psycopg.Connection[Any], relation: str) -> None:
    schema, table = parse_relation(relation)
    with conn.transaction():
        conn.execute(
            sql.SQL('DROP TABLE IF EXISTS {}.{}').format(
                qident(schema),
                qident(table),
            ),
        )


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.shard_size <= 0:
        raise ValueError('--shard-size must be positive')
    if args.start_shard < 0:
        raise ValueError('--start-shard must be nonnegative')
    if args.max_shards < 0:
        raise ValueError('--max-shards must be nonnegative')
    if args.impact_head_size <= 0:
        raise ValueError('--impact-head-size must be positive')

    order_table = args.order_table or default_order_table(args.source_table)
    shard_prefix = (
        args.shard_table_prefix
        or default_shard_prefix(args.source_table)
    )
    shard_schema, shard_base = parse_relation(shard_prefix)
    started = time.monotonic()
    published: list[dict[str, Any]] = []
    with psycopg.connect(args.dsn) as conn:
        conn.execute("SELECT set_config('statement_timeout', '0', false)")
        ensure_generation_table(conn, args.generation_table)
        total_rows = ensure_order_table(
            conn,
            order_table=order_table,
            reuse=args.reuse_order_table,
            source_table=args.source_table,
            tablespace=args.tablespace,
        )
        total_shards = math.ceil(total_rows / args.shard_size)
        stop_shard = total_shards
        if args.max_shards:
            stop_shard = min(stop_shard, args.start_shard + args.max_shards)
        for shard_index in range(args.start_shard, stop_shard):
            generation_id = f'{args.generation_prefix}_{shard_index:04d}'
            start_ord = shard_index * args.shard_size
            end_ord = min(start_ord + args.shard_size, total_rows)
            shard_table = f'{shard_schema}.{shard_base}_{shard_index:04d}'
            if (
                args.reuse_existing_generations
                and generation_exists(
                    conn,
                    generation_id=generation_id,
                    generation_table=args.generation_table,
                )
            ):
                published.append({
                    'end_ord': end_ord,
                    'generation_id': generation_id,
                    'reused': True,
                    'shard_index': shard_index,
                    'shard_table': shard_table,
                    'start_ord': start_ord,
                })
                continue
            row_count = create_shard_table(
                conn,
                end_ord=end_ord,
                order_table=order_table,
                shard_table=shard_table,
                source_table=args.source_table,
                start_ord=start_ord,
                tablespace=args.tablespace,
            )
            publish_generation(
                conn,
                args=args,
                end_ord=end_ord,
                generation_id=generation_id,
                row_count=row_count,
                shard_index=shard_index,
                shard_table=shard_table,
                start_ord=start_ord,
            )
            if args.drop_shard_tables:
                drop_relation(conn, shard_table)
            published.append({
                'end_ord': end_ord,
                'generation_id': generation_id,
                'reused': False,
                'row_count': row_count,
                'shard_index': shard_index,
                'shard_table': shard_table,
                'start_ord': start_ord,
            })
            print(json.dumps(published[-1], sort_keys=True), flush=True)

    return {
        'elapsed_s': time.monotonic() - started,
        'generation_ids': [row['generation_id'] for row in published],
        'generation_table': args.generation_table,
        'order_table': order_table,
        'published': published,
        'shard_size': args.shard_size,
        'source_table': args.source_table,
    }


def main() -> int:
    args = parse_args()
    payload = run(args)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write('\n')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
