#!/usr/bin/env python3
"""Publish a frozen sparse NPZ surface to common PostgreSQL postings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from psycopg import sql
from scipy import sparse

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_p1_native_atoms_pg import (  # noqa: E402
    default_postings_doc_relation,
    ensure_atom_postings_table,
    parse_relation,
    relation_storage,
)


DEFAULT_DSN = 'dbname=postgres'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--document-ids', type=Path, required=True)
    parser.add_argument('--query-ids', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--route', default='m1914_calibrated_granite')
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--base-doc-table', required=True)
    parser.add_argument('--atom-relation', required=True)
    parser.add_argument('--postings-relation', required=True)
    parser.add_argument('--query-output', type=Path, required=True)
    parser.add_argument('--manifest-output', type=Path, required=True)
    parser.add_argument('--document-id-prefix', default='')
    parser.add_argument('--query-id-prefix', default='')
    parser.add_argument('--tablespace', default='ii42_m603_betty')
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--progress-every', type=int, default=5000)
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument(
        '--replace-empty',
        action='store_true',
        help='Drop an entirely empty interrupted surface before rebuilding.',
    )
    return parser.parse_args()


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'sha256': digest.hexdigest(),
        'size': stat.st_size,
    }


def read_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if len(values) != len(set(values)):
        raise ValueError(f'duplicate ids: {path}')
    return values


def prefixed_id(value: str, prefix: str) -> str:
    if not prefix or value.startswith(prefix):
        return value
    return f'{prefix}{value}'


def row_payload(row: sparse.csr_matrix) -> tuple[list[int], list[float]]:
    if row.shape[0] != 1:
        raise ValueError('sparse row must contain exactly one row')
    row = row.tocsr(copy=True)
    row.sum_duplicates()
    row.sort_indices()
    atom_ids = row.indices.astype(np.int64).tolist()
    atom_impacts = row.data.astype(np.float64).tolist()
    if not atom_ids:
        raise ValueError('sparse row has no postings')
    if len(atom_ids) != len(set(atom_ids)):
        raise ValueError('sparse row has duplicate term ids')
    if any(atom_id < 0 for atom_id in atom_ids):
        raise ValueError('sparse row has a negative term id')
    if any(
        not math.isfinite(impact) or impact <= 0.0
        for impact in atom_impacts
    ):
        raise ValueError('sparse row has a non-positive impact')
    return atom_ids, atom_impacts


def expected_contract(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'atom_relation': args.atom_relation,
        'base_doc_table': args.base_doc_table,
        'base_schema': args.base_schema,
        'dataset': args.dataset,
        'document_id_prefix': args.document_id_prefix,
        'document_ids': file_signature(args.document_ids),
        'documents': file_signature(args.documents),
        'postings_relation': args.postings_relation,
        'query_id_prefix': args.query_id_prefix,
        'query_ids': file_signature(args.query_ids),
        'queries': file_signature(args.queries),
        'schema': 'm1916_sparse_npz_pg_v1',
        'tablespace': args.tablespace,
    }


def relation_exists(
    conn: psycopg.Connection[Any],
    relation: str,
) -> bool:
    row = conn.execute(
        'SELECT to_regclass(%s) IS NOT NULL',
        (relation,),
    ).fetchone()
    return row is not None and bool(row[0])


def relation_row_count(
    conn: psycopg.Connection[Any],
    relation: str,
) -> int:
    schema, table = parse_relation(relation)
    row = conn.execute(
        sql.SQL('SELECT count(*) FROM {}.{}').format(
            sql.Identifier(schema),
            sql.Identifier(table),
        ),
    ).fetchone()
    if row is None:
        raise ValueError(f'cannot count relation: {relation}')
    return int(row[0])


def drop_empty_surface(
    conn: psycopg.Connection[Any],
    *,
    atom_relation: str,
    postings_relation: str,
) -> bool:
    relations = (
        atom_relation,
        postings_relation,
        default_postings_doc_relation(postings_relation),
    )
    existing = [
        relation
        for relation in relations
        if relation_exists(conn, relation)
    ]
    if not existing:
        return False
    counts = {
        relation: relation_row_count(conn, relation)
        for relation in existing
    }
    if any(count != 0 for count in counts.values()):
        return False
    with conn.transaction():
        for relation in reversed(existing):
            schema, table = parse_relation(relation)
            conn.execute(
                sql.SQL('DROP TABLE {}.{}').format(
                    sql.Identifier(schema),
                    sql.Identifier(table),
                ),
            )
    return True


def create_atom_table(
    conn: psycopg.Connection[Any],
    *,
    relation: str,
    tablespace: str,
) -> None:
    schema, table = parse_relation(relation)
    table_space_sql = (
        sql.SQL(' TABLESPACE {}').format(sql.Identifier(tablespace))
        if tablespace else sql.SQL('')
    )
    with conn.transaction():
        conn.execute(
            sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
                sql.Identifier(schema),
            ),
        )
        conn.execute(
            sql.SQL("""
                CREATE UNLOGGED TABLE {}.{} (
                    doc_id text NOT NULL,
                    atom_ids int4[] NOT NULL,
                    atom_impacts real[] NOT NULL
                ){}
            """).format(
                sql.Identifier(schema),
                sql.Identifier(table),
                table_space_sql,
            ),
        )


def load_documents(
    conn: psycopg.Connection[Any],
    *,
    documents: sparse.csr_matrix,
    document_ids: list[str],
    relation: str,
    prefix: str,
    progress_every: int,
    tablespace: str,
) -> None:
    schema, table = parse_relation(relation)
    target = sql.SQL('{}.{}').format(
        sql.Identifier(schema),
        sql.Identifier(table),
    )
    copy_sql = sql.SQL(
        'COPY {} (doc_id, atom_ids, atom_impacts) FROM STDIN'
    ).format(target)
    started = time.monotonic()
    with conn.transaction():
        with conn.cursor() as cursor:
            with cursor.copy(copy_sql) as copy:
                for offset, raw_id in enumerate(document_ids):
                    atom_ids, atom_impacts = row_payload(
                        documents.getrow(offset),
                    )
                    copy.write_row((
                        prefixed_id(raw_id, prefix),
                        atom_ids,
                        atom_impacts,
                    ))
                    count = offset + 1
                    if count % max(progress_every, 1) == 0:
                        elapsed = max(time.monotonic() - started, 1.0e-9)
                        print(
                            f'[m1916-publish] documents={count} '
                            f'rows_per_s={count / elapsed:.1f}',
                            flush=True,
                        )
        index_name = f'{table[:45]}_doc_id_idx'
        table_space_sql = (
            sql.SQL(' TABLESPACE {}').format(sql.Identifier(tablespace))
            if tablespace else sql.SQL('')
        )
        conn.execute(
            sql.SQL('CREATE UNIQUE INDEX {} ON {} (doc_id){}').format(
                sql.Identifier(index_name),
                target,
                table_space_sql,
            ),
        )
        conn.execute(sql.SQL('ANALYZE {}').format(target))


def write_queries(
    *,
    matrix: sparse.csr_matrix,
    query_ids: list[str],
    output: Path,
    prefix: str,
    dataset: str,
    route: str,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        for offset, raw_id in enumerate(query_ids):
            atom_ids, atom_impacts = row_payload(matrix.getrow(offset))
            row = {
                'atom_ids': atom_ids,
                'atom_impacts': atom_impacts,
                'id': prefixed_id(raw_id, prefix),
                'metadata': {
                    'dataset': dataset,
                    'route': route,
                },
            }
            handle.write(json.dumps(row, separators=(',', ':')) + '\n')
    temporary.replace(output)


def validate_identity(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query_ids: list[str],
) -> None:
    atom_schema, atom_table = parse_relation(args.atom_relation)
    base_schema, base_table = parse_relation(args.base_doc_table)
    mismatch = conn.execute(
        sql.SQL("""
            SELECT count(*)
            FROM {}.{} atoms
            FULL OUTER JOIN {}.{} documents USING (doc_id)
            WHERE atoms.doc_id IS NULL OR documents.doc_id IS NULL
        """).format(
            sql.Identifier(atom_schema),
            sql.Identifier(atom_table),
            sql.Identifier(base_schema),
            sql.Identifier(base_table),
        ),
    ).fetchone()
    if mismatch is None or int(mismatch[0]) != 0:
        raise ValueError('document IDs do not match the native base table')

    qrel_rows = conn.execute(
        sql.SQL("""
            SELECT DISTINCT query_id
            FROM {}.qrels
            WHERE dataset = %s AND score > 0
        """).format(sql.Identifier(args.base_schema)),
        (args.dataset,),
    ).fetchall()
    expected_queries = {str(row[0]) for row in qrel_rows}
    actual_queries = {
        prefixed_id(query_id, args.query_id_prefix)
        for query_id in query_ids
    }
    if actual_queries != expected_queries:
        raise ValueError('query IDs do not exactly match native qrels')


def relation_stats(
    conn: psycopg.Connection[Any],
    *,
    atom_relation: str,
    postings_relation: str,
) -> dict[str, Any]:
    atom_schema, atom_table = parse_relation(atom_relation)
    atom_row = conn.execute(
        sql.SQL("""
            SELECT count(*), sum(cardinality(atom_ids))
            FROM {}.{}
        """).format(
            sql.Identifier(atom_schema),
            sql.Identifier(atom_table),
        ),
    ).fetchone()
    if atom_row is None:
        raise ValueError('atom relation statistics are missing')
    postings_storage = relation_storage(conn, postings_relation)
    docs_storage = relation_storage(
        conn,
        default_postings_doc_relation(postings_relation),
    )
    return {
        'document_count': int(atom_row[0]),
        'document_postings': int(atom_row[1]),
        'normalized_storage': {
            'documents': docs_storage,
            'postings': postings_storage,
            'total_bytes': (
                docs_storage['total_bytes']
                + postings_storage['total_bytes']
            ),
        },
    }


def reuse_payload(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    contract: dict[str, Any],
) -> dict[str, Any] | None:
    if not args.reuse or not args.manifest_output.is_file():
        return None
    payload = json.loads(args.manifest_output.read_text(encoding='utf-8'))
    if payload.get('contract') != contract:
        raise ValueError('existing M1916 manifest is stale')
    required = (
        args.atom_relation,
        args.postings_relation,
        default_postings_doc_relation(args.postings_relation),
    )
    if not args.query_output.is_file() or not all(
        relation_exists(conn, relation) for relation in required
    ):
        raise ValueError('existing M1916 surface is incomplete')
    current_stats = relation_stats(
        conn,
        atom_relation=args.atom_relation,
        postings_relation=args.postings_relation,
    )
    previous_stats = payload.get('stats')
    if not isinstance(previous_stats, dict) or any(
        int(current_stats[key]) != int(previous_stats.get(key, -1))
        for key in ('document_count', 'document_postings')
    ):
        raise ValueError('existing M1916 relation statistics are stale')
    query_signature = file_signature(args.query_output)
    previous_query_signature = payload.get('query_output_signature')
    if (
        previous_query_signature is not None
        and previous_query_signature != query_signature
    ):
        raise ValueError('existing M1916 query output is stale')
    query_count = sum(
        bool(line.strip())
        for line in args.query_output.read_text(
            encoding='utf-8',
        ).splitlines()
    )
    if query_count != int(payload.get('query_count', -1)):
        raise ValueError('existing M1916 query output count is stale')
    payload['query_output_signature'] = query_signature
    payload['stats'] = current_stats
    args.manifest_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return payload


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.progress_every <= 0:
        raise ValueError('--progress-every must be positive')
    contract = expected_contract(args)
    with psycopg.connect(args.dsn) as conn:
        if args.replace_empty:
            drop_empty_surface(
                conn,
                atom_relation=args.atom_relation,
                postings_relation=args.postings_relation,
            )
        reused = reuse_payload(conn, args=args, contract=contract)
        if reused is not None:
            return reused
        if relation_exists(conn, args.atom_relation):
            raise ValueError(f'atom relation already exists: {args.atom_relation}')
        if relation_exists(conn, args.postings_relation):
            raise ValueError(
                f'postings relation already exists: {args.postings_relation}'
            )

        documents = sparse.load_npz(args.documents).tocsr()
        queries = sparse.load_npz(args.queries).tocsr()
        document_ids = read_ids(args.document_ids)
        query_ids = read_ids(args.query_ids)
        if documents.shape[0] != len(document_ids):
            raise ValueError('document matrix and ID counts differ')
        if queries.shape[0] != len(query_ids):
            raise ValueError('query matrix and ID counts differ')
        if documents.shape[1] != queries.shape[1]:
            raise ValueError('document/query vocabularies differ')

        create_atom_table(
            conn,
            relation=args.atom_relation,
            tablespace=args.tablespace,
        )
        load_documents(
            conn,
            documents=documents,
            document_ids=document_ids,
            relation=args.atom_relation,
            prefix=args.document_id_prefix,
            progress_every=args.progress_every,
            tablespace=args.tablespace,
        )
        write_queries(
            matrix=queries,
            query_ids=query_ids,
            output=args.query_output,
            prefix=args.query_id_prefix,
            dataset=args.dataset,
            route=args.route,
        )
        validate_identity(
            conn,
            args=args,
            query_ids=query_ids,
        )
        ensure_atom_postings_table(
            conn,
            atom_relation=args.atom_relation,
            postings_relation=args.postings_relation,
            tablespace=args.tablespace,
        )
        stats = relation_stats(
            conn,
            atom_relation=args.atom_relation,
            postings_relation=args.postings_relation,
        )

    payload = {
        'contract': contract,
        'query_count': len(query_ids),
        'query_output': str(args.query_output.resolve()),
        'query_output_signature': file_signature(args.query_output),
        'stats': stats,
    }
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
