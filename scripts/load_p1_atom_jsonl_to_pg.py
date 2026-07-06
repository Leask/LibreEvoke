#!/usr/bin/env python3
"""Load P1/M549U atom JSONL into a PostgreSQL evidence atom table.

The table shape is the existing II-42 model-backed generation contract:
doc_id, atom_ids, atom_impacts, and atom_sources.  This script intentionally
does not publish generations or create indexes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import psycopg
from psycopg import sql


DEFAULT_DSN = 'dbname=postgres'


@dataclass(frozen=True)
class AtomRow:
    doc_id: str
    atom_ids: list[int]
    atom_impacts: list[float]
    atom_sources: list[int]
    metadata: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Load P1 atom JSONL into a PostgreSQL atom table.',
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--schema', default='ii42_p1')
    parser.add_argument('--table', default='p1_doc_atoms')
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--create-schema', action='store_true')
    parser.add_argument('--truncate', action='store_true')
    parser.add_argument('--default-source', type=int, default=1)
    parser.add_argument(
        '--skip-empty-atoms',
        action='store_true',
        help=(
            'Skip rows whose atom_ids field is an explicitly empty list. '
            'This is intended for empty-text documents that cannot produce '
            'semantic postings; malformed or missing atom fields still fail.'
        ),
    )
    parser.add_argument('--progress-every', type=int, default=100000)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def first_string(row: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def atom_payload(row: dict[str, Any], key: str) -> list[Any]:
    value = row.get(key)
    if not isinstance(value, list):
        raise ValueError(f'row {row.get("id")}: missing list field {key}')
    return value


def has_explicit_empty_atoms(row: dict[str, Any]) -> bool:
    atom_ids = row.get('atom_ids')
    if not isinstance(atom_ids, list) or atom_ids:
        return False
    atom_impacts = row.get('atom_impacts')
    if atom_impacts is None:
        atom_impacts = row.get('atom_weights')
    return isinstance(atom_impacts, list) and not atom_impacts


def normalize_atom_row(
    row: dict[str, Any],
    *,
    allow_negative_impacts: bool = False,
    id_field: str,
    default_source: int,
) -> AtomRow:
    doc_id = first_string(row, (id_field, 'doc_id', '_id'))
    if doc_id is None:
        raise ValueError(f'row is missing id field {id_field!r}')

    raw_ids = atom_payload(row, 'atom_ids')
    raw_impacts = row.get('atom_impacts')
    if raw_impacts is None:
        raw_impacts = row.get('atom_weights')
    if not isinstance(raw_impacts, list):
        raise ValueError(f'{doc_id}: missing atom_impacts or atom_weights')

    raw_sources = row.get('atom_sources')
    if raw_sources is None:
        raw_sources = [default_source for _ in raw_ids]
    if not isinstance(raw_sources, list):
        raise ValueError(f'{doc_id}: atom_sources must be a list')

    if not raw_ids:
        raise ValueError(f'{doc_id}: atom_ids must not be empty')
    if len(raw_ids) != len(raw_impacts):
        raise ValueError(f'{doc_id}: atom_ids/atom_impacts length mismatch')
    if len(raw_ids) != len(raw_sources):
        raise ValueError(f'{doc_id}: atom_ids/atom_sources length mismatch')

    atom_ids = [int(value) for value in raw_ids]
    atom_impacts = [float(value) for value in raw_impacts]
    atom_sources = [int(value) for value in raw_sources]

    if len(set(atom_ids)) != len(atom_ids):
        raise ValueError(f'{doc_id}: duplicate atom ids in one document')
    for atom_id in atom_ids:
        if atom_id < 0:
            raise ValueError(f'{doc_id}: negative atom id {atom_id}')
    for impact in atom_impacts:
        if not math.isfinite(impact):
            raise ValueError(f'{doc_id}: bad atom impact {impact}')
        if impact < 0.0 and not allow_negative_impacts:
            raise ValueError(f'{doc_id}: bad atom impact {impact}')
    for source in atom_sources:
        if source < 0 or source > 255:
            raise ValueError(f'{doc_id}: atom source out of range {source}')

    metadata = row.get('metadata') or {}
    if not isinstance(metadata, dict):
        metadata = {'raw_metadata': metadata}

    return AtomRow(
        doc_id=doc_id,
        atom_ids=atom_ids,
        atom_impacts=atom_impacts,
        atom_sources=atom_sources,
        metadata=json.dumps(metadata, ensure_ascii=False, separators=(',', ':')),
    )


def qident(name: str) -> sql.Identifier:
    return sql.Identifier(name)


def create_table(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    table: str,
    create_schema: bool,
    truncate: bool,
) -> None:
    with conn.transaction():
        if create_schema:
            conn.execute(
                sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
                    qident(schema),
                ),
            )
        conn.execute(
            sql.SQL("""
                CREATE TABLE IF NOT EXISTS {}.{} (
                    doc_id text PRIMARY KEY,
                    atom_ids int4[] NOT NULL,
                    atom_impacts real[] NOT NULL,
                    atom_sources int2[] NOT NULL,
                    metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb
                )
            """).format(qident(schema), qident(table)),
        )
        if truncate:
            conn.execute(
                sql.SQL('TRUNCATE {}.{}').format(
                    qident(schema),
                    qident(table),
                ),
            )


def load_rows(conn: psycopg.Connection[Any], args: argparse.Namespace) -> tuple[int, int]:
    started = time.monotonic()
    loaded = 0
    skipped_empty_atoms = 0
    table = sql.SQL('{}.{}').format(qident(args.schema), qident(args.table))
    copy_sql = sql.SQL(
        'COPY {} (doc_id, atom_ids, atom_impacts, atom_sources, metadata) '
        'FROM STDIN'
    ).format(table)
    with conn.transaction():
        with conn.cursor() as cur:
            with cur.copy(copy_sql) as copy:
                for raw_row in read_jsonl(args.input):
                    if (
                        args.skip_empty_atoms
                        and has_explicit_empty_atoms(raw_row)
                    ):
                        skipped_empty_atoms += 1
                        continue
                    row = normalize_atom_row(
                        raw_row,
                        id_field=args.id_field,
                        default_source=args.default_source,
                    )
                    copy.write_row((
                        row.doc_id,
                        row.atom_ids,
                        row.atom_impacts,
                        row.atom_sources,
                        row.metadata,
                    ))
                    loaded += 1
                    if loaded % max(1, args.progress_every) == 0:
                        elapsed = max(time.monotonic() - started, 1.0e-9)
                        print(
                            f'loaded={loaded} rows_per_s={loaded / elapsed:.2f}',
                            flush=True,
                        )
    return loaded, skipped_empty_atoms


def main() -> int:
    args = parse_args()
    if not 0 <= args.default_source <= 255:
        raise ValueError('--default-source must be in [0, 255]')
    with psycopg.connect(args.dsn) as conn:
        create_table(
            conn,
            schema=args.schema,
            table=args.table,
            create_schema=args.create_schema,
            truncate=args.truncate,
        )
        loaded, skipped_empty_atoms = load_rows(conn, args)
    print(
        json.dumps(
            {
                'input': str(args.input),
                'loaded_rows': loaded,
                'schema': args.schema,
                'skipped_empty_atom_rows': skipped_empty_atoms,
                'table': args.table,
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
