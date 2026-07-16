#!/usr/bin/env python3
"""Publish an M1972 compact-dense artifact into PostgreSQL."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import psycopg
from psycopg import sql

from materialize_m1972_compact_dense_payload import (
    SCHEMA as ARTIFACT_SCHEMA,
    sha256_file,
)


SAFE_NAME = re.compile(r'^[a-z][a-z0-9_]*$')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Publish an ID-bound M1972 compact-dense payload.',
    )
    parser.add_argument('--artifact-dir', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--schema', default='ii42_m1972')
    parser.add_argument('--relation', default='')
    parser.add_argument('--tablespace', default='')
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--output-json', type=Path)
    return parser.parse_args()


def safe_dataset(value: str) -> str:
    safe = value.replace('-', '_')
    if not SAFE_NAME.fullmatch(safe):
        raise ValueError(f'unsafe dataset name: {value}')
    return safe


def qident(*names: str) -> sql.Identifier:
    return sql.Identifier(*names)


def read_ids(path: Path) -> tuple[str, ...]:
    ids = tuple(
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    )
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'{path}: IDs must be non-empty and unique')
    return ids


def resolve_artifact(
    artifact_dir: Path,
    descriptor: dict[str, Any],
) -> Path:
    path = artifact_dir / str(descriptor['path'])
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != int(descriptor['size']):
        raise ValueError(f'{path}: size does not match manifest')
    if sha256_file(path) != str(descriptor['sha256']):
        raise ValueError(f'{path}: SHA256 does not match manifest')
    return path


def validate_artifact(
    artifact_dir: Path,
    *,
    dataset: str,
) -> dict[str, Any]:
    manifest_path = artifact_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != ARTIFACT_SCHEMA:
        raise ValueError('unsupported compact payload schema')
    if manifest.get('dataset') != dataset:
        raise ValueError('artifact dataset does not match requested dataset')
    dimensions = int(manifest['dimensions'])
    if dimensions <= 0 or dimensions % 2:
        raise ValueError('packed INT4 dimensions must be positive and even')
    rows = int(manifest['counts']['documents'])
    queries = int(manifest['counts']['queries'])
    artifacts = manifest['artifacts']
    paths = {
        name: resolve_artifact(artifact_dir, descriptor)
        for name, descriptor in artifacts.items()
    }
    document_ids = read_ids(paths['document_ids'])
    query_ids = read_ids(paths['query_ids'])
    code_bytes = dimensions // 2
    expected_sizes = {
        'document_codes': rows * code_bytes,
        'document_scales': rows * 4,
        'query_vectors': queries * dimensions * 4,
    }
    if len(document_ids) != rows or len(query_ids) != queries:
        raise ValueError('artifact ID counts do not match manifest')
    for name, expected_size in expected_sizes.items():
        if paths[name].stat().st_size != expected_size:
            raise ValueError(f'{name} has invalid packed size')
    return {
        'manifest': manifest,
        'manifest_path': manifest_path,
        'manifest_sha256': sha256_file(manifest_path),
        'paths': paths,
        'document_ids': document_ids,
        'query_ids': query_ids,
        'dimensions': dimensions,
        'code_bytes': code_bytes,
    }


def verify_database_ids(
    conn: psycopg.Connection[Any],
    *,
    base_schema: str,
    dataset: str,
    document_ids: tuple[str, ...],
    query_ids: tuple[str, ...],
) -> None:
    docs_table = f'docs_{safe_dataset(dataset)}'
    database_documents = tuple(
        str(row[0])
        for row in conn.execute(
            sql.SQL('SELECT doc_id FROM {}.{} ORDER BY doc_id').format(
                qident(base_schema),
                qident(docs_table),
            ),
        )
    )
    database_queries = tuple(
        str(row[0])
        for row in conn.execute(
            sql.SQL(
                'SELECT query_id FROM {}.queries '
                'WHERE dataset = %s ORDER BY query_id'
            ).format(qident(base_schema)),
            (dataset,),
        )
    )
    if database_documents != tuple(sorted(document_ids)):
        raise ValueError('artifact document IDs do not match PostgreSQL corpus')
    if database_queries != tuple(sorted(query_ids)):
        raise ValueError('artifact query IDs do not match PostgreSQL queries')


def payload_rows(
    artifact: dict[str, Any],
) -> Iterator[tuple[str, float, bytes]]:
    rows = len(artifact['document_ids'])
    code_bytes = int(artifact['code_bytes'])
    codes = np.memmap(
        artifact['paths']['document_codes'],
        dtype=np.uint8,
        mode='r',
        shape=(rows, code_bytes),
    )
    scales = np.memmap(
        artifact['paths']['document_scales'],
        dtype='<f4',
        mode='r',
        shape=(rows,),
    )
    for offset, doc_id in enumerate(artifact['document_ids']):
        yield doc_id, float(scales[offset]), codes[offset].tobytes()


def relation_exists(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    relation: str,
) -> bool:
    value = conn.execute(
        'SELECT to_regclass(%s)',
        (f'{schema}.{relation}',),
    ).fetchone()[0]
    return value is not None


def publish(args: argparse.Namespace) -> dict[str, Any]:
    artifact = validate_artifact(args.artifact_dir, dataset=args.dataset)
    relation = args.relation or f'compact_dense_{safe_dataset(args.dataset)}'
    if not SAFE_NAME.fullmatch(args.schema) or not SAFE_NAME.fullmatch(relation):
        raise ValueError('schema and relation must be safe SQL identifiers')
    table_space = (
        sql.SQL(' TABLESPACE {}').format(qident(args.tablespace))
        if args.tablespace else sql.SQL('')
    )
    reused = False
    with psycopg.connect(args.dsn) as conn:
        verify_database_ids(
            conn,
            base_schema=args.base_schema,
            dataset=args.dataset,
            document_ids=artifact['document_ids'],
            query_ids=artifact['query_ids'],
        )
        conn.execute(
            sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(qident(args.schema)),
        )
        conn.execute(
            sql.SQL("""
                CREATE TABLE IF NOT EXISTS {}.payload_manifests (
                    dataset text PRIMARY KEY,
                    relation_name text NOT NULL,
                    artifact_sha256 text NOT NULL,
                    manifest jsonb NOT NULL,
                    published_at timestamptz NOT NULL DEFAULT now()
                )
            """).format(qident(args.schema)),
        )
        exists = relation_exists(conn, schema=args.schema, relation=relation)
        if exists and not args.reuse:
            raise FileExistsError(f'{args.schema}.{relation}')
        if exists:
            row = conn.execute(
                sql.SQL("""
                    SELECT artifact_sha256
                    FROM {}.payload_manifests
                    WHERE dataset = %s AND relation_name = %s
                """).format(qident(args.schema)),
                (args.dataset, relation),
            ).fetchone()
            count = conn.execute(
                sql.SQL('SELECT count(*) FROM {}.{}').format(
                    qident(args.schema),
                    qident(relation),
                ),
            ).fetchone()[0]
            if (
                row is None
                or str(row[0]) != artifact['manifest_sha256']
                or int(count) != len(artifact['document_ids'])
            ):
                raise ValueError('existing payload does not match artifact')
            reused = True
        else:
            conn.execute(
                sql.SQL("""
                    CREATE TABLE {}.{} (
                        doc_id text PRIMARY KEY,
                        scale real NOT NULL CHECK (scale > 0.0),
                        codes bytea NOT NULL CHECK (octet_length(codes) = {})
                    ){}
                """).format(
                    qident(args.schema),
                    qident(relation),
                    sql.Literal(artifact['code_bytes']),
                    table_space,
                ),
            )
            copy_sql = sql.SQL(
                'COPY {}.{} (doc_id, scale, codes) FROM STDIN'
            ).format(qident(args.schema), qident(relation))
            with conn.cursor().copy(copy_sql) as copy:
                for row in payload_rows(artifact):
                    copy.write_row(row)
            conn.execute(
                sql.SQL('ANALYZE {}.{}').format(
                    qident(args.schema),
                    qident(relation),
                ),
            )
            conn.execute(
                sql.SQL("""
                    INSERT INTO {}.payload_manifests (
                        dataset, relation_name, artifact_sha256, manifest
                    ) VALUES (%s, %s, %s, %s::jsonb)
                    ON CONFLICT (dataset) DO UPDATE SET
                        relation_name = EXCLUDED.relation_name,
                        artifact_sha256 = EXCLUDED.artifact_sha256,
                        manifest = EXCLUDED.manifest,
                        published_at = now()
                """).format(qident(args.schema)),
                (
                    args.dataset,
                    relation,
                    artifact['manifest_sha256'],
                    json.dumps(artifact['manifest'], sort_keys=True),
                ),
            )
        conn.commit()
        storage_bytes = conn.execute(
            'SELECT pg_total_relation_size(%s::regclass)',
            (f'{args.schema}.{relation}',),
        ).fetchone()[0]
    payload = {
        'schema': 'm1972_compact_dense_pg_publish_v1',
        'dataset': args.dataset,
        'relation': f'{args.schema}.{relation}',
        'artifact_manifest_sha256': artifact['manifest_sha256'],
        'dimensions': artifact['dimensions'],
        'documents': len(artifact['document_ids']),
        'code_bytes': artifact['code_bytes'],
        'storage_bytes': int(storage_bytes),
        'reused': reused,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    return payload


def main() -> None:
    print(json.dumps(publish(parse_args()), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
