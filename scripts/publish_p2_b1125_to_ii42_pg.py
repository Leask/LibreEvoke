#!/usr/bin/env python3
"""Publish the frozen M1934 b1.125 route as one native II-42 index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from psycopg import sql


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DSN = 'dbname=postgres'
DEFAULT_BASE_SCHEMA = 'ii42_beir15'
DEFAULT_P2_SCHEMA = 'ii42_p2'
DEFAULT_MODEL_ROOT = Path('/Volumes/Betty/Tmp/ii42-p2-model-checkouts')
DEFAULT_SCORING_PROFILE = 'p2_unified_sparse_dot_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--source-table', required=True)
    parser.add_argument('--lexical-vocabulary', required=True, type=Path)
    parser.add_argument('--query-atoms', required=True, type=Path)
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument('--semantic-runtime-dir', type=Path)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--p2-schema', default=DEFAULT_P2_SCHEMA)
    parser.add_argument('--model-root', type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument('--model-id', default='')
    parser.add_argument('--atom-space', default='')
    parser.add_argument('--index-name', default='')
    parser.add_argument('--generation-id', default='')
    parser.add_argument('--impact-head-size', type=int, default=1024)
    parser.add_argument('--recreate-index', action='store_true')
    parser.add_argument('--reuse-checkout', action='store_true')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def parse_relation(value: str) -> tuple[str, str]:
    parts = value.split('.')
    if len(parts) != 2 or not all(parts):
        raise ValueError(f'expected schema.table relation, got {value!r}')
    return parts[0], parts[1]


def qident(value: str) -> sql.Identifier:
    return sql.Identifier(value)


def run_command(argv: list[str]) -> None:
    print('+', ' '.join(argv), flush=True)
    subprocess.run(argv, cwd=REPO_ROOT, check=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def resolved_names(args: argparse.Namespace) -> dict[str, str]:
    dataset_key = safe_name(args.dataset)
    return {
        'generation_id': args.generation_id or f'{dataset_key}_p2_b1125',
        'index_name': args.index_name or f'docs_{dataset_key}_p2_b1125_idx',
        'model_id': args.model_id or f'ii42_p2_m1934_b1125_{dataset_key}',
    }


def create_checkout(
    args: argparse.Namespace,
    *,
    model_id: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    model_path = args.model_root / model_id
    if not args.reuse_checkout or not (model_path / 'manifest.json').exists():
        command = [
            sys.executable,
            str(REPO_ROOT / 'scripts/create_p2_b1125_checkout.py'),
            '--output',
            str(model_path),
            '--dataset',
            args.dataset,
            '--lexical-vocabulary',
            str(args.lexical_vocabulary),
            '--query-atoms',
            str(args.query_atoms),
            '--model-id',
            model_id,
            '--impact-head-size',
            str(args.impact_head_size),
            '--overwrite',
        ]
        if args.atom_space:
            command.extend(['--atom-space', args.atom_space])
        if args.source_manifest is not None:
            command.extend(['--source-manifest', str(args.source_manifest)])
        if args.semantic_runtime_dir is not None:
            command.extend([
                '--semantic-runtime-dir',
                str(args.semantic_runtime_dir),
            ])
        run_command(command)

    manifest = json.loads(
        (model_path / 'manifest.json').read_text(encoding='utf-8'),
    )
    atom_space = json.loads(
        (model_path / 'sae/atom_space.json').read_text(encoding='utf-8'),
    )
    return model_path, manifest, atom_space


def fetch_dataset_table(
    conn: psycopg.Connection[Any],
    *,
    base_schema: str,
    dataset: str,
) -> str:
    row = conn.execute(
        sql.SQL("""
            SELECT table_name
            FROM {}.dataset_manifest
            WHERE dataset = %s
        """).format(qident(base_schema)),
        (dataset,),
    ).fetchone()
    if row is None:
        raise ValueError(f'dataset is missing from manifest: {dataset}')
    return str(row[0])


def ensure_registry(
    conn: psycopg.Connection[Any],
    *,
    p2_schema: str,
) -> None:
    with conn.transaction():
        conn.execute(
            sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
                qident(p2_schema),
            ),
        )
        conn.execute(
            'SELECT ii42_model_create_table(%s, %s)',
            (p2_schema, 'models'),
        )
        conn.execute(
            'SELECT ii42_sae_generation_create_table(%s, %s)',
            (p2_schema, 'generations'),
        )


def register_model(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    model_id: str,
    model_path: Path,
) -> None:
    metadata = {
        'budget_ratio': 1.125,
        'dataset': args.dataset,
        'product': 'P2',
        'route': 'M1934-b1.125-rms_m4',
    }
    with conn.transaction():
        conn.execute(
            sql.SQL("""
                SELECT ii42_model_register(
                    {}::regclass,
                    %s,
                    %s,
                    %s::jsonb
                )
            """).format(sql.Literal(f'{args.p2_schema}.models')),
            (model_id, str(model_path), json.dumps(metadata)),
        )


def audit_source(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_table: str,
    total_dims: int,
) -> dict[str, Any]:
    source_schema, source_table = parse_relation(args.source_table)
    identity = conn.execute(
        sql.SQL("""
            SELECT
                (SELECT count(*) FROM {}.{}) AS base_rows,
                (SELECT count(*) FROM {}.{}) AS source_rows,
                (SELECT count(DISTINCT doc_id) FROM {}.{})
                    AS source_distinct_doc_ids,
                (
                    SELECT count(*)
                    FROM (
                        SELECT doc_id FROM {}.{}
                        EXCEPT
                        SELECT doc_id FROM {}.{}
                    ) AS missing_source
                ) AS missing_source_rows,
                (
                    SELECT count(*)
                    FROM (
                        SELECT doc_id FROM {}.{}
                        EXCEPT
                        SELECT doc_id FROM {}.{}
                    ) AS extra_source
                ) AS extra_source_rows
        """).format(
            qident(args.base_schema),
            qident(doc_table),
            qident(source_schema),
            qident(source_table),
            qident(source_schema),
            qident(source_table),
            qident(args.base_schema),
            qident(doc_table),
            qident(source_schema),
            qident(source_table),
            qident(source_schema),
            qident(source_table),
            qident(args.base_schema),
            qident(doc_table),
        ),
    ).fetchone()
    assert identity is not None
    identity_keys = (
        'base_rows',
        'source_rows',
        'source_distinct_doc_ids',
        'missing_source_rows',
        'extra_source_rows',
    )
    identity_payload = {
        key: int(value) for key, value in zip(identity_keys, identity)
    }
    if (
        identity_payload['base_rows'] != identity_payload['source_rows']
        or identity_payload['source_rows']
        != identity_payload['source_distinct_doc_ids']
        or identity_payload['missing_source_rows'] != 0
        or identity_payload['extra_source_rows'] != 0
    ):
        raise RuntimeError(f'P2 source/base document mismatch: {identity_payload}')

    table_status_row = conn.execute(
        sql.SQL("""
            SELECT ii42_evidence_atom_table_status(
                {}::regclass,
                'doc_id'::name,
                'atom_ids'::name,
                'atom_impacts'::name,
                NULL::name
            )
        """).format(sql.Literal(args.source_table)),
    ).fetchone()
    assert table_status_row is not None
    table_status = table_status_row[0]
    if not isinstance(table_status, dict):
        raise TypeError('unexpected atom table status payload')
    if table_status.get('is_valid') is not True:
        raise RuntimeError(f'invalid P2 source atom table: {table_status}')

    stats_row = conn.execute(
        sql.SQL("""
            SELECT
                sum(cardinality(atom_ids))::int8,
                max((SELECT max(atom_id) FROM unnest(atom_ids) AS atom_id))
            FROM {}.{}
        """).format(qident(source_schema), qident(source_table)),
    ).fetchone()
    assert stats_row is not None
    source_postings = int(stats_row[0] or 0)
    maximum_atom_id = int(stats_row[1])
    if maximum_atom_id >= total_dims:
        raise RuntimeError(
            f'P2 source atom {maximum_atom_id} exceeds {total_dims} dims',
        )
    return {
        'atom_table_status': table_status,
        'identity': identity_payload,
        'maximum_atom_id': maximum_atom_id,
        'source_postings': source_postings,
        'total_dims': total_dims,
    }


def attach_query_calibration_statistics(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    model_path: Path,
    total_dims: int,
) -> dict[str, Any]:
    source_schema, source_table = parse_relation(args.source_table)
    squared_sum = np.zeros(total_dims, dtype=np.float64)
    document_count = 0
    cursor_name = f'p2_rms_{safe_name(args.dataset)}'[:60]
    with conn.cursor(name=cursor_name) as cursor:
        cursor.itersize = 512
        cursor.execute(
            sql.SQL('SELECT atom_ids, atom_impacts FROM {}.{}').format(
                qident(source_schema),
                qident(source_table),
            ),
        )
        for atom_ids, atom_impacts in cursor:
            ids = np.asarray(atom_ids, dtype=np.int64)
            impacts = np.asarray(atom_impacts, dtype=np.float64)
            if ids.shape != impacts.shape:
                raise RuntimeError('P2 RMS source atom/impact mismatch')
            np.add.at(squared_sum, ids, impacts * impacts)
            document_count += 1
    if document_count <= 0:
        raise RuntimeError('P2 RMS source contains no documents')

    rms = np.sqrt(squared_sum / document_count).astype(np.float32)
    stats_path = model_path / 'calibration/query_calibration_stats.npz'
    temporary = stats_path.with_suffix('.npz.partial')
    with temporary.open('wb') as handle:
        np.savez_compressed(
            handle,
            document_count=np.asarray(document_count, dtype=np.int64),
            rms=rms,
            total_dims=np.asarray(total_dims, dtype=np.int64),
        )
    os.replace(temporary, stats_path)
    runtime_stats_path = (
        model_path / 'calibration/query_calibration_rms.f32'
    )
    runtime_temporary = runtime_stats_path.with_suffix('.f32.partial')
    with runtime_temporary.open('wb') as handle:
        handle.write(struct.pack(
            '<8sIIQ',
            b'II42P2R1',
            1,
            total_dims,
            document_count,
        ))
        handle.write(rms.astype('<f4', copy=False).tobytes(order='C'))
    os.replace(runtime_temporary, runtime_stats_path)

    scoring_path = model_path / 'calibration/scoring_profile.json'
    scoring = json.loads(scoring_path.read_text(encoding='utf-8'))
    scoring['query_compiler']['corpus_statistics'] = {
        'artifact': 'calibration/query_calibration_stats.npz',
        'document_count': document_count,
        'method': 'column_rms_over_all_documents',
        'runtime_artifact': 'calibration/query_calibration_rms.f32',
        'source_table': args.source_table,
    }
    write_json(scoring_path, scoring)

    contract_path = model_path / 'provenance/p2_contract.json'
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    contract['query_calibration_statistics'] = {
        'document_count': document_count,
        'path': str(stats_path.resolve()),
        'sha256': sha256_file(stats_path),
        'size': stats_path.stat().st_size,
        'source_table': args.source_table,
    }
    write_json(contract_path, contract)

    manifest_path = model_path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['artifacts']['query_calibration_statistics'] = {
        'path': 'calibration/query_calibration_stats.npz',
        'sha256': sha256_file(stats_path),
    }
    manifest['artifacts']['query_calibration_runtime'] = {
        'path': 'calibration/query_calibration_rms.f32',
        'sha256': sha256_file(runtime_stats_path),
    }
    manifest['artifacts']['p2_contract']['sha256'] = sha256_file(
        contract_path,
    )
    manifest['artifacts']['scoring_profile']['sha256'] = sha256_file(
        scoring_path,
    )
    manifest['runtime_parameters']['query_compiler_ready'] = True
    manifest['runtime_parameters']['text_query_runtime_ready'] = (
        manifest.get('runtime_abi') == 'ii42_p2_unified_text_atoms_v1'
    )
    write_json(manifest_path, manifest)
    return {
        'active_dimensions': int(np.count_nonzero(rms)),
        'document_count': document_count,
        'maximum_rms': float(rms.max(initial=0.0)),
        'path': str(stats_path),
        'runtime_path': str(runtime_stats_path),
        'runtime_sha256': sha256_file(runtime_stats_path),
        'runtime_size': runtime_stats_path.stat().st_size,
        'sha256': sha256_file(stats_path),
        'size': stats_path.stat().st_size,
    }


def ensure_model_index(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    atom_space: str,
    doc_table: str,
    generation_id: str,
    index_name: str,
    model_id: str,
    model_path: Path,
) -> float:
    started = time.perf_counter()
    with conn.transaction():
        if args.recreate_index:
            existing_index = conn.execute(
                'SELECT to_regclass(%s)',
                (f'{args.base_schema}.{index_name}',),
            ).fetchone()[0]
            if existing_index is not None:
                conn.execute(
                    'SELECT ii42_index_drop(%s::regclass)',
                    (f'{args.base_schema}.{index_name}',),
                )
        conn.execute(
            sql.SQL("""
                CREATE INDEX IF NOT EXISTS {}
                ON {}.{}
                USING ii42 (text_content)
                WITH (
                    sae = true,
                    model = {},
                    model_path = {},
                    generation_table = {},
                    generation_id = {},
                    atom_space = {},
                    scoring_profile = {},
                    model_only = true,
                    consistency = 'eventual'
                )
            """).format(
                qident(index_name),
                qident(args.base_schema),
                qident(doc_table),
                sql.Literal(model_id),
                sql.Literal(str(model_path)),
                sql.Literal(f'{args.p2_schema}.generations'),
                sql.Literal(generation_id),
                sql.Literal(atom_space),
                sql.Literal(DEFAULT_SCORING_PROFILE),
            ),
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    options_row = conn.execute(
        sql.SQL('SELECT ii42_index_model_options({}::regclass)').format(
            sql.Literal(f'{args.base_schema}.{index_name}'),
        ),
    ).fetchone()
    assert options_row is not None
    options = options_row[0]
    if not isinstance(options, dict) or options.get('model_only') is not True:
        raise RuntimeError(f'P2 index is not model_only: {options}')
    return elapsed_ms


def build_plan(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    index_name: str,
) -> dict[str, Any]:
    row = conn.execute(
        sql.SQL("""
            SELECT ii42_model_generation_build_plan(
                {}::regclass,
                {}::regclass,
                'doc_id'::name,
                'atom_ids'::name,
                'atom_impacts'::name,
                %s,
                NULL::name
            )
        """).format(
            sql.Literal(f'{args.base_schema}.{index_name}'),
            sql.Literal(args.source_table),
        ),
        (args.impact_head_size,),
    ).fetchone()
    assert row is not None
    value = row[0]
    if not isinstance(value, dict):
        raise TypeError('unexpected P2 build plan payload')
    return value


def publish_generation(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    index_name: str,
) -> float:
    metadata = {
        'budget_ratio': 1.125,
        'dataset': args.dataset,
        'product': 'P2',
        'route': 'M1934-b1.125-rms_m4',
        'source': 'publish_p2_b1125_to_ii42_pg',
    }
    started = time.perf_counter()
    with conn.transaction():
        conn.execute(
            sql.SQL("""
                SELECT ii42_model_generation_upsert_from_table(
                    {}::regclass,
                    {}::regclass,
                    'doc_id'::name,
                    'atom_ids'::name,
                    'atom_impacts'::name,
                    %s,
                    NULL::name,
                    %s::jsonb
                )
            """).format(
                sql.Literal(f'{args.base_schema}.{index_name}'),
                sql.Literal(args.source_table),
            ),
            (args.impact_head_size, json.dumps(metadata)),
        )
    return (time.perf_counter() - started) * 1000.0


def collect_status(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    generation_id: str,
    index_name: str,
) -> dict[str, Any]:
    index_regclass = f'{args.base_schema}.{index_name}'
    generation_regclass = f'{args.p2_schema}.generations'
    row = conn.execute(
        sql.SQL("""
            SELECT
                ii42_index_status({}::regclass),
                ii42_index_options({}::regclass),
                pg_relation_size({}::regclass),
                pg_total_relation_size({}::regclass),
                octet_length(generation),
                pg_column_size(generation)
            FROM {}.generations
            WHERE generation_id = %s
        """).format(
            sql.Literal(index_regclass),
            sql.Literal(index_regclass),
            sql.Literal(index_regclass),
            sql.Literal(generation_regclass),
            qident(args.p2_schema),
        ),
        (generation_id,),
    ).fetchone()
    if row is None:
        index_status = conn.execute(
            sql.SQL('SELECT ii42_index_status({}::regclass)').format(
                sql.Literal(index_regclass)
            ),
        ).fetchone()[0]
        return {
            'deployment_status': index_status.get('deployment'),
            'generation_present': False,
            'index_status': index_status,
        }
    return {
        'deployment_status': row[0].get('deployment'),
        'generation_present': True,
        'index_status': row[0],
        'index_options': row[1],
        'model_only_anchor_bytes': int(row[2]),
        'generation_relation_bytes': int(row[3]),
        'generation_payload_bytes': int(row[4]),
        'generation_stored_bytes': int(row[5]),
    }


def run_publish(args: argparse.Namespace) -> dict[str, Any]:
    if args.impact_head_size <= 0:
        raise ValueError('--impact-head-size must be positive')
    for path in (args.lexical_vocabulary, args.query_atoms):
        if not path.is_file():
            raise FileNotFoundError(path)
    names = resolved_names(args)
    model_path, manifest, atom_space = create_checkout(
        args,
        model_id=names['model_id'],
    )
    total_dims = int(atom_space['latent_dims'])
    atom_space_name = str(atom_space['atom_space'])

    with psycopg.connect(args.dsn) as conn:
        conn.execute(
            'SELECT set_config(%s, %s, false)',
            ('statement_timeout', '0'),
        )
        doc_table = fetch_dataset_table(
            conn,
            base_schema=args.base_schema,
            dataset=args.dataset,
        )
        source_audit = audit_source(
            conn,
            args=args,
            doc_table=doc_table,
            total_dims=total_dims,
        )
        query_calibration_statistics = attach_query_calibration_statistics(
            conn,
            args=args,
            model_path=model_path,
            total_dims=total_dims,
        )
        manifest = json.loads(
            (model_path / 'manifest.json').read_text(encoding='utf-8'),
        )
        ensure_registry(conn, p2_schema=args.p2_schema)
        register_model(
            conn,
            args=args,
            model_id=names['model_id'],
            model_path=model_path,
        )
        index_build_ms = ensure_model_index(
            conn,
            args=args,
            atom_space=atom_space_name,
            doc_table=doc_table,
            generation_id=names['generation_id'],
            index_name=names['index_name'],
            model_id=names['model_id'],
            model_path=model_path,
        )
        plan = build_plan(conn, args=args, index_name=names['index_name'])
        generation_build_ms: float | None = None
        if args.publish:
            if plan.get('can_publish') is not True:
                raise RuntimeError(f'P2 build plan rejected publication: {plan}')
            generation_build_ms = publish_generation(
                conn,
                args=args,
                index_name=names['index_name'],
            )
        status = collect_status(
            conn,
            args=args,
            generation_id=names['generation_id'],
            index_name=names['index_name'],
        )

    return {
        'atom_space': atom_space_name,
        'build_plan': plan,
        'dataset': args.dataset,
        'generation_build_ms': generation_build_ms,
        'generation_id': names['generation_id'],
        'index_build_ms': index_build_ms,
        'index_name': f'{args.base_schema}.{names["index_name"]}',
        'manifest': manifest,
        'model_id': names['model_id'],
        'model_path': str(model_path),
        'product': 'P2',
        'published': bool(args.publish),
        'query_calibration_statistics': query_calibration_statistics,
        'source_audit': source_audit,
        'source_table': args.source_table,
        'status': status,
    }


def main() -> int:
    args = parse_args()
    payload = run_publish(args)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
