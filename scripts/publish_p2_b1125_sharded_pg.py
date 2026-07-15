#!/usr/bin/env python3
"""Publish a full P2.1 source as bounded native II-42 generations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import time
from typing import Any

import numpy as np
import psycopg
from psycopg import sql

from publish_p2_b1125_to_ii42_pg import (
    DEFAULT_BASE_SCHEMA,
    DEFAULT_DSN,
    DEFAULT_MODEL_ROOT,
    create_checkout,
    ensure_model_index,
    ensure_registry,
    fetch_dataset_table,
    register_model,
    safe_name,
    sha256_file,
    write_json,
)


SOURCE_SCHEMA = 'p2_b1125_streaming_pg_v1'
DEFAULT_P2_SCHEMA = 'ii42_p2_full'
DEFAULT_TABLESPACE = 'ii42_m603_betty'
SCORING_PROFILE = 'p2_unified_sparse_dot_v1'
COMPATIBILITY_METADATA_KEYS = frozenset({
    'model_id',
    'scoring_profile',
})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--source-manifest', required=True, type=Path)
    parser.add_argument('--semantic-runtime-dir', required=True, type=Path)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--p2-schema', default=DEFAULT_P2_SCHEMA)
    parser.add_argument('--tablespace', default=DEFAULT_TABLESPACE)
    parser.add_argument('--model-root', type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument('--model-id', default='')
    parser.add_argument('--atom-space', default='')
    parser.add_argument('--index-name', default='')
    parser.add_argument('--generation-prefix', default='')
    parser.add_argument('--impact-head-size', type=int, default=1024)
    parser.add_argument('--start-partition', type=int, default=0)
    parser.add_argument('--max-partitions', type=int, default=0)
    parser.add_argument('--work-mem', default='512MB')
    parser.add_argument('--recreate-index', action='store_true')
    parser.add_argument('--reuse-checkout', action='store_true')
    parser.add_argument('--reuse-existing', action='store_true')
    parser.add_argument('--replace-existing', action='store_true')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def parse_relation(value: str) -> tuple[str, str]:
    parts = value.split('.')
    if len(parts) != 2 or not all(parts):
        raise ValueError(f'expected schema.table relation, got {value!r}')
    return parts[0], parts[1]


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    write_json(temporary, payload)
    os.replace(temporary, path)


def load_source_manifest(
    path: Path,
    *,
    dataset: str,
) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('schema') != SOURCE_SCHEMA:
        raise ValueError(f'unsupported P2 source manifest: {path}')
    contract = manifest.get('contract')
    if not isinstance(contract, dict) or contract.get('dataset') != dataset:
        raise ValueError('P2 source manifest dataset mismatch')
    if float(contract.get('budget_ratio', 0.0)) != 1.125:
        raise ValueError('P2 source manifest is not the B1.125 route')
    partitions = manifest.get('partitions')
    if not isinstance(partitions, list) or not partitions:
        raise ValueError('P2 source manifest has no partitions')
    expected_ids = list(range(len(partitions)))
    actual_ids = [int(row['partition_id']) for row in partitions]
    if actual_ids != expected_ids:
        raise ValueError('P2 source partitions are not contiguous')
    for key in (
        'lexical_vocabulary',
        'query_atoms',
        'query_calibration_stats',
    ):
        artifact = Path(manifest['outputs'][key])
        if not artifact.is_file() or artifact.stat().st_size <= 0:
            raise FileNotFoundError(artifact)
    return manifest


def resolved_names(
    args: argparse.Namespace,
) -> dict[str, str]:
    key = safe_name(args.dataset)
    return {
        'generation_prefix': (
            args.generation_prefix or f'{key}_p2_b1125'
        ),
        'index_name': (
            args.index_name or f'docs_{key}_p2_b1125_full_idx'
        ),
        'model_id': (
            args.model_id or f'ii42_p2_m1934_b1125_{key}_full'
        ),
    }


def install_query_calibration(
    *,
    model_path: Path,
    source_manifest: Path,
    source_relation: str,
    source_stats: Path,
    total_dims: int,
    document_count: int,
) -> dict[str, Any]:
    with np.load(source_stats) as payload:
        rms = payload['rms'].astype(np.float32, copy=True)
        source_count = int(payload['document_count'])
        source_dims = int(payload['total_dims'])
    if source_count != document_count or source_dims != total_dims:
        raise ValueError('P2 query calibration statistics mismatch')
    if rms.shape != (total_dims,) or not np.all(np.isfinite(rms)):
        raise ValueError('invalid P2 query calibration RMS')
    if np.any(rms < 0.0):
        raise ValueError('P2 query calibration RMS contains negatives')

    stats_path = model_path / 'calibration/query_calibration_stats.npz'
    shutil.copy2(source_stats, stats_path)
    runtime_path = model_path / 'calibration/query_calibration_rms.f32'
    temporary = runtime_path.with_suffix('.f32.partial')
    with temporary.open('wb') as handle:
        handle.write(struct.pack(
            '<8sIIQ',
            b'II42P2R1',
            1,
            total_dims,
            document_count,
        ))
        handle.write(rms.astype('<f4', copy=False).tobytes(order='C'))
    os.replace(temporary, runtime_path)

    scoring_path = model_path / 'calibration/scoring_profile.json'
    scoring = json.loads(scoring_path.read_text(encoding='utf-8'))
    scoring['query_compiler']['corpus_statistics'] = {
        'artifact': 'calibration/query_calibration_stats.npz',
        'document_count': document_count,
        'method': 'column_rms_over_all_documents',
        'runtime_artifact': 'calibration/query_calibration_rms.f32',
        'source_manifest': str(source_manifest.resolve()),
        'source_table': source_relation,
    }
    write_json(scoring_path, scoring)

    contract_path = model_path / 'provenance/p2_contract.json'
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    contract['query_calibration_statistics'] = {
        'document_count': document_count,
        'path': str(stats_path.resolve()),
        'sha256': sha256_file(stats_path),
        'size': stats_path.stat().st_size,
        'source_manifest': {
            'path': str(source_manifest.resolve()),
            'sha256': sha256_file(source_manifest),
        },
        'source_table': source_relation,
    }
    write_json(contract_path, contract)

    manifest_path = model_path / 'manifest.json'
    checkout_manifest = json.loads(
        manifest_path.read_text(encoding='utf-8'),
    )
    checkout_manifest['artifacts']['query_calibration_statistics'] = {
        'path': 'calibration/query_calibration_stats.npz',
        'sha256': sha256_file(stats_path),
    }
    checkout_manifest['artifacts']['query_calibration_runtime'] = {
        'path': 'calibration/query_calibration_rms.f32',
        'sha256': sha256_file(runtime_path),
    }
    checkout_manifest['artifacts']['p2_contract']['sha256'] = (
        sha256_file(contract_path)
    )
    checkout_manifest['artifacts']['scoring_profile']['sha256'] = (
        sha256_file(scoring_path)
    )
    checkout_manifest['runtime_parameters']['query_compiler_ready'] = True
    checkout_manifest['runtime_parameters']['text_query_runtime_ready'] = (
        checkout_manifest.get('runtime_abi')
        == 'ii42_p2_unified_text_atoms_v1'
    )
    write_json(manifest_path, checkout_manifest)
    return {
        'active_dimensions': int(np.count_nonzero(rms)),
        'document_count': document_count,
        'maximum_rms': float(rms.max(initial=0.0)),
        'runtime_sha256': sha256_file(runtime_path),
        'sha256': sha256_file(stats_path),
        'total_dimensions': total_dims,
    }


def relation_tablespace(
    conn: psycopg.Connection[Any],
    relation: str,
) -> str:
    row = conn.execute(
        """
        SELECT COALESCE(t.spcname, d.spcname)
        FROM pg_class c
        CROSS JOIN pg_database db
        JOIN pg_tablespace d ON d.oid = db.dattablespace
        LEFT JOIN pg_tablespace t ON t.oid = c.reltablespace
        WHERE c.oid = %s::regclass
          AND db.datname = current_database()
        """,
        (relation,),
    ).fetchone()
    if row is None:
        raise ValueError(f'missing relation: {relation}')
    return str(row[0])


def ensure_generation_tablespace(
    conn: psycopg.Connection[Any],
    *,
    p2_schema: str,
    tablespace: str,
) -> None:
    if not tablespace:
        return
    relation = f'{p2_schema}.generations'
    if relation_tablespace(conn, relation) != tablespace:
        with conn.transaction():
            conn.execute(
                sql.SQL('ALTER TABLE {}.{} SET TABLESPACE {}').format(
                    sql.Identifier(p2_schema),
                    sql.Identifier('generations'),
                    sql.Identifier(tablespace),
                ),
            )
    indexes = conn.execute(
        """
        SELECT indexrelid::regclass::text
        FROM pg_index
        WHERE indrelid = %s::regclass
        """,
        (relation,),
    ).fetchall()
    for (index_relation,) in indexes:
        if relation_tablespace(conn, str(index_relation)) == tablespace:
            continue
        index_schema, index_name = parse_relation(str(index_relation))
        with conn.transaction():
            conn.execute(
                sql.SQL('ALTER INDEX {}.{} SET TABLESPACE {}').format(
                    sql.Identifier(index_schema),
                    sql.Identifier(index_name),
                    sql.Identifier(tablespace),
                ),
            )


def audit_partition(
    conn: psycopg.Connection[Any],
    *,
    expected: dict[str, Any],
    total_dims: int,
) -> dict[str, Any]:
    relation = str(expected['relation'])
    status_row = conn.execute(
        """
        SELECT ii42_evidence_atom_table_status(
            %s::regclass,
            'doc_id'::name,
            'atom_ids'::name,
            'atom_impacts'::name,
            NULL::name
        )
        """,
        (relation,),
    ).fetchone()
    if status_row is None or status_row[0].get('is_valid') is not True:
        raise RuntimeError(f'invalid P2 source partition: {relation}')
    schema_name, table_name = parse_relation(relation)
    row = conn.execute(
        sql.SQL("""
            SELECT
                count(*)::int8,
                count(DISTINCT doc_id)::int8,
                sum(cardinality(atom_ids))::int8,
                min(source_ordinal)::int8,
                max(source_ordinal)::int8,
                max((SELECT max(atom_id) FROM unnest(atom_ids) atom_id))
            FROM {}.{}
        """).format(
            sql.Identifier(schema_name),
            sql.Identifier(table_name),
        ),
    ).fetchone()
    assert row is not None
    actual = {
        'document_count': int(row[0]),
        'distinct_document_count': int(row[1]),
        'postings': int(row[2]),
        'source_ordinal_min': int(row[3]),
        'source_ordinal_max': int(row[4]),
        'maximum_atom_id': int(row[5]),
    }
    if actual['document_count'] != int(expected['document_count']):
        raise RuntimeError(f'P2 partition row mismatch: {relation}')
    if actual['distinct_document_count'] != actual['document_count']:
        raise RuntimeError(f'P2 partition has duplicate docs: {relation}')
    if actual['postings'] != int(expected['postings']):
        raise RuntimeError(f'P2 partition posting mismatch: {relation}')
    if actual['maximum_atom_id'] >= total_dims:
        raise RuntimeError(f'P2 partition atom is outside space: {relation}')
    return {
        **actual,
        'relation': relation,
        'table_status': status_row[0],
    }


def generation_metadata(
    *,
    args: argparse.Namespace,
    generation_id: str,
    manifest_sha256: str,
    model_id: str,
    partition: dict[str, Any],
) -> dict[str, Any]:
    return {
        'atom_space': args.atom_space,
        'budget_ratio': 1.125,
        'dataset': args.dataset,
        'generation_id': generation_id,
        'impact_head_size': args.impact_head_size,
        'model_id': model_id,
        'partition_id': int(partition['partition_id']),
        'product': 'P2.1',
        'route': 'M1934-b1.125-rms_m4',
        'scoring_profile': SCORING_PROFILE,
        'source_manifest_sha256': manifest_sha256,
        'source_postings': int(partition['postings']),
        'source_rows': int(partition['document_count']),
        'source_table': str(partition['relation']),
    }


def existing_generation(
    conn: psycopg.Connection[Any],
    *,
    generation_id: str,
    p2_schema: str,
) -> dict[str, Any] | None:
    row = conn.execute(
        sql.SQL("""
            SELECT metadata, octet_length(generation), pg_column_size(generation)
            FROM {}.generations
            WHERE generation_id = %s
        """).format(sql.Identifier(p2_schema)),
        (generation_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        'metadata': row[0],
        'payload_bytes': int(row[1]),
        'stored_bytes': int(row[2]),
    }


def generation_metadata_matches(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    allowed_engine_keys = {'generation_bytes'}
    if set(actual) - set(expected) - allowed_engine_keys:
        return False
    return all(actual.get(key) == value for key, value in expected.items())


def generation_metadata_upgradeable(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    allowed_engine_keys = {'generation_bytes'}
    missing = set(expected) - set(actual)
    if not missing or not missing <= COMPATIBILITY_METADATA_KEYS:
        return False
    if set(actual) - set(expected) - allowed_engine_keys:
        return False
    return all(
        actual.get(key) == value
        for key, value in expected.items()
        if key in actual
    )


def upgrade_generation_metadata(
    conn: psycopg.Connection[Any],
    *,
    generation_id: str,
    metadata: dict[str, Any],
    p2_schema: str,
) -> dict[str, Any]:
    with conn.transaction():
        conn.execute(
            sql.SQL("""
                UPDATE {}.generations
                SET metadata = metadata || %s::jsonb
                WHERE generation_id = %s
            """).format(sql.Identifier(p2_schema)),
            (json.dumps(metadata, sort_keys=True), generation_id),
        )
    upgraded = existing_generation(
        conn,
        generation_id=generation_id,
        p2_schema=p2_schema,
    )
    if upgraded is None or not generation_metadata_matches(
        upgraded['metadata'],
        metadata,
    ):
        raise RuntimeError(
            f'failed to upgrade P2 generation metadata: {generation_id}',
        )
    return upgraded


def publish_partition(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    generation_id: str,
    metadata: dict[str, Any],
    relation: str,
) -> dict[str, Any]:
    started = time.perf_counter()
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
                        NULL::name
                    ),
                    %s::jsonb
                )
            """).format(
                sql.Literal(f'{args.p2_schema}.generations'),
                sql.Literal(relation),
            ),
            (
                generation_id,
                args.impact_head_size,
                json.dumps(metadata, sort_keys=True),
            ),
        )
    status = existing_generation(
        conn,
        generation_id=generation_id,
        p2_schema=args.p2_schema,
    )
    assert status is not None
    return {
        **status,
        'build_ms': (time.perf_counter() - started) * 1000.0,
        'generation_id': generation_id,
        'reused': False,
    }


def validate_args(args: argparse.Namespace) -> None:
    if args.impact_head_size <= 0:
        raise ValueError('--impact-head-size must be positive')
    if args.start_partition < 0 or args.max_partitions < 0:
        raise ValueError('partition bounds must be non-negative')
    if args.reuse_existing and args.replace_existing:
        raise ValueError('reuse and replace are mutually exclusive')
    if not args.semantic_runtime_dir.is_dir():
        raise FileNotFoundError(args.semantic_runtime_dir)


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    source_manifest = load_source_manifest(
        args.source_manifest,
        dataset=args.dataset,
    )
    names = resolved_names(args)
    if not args.atom_space:
        args.atom_space = (
            f'p2_m1934_b1125_{safe_name(args.dataset)}_full_v1'
        )
    args.lexical_vocabulary = Path(
        source_manifest['outputs']['lexical_vocabulary'],
    )
    args.query_atoms = Path(source_manifest['outputs']['query_atoms'])
    args.source_table = source_manifest['contract']['atom_relation']
    model_path, checkout_manifest, atom_space = create_checkout(
        args,
        model_id=names['model_id'],
    )
    total_dims = int(atom_space['latent_dims'])
    if total_dims != int(source_manifest['contract']['total_dimensions']):
        raise RuntimeError('P2 checkout/source atom-space mismatch')
    document_count = int(source_manifest['statistics']['document_count'])
    calibration = install_query_calibration(
        model_path=model_path,
        source_manifest=args.source_manifest,
        source_relation=args.source_table,
        source_stats=Path(
            source_manifest['outputs']['query_calibration_stats'],
        ),
        total_dims=total_dims,
        document_count=document_count,
    )
    checkout_manifest = json.loads(
        (model_path / 'manifest.json').read_text(encoding='utf-8'),
    )

    selected = source_manifest['partitions'][args.start_partition:]
    if args.max_partitions:
        selected = selected[:args.max_partitions]
    if not selected:
        raise ValueError('no P2 source partitions selected')
    source_digest = sha256_file(args.source_manifest)
    result: dict[str, Any] = {
        'atom_space': str(atom_space['atom_space']),
        'calibration': calibration,
        'dataset': args.dataset,
        'generation_prefix': names['generation_prefix'],
        'generation_table': f'{args.p2_schema}.generations',
        'generations': [],
        'index_regclass': f'{args.base_schema}.{names["index_name"]}',
        'manifest': checkout_manifest,
        'model_id': names['model_id'],
        'model_path': str(model_path),
        'product': 'P2.1',
        'published': bool(args.publish),
        'source_manifest': str(args.source_manifest.resolve()),
        'source_manifest_sha256': source_digest,
        'source_partitions': len(source_manifest['partitions']),
        'tablespace': args.tablespace,
    }

    with psycopg.connect(args.dsn) as conn:
        conn.execute('SELECT set_config(%s, %s, false)', (
            'statement_timeout',
            '0',
        ))
        conn.execute('SELECT set_config(%s, %s, false)', (
            'work_mem',
            args.work_mem,
        ))
        doc_table = fetch_dataset_table(
            conn,
            base_schema=args.base_schema,
            dataset=args.dataset,
        )
        base_rows = int(conn.execute(
            sql.SQL('SELECT count(*) FROM {}.{}').format(
                sql.Identifier(args.base_schema),
                sql.Identifier(doc_table),
            ),
        ).fetchone()[0])
        if base_rows != document_count:
            raise RuntimeError('P2 source/base document count mismatch')

        audits = [
            audit_partition(conn, expected=row, total_dims=total_dims)
            for row in selected
        ]
        if args.start_partition == 0 and len(selected) == len(
            source_manifest['partitions'],
        ):
            if sum(row['document_count'] for row in audits) != base_rows:
                raise RuntimeError('P2 partition document total mismatch')
            if sum(row['postings'] for row in audits) != int(
                source_manifest['statistics']['combined_postings'],
            ):
                raise RuntimeError('P2 partition posting total mismatch')
            expected_ordinal = 0
            for row in audits:
                if row['source_ordinal_min'] != expected_ordinal:
                    raise RuntimeError('P2 source ordinal sequence has a gap')
                expected_ordinal = row['source_ordinal_max'] + 1
            if expected_ordinal != base_rows:
                raise RuntimeError('P2 source ordinal total mismatch')
        result['partition_audits'] = audits

        ensure_registry(conn, p2_schema=args.p2_schema)
        ensure_generation_tablespace(
            conn,
            p2_schema=args.p2_schema,
            tablespace=args.tablespace,
        )
        register_model(
            conn,
            args=args,
            model_id=names['model_id'],
            model_path=model_path,
        )
        anchor_generation = (
            f'{names["generation_prefix"]}_p'
            f'{int(selected[0]["partition_id"]):04d}'
        )
        result['index_build_ms'] = ensure_model_index(
            conn,
            args=args,
            atom_space=str(atom_space['atom_space']),
            doc_table=doc_table,
            generation_id=anchor_generation,
            index_name=names['index_name'],
            model_id=names['model_id'],
            model_path=model_path,
        )

        for partition in selected:
            partition_id = int(partition['partition_id'])
            generation_id = (
                f'{names["generation_prefix"]}_p{partition_id:04d}'
            )
            metadata = generation_metadata(
                args=args,
                generation_id=generation_id,
                manifest_sha256=source_digest,
                model_id=names['model_id'],
                partition=partition,
            )
            current = existing_generation(
                conn,
                generation_id=generation_id,
                p2_schema=args.p2_schema,
            )
            if current is not None:
                if not generation_metadata_matches(
                    current['metadata'],
                    metadata,
                ):
                    if generation_metadata_upgradeable(
                        current['metadata'],
                        metadata,
                    ):
                        current = upgrade_generation_metadata(
                            conn,
                            generation_id=generation_id,
                            metadata=metadata,
                            p2_schema=args.p2_schema,
                        )
                    elif not args.replace_existing:
                        raise RuntimeError(
                            f'stale P2 generation: {generation_id}',
                        )
                if (
                    generation_metadata_matches(
                        current['metadata'],
                        metadata,
                    )
                    and args.reuse_existing
                ):
                    row = {
                        **current,
                        'generation_id': generation_id,
                        'reused': True,
                    }
                    result['generations'].append(row)
                    if args.output is not None:
                        atomic_write_json(args.output, result)
                    print(json.dumps(row, sort_keys=True), flush=True)
                    continue
                if (
                    generation_metadata_matches(
                        current['metadata'],
                        metadata,
                    )
                    and not args.replace_existing
                ):
                    raise RuntimeError(
                        f'P2 generation exists: {generation_id}',
                    )
            if not args.publish:
                row = {
                    'generation_id': generation_id,
                    'metadata': metadata,
                    'planned': True,
                    'source_table': partition['relation'],
                }
            else:
                row = publish_partition(
                    conn,
                    args=args,
                    generation_id=generation_id,
                    metadata=metadata,
                    relation=str(partition['relation']),
                )
            result['generations'].append(row)
            if args.output is not None:
                atomic_write_json(args.output, result)
            print(json.dumps(row, sort_keys=True), flush=True)

        result['generation_payload_bytes'] = sum(
            int(row.get('payload_bytes', 0))
            for row in result['generations']
        )
        result['generation_stored_bytes'] = sum(
            int(row.get('stored_bytes', 0))
            for row in result['generations']
        )
        result['generation_table_tablespace'] = relation_tablespace(
            conn,
            f'{args.p2_schema}.generations',
        )
    if args.output is not None:
        atomic_write_json(args.output, result)
    return result


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
