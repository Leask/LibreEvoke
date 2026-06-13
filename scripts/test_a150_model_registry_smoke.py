#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


DB_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
EATMH_MAGIC = b'EATMH001'
EATMH_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run an A150 model registry and reloption smoke test.',
    )
    parser.add_argument('--psql', default='psql')
    parser.add_argument('--admin-db', default='postgres')
    parser.add_argument('--db', default='ii42_a150_smoke')
    parser.add_argument('--keep-db', action='store_true')
    return parser.parse_args()


def psql_cmd(args: argparse.Namespace, dbname: str) -> list[str]:
    return [
        args.psql,
        '-X',
        '-d',
        dbname,
        '-v',
        'ON_ERROR_STOP=1',
    ]


def run_psql(args: argparse.Namespace, dbname: str, sql: str) -> str:
    result = subprocess.run(
        psql_cmd(args, dbname),
        input=sql,
        text=True,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result.stdout.strip()


def run_psql_expect_error(
    args: argparse.Namespace,
    dbname: str,
    sql: str,
    expected: str,
) -> None:
    result = subprocess.run(
        psql_cmd(args, dbname),
        input=sql,
        text=True,
        check=False,
        capture_output=True,
    )
    if result.returncode == 0:
        raise AssertionError('expected psql command to fail')
    combined = f'{result.stdout}\n{result.stderr}'
    if expected not in combined:
        raise AssertionError(
            f'expected error containing {expected!r}, got: {combined.strip()}',
        )


def db_cleanup_sql(dbname: str, create: bool) -> str:
    create_sql = ''
    if create:
        create_sql = f'CREATE DATABASE {dbname} TEMPLATE template0;'
    return f'''
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{dbname}'
          AND pid <> pg_backend_pid()
          AND NOT (
              COALESCE(backend_type, '') LIKE 'ii42%'
              OR COALESCE(application_name, '') LIKE 'ii42%'
          );

        DO $$
        DECLARE
            deadline timestamptz :=
                clock_timestamp() + interval '15 seconds';
        BEGIN
            LOOP
                EXIT WHEN NOT EXISTS (
                    SELECT 1
                    FROM pg_stat_activity
                    WHERE datname = '{dbname}'
                      AND pid <> pg_backend_pid()
                      AND (
                          COALESCE(backend_type, '') LIKE 'ii42%'
                          OR COALESCE(application_name, '') LIKE 'ii42%'
                      )
                );
                IF clock_timestamp() >= deadline THEN
                    RAISE EXCEPTION
                        'timed out waiting for ii42 background workers on %',
                        '{dbname}';
                END IF;
                PERFORM pg_sleep(0.1);
            END LOOP;
        END;
        $$;

        DROP DATABASE IF EXISTS {dbname};
        {create_sql}
        '''


def validate_db_name(dbname: str) -> None:
    if DB_NAME_RE.fullmatch(dbname) is None:
        raise ValueError(f'unsafe database name: {dbname}')


def reset_db(args: argparse.Namespace) -> None:
    validate_db_name(args.db)
    run_psql(args, args.admin_db, db_cleanup_sql(args.db, create=True))


def drop_db(args: argparse.Namespace) -> None:
    validate_db_name(args.db)
    run_psql(args, args.admin_db, db_cleanup_sql(args.db, create=False))


def write_model_checkout(root: Path) -> Path:
    model_path = root / 'pplx_sae_m150_a150_smoke'
    (model_path / 'encoder').mkdir(parents=True)
    (model_path / 'sae').mkdir()
    calibration_dir = model_path / 'calibration'
    calibration_dir.mkdir()
    scoring_path = calibration_dir / 'scoring_profile.json'
    scoring_sha = write_scoring_profile(scoring_path)
    manifest = {
        'schema_version': 1,
        'model_id': 'pplx_sae_m150_a150_smoke',
        'api_version': 'A150',
        'encoder_type': 'text_to_sae_atoms',
        'runtime': 'mock',
        'runtime_parameters': {
            'max_batch_size': 1,
            'runtime_note': 'mock-fixture',
        },
        'latent_dims': 128,
        'query_active': 16,
        'doc_active': 32,
        'index_compatibility': {
            'atom_space': 'a150_smoke',
            'scoring': 'bm25sae_v1',
        },
        'runtime_test_queries': {
            'semantic sparse atoms': {
                'atoms': [0, 1, 2],
                'weights': [2.0, 1.0, 0.5],
            },
            'default': {
                'atoms': [0, 1, 2],
                'weights': [2.0, 1.0, 0.5],
            },
        },
        'artifacts': {
            'scoring_profile': {
                'path': 'calibration/scoring_profile.json',
                'sha256': scoring_sha,
            },
        },
    }
    (model_path / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True),
        encoding='utf-8',
    )
    return model_path


def write_invalid_model_checkout(root: Path) -> Path:
    model_path = root / 'invalid_a150_smoke'
    model_path.mkdir()
    manifest = {
        'schema_version': 1,
        'model_id': 'invalid_a150_smoke',
    }
    (model_path / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True),
        encoding='utf-8',
    )
    return model_path


def write_mismatched_model_checkout(root: Path) -> Path:
    model_path = root / 'mismatched_a150_smoke'
    model_path.mkdir()
    manifest = {
        'schema_version': 1,
        'model_id': 'manifest_model_id',
        'api_version': 'A150',
        'encoder_type': 'text_to_sae_atoms',
        'runtime': 'mock',
        'latent_dims': 128,
        'index_compatibility': {
            'atom_space': 'a150_smoke',
            'scoring': 'bm25sae_v1',
        },
    }
    (model_path / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True),
        encoding='utf-8',
    )
    return model_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8192), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_scoring_profile(path: Path) -> str:
    payload = {
        'profile': 'bm25sae_v1',
        'version': 1,
        'score_inputs': ['bm25', 'sae'],
        'dense_runtime_dependency': False,
        'normalization': {
            'bm25': {
                'method': 'max_in_candidate_pool',
                'epsilon': 1e-6,
            },
            'sae': {
                'method': 'impact_dot',
                'clamp_min': 0.0,
            },
        },
        'weights': {
            'bm25': 0.35,
            'sae': 0.65,
        },
        'query_scale': {
            'default': 1.0,
            'min': 0.0,
            'max': 4.0,
            'source': 'model_or_profile',
        },
        'admission_policy': {
            'bm25_candidates': 100,
            'sae_candidates': 100,
            'candidate_union': True,
        },
        'fanout_policy': {
            'max_atom_df': 0.05,
            'high_df_action': 'downweight',
        },
        'tie_break': ['score desc', 'doc id asc'],
        'diagnostics': {
            'source_contribution': True,
            'candidate_docs': True,
        },
    }
    path.write_text(
        json.dumps(payload, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return sha256_file(path)


def write_a170_model_checkout(
    root: Path,
    *,
    bad_checksum: bool = False,
    bad_path: str | None = None,
    runtime_abi: str = 'ii42_onnx_text_atoms_v1',
    bad_runtime_io: bool = False,
) -> Path:
    if runtime_abi != 'ii42_onnx_text_atoms_v1':
        suffix = 'bad_runtime_abi'
    elif bad_runtime_io:
        suffix = 'bad_runtime_io'
    else:
        suffix = 'bad_checksum' if bad_checksum else (
            'bad_path' if bad_path else 'ok'
        )
    model_id = f'pplx_sae_a170_smoke_{suffix}'
    model_path = root / model_id
    encoder_dir = model_path / 'encoder'
    calibration_dir = model_path / 'calibration'
    encoder_dir.mkdir(parents=True)
    calibration_dir.mkdir()
    encoder_path = encoder_dir / 'model.onnx'
    tokenizer_path = encoder_dir / 'tokenizer.json'
    scoring_path = calibration_dir / 'scoring_profile.json'
    encoder_path.write_bytes(b'a170 smoke model\n')
    tokenizer_path.write_text('{"type": "mock-tokenizer"}\n', encoding='utf-8')
    scoring_sha = write_scoring_profile(scoring_path)

    encoder_relpath = bad_path or 'encoder/model.onnx'
    encoder_sha = sha256_file(encoder_path)
    if bad_checksum:
        encoder_sha = '0' * 64

    manifest = {
        'schema_version': 1,
        'api_version': 'A170',
        'model_id': model_id,
        'encoder_type': 'text_to_sae_atoms',
        'runtime': 'onnxruntime',
        'runtime_abi': runtime_abi,
        'model_format': 'onnx',
        'runtime_parameters': {
            'max_batch_size': 1,
            'intra_op_threads': 1,
        },
        'runtime_io': {
            'input_ids': '' if bad_runtime_io else 'input_ids',
            'atom_ids': 'atom_ids',
            'atom_weights': 'atom_weights',
        },
        'runtime_output': {
            'atom_id_dtype': 'int64',
            'atom_weight_dtype': 'float32',
            'max_atoms': 4096,
        },
        'latent_dims': 128,
        'query_active_default': 16,
        'doc_active_default': 32,
        'index_compatibility': {
            'atom_space': 'a150_smoke',
            'scoring': 'bm25sae_v1',
        },
        'artifacts': {
            'encoder': {
                'path': encoder_relpath,
                'sha256': encoder_sha,
            },
            'tokenizer': {
                'path': 'encoder/tokenizer.json',
                'sha256': sha256_file(tokenizer_path),
            },
            'scoring_profile': {
                'path': 'calibration/scoring_profile.json',
                'sha256': scoring_sha,
            },
        },
    }
    (model_path / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True),
        encoding='utf-8',
    )
    return model_path


def write_u8(parts: list[bytes], value: int) -> None:
    parts.append(struct.pack('<B', value))


def write_u32(parts: list[bytes], value: int) -> None:
    parts.append(struct.pack('<I', value))


def write_f32(parts: list[bytes], value: float) -> None:
    parts.append(struct.pack('<f', value))


def write_string(parts: list[bytes], value: str) -> None:
    encoded = value.encode('utf-8')
    write_u32(parts, len(encoded))
    parts.append(encoded)


def make_a160_evidence_payload() -> tuple[str, list[int], list[float], list[int]]:
    """Build a minimal EATMH001 payload matching the C reader contract."""
    doc_ids = ['doc-a', 'doc-b', 'doc-c']
    atoms = ['latent:gpu', 'token:cuda', 'token:optimization']
    sources = [1, 0, 0]
    doc_rows = [
        [(0, 0.35), (1, 1.00)],
        [(0, 0.90), (1, 0.20)],
        [(0, 0.40), (2, 0.95)],
    ]
    head_rows = [
        [(1, 0.90), (2, 0.40), (0, 0.35)],
        [(0, 1.00), (1, 0.20)],
        [(2, 0.95)],
    ]

    doc_starts = [0]
    doc_atom_ids: list[int] = []
    doc_impacts: list[float] = []
    for row in doc_rows:
        for atom_id, impact in row:
            doc_atom_ids.append(atom_id)
            doc_impacts.append(impact)
        doc_starts.append(len(doc_atom_ids))

    head_starts = [0]
    head_doc_ords: list[int] = []
    head_impacts: list[float] = []
    for row in head_rows:
        for doc_ord, impact in row:
            head_doc_ords.append(doc_ord)
            head_impacts.append(impact)
        head_starts.append(len(head_doc_ords))

    parts: list[bytes] = [EATMH_MAGIC]
    write_u32(parts, EATMH_VERSION)
    write_u32(parts, 3)
    write_u32(parts, len(doc_ids))
    write_u32(parts, len(atoms))
    write_u32(parts, len(doc_atom_ids))
    write_u32(parts, len(head_doc_ords))
    for doc_id in doc_ids:
        write_string(parts, doc_id)
    for atom, source in zip(atoms, sources):
        write_u8(parts, source)
        write_string(parts, atom)
    for value in doc_starts:
        write_u32(parts, value)
    for atom_id, impact in zip(doc_atom_ids, doc_impacts):
        write_u32(parts, atom_id)
        write_f32(parts, impact)
    for value in head_starts:
        write_u32(parts, value)
    for doc_ord, impact in zip(head_doc_ords, head_impacts):
        write_u32(parts, doc_ord)
        write_f32(parts, impact)

    query_atoms = [0, 1, 2]
    query_weights = [2.0, 1.0, 0.5]
    expected_doc_ords = [1, 0, 2]
    return b''.join(parts).hex(), query_atoms, query_weights, expected_doc_ords


def a160_builder_expr() -> str:
    return '''
        ii42_evidence_atom_build_generation(
            3,
            ARRAY['doc-a', 'doc-b', 'doc-c']::text[],
            ARRAY[
                'latent:gpu',
                'token:cuda',
                'token:optimization'
            ]::text[],
            ARRAY[1, 0, 0]::int2[],
            ARRAY[0, 2, 4, 6]::int4[],
            ARRAY[0, 1, 0, 1, 0, 2]::int4[],
            ARRAY[0.35, 1.00, 0.90, 0.20, 0.40, 0.95]::real[],
            ARRAY[0, 3, 5, 6]::int4[],
            ARRAY[1, 2, 0, 0, 1, 2]::int4[],
            ARRAY[0.90, 0.40, 0.35, 1.00, 0.20, 0.95]::real[]
        )
    '''


def a160_compact_builder_expr() -> str:
    return '''
        ii42_evidence_atom_build_compact_generation(
            3,
            3,
            3,
            ARRAY[0, 2, 4, 6]::int4[],
            ARRAY[0, 1, 0, 1, 0, 2]::int4[],
            ARRAY[0.35, 1.00, 0.90, 0.20, 0.40, 0.95]::real[],
            ARRAY[0, 3, 5, 6]::int4[],
            ARRAY[1, 2, 0, 0, 1, 2]::int4[],
            ARRAY[0.90, 0.40, 0.35, 1.00, 0.20, 0.95]::real[]
        )
    '''


def write_a160_generation_file(root: Path) -> Path:
    payload_hex, query_atoms, query_weights, expected_doc_ords = (
        make_a160_evidence_payload()
    )
    path = root / 'a160_generation.bin'
    path.write_bytes(bytes.fromhex(payload_hex))
    return path


def smoke_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA a150;

    SELECT ii42_model_create_table('a150', 'models');
    SELECT ii42_model_register(
        'a150.models'::regclass,
        'pplx_sae_m150_a150_smoke',
        '{escaped_path}',
        '{{"purpose": "smoke"}}'::jsonb
    );
    SELECT ii42_sae_generation_create_table('a150', 'generations');
    SELECT ii42_model_mutable_overlay_create_table(
        'a150',
        'mutable_overlay'
    );
    SELECT ii42_model_semantic_debt_create_table(
        'a150',
        'semantic_debt'
    );
    SELECT ii42_model_generation_build_job_create_table(
        'a150',
        'generation_jobs'
    );

    CREATE TABLE a150.doc_atoms (
        doc_id text PRIMARY KEY,
        atom_ids int4[] NOT NULL,
        atom_impacts real[] NOT NULL,
        atom_sources int2[] NOT NULL
    );
    INSERT INTO a150.doc_atoms (
        doc_id,
        atom_ids,
        atom_impacts,
        atom_sources
    ) VALUES
        ('doc-a', ARRAY[0, 1]::int4[], ARRAY[0.35, 1.0]::real[],
            ARRAY[0, 0]::int2[]),
        ('doc-b', ARRAY[0, 1]::int4[], ARRAY[0.90, 0.20]::real[],
            ARRAY[0, 0]::int2[]),
        ('doc-c', ARRAY[0, 2]::int4[], ARRAY[0.40, 0.95]::real[],
            ARRAY[0, 0]::int2[]);

    DO $$
    DECLARE
        model_count int;
        manifest_model_id text;
        import_plan jsonb;
        imported_plan jsonb;
        imported_metadata jsonb;
    BEGIN
        SELECT ii42_model_import_plan(
            '{escaped_path}',
            '{{"operator_batch_size": 4}}'::jsonb
        )
        INTO import_plan;

        IF import_plan->>'model_id' <> 'pplx_sae_m150_a150_smoke'
            OR import_plan->>'runtime_provider' <> 'manifest_fixture'
            OR import_plan->>'runtime_address_type' <> 'model_checkout'
            OR (
                import_plan#>>'{{runtime_parameters,max_batch_size}}'
            )::int <> 1
            OR (
                import_plan#>>'{{runtime_parameters,operator_batch_size}}'
            )::int <> 4 THEN
            RAISE EXCEPTION 'unexpected import plan: %', import_plan;
        END IF;

        SELECT ii42_model_import(
            'a150.models'::regclass,
            '{escaped_path}',
            '{{"purpose": "import-smoke"}}'::jsonb,
            '{{"operator_batch_size": 4}}'::jsonb
        )
        INTO imported_plan;

        IF (imported_plan->>'registered')::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'import should register model: %', imported_plan;
        END IF;

        SELECT count(*)
        INTO model_count
        FROM ii42_model_list('a150.models'::regclass);

        IF model_count <> 1 THEN
            RAISE EXCEPTION 'expected one A150 model, got %', model_count;
        END IF;

        SELECT manifest->>'model_id'
        INTO manifest_model_id
        FROM ii42_model_list('a150.models'::regclass);

        IF manifest_model_id <> 'pplx_sae_m150_a150_smoke' THEN
            RAISE EXCEPTION 'unexpected manifest model id: %',
                manifest_model_id;
        END IF;

        SELECT metadata
        INTO imported_metadata
        FROM ii42_model_list('a150.models'::regclass)
        WHERE model_id = 'pplx_sae_m150_a150_smoke';

        IF imported_metadata->>'imported_by' <> 'ii42_model_import'
            OR imported_metadata->>'runtime_provider' <> 'manifest_fixture'
            OR (
                imported_metadata#>>'{{runtime_parameters,operator_batch_size}}'
            )::int <> 4 THEN
            RAISE EXCEPTION 'model import metadata mismatch: %',
                imported_metadata;
        END IF;
    END;
    $$;

    CREATE TABLE docs (
        id serial PRIMARY KEY,
        body text
    );
    INSERT INTO docs (body) VALUES
        ('alpha beta'),
        ('semantic sparse atoms');

    CREATE INDEX docs_a150_idx
    ON docs
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'smoke_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 2,
        auto_rebuild_semantic_pending_docs = 2,
        auto_rebuild_semantic_delta_bytes = 128,
        consistency = 'eventual'
    );

    CREATE TABLE docs_manual_model (
        id serial PRIMARY KEY,
        body text
    );
    INSERT INTO docs_manual_model (body) VALUES ('manual base document');

    CREATE INDEX docs_manual_model_idx
    ON docs_manual_model
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'smoke_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 2,
        consistency = 'manual'
    );

    DO $$
    DECLARE
        opts jsonb;
        loader_status jsonb;
        runtime_contract jsonb;
        scoring_contract jsonb;
        scoring_status jsonb;
        mutable_contract jsonb;
        mutable_status jsonb;
        function_def text;
    BEGIN
        SELECT ii42_index_model_options('docs_a150_idx'::regclass)
        INTO opts;

        IF opts->>'model' <> 'pplx_sae_m150_a150_smoke' THEN
            RAISE EXCEPTION 'model option not round-tripped: %', opts;
        END IF;

        IF opts->>'a150_model' <> 'pplx_sae_m150_a150_smoke' THEN
            RAISE EXCEPTION 'legacy A150 option not round-tripped: %', opts;
        END IF;

        IF (opts->>'is_model_configured')::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'model configured flag is false: %', opts;
        END IF;

        IF (opts->>'is_generation_configured')::boolean IS DISTINCT FROM true
        THEN
            RAISE EXCEPTION 'generation configured flag is false: %', opts;
        END IF;

        IF opts->>'atom_space' <> 'a150_smoke' THEN
            RAISE EXCEPTION 'atom_space option not round-tripped: %', opts;
        END IF;

        IF opts->>'scoring_profile' <> 'bm25sae_v1' THEN
            RAISE EXCEPTION 'scoring_profile option not round-tripped: %', opts;
        END IF;

        IF opts->>'consistency' <> 'eventual' THEN
            RAISE EXCEPTION 'consistency option not round-tripped: %', opts;
        END IF;

        IF ii42_index_shared_preload_resident('docs_a150_idx'::regclass)
            IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'non-shared A150 smoke index unexpectedly reports shared holder';
        END IF;

        IF opts->>'semantic_overlay_table' <> 'a150.mutable_overlay' THEN
            RAISE EXCEPTION 'semantic overlay table not round-tripped: %',
                opts;
        END IF;

        IF opts->>'semantic_debt_table' <> 'a150.semantic_debt' THEN
            RAISE EXCEPTION 'semantic debt table not round-tripped: %', opts;
        END IF;

        IF (opts->>'semantic_maintenance_max_rows')::int <> 2
            OR (opts->>'auto_rebuild_semantic_pending_docs')::int <> 2
            OR (opts->>'auto_rebuild_semantic_delta_bytes')::int <> 128 THEN
            RAISE EXCEPTION 'semantic maintenance options mismatch: %', opts;
        END IF;

        IF (
            opts->>'native_semantic_delta_maintenance'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'native semantic maintenance default mismatch: %',
                opts;
        END IF;

        IF (
            opts->>'is_generation_compatibility_configured'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'compatibility configured flag is false: %', opts;
        END IF;

        IF to_regprocedure(
            'ii42_model_query_atoms(regclass,integer[],real[],integer,tid[])'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_query_atoms is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_query_text(regclass,text,integer,tid[])'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_query_text is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_search(regclass,text,integer,tid[])'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_search is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_overlay_create_table(text,text)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_overlay_create_table is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_delta_upsert'
            || '(regclass,regclass,text,integer[],real[],tid,smallint[],jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_mutable_delta_upsert is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_tombstone'
            || '(regclass,regclass,text,integer,tid,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_mutable_tombstone is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_overlay_status(regclass,regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_mutable_overlay_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_semantic_delta_generation_id(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_semantic_delta_generation_id is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_overlay_signature(regclass,regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_mutable_overlay_signature is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_semantic_delta_publish(regclass,integer)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_semantic_delta_publish is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_semantic_delta_publish_native(regclass,integer)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_semantic_delta_publish_native is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_semantic_delta_status(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_semantic_delta_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_realtime_readiness(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_realtime_readiness is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_semantic_delta_publish_shared(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_semantic_delta_publish_shared is missing';
        END IF;

        IF to_regprocedure(
            'ii42_sae_generation_publish_shared(regclass,text,text)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_sae_generation_publish_shared is missing';
        END IF;

        IF to_regprocedure('ii42_sae_shared_resident_available()')
            IS NULL THEN
            RAISE EXCEPTION 'ii42_sae_shared_resident_available is missing';
        END IF;

        IF to_regprocedure(
            'ii42_sae_generation_shared_resident(regclass,text,text)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_sae_generation_shared_resident is missing';
        END IF;

        IF to_regprocedure(
            'ii42_index_shared_preload_resident(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_index_shared_preload_resident is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_query_atoms'
            || '(regclass,regclass,integer[],real[],integer,tid[],boolean)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_mutable_query_atoms is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_query_text'
            || '(regclass,regclass,text,integer,tid[],boolean)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_mutable_query_text is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_query_atoms'
            || '(regclass,integer[],real[],integer,tid[],boolean)'
        ) IS NULL THEN
            RAISE EXCEPTION 'configured ii42_model_mutable_query_atoms is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_query_text(regclass,text,integer,tid[],boolean)'
        ) IS NULL THEN
            RAISE EXCEPTION 'configured ii42_model_mutable_query_text is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_create_table(text,text)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_semantic_debt_create_table is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_record'
            || '(regclass,regclass,text,text,tid,text,integer,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_semantic_debt_record is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_resolve'
            || '(regclass,regclass,text,text,text,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_semantic_debt_resolve is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_resolve_c'
            || '(regclass,regclass,text,text,text,text,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_semantic_debt_resolve_c is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_status(regclass,regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_semantic_debt_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_sync_native_counters(regclass,regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_semantic_debt_sync_native_counters is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_native_log_snapshot(regclass,regclass)'
        ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_debt_native_log_consistency'
                || '(regclass,regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_debt_native_log_records'
                || '(regclass,regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_plan(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_batch(regclass,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_payload_plan'
                || '(regclass,int4,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_build_payload'
                || '(regclass,jsonb,int4,boolean)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_encode_batch'
                || '(regclass,jsonb,boolean)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_encoded_handoff_profile'
                || '(jsonb,jsonb,boolean)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_resolve_preflight_c'
                || '(regclass,regclass,text,jsonb,boolean)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_authority_handoff_plan'
                || '(regclass,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_resolve_batch_c'
                || '(regclass,regclass,text,jsonb,text,jsonb)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_resolve_batch'
                || '(regclass,regclass,jsonb,text,jsonb)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_build_payload_from_encoded'
                || '(regclass,jsonb,jsonb,integer,boolean)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_merge_build_payload'
                || '(regclass,bytea,jsonb,jsonb,jsonb,int4,boolean)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_merge_build_payload'
                || '_from_encoded'
                || '(regclass,bytea,jsonb,jsonb,jsonb,jsonb,int4,boolean)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_apply_empty_tail'
                || '(regclass,int4,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_apply_empty_tail'
                || '_from_encoded(regclass,jsonb,jsonb,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_ingestion_apply_merge'
                || '_from_encoded(regclass,jsonb,jsonb,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_posting_writer_apply'
                || '_locked(regclass,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_posting_writer_apply'
                || '_from_encoded_locked(regclass,jsonb,jsonb,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_posting_writer_apply'
                || '_from_encoded_locked(regclass,jsonb,jsonb,int4,boolean)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_posting_writer_apply'
                || '_from_encoded(regclass,jsonb,int4,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_tail_fold_plan(regclass,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_tail_fold_manifest_status'
                || '(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_tail_fold_build_payload'
                || '(bytea,bytea,jsonb,jsonb,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_tail_fold(regclass,int4)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_model_semantic_native_tail_fold_apply_locked'
                || '(regclass,int4)'
            ) IS NULL THEN
            RAISE EXCEPTION
                'ii42 semantic debt native log snapshot helpers are missing';
        END IF;

        IF to_regprocedure(
            'ii42_index_native_semantic_debt_status(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_index_native_semantic_debt_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_index_native_semantic_debt_set'
            || '(regclass,integer,integer,integer,integer,bigint)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_index_native_semantic_debt_set is missing';
        END IF;

        IF to_regprocedure(
            'ii42_index_native_semantic_debt_log_status(regclass)'
        ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_debt_log_validate(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_debt_log_store'
                || '(regclass,bytea,integer)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_debt_log_load(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_debt_log_clear(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_tail_status(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_sidecar_state(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_debt_log_payload_state(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_debt_log_batch_state'
                || '(regclass,integer)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_tail_payload_load(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_native_semantic_tail_metadata(bytea)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_tail_clear(regclass)'
            ) IS NULL
            OR to_regprocedure(
                'ii42_index_native_semantic_tail_store'
                || '(regclass,bytea,integer,bytea,integer)'
            ) IS NULL THEN
            RAISE EXCEPTION
                'native semantic debt log storage functions are missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_maintenance_plan(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_semantic_maintenance_plan is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_maintain(regclass,integer)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_semantic_debt_maintain is missing';
        END IF;

        IF to_regprocedure(
            'ii42_index_try_maintenance_lock(regclass)'
            ) IS NULL
                OR to_regprocedure(
                    'ii42_index_maintenance_unlock(regclass)'
                ) IS NULL
                OR to_regprocedure(
                    'ii42_index_maintenance_lock_held(regclass)'
                ) IS NULL THEN
            RAISE EXCEPTION 'ii42 maintenance lock helpers are missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_maintain_native(regclass,integer)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_semantic_debt_maintain_native is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_native_posting_writer_apply'
            || '(regclass,integer)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_semantic_native_posting_writer_apply is missing';
        END IF;

        SELECT pg_get_functiondef(
            'ii42_index_maintain_due(integer)'::regprocedure
        )
        INTO function_def;

        IF function_def NOT LIKE '%ii42_model_semantic_debt_maintain%'
            OR function_def LIKE '%ii42_model_semantic_debt_maintain_internal%'
            OR function_def NOT LIKE '%ii42_index_try_maintain%' THEN
            RAISE EXCEPTION
                'ii42_index_maintain_due bypasses semantic maintenance lock';
        END IF;

        IF to_regprocedure('ii42_index_touch_maintenance()') IS NULL THEN
            RAISE EXCEPTION 'ii42_index_touch_maintenance is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_semantic_debt_record_index'
            || '(regclass,text,text,tid,text,integer,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_semantic_debt_record_index is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_compaction_plan(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_mutable_compaction_plan is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_compaction_finalize(regclass,text,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_compaction_finalize is missing';
        END IF;

        IF to_regprocedure('ii42_model_encode_text(regclass,text)') IS NULL
        THEN
            RAISE EXCEPTION 'ii42_model_encode_text is missing';
        END IF;

        IF to_regprocedure('ii42_model_encode_text_c(regclass,text)')
            IS NULL THEN
            RAISE EXCEPTION 'ii42_model_encode_text_c is missing';
        END IF;

        IF to_regprocedure('ii42_model_try_encode_text(regclass,text)')
            IS NULL THEN
            RAISE EXCEPTION 'ii42_model_try_encode_text is missing';
        END IF;

        IF to_regprocedure('ii42_model_try_encode_text_c(regclass,text)')
            IS NULL THEN
            RAISE EXCEPTION 'ii42_model_try_encode_text_c is missing';
        END IF;

        IF to_regprocedure('ii42_model_query_encoder_status(regclass)')
            IS NULL THEN
            RAISE EXCEPTION 'ii42_model_query_encoder_status is missing';
        END IF;

        IF to_regprocedure('ii42_model_import_plan(text,jsonb)') IS NULL THEN
            RAISE EXCEPTION 'ii42_model_import_plan is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_import(regclass,text,jsonb,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_import is missing';
        END IF;

        IF to_regprocedure('ii42_runtime_loader_status()') IS NULL THEN
            RAISE EXCEPTION 'ii42_runtime_loader_status is missing';
        END IF;

        IF to_regprocedure('ii42_runtime_service_status()') IS NULL THEN
            RAISE EXCEPTION 'ii42_runtime_service_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_runtime_service_query_atoms(text,text)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_runtime_service_query_atoms is missing';
        END IF;

        IF to_regprocedure('ii42_onnxruntime_build_info()') IS NULL THEN
            RAISE EXCEPTION 'ii42_onnxruntime_build_info is missing';
        END IF;

        IF to_regprocedure('ii42_onnxruntime_cache_clear()') IS NULL THEN
            RAISE EXCEPTION 'ii42_onnxruntime_cache_clear is missing';
        END IF;

        IF to_regprocedure('ii42_onnxruntime_cache_state()') IS NULL THEN
            RAISE EXCEPTION 'ii42_onnxruntime_cache_state is missing';
        END IF;

        IF to_regprocedure('ii42_runtime_contract()') IS NULL THEN
            RAISE EXCEPTION 'ii42_runtime_contract is missing';
        END IF;

        IF to_regprocedure('ii42_scoring_profile_contract(text)') IS NULL THEN
            RAISE EXCEPTION 'ii42_scoring_profile_contract is missing';
        END IF;

        IF to_regprocedure('ii42_model_scoring_config(regclass)') IS NULL THEN
            RAISE EXCEPTION 'ii42_model_scoring_config is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_runtime_decode_contract(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_runtime_decode_contract is missing';
        END IF;

        IF to_regprocedure('ii42_model_artifact_json(text,text)') IS NULL THEN
            RAISE EXCEPTION 'ii42_model_artifact_json is missing';
        END IF;

        IF to_regprocedure('ii42_model_deployment_status(regclass)') IS NULL
        THEN
            RAISE EXCEPTION 'ii42_model_deployment_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_maintenance_contract()'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_maintenance_contract is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_mutable_maintenance_status(regclass)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_mutable_maintenance_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_evidence_atom_build_generation_from_table'
            || '(regclass,name,name,name,integer,name)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_evidence_atom_build_generation_from_table is missing';
        END IF;

        IF to_regprocedure(
            'ii42_evidence_atom_dump_docs_with_ids(bytea)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_evidence_atom_dump_docs_with_ids is missing';
        END IF;

        IF to_regprocedure(
            'ii42_evidence_atom_query_by_id_with_ids'
            || '(regclass,text,integer[],real[],integer,tid[])'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_evidence_atom_query_by_id_with_ids is missing';
        END IF;

        IF to_regprocedure(
            'ii42_evidence_atom_build_compact_generation'
            || '(integer,integer,integer,integer[],integer[],real[],'
            || 'integer[],integer[],real[])'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_evidence_atom_build_compact_generation is missing';
        END IF;

        IF to_regprocedure(
            'ii42_evidence_atom_build_compact_generation_from_docs'
            || '(integer,text[],text[],integer[],integer[],text[],'
            || 'integer[],integer[],real[])'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_evidence_atom_build_compact_generation_from_docs is missing';
        END IF;

        IF to_regprocedure(
            'ii42_evidence_atom_merge_compact_generation'
            || '(integer,bytea,integer[],text[],text[],integer[],'
            || 'text[],text[],integer[],text[],integer[],text[],'
            || 'text[],text[],integer[],integer[],text[],'
            || 'text[],text[],integer[],integer[],text[],'
            || 'integer[],integer[],real[])'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_evidence_atom_merge_compact_generation is missing';
        END IF;

        IF to_regprocedure(
            'ii42_evidence_atom_build_compact_generation_from_table'
            || '(regclass,name,name,name,integer,name)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_evidence_atom_build_compact_generation_from_table is missing';
        END IF;

        IF to_regprocedure(
            'ii42_evidence_atom_table_status'
            || '(regclass,name,name,name,name)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_evidence_atom_table_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_upsert_from_table'
            || '(regclass,regclass,name,name,name,integer,name,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_upsert_from_table is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_from_text_table'
            || '(regclass,regclass,name,name,integer,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_from_text_table is missing';
        END IF;

        IF to_regprocedure('ii42_model_scoring_status(regclass)') IS NULL THEN
            RAISE EXCEPTION 'ii42_model_scoring_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_plan'
            || '(regclass,regclass,name,name,name,integer,name)'
        ) IS NULL THEN
            RAISE EXCEPTION 'ii42_model_generation_build_plan is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_create_table(text,text)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_create_table is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_start'
            || '(regclass,regclass,regclass,name,name,name,integer,name,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_start is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_update'
            || '(regclass,text,text,jsonb,text,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_update is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_status(regclass,text)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_status is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_run_text_table'
            || '(regclass,regclass,regclass,name,name,integer,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_run_text_table is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_start_text_table'
            || '(regclass,regclass,regclass,name,name,integer,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_start_text_table is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_run_text_chunk'
            || '(regclass,text,integer,boolean)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_run_text_chunk is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_run_text_batch'
            || '(regclass,text,integer,integer,boolean,jsonb)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_run_text_batch is missing';
        END IF;

        IF to_regprocedure(
            'ii42_model_generation_build_job_cleanup'
            || '(regclass,text,boolean,boolean)'
        ) IS NULL THEN
            RAISE EXCEPTION
                'ii42_model_generation_build_job_cleanup is missing';
        END IF;

        SELECT ii42_runtime_contract()
        INTO runtime_contract;

        SELECT ii42_runtime_loader_status()
        INTO loader_status;

        IF NULLIF(loader_status->>'onnxruntime_build', '') IS NULL THEN
            RAISE EXCEPTION 'ONNX Runtime build status is missing: %',
                loader_status;
        END IF;

        IF jsonb_typeof(loader_status->'onnxruntime_cache') <> 'object' THEN
            RAISE EXCEPTION 'ONNX Runtime cache status is missing: %',
                loader_status;
        END IF;

        IF NULLIF(
            current_setting('ii42.onnxruntime_session_cache_size'),
            ''
        ) IS NULL THEN
            RAISE EXCEPTION 'ONNX Runtime cache GUC is missing';
        END IF;

        IF runtime_contract->>'api_version' <> 'A172b' THEN
            RAISE EXCEPTION 'unexpected runtime contract: %',
                runtime_contract;
        END IF;

        SELECT ii42_scoring_profile_contract('bm25sae_v1')
        INTO scoring_contract;

        IF (
            scoring_contract->>'is_supported'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'bm25sae_v1 contract is unsupported: %',
                scoring_contract;
        END IF;

        SELECT ii42_model_scoring_status('docs_a150_idx'::regclass)
        INTO scoring_status;

        IF (
            scoring_status->>'is_artifact_compatible'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'scoring artifact is incompatible: %',
                scoring_status;
        END IF;

        IF (
            scoring_status#>>'{{scoring_config,weights,bm25}}'
        )::float8 <> 0.35
            OR (
                scoring_status#>>'{{scoring_config,weights,sae}}'
            )::float8 <> 0.65
            OR (
                scoring_status->>'has_fanout_policy'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A180b scoring config mismatch: %',
                scoring_status;
        END IF;

        SELECT ii42_model_scoring_config('docs_a150_idx'::regclass)
        INTO scoring_status;

        IF scoring_status->>'api_version' <> 'A180b'
            OR (
                scoring_status->>'is_artifact_compatible'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A180b scoring config status mismatch: %',
                scoring_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_contract()
        INTO mutable_contract;

        IF mutable_contract->>'api_version' <> 'A200f' THEN
            RAISE EXCEPTION 'A200 contract version mismatch: %',
                mutable_contract;
        END IF;

        IF (
            mutable_contract#>>'{{scheduler_model,introduces_separate_sae_scheduler}}'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'A200 must not introduce a SAE scheduler: %',
                mutable_contract;
        END IF;

        IF (
            mutable_contract#>>'{{consistency,hidden_default}}'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'A200 consistency must not hide a default: %',
                mutable_contract;
        END IF;

        IF (
            mutable_contract
            #>>'{{consistency,manual,records_semantic_debt}}'
        )::boolean IS DISTINCT FROM false
            OR (
                mutable_contract
                #>>'{{consistency,manual,manual_convergence_required}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{consistency,realtime,foreground_semantic_posting_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_contract
                #>>'{{consistency,realtime,dml_without_synchronous_posting}}'
            ) <> 'fail_fast' THEN
            RAISE EXCEPTION 'A200 consistency contract mismatch: %',
                mutable_contract;
        END IF;

        IF (
            mutable_contract
            #>>'{{hardening,base_generation_delete_clears_semantic_materialization}}'
        )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{hardening,base_generation_upsert_invalidates_semantic_materialization}}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A200 generation lifecycle hardening flags are missing: %',
                mutable_contract;
        END IF;

        IF (
            mutable_contract
            #>>'{{a200_scope,changes_write_path}}'
        )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_page_storage_role}}'
        ) <> 'materialized_semantic_delta_mirror_and_debt_log'
            OR (
                mutable_contract
                #>>'{{a200_scope,index_am_foreground_semantic_debt_recording_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,index_am_foreground_semantic_debt_recording_scope}}'
            ) <> 'eventual_insert_update_encode_debt_to_sql_ledger_deferred_native_log_mirror'
            OR (
                mutable_contract
                #>>'{{a200_scope,index_am_vacuum_semantic_delete_debt_recording_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,index_am_vacuum_semantic_delete_debt_recording_scope}}'
            ) <> 'vacuum_exact_delete_debt_to_sql_ledger_deferred_native_log_mirror'
            OR (
                mutable_contract
                #>>'{{a200_scope,index_am_vacuum_semantic_delete_debt_batch_helper_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,index_am_vacuum_semantic_delete_debt_batch_helper}}'
            ) <> 'ii42_model_semantic_debt_record_index_batch'
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_index_am_ingestion_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_debt_counter_mirror_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_empty_tail_apply_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_append_merge_apply_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_encoded_worker_data_plane_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_encoded_worker_data_plane_scope}}'
            ) <> 'encoded_empty_tail_and_append_merge_native_page_apply'
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_tail_fold_lifecycle_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_page_storage_lifecycle_complete}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,lightweight_multi_delta_fold_lifecycle_complete}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_lifecycle_execution_route}}'
            ) <> 'sql_control_plane_to_c_spi_native_page_primitives'
            OR (
                mutable_contract
                #>>'{{a200_scope,native_semantic_debt_ingestion_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_contract
                #>>'{{a200_scope,native_debt_log_batch_selection_bridge_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,c_spi_query_time_encoder_invocation_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,c_spi_query_time_encoder_failure_accounting_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,c_spi_native_posting_writer_bridge_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_contract
                #>>'{{a200_scope,embedded_index_am_query_encoder_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_contract
                #>>'{{a200_scope,final_c_index_am_posting_writer_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_contract
                #>>'{{a200_scope,single_call_c_index_am_tail_fold_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_contract
                #>>'{{a200_scope,single_call_c_index_am_tail_fold_blocker}}'
            ) <> 'single_call_c_index_am_tail_fold_not_attached'
            OR (
                mutable_contract
                #>>'{{a200_scope,current_query_encoder_model_holder}}'
            ) <> 'shared_runtime_service'
            OR (
                mutable_contract
                #>>'{{a200_scope,backend_local_model_session_allowed_for_product_query}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A200 native semantic scope flags are inconsistent: %',
                mutable_contract;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_a150_idx'::regclass
        )
        INTO mutable_status;

        IF mutable_status->>'api_version' <> 'A200f'
            OR mutable_status->>'implementation_stage'
                <> 'semantic_native_lifecycle_complete_index_am_ingestion_pending' THEN
            RAISE EXCEPTION 'A200 status shape mismatch: %',
                mutable_status;
        END IF;

        IF (
            mutable_status#>>'{{maintenance,separate_sae_scheduler}}'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'A200 status has separate scheduler: %',
                mutable_status;
        END IF;

        IF (
            mutable_status#>>'{{consistency,single_policy_for_lexical_and_semantic}}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200 consistency split detected: %',
                mutable_status;
        END IF;

        IF (
            mutable_status#>>'{{semantic_debt,native_index_am_counters_attached}}'
        )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{semantic_debt,native_semantic_debt_counter_mirror_consistent}}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A210 semantic debt counter mirror mismatch: %',
                mutable_status;
        END IF;

        IF (
            mutable_status#>>'{{semantic_debt,debt_ledger_attached}}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200 semantic debt ledger should be attached: %',
                mutable_status;
        END IF;

        IF (
            mutable_status#>>'{{maintenance,worker_ready_for_semantic_debt}}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200 semantic debt worker should be ready: %',
                mutable_status;
        END IF;

        IF (
            mutable_status#>>'{{maintenance,semantic_maintenance_plan,api_version}}'
        ) <> 'A200e' THEN
            RAISE EXCEPTION 'A200e semantic maintenance plan is missing: %',
                mutable_status;
        END IF;

        IF (
            mutable_status#>>'{{segments,delta_segment,semantic_delta_overlay_api_available}}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200 overlay API should be available: %',
                mutable_status;
        END IF;

        IF (
            mutable_status
            #>>'{{segments,delta_segment,native_semantic_page_storage_available}}'
        )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{semantic_debt,native_semantic_debt_log_pages_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{semantic_debt,native_semantic_debt_log_present}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{semantic_debt,native_semantic_debt_log_valid}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_index_am_ingestion_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_c_index_am_posting_ingestion_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{native_semantic_posting_writer_plan,final_c_index_am_posting_writer_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{native_semantic_posting_writer_plan,final_c_index_am_posting_writer_blocker}}'
            ) <> 'model_generation_unavailable'
            OR (
                mutable_status
                #>>'{{native_semantic_posting_writer_plan,writer_contract_gap}}'
            ) <> 'final_c_index_am_posting_writer_not_attached'
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_final_c_index_am_posting_writer_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_final_c_index_am_posting_writer_blocker}}'
            ) <> 'model_generation_unavailable'
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_writer_contract_gap}}'
            ) <> 'final_c_index_am_posting_writer_not_attached'
            OR (
                mutable_status
                #>>'{{maintenance,native_semantic_final_c_index_am_posting_writer_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{maintenance,native_semantic_final_c_index_am_posting_writer_blocker}}'
            ) <> 'model_generation_unavailable'
            OR (
                mutable_status
                #>>'{{maintenance,native_semantic_writer_contract_gap}}'
            ) <> 'final_c_index_am_posting_writer_not_attached'
            OR (
                mutable_status
                #>>'{{native_semantic_posting_writer_plan,operation}}'
            ) <> 'semantic_native_posting_writer_plan'
            OR (
                mutable_status
                #>>'{{native_semantic_posting_writer_plan,writer_ready}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{native_semantic_posting_writer_plan,writer_blocker}}'
            ) <> 'model_generation_unavailable'
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_empty_tail_apply_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_append_merge_apply_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_encoded_worker_data_plane_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_encoded_worker_data_plane_scope}}'
            ) <> 'encoded_empty_tail_and_append_merge_native_page_apply'
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_tail_fold_lifecycle_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_semantic_page_storage_lifecycle_complete}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{segments,delta_segment,lightweight_multi_delta_fold_lifecycle_complete}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{query_semantics,sql_query_time_encoder_invocation_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{query_semantics,sql_query_time_encoder_failure_accounting_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                mutable_status
                #>>'{{query_semantics,index_am_query_time_encoder_invocation_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{query_semantics,index_am_query_time_encoder_failure_accounting_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{query_semantics,index_am_query_time_encoder_invocation_blocker}}'
            ) <> 'index_am_query_time_encoder_invocation_not_attached'
            OR (
                mutable_status
                #>>'{{query_semantics,index_am_query_time_encoder_failure_accounting_blocker}}'
            ) <> 'index_am_query_time_encoder_failure_accounting_not_attached'
            OR (
                mutable_status
                #>>'{{query_semantics,query_time_encoder_contract_gap}}'
            ) <> 'index_am_query_time_encoder_not_attached'
            OR (
                mutable_status
                #>>'{{query_semantics,product_query_model_holder}}'
            ) <> 'shared_runtime_service'
            OR (
                mutable_status
                #>>'{{query_semantics,backend_local_model_session_allowed_for_product_query}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{segments,delta_segment,remaining_native_semantic_index_am_work}}'
            ) <> 'embedded index-AM semantic posting and encoder integration'
            OR (
                mutable_status
                #>>'{{native_semantic_authority_handoff_plan,operation}}'
            ) <> 'semantic_native_authority_handoff_plan'
            OR (
                mutable_status
                #>>'{{native_semantic_authority_handoff_plan,native_debt_log_selection_ready}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{native_semantic_authority_handoff_plan,native_debt_lifecycle_authority_handoff_ready}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{native_semantic_authority_handoff_plan,handoff_blocker}}'
            ) <> 'model_generation_unavailable'
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_debt_lifecycle_authority_handoff_ready}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{segments,delta_segment,native_debt_lifecycle_authority_handoff_blocker}}'
            ) <> 'model_generation_unavailable'
            OR (
                mutable_status
                #>>'{{maintenance,native_debt_lifecycle_authority_handoff_ready}}'
            )::boolean IS DISTINCT FROM false
            OR (
                mutable_status
                #>>'{{maintenance,native_debt_lifecycle_authority_handoff_blocker}}'
            ) <> 'model_generation_unavailable'
            OR (
                jsonb_array_length(
                    mutable_status
                    #> '{{segments,delta_segment,remaining_native_semantic_index_am_scope}}'
                )
            ) <> 5
            OR NOT (
                (
                    mutable_status
                    #> '{{segments,delta_segment,remaining_native_semantic_index_am_scope}}'
                ) ? 'final index-AM semantic debt ownership'
            )
            OR NOT (
                (
                    mutable_status
                    #> '{{segments,delta_segment,remaining_native_semantic_index_am_scope}}'
                ) ? 'single-call C/index-AM base/native/tombstone fold merge'
            )
            OR (
                (
                    mutable_status
                    #> '{{segments,delta_segment,remaining_native_semantic_index_am_scope}}'
                ) ? 'native debt lifecycle authority handoff'
            )
            OR (
                (
                    mutable_status
                    #> '{{segments,delta_segment,remaining_native_semantic_index_am_scope}}'
                ) ? 'native record selection'
            )
            OR (
                mutable_status
                #>>'{{maintenance,native_semantic_debt_ingestion_attached}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A200 native semantic storage boundary mismatch: %',
                mutable_status;
        END IF;

        IF mutable_status#>>'{{lexical_debt,source}}' <> 'ii42_index_details'
        THEN
            RAISE EXCEPTION 'A200 lexical debt source mismatch: %',
                mutable_status;
        END IF;
    END;
    $$;
    '''


def a190_generation_build_job_sql() -> str:
    return '''
    DO $$
    DECLARE
        job_id text;
        job_status jsonb;
        all_jobs jsonb;
    BEGIN
        SELECT ii42_model_generation_build_job_start(
            'a150.generation_jobs'::regclass,
            'docs_a150_idx'::regclass,
            'a150.doc_atoms'::regclass,
            'doc_id'::name,
            'atom_ids'::name,
            'atom_impacts'::name,
            128,
            'atom_sources'::name,
            '{"purpose": "a190-job-smoke"}'::jsonb
        )
        INTO job_id;

        SELECT ii42_model_generation_build_job_status(
            'a150.generation_jobs'::regclass,
            job_id
        )
        INTO job_status;

        IF job_status->>'state' <> 'planned' THEN
            RAISE EXCEPTION 'A190 job should start as planned: %',
                job_status;
        END IF;

        IF (
            job_status#>>'{plan,can_publish}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A190 job plan should be publishable: %',
                job_status;
        END IF;

        IF job_status#>>'{metadata,purpose}' <> 'a190-job-smoke' THEN
            RAISE EXCEPTION 'A190 job metadata mismatch: %', job_status;
        END IF;

        SELECT ii42_model_generation_build_job_update(
            'a150.generation_jobs'::regclass,
            job_id,
            'running',
            '{"phase": "encoding", "rows_done": 1, "rows_total": 3}'::jsonb,
            NULL,
            '{"worker": "smoke"}'::jsonb
        )
        INTO job_status;

        IF job_status->>'state' <> 'running' THEN
            RAISE EXCEPTION 'A190 job should be running: %', job_status;
        END IF;

        IF (job_status#>>'{progress,rows_done}')::int <> 1 THEN
            RAISE EXCEPTION 'A190 job progress mismatch: %', job_status;
        END IF;

        SELECT ii42_model_generation_build_job_update(
            'a150.generation_jobs'::regclass,
            job_id,
            'published',
            '{"phase": "published", "rows_done": 3, "rows_total": 3}'::jsonb,
            NULL,
            '{"published_generation": "smoke_generation"}'::jsonb
        )
        INTO job_status;

        IF job_status->>'state' <> 'published' THEN
            RAISE EXCEPTION 'A190 job should be published: %', job_status;
        END IF;

        IF job_status->>'finished_at' IS NULL THEN
            RAISE EXCEPTION 'A190 finished job must have finished_at: %',
                job_status;
        END IF;

        SELECT ii42_model_generation_build_job_status(
            'a150.generation_jobs'::regclass
        )
        INTO all_jobs;

        IF jsonb_array_length(all_jobs) <> 1 THEN
            RAISE EXCEPTION 'A190 job list length mismatch: %', all_jobs;
        END IF;
    END;
    $$;
    '''


def a190_text_generation_worker_sql() -> str:
    return '''
    DO $$
    DECLARE
        build_result jsonb;
        encoded jsonb;
        actual int[];
        expected int[] := ARRAY[0, 1]::int[];
    BEGIN
        SELECT ii42_model_encode_text(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms'
        )
        INTO encoded;

        IF encoded->>'runtime' <> 'mock'
            OR jsonb_array_length(encoded->'atoms') <> 3 THEN
            RAISE EXCEPTION 'A190 text encoder result mismatch: %', encoded;
        END IF;

        SELECT ii42_model_generation_build_from_text_table(
            'docs_a150_idx'::regclass,
            'docs'::regclass,
            'id'::name,
            'body'::name,
            128,
            '{"purpose": "a190-text-worker-smoke"}'::jsonb
        )
        INTO build_result;

        IF (build_result->>'rows_encoded')::int <> 2 THEN
            RAISE EXCEPTION 'A190 text build row count mismatch: %',
                build_result;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_query_text(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            2
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'A190 text build query mismatch: expected % actual %',
                expected, actual;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_search(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            2
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'A190 model search mismatch: expected % actual %',
                expected, actual;
        END IF;

        IF build_result#>>'{metadata,build_mode}' <> 'runtime_text_table'
            OR (build_result#>>'{metadata,rows_encoded}')::int <> 2 THEN
            RAISE EXCEPTION 'A190 text build metadata mismatch: %',
                build_result;
        END IF;

        PERFORM ii42_model_generation_delete('docs_a150_idx'::regclass);
    END;
    $$;
    '''


def a190_text_generation_job_runner_sql() -> str:
    return '''
    DO $$
    DECLARE
        job_status jsonb;
        actual int[];
        expected int[] := ARRAY[0, 1]::int[];
    BEGIN
        SELECT ii42_model_generation_build_job_run_text_table(
            'a150.generation_jobs'::regclass,
            'docs_a150_idx'::regclass,
            'docs'::regclass,
            'id'::name,
            'body'::name,
            128,
            '{"purpose": "a190-text-job-runner-smoke"}'::jsonb
        )
        INTO job_status;

        IF job_status->>'state' <> 'published' THEN
            RAISE EXCEPTION 'A190 text job runner should publish: %',
                job_status;
        END IF;

        IF job_status#>>'{progress,phase}' <> 'published'
            OR (job_status#>>'{progress,rows_done}')::int <> 2 THEN
            RAISE EXCEPTION 'A190 text job runner progress mismatch: %',
                job_status;
        END IF;

        IF (
            job_status#>>'{metadata,build_result,rows_encoded}'
        )::int <> 2 THEN
            RAISE EXCEPTION 'A190 text job runner result mismatch: %',
                job_status;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_search(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            2
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION
                'A190 text job runner search mismatch: expected % actual %',
                expected, actual;
        END IF;

        PERFORM ii42_model_generation_delete('docs_a150_idx'::regclass);
    END;
    $$;
    '''


def a190_chunked_text_generation_job_sql() -> str:
    return '''
    DO $$
    DECLARE
        job_id text;
        job_status jsonb;
        staging_table text;
        actual int[];
        expected int[] := ARRAY[0, 1]::int[];
    BEGIN
        SELECT ii42_model_generation_build_job_start_text_table(
            'a150.generation_jobs'::regclass,
            'docs_a150_idx'::regclass,
            'docs'::regclass,
            'id'::name,
            'body'::name,
            128,
            '{"purpose": "a190-chunked-text-smoke"}'::jsonb
        )
        INTO job_id;

        SELECT ii42_model_generation_build_job_status(
            'a150.generation_jobs'::regclass,
            job_id
        )
        INTO job_status;

        IF job_status->>'state' <> 'planned'
            OR job_status->>'build_mode' <> 'runtime_text_table_chunked' THEN
            RAISE EXCEPTION 'A190 chunked job start mismatch: %',
                job_status;
        END IF;

        IF NULLIF(job_status#>>'{plan,staging_table}', '') IS NULL THEN
            RAISE EXCEPTION 'A190 chunked job staging table missing: %',
                job_status;
        END IF;
        staging_table := job_status#>>'{plan,staging_table}';

        SELECT ii42_model_generation_build_job_run_text_chunk(
            'a150.generation_jobs'::regclass,
            job_id,
            1,
            true
        )
        INTO job_status;

        IF job_status->>'state' <> 'running'
            OR (job_status#>>'{progress,rows_done}')::int <> 1
            OR job_status#>>'{progress,phase}' <> 'encoding' THEN
            RAISE EXCEPTION 'A190 first chunk mismatch: %', job_status;
        END IF;

        SELECT ii42_model_generation_build_job_run_text_chunk(
            'a150.generation_jobs'::regclass,
            job_id,
            1,
            true
        )
        INTO job_status;

        IF job_status->>'state' <> 'published'
            OR (job_status#>>'{progress,rows_done}')::int <> 2
            OR job_status#>>'{progress,phase}' <> 'published' THEN
            RAISE EXCEPTION 'A190 second chunk publish mismatch: %',
                job_status;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_search(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            2
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION
                'A190 chunked text search mismatch: expected % actual %',
                expected, actual;
        END IF;

        IF to_regclass(staging_table) IS NULL THEN
            RAISE EXCEPTION 'A190 staging table should exist before cleanup: %',
                job_status;
        END IF;

        SELECT ii42_model_generation_build_job_cleanup(
            'a150.generation_jobs'::regclass,
            job_id,
            true,
            false
        )
        INTO job_status;

        IF (
            job_status#>>'{metadata,cleanup,staging_dropped}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A190 cleanup metadata mismatch: %', job_status;
        END IF;

        IF to_regclass(staging_table) IS NOT NULL THEN
            RAISE EXCEPTION 'A190 staging table should be dropped: %',
                staging_table;
        END IF;

        PERFORM ii42_model_generation_delete('docs_a150_idx'::regclass);
    END;
    $$;
    '''


def a190_batch_text_generation_job_sql() -> str:
    return '''
    DO $$
    DECLARE
        job_id text;
        job_status jsonb;
        actual int[];
        expected int[] := ARRAY[0, 1]::int[];
    BEGIN
        SELECT ii42_model_generation_build_job_start_text_table(
            'a150.generation_jobs'::regclass,
            'docs_a150_idx'::regclass,
            'docs'::regclass,
            'id'::name,
            'body'::name,
            128,
            '{"purpose": "a190d-batch-text-smoke"}'::jsonb
        )
        INTO job_id;

        SELECT ii42_model_generation_build_job_run_text_batch(
            'a150.generation_jobs'::regclass,
            job_id,
            10,
            2,
            true,
            '{"operator": "smoke"}'::jsonb
        )
        INTO job_status;

        IF job_status->>'api_version' <> 'A190d'
            OR job_status->>'state' <> 'published'
            OR (job_status#>>'{progress,rows_done}')::int <> 2
            OR (job_status->>'runtime_batch_size')::int <> 2 THEN
            RAISE EXCEPTION 'A190d batch runner mismatch: %', job_status;
        END IF;

        IF (
            job_status#>>'{worker_policy,concurrency,job_advisory_lock}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A190d worker policy mismatch: %', job_status;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_search(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            2
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION
                'A190d batch text search mismatch: expected % actual %',
                expected, actual;
        END IF;

        PERFORM ii42_model_generation_build_job_cleanup(
            'a150.generation_jobs'::regclass,
            job_id,
            true,
            false
        );

        PERFORM ii42_model_generation_delete('docs_a150_idx'::regclass);
    END;
    $$;
    '''


def a160_generation_upsert_sql(*, atom_space: str = 'a150_smoke') -> str:
    payload_hex, query_atoms, query_weights, expected_doc_ords = (
        make_a160_evidence_payload()
    )
    return f'''
    SELECT ii42_sae_generation_upsert(
        'a150.generations'::regclass,
        'smoke_generation',
        decode('{payload_hex}', 'hex'),
        '{{
            "purpose": "a160-smoke",
            "model_id": "pplx_sae_m150_a150_smoke",
            "atom_space": "{atom_space}",
            "scoring_profile": "bm25sae_v1"
        }}'::jsonb
    );
    '''


def a170_runtime_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE INDEX docs_a170_idx
    ON docs
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_a170_smoke_ok',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'smoke_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1'
    );

    DO $$
    DECLARE
        status jsonb;
    BEGIN
        SELECT ii42_model_runtime_status('docs_a170_idx'::regclass)
        INTO status;

        IF (status->>'is_runtime_compatible')::boolean IS DISTINCT FROM true
        THEN
            RAISE EXCEPTION 'A170 runtime status is incompatible: %', status;
        END IF;

        IF status#>>'{{runtime,runtime}}' <> 'onnxruntime' THEN
            RAISE EXCEPTION 'A170 runtime was not detected: %', status;
        END IF;

        IF status#>>'{{runtime,runtime_provider}}' <> 'ii42_runtime_service'
            OR status#>>'{{runtime,runtime_address_type}}' <>
                'server_local_artifact'
            OR status#>>'{{runtime,runtime_address}}'
                NOT LIKE '%/encoder/model.onnx'
            OR (
                status#>>'{{runtime,runtime_parameters,intra_op_threads}}'
            )::int <> 1 THEN
            RAISE EXCEPTION 'A170 runtime config is wrong: %', status;
        END IF;

        IF status->>'runtime_name' <> 'onnxruntime' THEN
            RAISE EXCEPTION 'A170 top-level runtime name is wrong: %',
                status;
        END IF;

        IF status#>>'{{runtime,runtime_io,input_ids}}' <> 'input_ids'
            OR status#>>'{{runtime,runtime_io,atom_ids}}' <> 'atom_ids'
            OR status#>>'{{runtime,runtime_io,atom_weights}}' <>
                'atom_weights' THEN
            RAISE EXCEPTION 'A170 runtime_io status is wrong: %', status;
        END IF;

        IF status#>>'{{decode_contract,api_version}}' <> 'A172b'
            OR status#>>'{{decode_contract,decoder,atom_id_dtype}}' <> 'int64'
            OR status#>>'{{decode_contract,decoder,atom_weight_dtype}}'
                <> 'float32'
            OR (
                status#>>'{{decode_contract,limits,max_atoms}}'
            )::int <> 4096 THEN
            RAISE EXCEPTION 'A172b ONNX decode contract mismatch: %', status;
        END IF;

        IF NULLIF(
            status#>>'{{runtime,runtime_service,api_version}}',
            ''
        ) IS NULL THEN
            RAISE EXCEPTION 'A172c runtime service status missing: %',
                status;
        END IF;

        IF (
            status#>>'{{runtime,can_execute_in_this_build}}'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A170 ONNX runtime should require shared runtime service: %',
                status;
        END IF;

        IF NULLIF(
            status#>>'{{runtime,loader_status,onnxruntime_probe}}',
            ''
        ) IS NULL THEN
            RAISE EXCEPTION 'A170 loader probe is missing: %', status;
        END IF;

        IF NULLIF(
            status#>>'{{loader_status,onnxruntime_available}}',
            ''
        ) IS NULL THEN
            RAISE EXCEPTION 'A170 loader availability is missing: %',
                status;
        END IF;

        IF NULLIF(
            status#>>'{{loader_status,onnxruntime_build}}',
            ''
        ) IS NULL THEN
            RAISE EXCEPTION 'A170 loader build status is missing: %',
                status;
        END IF;

        IF position(
            'SAE runtime service requires shared_preload_libraries'
            IN COALESCE(status#>>'{{runtime,runtime_error}}', '')
        ) = 0 AND position(
            'ONNX Runtime execution is not linked'
            IN COALESCE(status#>>'{{runtime,runtime_error}}', '')
        ) = 0 THEN
            RAISE EXCEPTION 'A170 runtime error is not explicit: %', status;
        END IF;
    END;
    $$;
    '''


def a170_runtime_service_holder_boundary_sql() -> str:
    return '''
    DO $$
    DECLARE
        cache_before jsonb;
        cache_after jsonb;
        saw_expected_error boolean := false;
    BEGIN
        PERFORM ii42_onnxruntime_cache_clear();

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_before;

        IF (cache_before->>'has_session')::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'backend-local ONNX cache should start empty: %',
                cache_before;
        END IF;

        BEGIN
            PERFORM *
            FROM ii42_model_query_text(
                'docs_a170_idx'::regclass,
                'semantic sparse atoms',
                3
            );
        EXCEPTION WHEN OTHERS THEN
            IF SQLERRM LIKE '%ii42 SAE runtime service is not available%'
                OR SQLERRM LIKE '%ii42 SAE runtime worker is not ready%' THEN
                saw_expected_error := true;
            ELSE
                RAISE;
            END IF;
        END;

        IF saw_expected_error IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'ONNX product query unexpectedly succeeded without service';
        END IF;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_after;

        IF (cache_after->>'has_session')::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'product query created backend-local ONNX cache: before=% after=%',
                cache_before,
                cache_after;
        END IF;
    END;
    $$;
    '''


def a160_generation_sql() -> str:
    payload_hex, query_atoms, query_weights, expected_doc_ords = (
        make_a160_evidence_payload()
    )
    builder_expr = a160_builder_expr()
    compact_builder_expr = a160_compact_builder_expr()
    atom_sql = ','.join(str(atom) for atom in query_atoms)
    weight_sql = ','.join(f'{weight:.6f}' for weight in query_weights)
    expected_sql = ','.join(str(doc_ord) for doc_ord in expected_doc_ords)
    return f'''
    SELECT ii42_model_generation_upsert(
        'docs_a150_idx'::regclass,
        {builder_expr},
        '{{"purpose": "a160-smoke"}}'::jsonb
    );

    DO $$
    DECLARE
        direct_actual int[];
        by_id_actual int[];
        text_actual int[];
        actual int[];
        expected int[] := ARRAY[{expected_sql}]::int[];
        config jsonb;
        status jsonb;
        runtime_status jsonb;
        deployment_status jsonb;
        query_encoder_status jsonb;
        try_encode_status jsonb;
        try_encode_failure jsonb;
        built_hex text;
        compact_actual int[];
        compact_metadata_bytes bigint;
        compact_serialized_bytes bigint;
    BEGIN
        SELECT encode({builder_expr}, 'hex')
        INTO built_hex;

        IF built_hex <> '{payload_hex}' THEN
            RAISE EXCEPTION 'SQL EATMH builder mismatch';
        END IF;

        SELECT ii42_model_generation_options('docs_a150_idx'::regclass)
        INTO config;

        IF config#>>'{{generation_metadata,model_id}}'
            <> 'pplx_sae_m150_a150_smoke' THEN
            RAISE EXCEPTION 'generation model metadata mismatch: %', config;
        END IF;

        IF config#>>'{{generation_metadata,atom_space}}'
            <> 'a150_smoke' THEN
            RAISE EXCEPTION 'generation atom metadata mismatch: %', config;
        END IF;

        IF config#>>'{{generation_metadata,scoring_profile}}'
            <> 'bm25sae_v1' THEN
            RAISE EXCEPTION 'generation scoring metadata mismatch: %', config;
        END IF;

        SELECT ii42_model_index_status('docs_a150_idx'::regclass)
        INTO status;

        IF (status->>'generation_exists')::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'generation status is missing: %', status;
        END IF;

        IF (status->>'is_compatible')::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'generation status is incompatible: %', status;
        END IF;

        SELECT ii42_model_runtime_status('docs_a150_idx'::regclass)
        INTO runtime_status;

        IF (
            runtime_status->>'is_runtime_compatible'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'runtime status is incompatible: %',
                runtime_status;
        END IF;

        IF runtime_status#>>'{{runtime,runtime}}' <> 'mock' THEN
            RAISE EXCEPTION 'unexpected runtime status: %', runtime_status;
        END IF;

        IF runtime_status#>>'{{runtime,runtime_provider}}'
                <> 'manifest_fixture'
            OR runtime_status#>>'{{runtime,runtime_address_type}}'
                <> 'model_checkout'
            OR (
                runtime_status#>>'{{runtime,runtime_parameters,max_batch_size}}'
            )::int <> 1 THEN
            RAISE EXCEPTION 'runtime config was not exposed: %',
                runtime_status;
        END IF;

        IF runtime_status->>'runtime_name' <> 'mock' THEN
            RAISE EXCEPTION 'unexpected top-level runtime status: %',
                runtime_status;
        END IF;

        IF runtime_status#>>'{{decode_contract,api_version}}' <> 'A172b'
            OR (
                runtime_status#>>'{{decode_contract,limits,max_batch_size}}'
            )::int <> 1
            OR (
                runtime_status#>>'{{decode_contract,tokenizer,production_tokenizer_required}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'A172b mock decode contract mismatch: %',
                runtime_status;
        END IF;

        SELECT ii42_model_deployment_status('docs_a150_idx'::regclass)
        INTO deployment_status;

        IF (
            deployment_status->>'atom_query_ready'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'atom query should be deployment-ready: %',
                deployment_status;
        END IF;

        IF (
            deployment_status->>'text_query_ready'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'mock text query should be deployment-ready: %',
                deployment_status;
        END IF;

        SELECT ii42_model_query_encoder_status('docs_a150_idx'::regclass)
        INTO query_encoder_status;

        IF (
            query_encoder_status
            ->>'sql_query_time_encoder_invocation_attached'
        )::boolean IS DISTINCT FROM true
            OR (
                query_encoder_status
                ->>'sql_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                query_encoder_status
                ->>'c_spi_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR query_encoder_status
                ->>'c_spi_query_time_encoder_invocation_scope'
                <> 'ii42_model_encode_text_c_over_sql_encode'
            OR (
                query_encoder_status
                ->>'c_spi_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                query_encoder_status
                ->>'index_am_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                query_encoder_status
                ->>'index_am_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM false
            OR query_encoder_status
                ->>'index_am_query_time_encoder_invocation_blocker'
                <> 'index_am_query_time_encoder_invocation_not_attached'
            OR query_encoder_status
                ->>'index_am_query_time_encoder_failure_accounting_blocker'
                <> 'index_am_query_time_encoder_failure_accounting_not_attached'
            OR query_encoder_status->>'query_time_encoder_contract_gap'
                <> 'index_am_query_time_encoder_not_attached'
            OR query_encoder_status->>'product_query_model_holder'
                <> 'shared_runtime_service'
            OR (
                query_encoder_status
                ->>'runtime_service_required_for_product_query'
            )::boolean IS DISTINCT FROM true
            OR (
                query_encoder_status
                ->>'backend_local_model_session_allowed_for_product_query'
            )::boolean IS DISTINCT FROM false
            OR (
                query_encoder_status
                ->>'backend_local_onnx_fallback_attached'
            )::boolean IS DISTINCT FROM false
            OR query_encoder_status->>'backend_local_onnx_fallback_blocker'
                <> 'product_query_requires_shared_runtime_service'
            OR (
                query_encoder_status
                ->>'query_time_encoder_product_path_ready'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A210 query encoder status mismatch: %',
                query_encoder_status;
        END IF;

        SELECT ii42_model_try_encode_text(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms'
        )
        INTO try_encode_status;

        IF (try_encode_status->>'ok')::boolean IS DISTINCT FROM true
            OR (try_encode_status->>'atom_count')::int <> 3
            OR try_encode_status->>'runtime' <> 'mock' THEN
            RAISE EXCEPTION 'A210 try encode success mismatch: %',
                try_encode_status;
        END IF;

        SELECT ii42_model_try_encode_text(
            'docs_a150_idx'::regclass,
            ''
        )
        INTO try_encode_failure;

        IF (try_encode_failure->>'ok')::boolean IS DISTINCT FROM false
            OR (
                try_encode_failure->>'failure_accounted'
            )::boolean IS DISTINCT FROM true
            OR try_encode_failure->>'failure_scope'
                <> 'query_time_non_mutating_encode'
            OR NULLIF(try_encode_failure->>'encode_error', '') IS NULL THEN
            RAISE EXCEPTION 'A210 try encode failure mismatch: %',
                try_encode_failure;
        END IF;

        SELECT ii42_model_try_encode_text_c(
            'docs_a150_idx'::regclass,
            'semantic runtime query'
        )
        INTO try_encode_status;

        IF (try_encode_status->>'ok')::boolean IS DISTINCT FROM true
            OR (try_encode_status->>'atom_count')::int <> 3
            OR try_encode_status->>'runtime' <> 'mock' THEN
            RAISE EXCEPTION 'A210 C/SPI try encode success mismatch: %',
                try_encode_status;
        END IF;

        SELECT ii42_model_try_encode_text_c(
            'docs_a150_idx'::regclass,
            ''
        )
        INTO try_encode_failure;

        IF (try_encode_failure->>'ok')::boolean IS DISTINCT FROM false
            OR (
                try_encode_failure->>'failure_accounted'
            )::boolean IS DISTINCT FROM true
            OR try_encode_failure->>'failure_scope'
                <> 'query_time_non_mutating_encode'
            OR NULLIF(try_encode_failure->>'encode_error', '') IS NULL THEN
            RAISE EXCEPTION 'A210 C/SPI try encode failure mismatch: %',
                try_encode_failure;
        END IF;

        SELECT ii42_model_encode_text_c(
            'docs_a150_idx'::regclass,
            'semantic runtime query'
        )
        INTO try_encode_status;

        IF try_encode_status->>'runtime' <> 'mock'
            OR jsonb_array_length(try_encode_status->'atoms') <> 3
            OR jsonb_array_length(try_encode_status->'weights') <> 3 THEN
            RAISE EXCEPTION 'A210 C/SPI encode mismatch: %',
                try_encode_status;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO direct_actual
        FROM ii42_evidence_atom_query(
            decode('{payload_hex}', 'hex'),
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF direct_actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'direct A160 query mismatch: expected % actual %',
                expected, direct_actual;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO compact_actual
        FROM ii42_evidence_atom_query(
            {compact_builder_expr},
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF compact_actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION
                'direct compact A160 query mismatch: expected % actual %',
                expected, compact_actual;
        END IF;

        PERFORM ii42_sae_generation_cache_clear();
        PERFORM ii42_sae_generation_upsert(
            'a150.generations'::regclass,
            'smoke_compact_generation',
            {compact_builder_expr},
            '{{"purpose": "a160-compact-smoke"}}'::jsonb
        );
        PERFORM count(*)
        FROM ii42_evidence_atom_query_by_id(
            'a150.generations'::regclass,
            'smoke_compact_generation',
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );
        SELECT metadata_bytes, serialized_bytes
        INTO compact_metadata_bytes, compact_serialized_bytes
        FROM ii42_sae_generation_cache_state()
        WHERE generation_id = 'smoke_compact_generation'
            AND payload_kind = 'evidence_atom';

        IF compact_metadata_bytes IS DISTINCT FROM 0
            OR compact_serialized_bytes >= length(decode('{payload_hex}', 'hex'))
        THEN
            RAISE EXCEPTION
                'compact A160 cache sizing mismatch: metadata=% serialized=%',
                compact_metadata_bytes,
                compact_serialized_bytes;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO by_id_actual
        FROM ii42_evidence_atom_query_by_id(
            'a150.generations'::regclass,
            'smoke_generation',
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF by_id_actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'by-id A160 query mismatch: expected % actual %',
                expected, by_id_actual;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_query_atoms(
            'docs_a150_idx'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'A160 query mismatch: expected % actual %',
                expected, actual;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO text_actual
        FROM ii42_model_query_text(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            3
        );

        IF text_actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'A170 mock text query mismatch: expected % actual %',
                expected, text_actual;
        END IF;
    END;
    $$;
    '''


def a200b_mutable_overlay_sql() -> str:
    payload_hex, query_atoms, query_weights, expected_doc_ords = (
        make_a160_evidence_payload()
    )
    del payload_hex
    atom_sql = ','.join(str(atom) for atom in query_atoms)
    weight_sql = ','.join(f'{weight:.6f}' for weight in query_weights)
    expected_base_keys = ','.join(
        f"'base_doc_ord:{doc_ord}'" for doc_ord in expected_doc_ords
    )
    return f'''
    DO $$
    DECLARE
        base_keys text[];
        overlay_keys text[];
        shared_holder_base_only_keys text[];
        text_keys text[];
        source_delta text;
        source_replaced text;
        status jsonb;
        delta_status jsonb;
        semantic_delta_status jsonb;
        realtime_readiness_status jsonb;
        maintenance_status jsonb;
        plan_status jsonb;
        maintain_status jsonb;
        publish_status jsonb;
        native_only_publish_status jsonb;
        preload_result text;
        fold_result text;
        materialized_keys text[];
        second_materialized_keys text[];
        native_only_keys text[];
        post_fold_native_only_keys text[];
        mutable_doc_ords int[];
        product_search_doc_ords int[];
        product_search_base_traversal_visits int8;
        semantic_delta_rows int;
        semantic_delta_generation_id text;
        native_generation_rows int;
        shared_resident_published boolean;
        shared_holder_available boolean;
        cache_rows int;
        foreground_uses_native boolean;
        foreground_avoids_local_rebuild boolean;
        native_delta_payload bytea;
        native_bad_metadata jsonb;
        native_bad_metadata_bytes bytea;
        native_bad_bundle bytea;
        touch_result text;
        lexical_fold_ctid tid;
        lexical_fold_doc_key text;
        dml_cleanup_status jsonb;
    BEGIN
        SELECT array_agg(doc_key ORDER BY rank)
        INTO base_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF base_keys IS DISTINCT FROM ARRAY[{expected_base_keys}]::text[] THEN
            RAISE EXCEPTION 'A200b base-only keys mismatch: %', base_keys;
        END IF;

        SELECT ii42_model_mutable_delta_upsert(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass,
            'delta-doc',
            ARRAY[0, 1, 2]::int4[],
            ARRAY[3.0, 3.0, 3.0]::real[],
            NULL::tid,
            ARRAY[1, 1, 1]::int2[],
            '{{"purpose": "a200b-delta-smoke"}}'::jsonb
        )
        INTO delta_status;

        IF delta_status->>'operation' <> 'delta_upsert'
            OR (delta_status->>'atom_count')::int <> 3 THEN
            RAISE EXCEPTION 'A200b delta status mismatch: %', delta_status;
        END IF;

        PERFORM ii42_model_mutable_delta_upsert(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass,
            'base_doc_ord:0',
            ARRAY[0, 1, 2]::int4[],
            ARRAY[1.5, 1.5, 1.5]::real[],
            NULL::tid,
            ARRAY[1, 1, 1]::int2[],
            '{{"purpose": "a200b-base-replacement-smoke"}}'::jsonb
        );

        PERFORM ii42_model_mutable_tombstone(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass,
            NULL,
            1,
            NULL::tid,
            '{{"purpose": "a200b-tombstone-smoke"}}'::jsonb
        );

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO status;

        IF status->>'api_version' <> 'A200b'
            OR (status->>'delta_rows')::int <> 2
            OR (status->>'tombstone_rows')::int <> 1
            OR (status->>'query_uses_base_plus_delta_overlay')::boolean
                IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200b overlay status mismatch: %', status;
        END IF;

        IF (
            status->>'native_semantic_page_storage_available'
        )::boolean IS DISTINCT FROM true
            OR status->>'native_semantic_page_storage_role'
                <> 'materialized_semantic_delta_mirror_and_debt_log'
            OR (
                status->>'native_semantic_index_am_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR status->>'native_semantic_ingestion_source'
                <> 'sql_overlay_to_generation_table_then_native_mirror' THEN
            RAISE EXCEPTION
                'A200b native semantic storage boundary mismatch: %',
                status;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO overlay_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF overlay_keys IS DISTINCT FROM ARRAY[
            'delta-doc',
            'base_doc_ord:0',
            'base_doc_ord:2'
        ]::text[] THEN
            RAISE EXCEPTION 'A200b overlay keys mismatch: %', overlay_keys;
        END IF;

        SELECT source_kind
        INTO source_delta
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        )
        WHERE doc_key = 'delta-doc';

        IF source_delta <> 'delta' THEN
            RAISE EXCEPTION 'A200b delta source mismatch: %', source_delta;
        END IF;

        SELECT source_kind
        INTO source_replaced
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        )
        WHERE doc_key = 'base_doc_ord:0';

        IF source_replaced <> 'base_delta' THEN
            RAISE EXCEPTION 'A200b replacement source mismatch: %',
                source_replaced;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        SELECT ii42_sae_shared_resident_available()
        INTO shared_holder_available;

        IF (semantic_delta_status->>'needs_publish')::boolean
                IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 semantic delta pre-publish status mismatch: %',
                semantic_delta_status;
        END IF;
        IF semantic_delta_status->>'consistency_policy' <> 'eventual'
            OR (
                semantic_delta_status->>'realtime_semantic_delta_ready'
            )::boolean IS DISTINCT FROM true
            OR semantic_delta_status->>'realtime_semantic_delta_blocker'
                <> 'none' THEN
            RAISE EXCEPTION
                'A210 eventual semantic delta policy mismatch: %',
                semantic_delta_status;
        END IF;
        SELECT ii42_model_mutable_realtime_readiness(
            'docs_a150_idx'::regclass
        )
        INTO realtime_readiness_status;
        IF (
            realtime_readiness_status
            ->>'runtime_or_deployment_status_read'
        )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status->>'model_session_required'
            )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status
                ->>'shared_runtime_service_required_for_this_check'
            )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status
                ->>'realtime_semantic_query_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                realtime_readiness_status
                ->>'semantic_delta_status_read'
            )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status
                ->>'semantic_delta_status_skipped_reason'
            ) <> 'not_realtime' THEN
            RAISE EXCEPTION
                'A210 narrow eventual realtime readiness mismatch: %',
                realtime_readiness_status;
        END IF;

        ALTER INDEX docs_a150_idx SET (consistency = 'realtime');
        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF semantic_delta_status->>'consistency_policy' <> 'realtime'
            OR (
                semantic_delta_status->>'realtime_semantic_delta_ready'
            )::boolean IS DISTINCT FROM false
            OR semantic_delta_status->>'realtime_semantic_delta_blocker'
                <> 'semantic_delta_generation_not_materialized_for_realtime' THEN
            RAISE EXCEPTION
                'A210 realtime pending semantic delta status mismatch: %',
                semantic_delta_status;
        END IF;
        SELECT ii42_model_mutable_realtime_readiness(
            'docs_a150_idx'::regclass
        )
        INTO realtime_readiness_status;
        IF (
            realtime_readiness_status->>'realtime_semantic_query_ready'
        )::boolean IS DISTINCT FROM false
            OR realtime_readiness_status->>'realtime_semantic_query_blocker'
                <> 'semantic_delta_generation_not_materialized_for_realtime'
            OR (
                realtime_readiness_status
                ->>'runtime_or_deployment_status_read'
            )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status->>'model_session_required'
            )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status
                ->>'semantic_delta_status_read'
            )::boolean IS DISTINCT FROM true
            OR (
                realtime_readiness_status
                ->>'semantic_delta_status_skipped_reason'
            ) IS NOT NULL THEN
            RAISE EXCEPTION
                'A210 narrow realtime readiness mismatch: %',
                realtime_readiness_status;
        END IF;
        SELECT ii42_model_mutable_maintenance_status(
            'docs_a150_idx'::regclass
        )
        INTO status;
        IF (
            status#>>'{{consistency,realtime_semantic_query_ready}}'
        )::boolean IS DISTINCT FROM false
            OR status#>>'{{consistency,realtime_semantic_query_blocker}}'
                <> 'semantic_delta_generation_not_materialized_for_realtime'
        THEN
            RAISE EXCEPTION
                'A210 realtime mutable maintenance status mismatch: %',
                status;
        END IF;
        IF (
            status
            #>>'{{consistency,realtime_readiness,runtime_or_deployment_status_read}}'
        )::boolean IS DISTINCT FROM false
            OR (
                status
                #>>'{{consistency,realtime_readiness,model_session_required}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 aggregate readiness helper leaked runtime path: %',
                status;
        END IF;
        BEGIN
            PERFORM *
            FROM ii42_model_mutable_query_atoms(
                'docs_a150_idx'::regclass,
                'a150.mutable_overlay'::regclass,
                ARRAY[{atom_sql}]::int4[],
                ARRAY[{weight_sql}]::real[],
                3
            );
            RAISE EXCEPTION
                'A210 realtime query unexpectedly allowed pending semantic delta';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE
                'ii42 realtime model query requires current semantic materialization%' THEN
                RAISE;
            END IF;
        END;
        BEGIN
            PERFORM *
            FROM ii42_model_mutable_query_text(
                'docs_a150_idx'::regclass,
                'a150.mutable_overlay'::regclass,
                'missing runtime fixture should not be encoded',
                3
            );
            RAISE EXCEPTION
                'A210 realtime text query unexpectedly encoded before freshness preflight';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE
                'ii42 realtime model query requires current semantic materialization%' THEN
                RAISE;
            END IF;
        END;
        ALTER INDEX docs_a150_idx SET (consistency = 'eventual');

        IF (
            semantic_delta_status->>'shared_resident_available'
        )::boolean IS DISTINCT FROM shared_holder_available
            OR (
                semantic_delta_status->>'shared_resident_holder_available'
            )::boolean IS DISTINCT FROM shared_holder_available THEN
            RAISE EXCEPTION
                'A210 semantic delta holder availability mismatch: %',
                semantic_delta_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_a150_idx'::regclass
        )
        INTO status;

        IF (
            status#>>'{{shared_holder_readiness,semantic_delta_needs_publish}}'
        )::boolean IS DISTINCT FROM true
            OR (
                status#>>'{{shared_holder_readiness,semantic_delta_current}}'
            )::boolean IS DISTINCT FROM false
            OR (
                status
                #>>'{{shared_holder_readiness,avoids_backend_local_semantic_delta_rebuild}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 shared holder pre-publish readiness mismatch: %',
                status;
        END IF;

        PERFORM ii42_sae_generation_cache_clear();

        SELECT array_agg(doc_key ORDER BY rank)
        INTO shared_holder_base_only_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3,
            NULL::tid[],
            false
        );

        IF shared_holder_base_only_keys IS DISTINCT FROM ARRAY[
            'base_doc_ord:0',
            'base_doc_ord:2'
        ]::text[] THEN
            RAISE EXCEPTION
                'A210 fallback-off base-only keys mismatch: %',
                shared_holder_base_only_keys;
        END IF;

        IF EXISTS (
            SELECT 1
            FROM ii42_sae_generation_cache_state()
            WHERE relation_oid = 'a150.generations'::regclass::oid
              AND generation_id =
                ii42_model_mutable_semantic_delta_generation_id(
                    'docs_a150_idx'::regclass
                )
              AND payload_kind = 'evidence_atom'
        ) THEN
            RAISE EXCEPTION
                'A210 fallback-off query unexpectedly loaded semantic delta cache';
        END IF;

        SELECT ii42_model_semantic_maintenance_plan(
            'docs_a150_idx'::regclass
        )
        INTO plan_status;

        IF (plan_status->>'maintenance_due')::boolean
                IS DISTINCT FROM true
            OR plan_status->>'reason' NOT IN (
                'semantic_delta_generation_publish_due',
                'semantic_compaction_due'
            ) THEN
            RAISE EXCEPTION
                'A210 semantic delta plan mismatch: %',
                plan_status;
        END IF;

        SELECT ii42_generation_cache_preload('docs_a150_idx'::regclass)
        INTO preload_result;

        IF preload_result NOT LIKE '%semantic_delta_attempted=true%'
            OR preload_result NOT LIKE '%semantic_delta_published=true%'
            OR preload_result NOT LIKE '%semantic_delta_error=false%' THEN
            RAISE EXCEPTION
                'A210 preload semantic delta publish mismatch: %',
                preload_result;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF (
            semantic_delta_status->>'materialized_generation_current'
        )::boolean IS DISTINCT FROM true
            OR (semantic_delta_status->>'needs_publish')::boolean
                IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 semantic delta post-preload status mismatch: %',
                semantic_delta_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_a150_idx'::regclass
        )
        INTO status;

        IF (
            status#>>'{{shared_holder_readiness,semantic_delta_current}}'
        )::boolean IS DISTINCT FROM true
            OR (
                status
                #>>'{{shared_holder_readiness,avoids_backend_local_semantic_delta_rebuild}}'
            )::boolean IS DISTINCT FROM true
            OR (
                status#>>'{{shared_holder_readiness,semantic_delta_needs_publish}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 shared holder post-preload readiness mismatch: %',
                status;
        END IF;

        PERFORM ii42_sae_generation_delete(
            'a150.generations'::regclass,
            ii42_model_mutable_semantic_delta_generation_id(
                'docs_a150_idx'::regclass
            )
        );

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'materialized_generation_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'needs_publish'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native-only semantic delta status mismatch: %',
                semantic_delta_status;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO materialized_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3,
            NULL::tid[],
            true
        );

        IF materialized_keys IS DISTINCT FROM overlay_keys THEN
            RAISE EXCEPTION
                'A210 native-only semantic delta query mismatch: expected % actual %',
                overlay_keys,
                materialized_keys;
        END IF;

        PERFORM ii42_model_mutable_semantic_delta_publish(
            'docs_a150_idx'::regclass
        );

        SELECT count(*)::int
        INTO semantic_delta_rows
        FROM ii42_sae_generation_list('a150.generations'::regclass)
        WHERE generation_id =
            ii42_model_mutable_semantic_delta_generation_id(
                'docs_a150_idx'::regclass
            )
          AND metadata->>'role' = 'semantic_delta'
          AND metadata->'overlay_signature'
                = ii42_model_mutable_overlay_signature(
                    'a150.mutable_overlay'::regclass,
                    'docs_a150_idx'::regclass
                );

        IF semantic_delta_rows <> 1 THEN
            RAISE EXCEPTION
                'A210 semantic delta generation was not published correctly';
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF (
            semantic_delta_status->>'materialized_generation_current'
        )::boolean IS DISTINCT FROM true
            OR (semantic_delta_status->>'needs_publish')::boolean
                IS DISTINCT FROM false
            OR semantic_delta_status->>'payload_format' <> 'EATMH002'
            OR (semantic_delta_status->>'compact_payload')::boolean
                IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 semantic delta post-publish status mismatch: %',
                semantic_delta_status;
        END IF;

        PERFORM ii42_index_native_semantic_delta_store(
            'docs_a150_idx'::regclass,
            convert_to('II42NSB1abcdefghijklmnopqrstuvwx', 'UTF8'),
            1
        );

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'materialized_generation_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_page_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_bundle_valid'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_semantic_delta_valid'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'needs_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 malformed native semantic bundle status mismatch: %',
                semantic_delta_status;
        END IF;

        PERFORM ii42_model_mutable_semantic_delta_publish(
            'docs_a150_idx'::regclass
        );

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'native_semantic_delta_valid'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_bundle_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'needs_publish'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native semantic bundle repair mismatch: %',
                semantic_delta_status;
        END IF;

        PERFORM ii42_index_native_semantic_delta_store(
            'docs_a150_idx'::regclass,
            ii42_native_semantic_delta_bundle(
                convert_to('not-an-eatmh-payload', 'UTF8'),
                semantic_delta_status->'generation_metadata'
            ),
            1
        );

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'materialized_generation_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_page_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_bundle_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_payload_valid'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_semantic_delta_valid'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'needs_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 invalid native semantic payload status mismatch: %',
                semantic_delta_status;
        END IF;

        PERFORM ii42_model_mutable_semantic_delta_publish(
            'docs_a150_idx'::regclass
        );

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'native_semantic_delta_valid'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_payload_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status
                ->>'native_semantic_payload_checksum_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'needs_publish'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native semantic payload repair mismatch: %',
                semantic_delta_status;
        END IF;

        native_delta_payload := ii42_native_semantic_delta_payload(
            ii42_index_native_semantic_delta_load(
                'docs_a150_idx'::regclass
            )
        );
        native_bad_metadata :=
            (semantic_delta_status->'generation_metadata')
            || jsonb_build_object(
                'native_payload_sha256',
                    repeat('0', 64),
                'native_payload_bytes',
                    octet_length(native_delta_payload)
            );
        native_bad_metadata_bytes := convert_to(
            native_bad_metadata::text,
            'UTF8'
        );
        native_bad_bundle := convert_to(
            'II42NSB1'
            || lpad(octet_length(native_bad_metadata_bytes)::text, 12, '0')
            || lpad(octet_length(native_delta_payload)::text, 12, '0'),
            'UTF8'
        ) || native_bad_metadata_bytes || native_delta_payload;

        PERFORM ii42_index_native_semantic_delta_store(
            'docs_a150_idx'::regclass,
            native_bad_bundle,
            1
        );

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'materialized_generation_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_page_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_bundle_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_payload_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status
                ->>'native_semantic_payload_checksum_valid'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_semantic_delta_valid'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'needs_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native semantic checksum status mismatch: %',
                semantic_delta_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_a150_idx'::regclass
        )
        INTO maintenance_status;
        IF (
            maintenance_status
            #>>'{{native_semantic_lifecycle,payload_checksum_valid}}'
        )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{{native_semantic_lifecycle,repair_due}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{{native_semantic_lifecycle,generation_table_current}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{{native_semantic_lifecycle,native_current}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 maintenance checksum lifecycle mismatch: %',
                maintenance_status;
        END IF;
        IF (
            maintenance_status
            #>>'{{maintenance,native_semantic_repair_or_clear_due}}'
        )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{{maintenance,lightweight_multi_delta_fold_execution_ready}}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{{maintenance,lightweight_multi_delta_fold_blocker}}'
            ) <> 'native_semantic_repair_or_clear_due'
            OR (
                maintenance_status
                #>>'{{maintenance,native_side_pages_valid_for_lightweight_fold}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{{maintenance,native_side_page_validation_blocker}}'
            ) <> 'none'
            OR (
                maintenance_status
                #>>'{{maintenance,lightweight_multi_delta_fold_payload_state,native_semantic_delta_valid_for_lightweight_fold}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{{maintenance,lightweight_multi_delta_fold_payload_state,native_semantic_delta_validation_reason}}'
            ) <> 'ok' THEN
            RAISE EXCEPTION
                'A210 native repair did not block lightweight fold: %',
                maintenance_status;
        END IF;
        IF (
            maintenance_status#>>'{{maintenance,current_fold_strategy}}'
        ) <> 'native_semantic_repair_or_clear'
            OR (
                maintenance_status#>>'{{maintenance,target_fold_strategy}}'
            ) <> 'native_semantic_repair_or_clear'
            OR (
                maintenance_status#>>'{{maintenance,next_implementation_step}}'
            ) <> 'repair_or_clear_native_semantic_delta'
            OR (
                maintenance_status
                #>>'{{shared_holder_readiness,current_fold_strategy}}'
            ) <> 'native_semantic_repair_or_clear'
            OR (
                maintenance_status
                #>>'{{shared_holder_readiness,target_fold_strategy}}'
            ) <> 'native_semantic_repair_or_clear' THEN
            RAISE EXCEPTION
                'A210 native repair strategy was not prioritized: %',
                maintenance_status;
        END IF;

        PERFORM ii42_model_mutable_semantic_delta_publish(
            'docs_a150_idx'::regclass
        );

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'native_semantic_delta_valid'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status
                ->>'native_semantic_payload_checksum_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'needs_publish'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native semantic checksum repair mismatch: %',
                semantic_delta_status;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_generation_id(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_generation_id;

        SELECT ii42_sae_generation_publish_shared(
            'a150.generations'::regclass,
            semantic_delta_generation_id,
            'evidence_atom'
        )
        INTO shared_resident_published;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF (
            semantic_delta_status->>'shared_resident_current'
        )::boolean IS DISTINCT FROM shared_resident_published THEN
            RAISE EXCEPTION
                'A210 semantic delta shared-resident status mismatch: %',
                semantic_delta_status;
        END IF;
        IF (
            semantic_delta_status->>'shared_resident_available'
        )::boolean IS DISTINCT FROM shared_holder_available
            OR (
                semantic_delta_status->>'shared_resident_publish_due'
            )::boolean IS DISTINCT FROM (
                shared_holder_available AND NOT shared_resident_published
            ) THEN
            RAISE EXCEPTION
                'A210 semantic delta shared-resident due mismatch: %',
                semantic_delta_status;
        END IF;

        PERFORM ii42_sae_generation_cache_clear();

        SELECT array_agg(doc_key ORDER BY rank)
        INTO materialized_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF materialized_keys IS DISTINCT FROM overlay_keys THEN
            RAISE EXCEPTION
                'A210 materialized semantic delta query mismatch: expected % actual %',
                overlay_keys,
                materialized_keys;
        END IF;

        SELECT count(*)
        INTO cache_rows
        FROM ii42_sae_generation_cache_state()
        WHERE relation_oid = 'a150.generations'::regclass::oid
          AND generation_id = semantic_delta_generation_id
          AND payload_kind = 'evidence_atom';

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        foreground_uses_native :=
            (semantic_delta_status->>'foreground_uses_native_semantic_delta')
                ::boolean
            OR (
                semantic_delta_status->>'foreground_semantic_delta_query_source'
            ) = 'native_semantic_delta_pages';
        foreground_avoids_local_rebuild :=
            COALESCE(
                (
                    semantic_delta_status
                    ->>'foreground_avoids_backend_local_semantic_delta_rebuild'
                )::boolean,
                false
            );

        IF shared_resident_published AND cache_rows IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION
                'A210 materialized semantic delta rebuilt parsed cache rows=%',
                cache_rows;
        ELSIF NOT shared_resident_published
            AND NOT foreground_uses_native
            AND NOT foreground_avoids_local_rebuild
            AND cache_rows < 1 THEN
            RAISE EXCEPTION
                'A210 semantic delta fallback did not build parsed cache';
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO second_materialized_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF second_materialized_keys IS DISTINCT FROM overlay_keys THEN
            RAISE EXCEPTION
                'A210 second materialized semantic delta query mismatch: expected % actual %',
                overlay_keys,
                second_materialized_keys;
        END IF;

        SELECT count(*)
        INTO cache_rows
        FROM ii42_sae_generation_cache_state()
        WHERE relation_oid = 'a150.generations'::regclass::oid
          AND generation_id = semantic_delta_generation_id
          AND payload_kind = 'evidence_atom';

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        foreground_uses_native :=
            (semantic_delta_status->>'foreground_uses_native_semantic_delta')
                ::boolean
            OR (
                semantic_delta_status->>'foreground_semantic_delta_query_source'
            ) = 'native_semantic_delta_pages';
        foreground_avoids_local_rebuild :=
            COALESCE(
                (
                    semantic_delta_status
                    ->>'foreground_avoids_backend_local_semantic_delta_rebuild'
                )::boolean,
                false
            );

        IF shared_resident_published AND cache_rows IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION
                'A210 second materialized semantic delta rebuilt parsed cache rows=%',
                cache_rows;
        ELSIF NOT shared_resident_published
            AND NOT foreground_uses_native
            AND NOT foreground_avoids_local_rebuild
            AND cache_rows < 1 THEN
            RAISE EXCEPTION
                'A210 second semantic delta fallback lost parsed cache';
        END IF;

        SELECT ii42_model_mutable_semantic_delta_publish_native(
            'docs_a150_idx'::regclass
        )
        INTO native_only_publish_status;

        IF (
            native_only_publish_status->>'published'
        )::boolean IS DISTINCT FROM true
            OR (
                native_only_publish_status->>'native_only_materialization'
            )::boolean IS DISTINCT FROM true
            OR native_only_publish_status->>'native_semantic_status'
                NOT LIKE '%present=true%' THEN
            RAISE EXCEPTION
                'A210 native-only semantic publish mismatch: %',
                native_only_publish_status;
        END IF;

        SELECT count(*)
        INTO native_generation_rows
        FROM a150.generations
        WHERE generation_id = semantic_delta_generation_id;

        IF native_generation_rows IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION
                'A210 native-only publish left generation-table rows: %',
                native_generation_rows;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF (
            semantic_delta_status->>'native_materialized_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'foreground_uses_native_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR semantic_delta_status->>'foreground_semantic_delta_query_source'
                <> 'native_semantic_delta_pages' THEN
            RAISE EXCEPTION
                'A210 native-only semantic lifecycle mismatch: %',
                semantic_delta_status;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO native_only_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF native_only_keys IS DISTINCT FROM overlay_keys THEN
            RAISE EXCEPTION
                'A210 native-only semantic delta query mismatch: expected % actual %',
                overlay_keys,
                native_only_keys;
        END IF;

        IF ii42_index_native_semantic_delta_status(
            'docs_a150_idx'::regclass
        ) NOT LIKE '%present=true%'
            OR ii42_index_native_semantic_delta_validate(
                'docs_a150_idx'::regclass
            ) NOT LIKE '%valid=true%' THEN
            RAISE EXCEPTION
                'A210 native semantic tail missing after native publish';
        END IF;

        ALTER INDEX docs_a150_idx SET (auto_rebuild_threshold = 1);

        IF ii42_index_native_semantic_delta_status(
            'docs_a150_idx'::regclass
        ) NOT LIKE '%present=true%'
            OR ii42_index_native_semantic_delta_validate(
                'docs_a150_idx'::regclass
            ) NOT LIKE '%valid=true%' THEN
            RAISE EXCEPTION
                'A210 native semantic tail missing after reloptions update';
        END IF;

        INSERT INTO docs (body)
        VALUES ('native semantic lexical fold marker')
        RETURNING ctid INTO lexical_fold_ctid;

        SELECT doc_key
        INTO lexical_fold_doc_key
        FROM a150.semantic_debt
        WHERE index_oid = 'docs_a150_idx'::regclass
            AND heap_tid = lexical_fold_ctid
            AND operation = 'encode'
            AND state = 'pending'
        ORDER BY updated_at DESC
        LIMIT 1;

        IF lexical_fold_doc_key IS NOT NULL THEN
            SELECT ii42_model_semantic_debt_resolve(
                'a150.semantic_debt'::regclass,
                'docs_a150_idx'::regclass,
                lexical_fold_doc_key,
                'cleared',
                NULL,
                '{{"worker": "a200b-lexical-fold-isolation"}}'::jsonb
            )
            INTO dml_cleanup_status;

            IF (dml_cleanup_status->>'rows_affected')::int <> 1 THEN
                RAISE EXCEPTION
                    'A200b lexical fold semantic cleanup mismatch: %',
                    dml_cleanup_status;
            END IF;
        END IF;

        IF ii42_index_native_semantic_delta_status(
            'docs_a150_idx'::regclass
        ) NOT LIKE '%present=true%'
            OR ii42_index_native_semantic_delta_validate(
                'docs_a150_idx'::regclass
            ) NOT LIKE '%valid=true%' THEN
            RAISE EXCEPTION
                'A210 native semantic tail missing after lexical delta insert';
        END IF;

        SELECT ii42_index_try_maintain('docs_a150_idx'::regclass)
        INTO fold_result;

        IF fold_result NOT LIKE '%reason=lightweight_delta_fold%' THEN
            RAISE EXCEPTION
                'A210 expected native semantic lexical fold: %',
                fold_result;
        END IF;
        IF fold_result NOT LIKE '%native_semantic_present_before=true%'
            OR fold_result NOT LIKE '%native_semantic_present_after=true%'
            OR fold_result NOT LIKE '%native_semantic_preserved=true%' THEN
            RAISE EXCEPTION
                'A210 fold did not preserve native semantic pages: %',
                fold_result;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF (
            semantic_delta_status->>'native_materialized_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'foreground_uses_native_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR semantic_delta_status->>'foreground_semantic_delta_query_source'
                <> 'native_semantic_delta_pages' THEN
            RAISE EXCEPTION
                'A210 native semantic lifecycle changed after fold: %',
                semantic_delta_status;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO post_fold_native_only_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF post_fold_native_only_keys IS DISTINCT FROM overlay_keys THEN
            RAISE EXCEPTION
                'A210 native-only query changed after fold: expected % actual %',
                overlay_keys,
                post_fold_native_only_keys;
        END IF;

        SELECT ii42_index_try_maintain('docs_a150_idx'::regclass)
        INTO fold_result;

        IF fold_result NOT LIKE '%reason=no_lexical_rebuild_due%'
            AND fold_result NOT LIKE '%reason=semantic_delta%' THEN
            RAISE EXCEPTION
                'A210 semantic-only wakeup fell through to rebuild: %',
                fold_result;
        END IF;

        SELECT ii42_index_touch_maintenance()
        INTO touch_result;

        IF touch_result NOT LIKE '%mode=background_wakeup_deferred%' THEN
            RAISE EXCEPTION
                'A210 SQL touch should defer worker launch to commit: %',
                touch_result;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO text_keys
        FROM ii42_model_mutable_query_text(
            'docs_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            'semantic sparse atoms',
            3
        );

        IF text_keys IS DISTINCT FROM overlay_keys THEN
            RAISE EXCEPTION
                'A200b mutable text query mismatch: expected % actual %',
                overlay_keys,
                text_keys;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO text_keys
        FROM ii42_model_mutable_query_text(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            3
        );

        IF text_keys IS DISTINCT FROM overlay_keys THEN
            RAISE EXCEPTION
                'A200c configured mutable text query mismatch: expected % actual %',
                overlay_keys,
                text_keys;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO mutable_doc_ords
        FROM ii42_model_mutable_query_text(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            3
        );

        SELECT
            array_agg(doc_ord ORDER BY rank),
            COALESCE(sum(generator_entry_visits), 0)
        INTO product_search_doc_ords, product_search_base_traversal_visits
        FROM ii42_model_search(
            'docs_a150_idx'::regclass,
            'semantic sparse atoms',
            3
        );

        IF product_search_doc_ords IS DISTINCT FROM mutable_doc_ords
            OR product_search_base_traversal_visits <> 0 THEN
            RAISE EXCEPTION
                'A210 product search did not route through mutable query: '
                'product_ords=%, mutable_ords=%, base_visits=%',
                product_search_doc_ords,
                mutable_doc_ords,
                product_search_base_traversal_visits;
        END IF;
    END;
    $$;
    '''


def a210_lightweight_fold_payload_state_sql() -> str:
    return '''
    CREATE TABLE a150.fold_state_counter_only (
        id int PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO a150.fold_state_counter_only VALUES
        (1, 'base alpha'),
        (2, 'base beta');
    CREATE INDEX fold_state_counter_only_idx
        ON a150.fold_state_counter_only USING ii42 (body)
        WITH (consistency = 'eventual', auto_rebuild_threshold = 1);

    CREATE TABLE a150.fold_state_incomplete (
        id int PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO a150.fold_state_incomplete VALUES
        (1, 'base alpha'),
        (2, 'base beta');
    CREATE INDEX fold_state_incomplete_idx
        ON a150.fold_state_incomplete USING ii42 (body)
        WITH (consistency = 'eventual', auto_rebuild_threshold = 2);

    DO $$
    DECLARE
        maintenance_status jsonb;
        maintain_result text;
    BEGIN
        INSERT INTO a150.fold_state_counter_only
        VALUES (3, repeat('oversized ', 2000));

        SELECT ii42_model_mutable_maintenance_status(
            'a150.fold_state_counter_only_idx'::regclass
        )
        INTO maintenance_status;

        IF (
            maintenance_status
            #>>'{maintenance,lightweight_multi_delta_fold_blocker}'
        ) <> 'counter_only_or_unrecorded_payload'
            OR (
                maintenance_status
                #>>'{maintenance,current_fold_strategy}'
            ) <> 'full_rebuild_fallback'
            OR (
                maintenance_status
                #>>'{maintenance,target_fold_strategy}'
            ) <> 'full_rebuild_fallback'
            OR (
                maintenance_status
                #>>'{maintenance,next_implementation_step}'
            ) <> 'run_heap_backed_online_rebuild'
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,counter_only_debt}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,lexical_rebuild_due}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,native_side_pages_valid_for_lightweight_fold}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,native_side_page_validation_blocker}'
            ) <> 'none'
            OR (
                maintenance_status
                #>>'{maintenance,native_side_pages_valid_for_lightweight_fold}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_side_page_validation_blocker}'
            ) <> 'none'
            OR (
                maintenance_status
                #>>'{shared_holder_readiness,native_side_pages_valid_for_lightweight_fold}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{shared_holder_readiness,native_side_page_validation_blocker}'
            ) <> 'none' THEN
            RAISE EXCEPTION
                'A210 counter-only fold payload state mismatch: %',
                maintenance_status;
        END IF;

        SELECT ii42_index_try_maintain(
            'a150.fold_state_counter_only_idx'::regclass
        )
        INTO maintain_result;

        IF maintain_result LIKE '%reason=lightweight_delta_fold%'
            OR maintain_result NOT LIKE '%reason=rebuilt%' THEN
            RAISE EXCEPTION
                'A210 counter-only debt should use heap rebuild: %',
                maintain_result;
        END IF;

        INSERT INTO a150.fold_state_incomplete
        VALUES (3, 'small delta');
        INSERT INTO a150.fold_state_incomplete
        VALUES (4, repeat('oversized ', 2000));

        SELECT ii42_model_mutable_maintenance_status(
            'a150.fold_state_incomplete_idx'::regclass
        )
        INTO maintenance_status;

        IF (
            maintenance_status
            #>>'{maintenance,lightweight_multi_delta_fold_blocker}'
        ) <> 'incomplete_delta_payload'
            OR (
                maintenance_status
                #>>'{maintenance,current_fold_strategy}'
            ) <> 'full_rebuild_fallback'
            OR (
                maintenance_status
                #>>'{maintenance,target_fold_strategy}'
            ) <> 'full_rebuild_fallback'
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,incomplete_delta_payload}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,pending_total}'
            )::int <> 2
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,delta_records}'
            )::int <> 1
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,native_side_pages_valid_for_lightweight_fold}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,lightweight_multi_delta_fold_payload_state,native_side_page_validation_blocker}'
            ) <> 'none'
            OR (
                maintenance_status
                #>>'{maintenance,native_side_pages_valid_for_lightweight_fold}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_side_page_validation_blocker}'
            ) <> 'none'
            OR (
                maintenance_status
                #>>'{shared_holder_readiness,native_side_pages_valid_for_lightweight_fold}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{shared_holder_readiness,native_side_page_validation_blocker}'
            ) <> 'none' THEN
            RAISE EXCEPTION
                'A210 incomplete fold payload state mismatch: %',
                maintenance_status;
        END IF;

        SELECT ii42_index_try_maintain(
            'a150.fold_state_incomplete_idx'::regclass
        )
        INTO maintain_result;

        IF maintain_result LIKE '%reason=lightweight_delta_fold%'
            OR maintain_result NOT LIKE '%reason=rebuilt%' THEN
            RAISE EXCEPTION
                'A210 incomplete delta should use heap rebuild: %',
                maintain_result;
        END IF;
    END;
    $$;
    '''


def a200c_semantic_debt_sql() -> str:
    return '''
    DO $$
    DECLARE
        record_status jsonb;
        resolve_status jsonb;
        debt_status jsonb;
        debt_log jsonb;
        debt_log_consistency jsonb;
        native_sidecar_state jsonb;
        native_debt_log_payload_state jsonb;
        native_debt_log_batch_state jsonb;
        native_ingestion_plan jsonb;
        native_ingestion_batch jsonb;
        native_encoded_batch jsonb;
        native_authority_handoff_plan jsonb;
        native_posting_writer_plan jsonb;
        native_payload_plan jsonb;
        encoded_batch_records jsonb;
        encoded_handoff_profile jsonb;
        encoded_handoff_stale_profile jsonb;
        encoded_payload jsonb;
        maintenance_status jsonb;
        realtime_readiness_status jsonb;
        manual_debt_status jsonb;
        manual_details record;
        manual_maintain_result text;
        pending_state text;
        dml_bridge_ctid tid;
        dml_bridge_doc_key text;
    BEGIN
        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF debt_status->>'api_version' <> 'A200c'
            OR (debt_status->>'debt_ledger_attached')::boolean
                IS DISTINCT FROM true
            OR (debt_status->>'pending_total_tuples')::int <> 0 THEN
            RAISE EXCEPTION 'A200c initial debt status mismatch: %',
                debt_status;
        END IF;

        IF (
            debt_status->>'native_semantic_page_storage_available'
        )::boolean IS DISTINCT FROM true
            OR debt_status->>'native_semantic_page_storage_role'
                <> 'materialized_semantic_delta_mirror_and_debt_log'
            OR (
                debt_status->>'native_index_am_counters_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status->>'native_semantic_debt_counter_mirror_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status->>'native_semantic_debt_log_pages_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status->>'native_semantic_debt_log_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true
            OR (debt_status->>'native_semantic_debt_log_bytes')::int8 <> 0
            OR (
                debt_status->>'native_semantic_debt_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR debt_status->>'semantic_debt_ingestion_source'
                <> 'sql_debt_ledger_to_native_counter_mirror_to_overlay_then_native_mirror' THEN
            RAISE EXCEPTION
                'A200c native semantic debt boundary mismatch: %',
                debt_status;
        END IF;

        INSERT INTO docs_manual_model (body)
        VALUES ('manual semantic change');
        UPDATE docs_manual_model
        SET body = 'manual semantic change updated'
        WHERE body = 'manual semantic change';

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_manual_model_idx'::regclass
        )
        INTO manual_debt_status;

        IF (manual_debt_status->>'pending_total_tuples')::int <> 0 THEN
            RAISE EXCEPTION
                'A210 manual model-backed DML should not queue semantic debt: %',
                manual_debt_status;
        END IF;

        SELECT *
        INTO manual_details
        FROM ii42_index_details('docs_manual_model_idx'::regclass);

        IF manual_details.consistency <> 'manual'
            OR manual_details.stale IS DISTINCT FROM true
            OR manual_details.pending_writes < 2 THEN
            RAISE EXCEPTION
                'A210 manual model-backed DML stale state mismatch: %',
                row_to_json(manual_details);
        END IF;

        SELECT ii42_index_maintain('docs_manual_model_idx'::regclass)
        INTO manual_maintain_result;

        SELECT *
        INTO manual_details
        FROM ii42_index_details('docs_manual_model_idx'::regclass);

        IF manual_maintain_result NOT LIKE '%stale=false%'
            OR manual_details.stale IS DISTINCT FROM false
            OR manual_details.pending_writes <> 0 THEN
            RAISE EXCEPTION
                'A210 manual explicit maintenance mismatch: result=%, details=%',
                manual_maintain_result,
                row_to_json(manual_details);
        END IF;

        ALTER INDEX docs_a150_idx SET (consistency = 'realtime');
        BEGIN
            INSERT INTO docs (body)
            VALUES ('realtime semantic dml must fail before debt');
            RAISE EXCEPTION
                'A210 realtime semantic DML unexpectedly queued debt';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE
                'ii42 realtime model-backed DML requires synchronous semantic posting%' THEN
                RAISE;
            END IF;
        END;
        BEGIN
            UPDATE docs
            SET body = 'realtime semantic update must fail before debt'
            WHERE id = 1;
            RAISE EXCEPTION
                'A210 realtime semantic UPDATE unexpectedly queued debt';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE
                'ii42 realtime model-backed DML requires synchronous semantic posting%' THEN
                RAISE;
            END IF;
        END;
        ALTER INDEX docs_a150_idx SET (consistency = 'eventual');

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0 THEN
            RAISE EXCEPTION
                'A210 realtime semantic DML left pending debt: %',
                debt_status;
        END IF;

        INSERT INTO docs (body)
        VALUES ('automatic semantic dml bridge')
        RETURNING ctid INTO dml_bridge_ctid;

        SELECT doc_key
        INTO dml_bridge_doc_key
        FROM a150.semantic_debt
        WHERE index_oid = 'docs_a150_idx'::regclass
            AND heap_tid = dml_bridge_ctid
            AND operation = 'encode'
            AND state = 'pending'
        ORDER BY updated_at DESC
        LIMIT 1;

        IF dml_bridge_doc_key IS NULL THEN
            RAISE EXCEPTION
                'A210 DML bridge did not record semantic encode debt';
        END IF;

        IF NOT EXISTS (
            SELECT 1
            FROM a150.semantic_debt
            WHERE index_oid = 'docs_a150_idx'::regclass
                AND doc_key = dml_bridge_doc_key
                AND input_text = 'automatic semantic dml bridge'
                AND metadata->>'recorded_by' = 'ii42_aminsert'
                AND metadata->>'recording_scope' = 'index_am_dml_encode'
        ) THEN
            RAISE EXCEPTION
                'A210 DML bridge semantic debt metadata mismatch: %',
                dml_bridge_doc_key;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 1
            OR (debt_status->>'pending_encode_tuples')::int <> 1
            OR (
                debt_status->>'native_semantic_debt_counter_mirror_consistent'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status->>'native_semantic_debt_log_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 DML bridge debt status mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_semantic_debt_resolve(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            dml_bridge_doc_key,
            'cleared',
            NULL,
            '{"worker": "a210-dml-bridge-cleanup"}'::jsonb
        )
        INTO resolve_status;

        IF (resolve_status->>'rows_affected')::int <> 1
            OR resolve_status->>'resolver' <> 'c_semantic_debt_resolve' THEN
            RAISE EXCEPTION
                'A210 DML bridge cleanup resolve mismatch: %',
                resolve_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 DML bridge cleanup status mismatch: %',
                debt_status;
        END IF;

        UPDATE docs
        SET body = 'automatic semantic dml bridge updated'
        WHERE ctid = dml_bridge_ctid
        RETURNING ctid INTO dml_bridge_ctid;

        SELECT doc_key
        INTO dml_bridge_doc_key
        FROM a150.semantic_debt
        WHERE index_oid = 'docs_a150_idx'::regclass
            AND heap_tid = dml_bridge_ctid
            AND operation = 'encode'
            AND state = 'pending'
        ORDER BY updated_at DESC
        LIMIT 1;

        IF dml_bridge_doc_key IS NULL THEN
            RAISE EXCEPTION
                'A210 DML update bridge did not record semantic encode debt';
        END IF;

        IF NOT EXISTS (
            SELECT 1
            FROM a150.semantic_debt
            WHERE index_oid = 'docs_a150_idx'::regclass
                AND doc_key = dml_bridge_doc_key
                AND input_text = 'automatic semantic dml bridge updated'
                AND metadata->>'recorded_by' = 'ii42_aminsert'
                AND metadata->>'recording_scope' = 'index_am_dml_encode'
        ) THEN
            RAISE EXCEPTION
                'A210 DML update bridge metadata mismatch: %',
                dml_bridge_doc_key;
        END IF;

        SELECT ii42_model_semantic_debt_resolve(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            dml_bridge_doc_key,
            'cleared',
            NULL,
            '{"worker": "a210-dml-update-bridge-cleanup"}'::jsonb
        )
        INTO resolve_status;

        IF (resolve_status->>'rows_affected')::int <> 1
            OR resolve_status->>'resolver' <> 'c_semantic_debt_resolve' THEN
            RAISE EXCEPTION
                'A210 DML update bridge cleanup mismatch: %',
                resolve_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0 THEN
            RAISE EXCEPTION
                'A210 DML update cleanup left pending debt: %',
                debt_status;
        END IF;

        SELECT ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'doc-new',
            'encode',
            NULL::tid,
            'new semantic document text',
            NULL,
            '{"source": "smoke"}'::jsonb
        )
        INTO record_status;

        IF record_status->>'operation' <> 'semantic_debt_record'
            OR record_status->>'state' <> 'pending'
            OR (record_status->>'input_bytes')::int <= 0
            OR (
                record_status
                #>>'{native_counter_sync,native_index_am_counters_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                record_status
                #>>'{native_counter_sync,native_semantic_debt_log_synced}'
            )::boolean IS DISTINCT FROM false
            OR (
                record_status
                #>>'{native_counter_sync,sync_deferred}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200c debt record mismatch: %',
                record_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'base_doc_ord:0',
            'replace',
            NULL::tid,
            'replacement semantic document text',
            0,
            '{"source": "smoke"}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 2
            OR (debt_status->>'pending_encode_tuples')::int <> 1
            OR (debt_status->>'pending_replace_tuples')::int <> 1
            OR (debt_status->>'semantic_stale')::boolean
                IS DISTINCT FROM true
            OR (
                debt_status->>'native_semantic_debt_counter_mirror_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status #>>'{native_counter_mirror,pending_total_tuples}'
            )::int <> 2 THEN
            RAISE EXCEPTION 'A200c pending debt status mismatch: %',
                debt_status;
        END IF;

        ALTER INDEX docs_a150_idx SET (consistency = 'realtime');
        SELECT ii42_model_mutable_realtime_readiness(
            'docs_a150_idx'::regclass
        )
        INTO realtime_readiness_status;
        IF (
            realtime_readiness_status
            ->>'realtime_semantic_query_ready'
        )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status
                ->>'realtime_pending_semantic_rows'
            )::int <> 2
            OR (
                realtime_readiness_status
                ->>'realtime_semantic_query_blocker'
            ) <> 'pending_semantic_debt_for_realtime'
            OR (
                realtime_readiness_status
                ->>'runtime_or_deployment_status_read'
            )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status->>'model_session_required'
            )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status
                ->>'semantic_delta_status_read'
            )::boolean IS DISTINCT FROM false
            OR (
                realtime_readiness_status
                ->>'semantic_delta_status_skipped_reason'
            ) <> 'pending_semantic_debt_for_realtime' THEN
            RAISE EXCEPTION
                'A210 narrow pending debt readiness mismatch: %',
                realtime_readiness_status;
        END IF;
        SELECT ii42_model_mutable_maintenance_status(
            'docs_a150_idx'::regclass
        )
        INTO maintenance_status;
        IF (
            maintenance_status
            #>>'{consistency,realtime_semantic_query_ready}'
        )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{consistency,realtime_pending_semantic_rows}'
            )::int <> 2
            OR (
                maintenance_status
                #>>'{consistency,realtime_semantic_query_blocker}'
            ) <> 'pending_semantic_debt_for_realtime' THEN
            RAISE EXCEPTION
                'A210 realtime pending debt readiness mismatch: %',
                maintenance_status;
        END IF;
        BEGIN
            PERFORM *
            FROM ii42_model_mutable_query_atoms(
                'docs_a150_idx'::regclass,
                'docs'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 1.0, 1.0]::real[],
                3
            );
            RAISE EXCEPTION
                'A210 realtime atom query unexpectedly read overlay before debt preflight';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE
                'ii42 realtime model query requires current semantic materialization%' THEN
                RAISE;
            END IF;
        END;
        ALTER INDEX docs_a150_idx SET (consistency = 'eventual');

        IF (
            debt_status->>'native_semantic_debt_log_present'
        )::boolean IS DISTINCT FROM true
            OR (
                debt_status->>'native_semantic_debt_log_valid'
            )::boolean IS DISTINCT FROM true
            OR (debt_status->>'native_semantic_debt_log_bytes')::int8 <= 0
            OR (
                debt_status #>>'{native_counter_mirror,log_present}'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status
                #>>'{native_semantic_debt_log_consistency,pending_total_tuples}'
            )::int <> 2 THEN
            RAISE EXCEPTION
                'A200c native debt log pending status mismatch: %',
                debt_status;
        END IF;

        SELECT convert_from(
            ii42_index_native_semantic_debt_log_load(
                'docs_a150_idx'::regclass
            ),
            'UTF8'
        )::jsonb
        INTO debt_log;

        IF debt_log->>'api_version' <> 'A210'
            OR debt_log->>'kind' <> 'semantic_debt_log_snapshot'
            OR (debt_log->>'pending_total_tuples')::int <> 2
            OR jsonb_array_length(debt_log->'rows') <> 2
            OR NOT EXISTS (
                SELECT 1
                FROM jsonb_array_elements(debt_log->'rows') AS row_info(value)
                WHERE row_info.value->>'doc_key' = 'doc-new'
                    AND row_info.value->>'operation' = 'encode'
            )
            OR NOT EXISTS (
                SELECT 1
                FROM jsonb_array_elements(debt_log->'rows') AS row_info(value)
                WHERE row_info.value->>'doc_key' = 'base_doc_ord:0'
                    AND row_info.value->>'operation' = 'replace'
                    AND (row_info.value->>'base_doc_ord')::int = 0
            ) THEN
            RAISE EXCEPTION 'A200c native debt log snapshot mismatch: %',
                debt_log;
        END IF;

        SELECT ii42_index_native_semantic_debt_log_payload_state(
            'docs_a150_idx'::regclass
        )
        INTO native_debt_log_payload_state;

        IF native_debt_log_payload_state->>'api_version' <> 'A210'
            OR native_debt_log_payload_state->>'operation'
                <> 'native_semantic_debt_log_payload_state'
            OR (
                native_debt_log_payload_state->>'present'
            )::boolean IS DISTINCT FROM true
            OR (
                native_debt_log_payload_state->>'valid'
            )::boolean IS DISTINCT FROM true
            OR (
                native_debt_log_payload_state->>'payload_loaded'
            )::boolean IS DISTINCT FROM true
            OR (
                native_debt_log_payload_state->>'record_count'
            )::int <> 2
            OR (
                native_debt_log_payload_state->>'bytes'
            )::int <= 0
            OR (
                native_debt_log_payload_state->>'payload_bytes'
            )::int <= 0
            OR NULLIF(
                native_debt_log_payload_state->>'payload_sha256',
                ''
            ) IS NULL
            OR (
                native_debt_log_payload_state
                #>>'{loaded_snapshot,pending_total_tuples}'
            )::int <> 2
            OR (
                native_debt_log_payload_state
                #>>'{loaded_snapshot,rows,0,doc_key}'
            ) <> 'base_doc_ord:0' THEN
            RAISE EXCEPTION
                'A210 native debt log payload state mismatch: %',
                native_debt_log_payload_state;
        END IF;

        SELECT ii42_index_native_semantic_debt_log_batch_state(
            'docs_a150_idx'::regclass,
            10
        )
        INTO native_debt_log_batch_state;

        IF native_debt_log_batch_state->>'api_version' <> 'A210'
            OR native_debt_log_batch_state->>'operation'
                <> 'native_semantic_debt_log_batch_state'
            OR (
                native_debt_log_batch_state
                ->>'native_record_stream_available'
            )::boolean IS DISTINCT FROM true
            OR (
                native_debt_log_batch_state
                ->>'native_record_stream_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                native_debt_log_batch_state
                ->>'record_stream_source'
            ) <> 'native_semantic_debt_log_batch_state'
            OR (
                native_debt_log_batch_state->>'native_log_record_count'
            )::int <> 2
            OR (
                native_debt_log_batch_state->>'batch_row_count'
            )::int <> 2
            OR (
                native_debt_log_batch_state->>'encode_rows'
            )::int <> 1
            OR (
                native_debt_log_batch_state->>'replace_rows'
            )::int <> 1
            OR (
                native_debt_log_batch_state->>'delete_rows'
            )::int <> 0
            OR (
                native_debt_log_batch_state
                ->>'all_encode_inputs_present'
            )::boolean IS DISTINCT FROM true
            OR (
                native_debt_log_batch_state->>'payload_sha256'
            ) IS DISTINCT FROM (
                native_debt_log_payload_state->>'payload_sha256'
            )
            OR (
                native_debt_log_batch_state
                #>>'{records,0,doc_key}'
            ) <> 'base_doc_ord:0'
            OR (
                native_debt_log_batch_state
                #>>'{manifest_records,1,operation}'
            ) <> 'encode' THEN
            RAISE EXCEPTION
                'A210 native debt log batch state mismatch: %',
                native_debt_log_batch_state;
        END IF;

        SELECT ii42_model_semantic_debt_native_log_consistency(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_log_consistency;

        IF (
            debt_log_consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean IS DISTINCT FROM true
            OR (debt_log_consistency->>'pending_total_tuples')::int <> 2
            OR (
                debt_log_consistency
                #>>'{expected_snapshot,pending_total_tuples}'
            )::int <> 2
            OR (
                debt_log_consistency
                #>>'{loaded_snapshot,pending_total_tuples}'
            )::int <> 2
            OR (
                debt_log_consistency
                #>>'{native_state,operation}'
            ) <> 'native_semantic_debt_log_payload_state'
            OR (
                debt_log_consistency
                #>>'{native_state,record_count}'
            )::int <> 2
            OR (
                debt_log_consistency
                #>>'{native_state,bytes}'
            )::int <= 0
            OR (
                debt_log_consistency
                ->>'native_semantic_debt_log_payload_loaded'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_log_consistency
                ->>'native_semantic_debt_log_payload_sha256'
            ) IS DISTINCT FROM (
                native_debt_log_payload_state->>'payload_sha256'
            ) THEN
            RAISE EXCEPTION
                'A200c native debt log consistency mismatch: %',
                debt_log_consistency;
        END IF;

        SELECT ii42_index_native_semantic_sidecar_state(
            'docs_a150_idx'::regclass
        )
        INTO native_sidecar_state;

        IF native_sidecar_state->>'api_version' <> 'A210'
            OR native_sidecar_state->>'operation'
                <> 'native_semantic_sidecar_state'
            OR (
                native_sidecar_state
                #>>'{semantic_debt_log,present}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_sidecar_state
                #>>'{semantic_debt_log,valid}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_sidecar_state
                #>>'{semantic_debt_log,record_count}'
            )::int <> 2
            OR (
                native_sidecar_state
                #>>'{aggregate,present}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_sidecar_state
                #>>'{aggregate,valid}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native semantic sidecar state mismatch: %',
                native_sidecar_state;
        END IF;

        IF (
            SELECT count(*)
            FROM ii42_model_semantic_debt_native_log_records(
                'a150.semantic_debt'::regclass,
                'docs_a150_idx'::regclass
            )
        ) <> 2
            OR COALESCE(
                (
                    SELECT array_agg(
                        row_info.doc_key || ':' || row_info.debt_operation
                        ORDER BY row_info.row_ordinal
                    )
                    FROM ii42_model_semantic_debt_native_log_records(
                        'a150.semantic_debt'::regclass,
                        'docs_a150_idx'::regclass
                    ) AS row_info
                ),
                ARRAY[]::text[]
            ) IS DISTINCT FROM ARRAY[
                'base_doc_ord:0:replace',
                'doc-new:encode'
            ]::text[]
            OR NOT EXISTS (
                SELECT 1
                FROM ii42_model_semantic_debt_native_log_records(
                    'a150.semantic_debt'::regclass,
                    'docs_a150_idx'::regclass
                ) AS row_info
                WHERE row_info.doc_key = 'doc-new'
                    AND row_info.debt_operation = 'encode'
                    AND row_info.input_text = 'new semantic document text'
            )
            OR NOT EXISTS (
                SELECT 1
                FROM ii42_model_semantic_debt_native_log_records(
                    'a150.semantic_debt'::regclass,
                    'docs_a150_idx'::regclass
                ) AS row_info
                WHERE row_info.doc_key = 'base_doc_ord:0'
                    AND row_info.debt_operation = 'replace'
                    AND row_info.base_doc_ord = 0
                    AND row_info.input_text = 'replacement semantic document text'
                    AND row_info.input_bytes > 0
        ) THEN
            RAISE EXCEPTION
                'A200c native debt log record stream mismatch';
        END IF;

        SELECT ii42_model_semantic_native_ingestion_plan(
            'docs_a150_idx'::regclass
        )
        INTO native_ingestion_plan;

        IF native_ingestion_plan->>'api_version' <> 'A210'
            OR native_ingestion_plan->>'operation'
                <> 'semantic_native_ingestion_plan'
            OR (
                native_ingestion_plan
                ->>'native_debt_log_record_stream_available'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'native_debt_log_record_stream_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'native_debt_log_record_stream_can_drive_worker'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_plan
                ->>'native_record_stream_is_authoritative'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_plan->>'sql_ledger_authoritative'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'direct_native_semantic_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_plan
                ->>'native_semantic_c_index_am_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_plan
                ->>'direct_native_semantic_empty_tail_apply_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'direct_native_semantic_append_merge_apply_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'direct_native_semantic_tail_fold_lifecycle_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'native_semantic_page_storage_lifecycle_complete'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'lightweight_multi_delta_fold_lifecycle_complete'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_plan->>'remaining_native_semantic_index_am_work'
                <> 'embedded index-AM semantic posting and encoder integration'
            OR (
                native_ingestion_plan
                ->>'native_semantic_encoded_worker_data_plane_attached'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_plan
                ->>'native_semantic_encoded_worker_data_plane_scope'
                <> 'encoded_empty_tail_and_append_merge_native_page_apply'
            OR (
                native_ingestion_plan
                ->>'maintenance_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'maintenance_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'c_spi_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_plan
                ->>'c_spi_query_time_encoder_invocation_scope'
                <> 'ii42_model_encode_text_c_over_sql_encode'
            OR (
                native_ingestion_plan
                ->>'c_spi_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'index_am_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_plan
                ->>'index_am_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM false
            OR jsonb_array_length(
                native_ingestion_plan
                ->'remaining_native_semantic_index_am_scope'
            ) <> 5
            OR NOT (
                (
                    native_ingestion_plan
                    ->'remaining_native_semantic_index_am_scope'
                ) ? 'final index-AM semantic debt ownership'
            )
            OR NOT (
                (
                    native_ingestion_plan
                    ->'remaining_native_semantic_index_am_scope'
                ) ? 'single-call C/index-AM base/native/tombstone fold merge'
            )
            OR (
                (
                    native_ingestion_plan
                    ->'remaining_native_semantic_index_am_scope'
                ) ? 'native debt lifecycle authority handoff'
            )
            OR (
                (
                    native_ingestion_plan
                    ->'remaining_native_semantic_index_am_scope'
                ) ? 'native record selection'
            )
            OR native_ingestion_plan->>'current_native_semantic_lifecycle_route'
                <> 'sql_debt_ledger_to_generation_table_bridge'
            OR native_ingestion_plan->>'current_worker_input_source'
                <> 'sql_debt_ledger'
            OR (
                native_ingestion_plan
                ->>'record_stream_pending_total_tuples'
            )::int <> 2
            OR native_ingestion_plan->>'next_storage_step'
                <> 'direct_native_semantic_posting_ingestion' THEN
            RAISE EXCEPTION
                'A210 native semantic ingestion plan mismatch: %',
                native_ingestion_plan;
        END IF;

        SELECT ii42_model_semantic_native_posting_writer_plan(
            'docs_a150_idx'::regclass,
            NULL
        )
        INTO native_posting_writer_plan;

        IF native_posting_writer_plan->>'api_version' <> 'A210'
            OR native_posting_writer_plan->>'operation'
                <> 'semantic_native_posting_writer_plan'
            OR native_posting_writer_plan->>'writer_contract_version'
                <> 'A210.native_posting_writer_plan.v1'
            OR (
                native_posting_writer_plan
                ->>'native_debt_log_selection_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan->>'sql_ledger_preflight_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'current_c_primitives_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'encoder_batch_contract_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'encoded_native_data_plane_apply_ready'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_plan
                ->>'encoded_native_data_plane_apply_blocker'
                <> 'none'
            OR (
                native_posting_writer_plan
                ->>'single_call_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_posting_writer_plan
                ->>'final_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR native_posting_writer_plan
                ->>'final_c_index_am_posting_writer_blocker'
                <> 'single_call_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_plan->>'writer_contract_gap'
                <> 'final_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_plan->>'final_writer_migration_target'
                <> 'single_c_index_am_posting_writer'
            OR (
                native_posting_writer_plan
                ->>'native_semantic_c_index_am_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_posting_writer_plan
                ->>'direct_native_semantic_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR (native_posting_writer_plan->>'writer_ready')::boolean
                IS DISTINCT FROM false
            OR native_posting_writer_plan->>'writer_blocker'
                <> 'single_call_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_plan->>'current_orchestration'
                <> 'c_spi_native_posting_writer_over_c_primitives'
            OR native_posting_writer_plan->>'target_orchestration'
                <> 'single_c_index_am_posting_writer'
            OR native_posting_writer_plan
                ->>'native_record_stream_authority_scope'
                <> 'none'
            OR native_posting_writer_plan
                ->>'native_record_selection_authority'
                <> 'sql_debt_ledger'
            OR native_posting_writer_plan
                ->>'current_native_semantic_lifecycle_route'
                <> 'sql_debt_ledger_to_generation_table_bridge'
            OR native_posting_writer_plan->>'current_worker_input_source'
                <> 'sql_debt_ledger'
            OR native_posting_writer_plan
                ->>'semantic_posting_materialization_target'
                <> 'generation_table_bridge_with_native_mirror'
            OR (
                native_posting_writer_plan
                ->>'single_call_c_spi_native_posting_writer_attached'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_plan
                ->>'single_call_c_spi_native_posting_writer_contract'
                <> 'A210.native_posting_writer_apply.v1'
            OR (
                native_posting_writer_plan
                ->>'lock_owned_worker_posting_writer_attached'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_plan
                ->>'lock_owned_worker_posting_writer_contract'
                <> 'A210.native_posting_writer_apply_locked.v1'
            OR (
                native_posting_writer_plan
                ->>'lock_owned_encoded_data_plane_first_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'lock_owned_encoded_posting_writer_attached'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_plan
                ->>'lock_owned_encoded_posting_writer_contract'
                <> 'A210.native_posting_writer_apply_from_encoded_locked.v1'
            OR native_posting_writer_plan
                ->>'lock_owned_encoded_data_plane_first_contract'
                <> 'A210.lock_owned_encoded_native_page_apply_first.v1'
            OR (
                native_posting_writer_plan
                ->>'fallback_to_semantic_debt_maintain_internal_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'sql_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'sql_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'c_spi_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_plan
                ->>'c_spi_query_time_encoder_invocation_scope'
                <> 'ii42_model_encode_text_c_over_sql_encode'
            OR (
                native_posting_writer_plan
                ->>'c_spi_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'index_am_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_posting_writer_plan
                ->>'index_am_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_posting_writer_plan#>>'{sql_ledger_preflight,resolver}'
            ) <> 'c_semantic_debt_resolve_preflight'
            OR (
                native_posting_writer_plan
                #>>'{writer_step_contract,current_page_store}'
            ) <> 'c_native_semantic_page_store'
            OR (
                native_posting_writer_plan
                #>>'{writer_step_contract,current_worker_lock_owned_entrypoint}'
            ) <> 'ii42_model_semantic_native_posting_writer_apply_locked'
            OR (
                native_posting_writer_plan
                #>>'{writer_step_contract,current_lock_owned_apply_preference}'
            ) <> 'encoded_native_page_apply_before_internal_maintain'
            OR jsonb_array_length(
                native_posting_writer_plan->'remaining_writer_scope'
            ) <> 4 THEN
            RAISE EXCEPTION
                'A210 native posting writer plan mismatch: %',
                native_posting_writer_plan;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_batch(
            'docs_a150_idx'::regclass,
            10
        )
        INTO native_ingestion_batch;

        IF native_ingestion_batch->>'api_version' <> 'A210'
            OR native_ingestion_batch->>'operation'
                <> 'semantic_native_ingestion_batch_plan'
            OR (
                native_ingestion_batch
                ->>'native_record_stream_available'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'record_stream_batch_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'direct_native_semantic_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_batch
                ->>'native_semantic_c_index_am_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_batch
                ->>'batch_can_feed_direct_ingestion'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_batch
                ->>'direct_native_semantic_append_merge_apply_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'native_semantic_encoded_worker_data_plane_attached'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_batch
                ->>'native_semantic_encoded_worker_data_plane_scope'
                <> 'encoded_empty_tail_and_append_merge_native_page_apply'
            OR (
                native_ingestion_batch
                ->>'maintenance_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'maintenance_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'c_spi_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_batch
                ->>'c_spi_query_time_encoder_invocation_scope'
                <> 'ii42_model_encode_text_c_over_sql_encode'
            OR (
                native_ingestion_batch
                ->>'c_spi_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_batch
                ->>'c_spi_query_time_encoder_failure_accounting_scope'
                <> 'ii42_model_try_encode_text_c_over_sql_try_encode'
            OR (
                native_ingestion_batch
                ->>'index_am_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_batch
                ->>'index_am_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_batch
                ->>'direct_native_semantic_tail_fold_lifecycle_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                #>>'{ingestion_plan,native_semantic_page_storage_lifecycle_complete}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                #>>'{ingestion_plan,lightweight_multi_delta_fold_lifecycle_complete}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'batch_can_feed_append_merge_apply_candidate'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'native_semantic_tail_present'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_batch->>'batch_blocker'
                <> 'direct_native_semantic_posting_ingestion_not_attached'
            OR native_ingestion_batch->>'batch_manifest_format'
                <> 'A210.native_ingestion_batch_manifest.v1'
            OR NULLIF(
                native_ingestion_batch->>'batch_manifest_sha256',
                ''
            ) IS NULL
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,format}'
            ) <> 'A210.native_ingestion_batch_manifest.v1'
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,ready}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,maintenance_encoder_failure_accounting_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,record_stream_source}'
            ) <> 'native_semantic_debt_log_batch_state'
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,native_log_record_count}'
            )::int <> 2
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,batch_row_count}'
            )::int <> 2
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,row_ordinal_min}'
            )::int <> 1
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,row_ordinal_max}'
            )::int <> 2
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,records,0,doc_key}'
            ) <> 'base_doc_ord:0'
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,records,1,operation}'
            ) <> 'encode'
            OR (
                native_ingestion_batch
                #>>'{native_debt_log_batch_state,operation}'
            ) <> 'native_semantic_debt_log_batch_state'
            OR (
                native_ingestion_batch
                #>>'{native_debt_log_batch_state,batch_row_count}'
            )::int <> 2
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,manifest_sha256}'
            ) <> native_ingestion_batch->>'batch_manifest_sha256'
            OR (native_ingestion_batch->>'batch_row_count')::int <> 2
            OR (native_ingestion_batch->>'encode_rows')::int <> 1
            OR (native_ingestion_batch->>'replace_rows')::int <> 1
            OR (native_ingestion_batch->>'delete_rows')::int <> 0
            OR (native_ingestion_batch->>'batch_input_bytes')::int <= 0
            OR (
                native_ingestion_batch->>'all_encode_inputs_present'
            )::boolean IS DISTINCT FROM true
            OR jsonb_array_length(native_ingestion_batch->'records') <> 2
            OR (
                native_ingestion_batch
                #>>'{records,0,doc_key}'
            ) <> 'base_doc_ord:0'
            OR (
                native_ingestion_batch
                #>>'{records,1,doc_key}'
            ) <> 'doc-new' THEN
            RAISE EXCEPTION
                'A210 native semantic ingestion batch mismatch: %',
                native_ingestion_batch;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_encode_batch(
            'docs_a150_idx'::regclass,
            native_ingestion_batch,
            true
        )
        INTO native_encoded_batch;

        IF native_encoded_batch->>'api_version' <> 'A210'
            OR native_encoded_batch->>'operation'
                <> 'semantic_native_ingestion_encode_batch'
            OR native_encoded_batch->>'encoder_batch_contract'
                <> 'A210.native_ingestion_encoder_batch.v1'
            OR native_encoded_batch->>'encoded_input_contract'
                <> 'A210.native_ingestion_encoded_records.v1'
            OR native_encoded_batch->>'batch_manifest_sha256'
                <> native_ingestion_batch->>'batch_manifest_sha256'
            OR (native_encoded_batch->>'batch_row_count')::int <> 2
            OR (native_encoded_batch->>'encoded_rows')::int <> 2
            OR (native_encoded_batch->>'encode_failed_rows')::int <> 0
            OR (native_encoded_batch->>'delete_rows')::int <> 0
            OR (native_encoded_batch->>'replace_rows')::int <> 1
            OR (
                native_encoded_batch->>'encoded_records_input_count'
            )::int <> 2
            OR jsonb_array_length(
                native_encoded_batch->'encoded_records'
            ) <> 2
            OR (
                native_encoded_batch
                #>>'{encoded_records,0,doc_key}'
            ) <> 'base_doc_ord:0'
            OR (
                native_encoded_batch
                #>>'{encoded_records,0,operation}'
            ) <> 'replace'
            OR (
                native_encoded_batch
                #>>'{encoded_records,0,batch_manifest_sha256}'
            ) <> native_ingestion_batch->>'batch_manifest_sha256'
            OR (
                native_encoded_batch
                #>>'{encoded_records,1,operation}'
            ) <> 'encode'
            OR (
                native_encoded_batch
                #>>'{encoded_records,1,batch_manifest_sha256}'
            ) <> native_ingestion_batch->>'batch_manifest_sha256'
            OR (
                native_encoded_batch
                #>>'{source_batch,encoder_batch_contract}'
            ) <> 'A210.native_ingestion_encoder_batch.v1' THEN
            RAISE EXCEPTION
                'A210 native semantic encoded batch mismatch: %',
                native_encoded_batch;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_authority_handoff_plan(
            'docs_a150_idx'::regclass,
            10
        )
        INTO native_authority_handoff_plan;

        IF native_authority_handoff_plan->>'api_version' <> 'A210'
            OR native_authority_handoff_plan->>'operation'
                <> 'semantic_native_authority_handoff_plan'
            OR (
                native_authority_handoff_plan
                ->>'native_debt_log_selection_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'sql_ledger_preflight_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'native_lifecycle_preconditions_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'native_debt_lifecycle_authority_handoff_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                ->>'native_debt_lifecycle_authority_handoff_ready'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                ->>'query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'maintenance_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'maintenance_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'c_spi_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR native_authority_handoff_plan
                ->>'c_spi_query_time_encoder_invocation_scope'
                <> 'ii42_model_encode_text_c_over_sql_encode'
            OR (
                native_authority_handoff_plan
                ->>'c_spi_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR native_authority_handoff_plan
                ->>'c_spi_query_time_encoder_failure_accounting_scope'
                <> 'ii42_model_try_encode_text_c_over_sql_try_encode'
            OR (
                native_authority_handoff_plan
                ->>'index_am_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                ->>'index_am_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                ->>'encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'final_c_index_am_posting_storage_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                ->>'sql_ledger_authoritative'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'native_record_stream_is_authoritative'
            )::boolean IS DISTINCT FROM false
            OR native_authority_handoff_plan->>'handoff_blocker'
                <> 'native_debt_lifecycle_authority_handoff_not_attached'
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,batch_not_ready}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,sql_ledger_preflight_not_ready}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,maintenance_encoder_failure_accounting_not_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,encoder_failure_accounting_not_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,query_time_encoder_invocation_not_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,query_time_encoder_failure_accounting_not_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,c_spi_query_time_encoder_invocation_not_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,c_spi_query_time_encoder_failure_accounting_not_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,index_am_query_time_encoder_invocation_not_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,index_am_query_time_encoder_failure_accounting_not_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,final_c_index_am_posting_storage_not_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                #>>'{sql_ledger_preflight,resolver}'
            ) <> 'c_semantic_debt_resolve_preflight'
            OR (
                native_authority_handoff_plan
                #>>'{sql_ledger_preflight,ready}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                #>>'{sql_ledger_preflight,locks_requested}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{sql_ledger_preflight,matched_rows}'
            )::int <> 2
            OR (
                native_authority_handoff_plan
                #>>'{sql_ledger_preflight,missing_rows}'
            )::int <> 0
            OR (
                native_authority_handoff_plan
                #>>'{batch_plan,native_ingestion_batch_manifest,manifest_sha256}'
            ) <> native_authority_handoff_plan->>'batch_manifest_sha256'
            THEN
            RAISE EXCEPTION
                'A210 native semantic authority handoff mismatch: %',
                native_authority_handoff_plan;
        END IF;

        SELECT jsonb_agg(
            record.value || jsonb_build_object(
                'batch_manifest_sha256',
                    native_ingestion_batch->>'batch_manifest_sha256',
                'atoms',
                    CASE
                        WHEN record.value->>'operation' = 'replace'
                        THEN '[501, 502]'::jsonb
                        ELSE '[601, 602]'::jsonb
                    END,
                'weights',
                    CASE
                        WHEN record.value->>'operation' = 'replace'
                        THEN '[1.0, 0.5]'::jsonb
                        ELSE '[0.75, 0.25]'::jsonb
                    END
            )
            ORDER BY (record.value->>'row_ordinal')::int4
        )
        INTO encoded_batch_records
        FROM jsonb_array_elements(native_ingestion_batch->'records')
            AS record(value)
        WHERE record.value->>'operation' <> 'delete';

        SELECT ii42_model_semantic_native_ingestion_encoded_handoff_profile(
            native_ingestion_batch,
            encoded_batch_records,
            false
        )
        INTO encoded_handoff_profile;

        IF encoded_handoff_profile->>'api_version' <> 'A210'
            OR encoded_handoff_profile->>'operation'
                <> 'encoded_native_ingestion_handoff_profile'
            OR encoded_handoff_profile->>'contract'
                <> 'A210.native_ingestion_encoded_records.v1'
            OR encoded_handoff_profile->>'validator'
                <> 'c_encoded_native_handoff_profile'
            OR (
                encoded_handoff_profile->>'ready'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_handoff_profile->>'expected_rows'
            )::int <> 2
            OR (
                encoded_handoff_profile->>'encoded_rows'
            )::int <> 2
            OR (
                encoded_handoff_profile->>'invalid_rows'
            )::int <> 0
            OR (
                encoded_handoff_profile->>'unmatched_rows'
            )::int <> 0
            OR (
                encoded_handoff_profile->>'duplicate_rows'
            )::int <> 0
            OR (
                encoded_handoff_profile->>'missing_rows'
            )::int <> 0
            OR (
                encoded_handoff_profile->>'manifest_bound_rows'
            )::int <> 2
            OR (
                encoded_handoff_profile->>'manifest_missing_rows'
            )::int <> 0
            OR (
                encoded_handoff_profile->>'manifest_mismatch_rows'
            )::int <> 0
            OR (
                encoded_handoff_profile->>'delete_rows'
            )::int <> 0
            OR (
                encoded_handoff_profile->>'replace_rows'
            )::int <> 1 THEN
            RAISE EXCEPTION
                'A210 encoded native handoff profile mismatch: %',
                encoded_handoff_profile;
        END IF;

        SELECT jsonb_agg(
            record.value || jsonb_build_object(
                'batch_manifest_sha256', 'stale-batch-manifest',
                'atoms',
                    CASE
                        WHEN record.value->>'operation' = 'replace'
                        THEN '[501, 502]'::jsonb
                        ELSE '[601, 602]'::jsonb
                    END,
                'weights',
                    CASE
                        WHEN record.value->>'operation' = 'replace'
                        THEN '[1.0, 0.5]'::jsonb
                        ELSE '[0.75, 0.25]'::jsonb
                    END
            )
            ORDER BY (record.value->>'row_ordinal')::int4
        )
        INTO encoded_batch_records
        FROM jsonb_array_elements(native_ingestion_batch->'records')
            AS record(value)
        WHERE record.value->>'operation' <> 'delete';

        SELECT ii42_model_semantic_native_ingestion_encoded_handoff_profile(
            native_ingestion_batch,
            encoded_batch_records,
            false
        )
        INTO encoded_handoff_stale_profile;

        IF (
                encoded_handoff_stale_profile->>'ready'
            )::boolean IS DISTINCT FROM false
            OR (
                encoded_handoff_stale_profile->>'manifest_mismatch_rows'
            )::int <> 2
            OR (
                encoded_handoff_stale_profile->>'manifest_bound_rows'
            )::int <> 0 THEN
            RAISE EXCEPTION
                'A210 encoded stale manifest handoff mismatch: %',
                encoded_handoff_stale_profile;
        END IF;

        SELECT jsonb_agg(
            record.value || jsonb_build_object(
                'batch_manifest_sha256',
                    native_ingestion_batch->>'batch_manifest_sha256',
                'atoms',
                    CASE
                        WHEN record.value->>'operation' = 'replace'
                        THEN '[501, 502]'::jsonb
                        ELSE '[601, 602]'::jsonb
                    END,
                'weights',
                    CASE
                        WHEN record.value->>'operation' = 'replace'
                        THEN '[1.0, 0.5]'::jsonb
                        ELSE '[0.75, 0.25]'::jsonb
                    END
            )
            ORDER BY (record.value->>'row_ordinal')::int4
        )
        INTO encoded_batch_records
        FROM jsonb_array_elements(native_ingestion_batch->'records')
            AS record(value)
        WHERE record.value->>'operation' <> 'delete';

        SELECT to_jsonb(payload)
        INTO encoded_payload
        FROM ii42_model_semantic_native_ingestion_build_payload_from_encoded(
            'docs_a150_idx'::regclass,
            native_ingestion_batch,
            encoded_batch_records,
            16,
            false
        ) AS payload;

        IF encoded_payload->>'generation_validation' NOT LIKE '%valid=true%'
            OR (encoded_payload->>'encoded_rows')::int <> 2
            OR (encoded_payload->>'delete_rows')::int <> 0
            OR (encoded_payload->>'replace_rows')::int <> 1
            OR (encoded_payload->>'payload_rows')::int <> 2
            OR (encoded_payload->>'native_doc_map_records')::int <> 2
            OR (
                encoded_payload#>>'{native_doc_map,0,doc_key}'
            ) <> 'base_doc_ord:0'
            OR (
                encoded_payload#>>'{native_doc_map,1,doc_key}'
            ) <> 'doc-new' THEN
            RAISE EXCEPTION
                'A210 encoded native ingestion payload mismatch: %',
                encoded_payload;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_batch(
            'docs_a150_idx'::regclass,
            1
        )
        INTO native_ingestion_batch;

        IF (native_ingestion_batch->>'effective_max_rows')::int <> 1
            OR (native_ingestion_batch->>'batch_row_count')::int <> 1
            OR jsonb_array_length(native_ingestion_batch->'records') <> 1
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,batch_row_count}'
            )::int <> 1
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,records,0,operation}'
            ) <> 'replace'
            OR (
                native_ingestion_batch
                #>>'{records,0,operation}'
            ) <> 'replace' THEN
            RAISE EXCEPTION
                'A210 limited native ingestion batch mismatch: %',
                native_ingestion_batch;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_payload_plan(
            'docs_a150_idx'::regclass,
            10,
            16
        )
        INTO native_payload_plan;

        IF native_payload_plan->>'api_version' <> 'A210'
            OR native_payload_plan->>'operation'
                <> 'semantic_native_ingestion_payload_plan'
            OR (
                native_payload_plan->>'payload_built'
            )::boolean IS DISTINCT FROM true
            OR (
                native_payload_plan->>'payload_covers_batch'
            )::boolean IS DISTINCT FROM true
            OR native_payload_plan->>'payload_build_blocker' <> 'none'
            OR (
                native_payload_plan->>'direct_store_ready'
            )::boolean IS DISTINCT FROM false
            OR native_payload_plan->>'direct_store_blocker'
                <> 'sql_overlay_not_empty'
            OR (
                native_payload_plan->>'direct_append_merge_apply_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_payload_plan->>'direct_append_merge_apply_candidate'
            )::boolean IS DISTINCT FROM true
            OR (
                native_payload_plan->>'direct_tail_fold_lifecycle_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_payload_plan
                ->>'native_semantic_c_index_am_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR native_payload_plan->>'payload_format' <> 'EATMH002'
            OR (native_payload_plan->>'payload_bytes')::int <= 0
            OR NULLIF(native_payload_plan->>'payload_sha256', '') IS NULL
            OR native_payload_plan->>'payload_validation'
                NOT LIKE '%valid=true%'
            OR (
                native_payload_plan->>'native_doc_map_ready'
            )::boolean IS DISTINCT FROM true
            OR (native_payload_plan->>'native_doc_map_records')::int <> 2
            OR (
                native_payload_plan#>>'{native_doc_map,0,doc_ord}'
            )::int <> 0
            OR (
                native_payload_plan#>>'{native_doc_map,0,doc_key}'
            ) <> 'base_doc_ord:0'
            OR (
                native_payload_plan#>>'{native_doc_map,1,doc_ord}'
            )::int <> 1
            OR (
                native_payload_plan#>>'{native_doc_map,1,doc_key}'
            ) <> 'doc-new'
            OR (native_payload_plan->>'encoded_rows')::int <> 2
            OR (native_payload_plan->>'delete_rows')::int <> 0
            OR (native_payload_plan->>'encode_failed_rows')::int <> 0
            OR (
                native_payload_plan->>'native_tombstone_layout_required'
            )::boolean IS DISTINCT FROM false
            OR (
                native_payload_plan
                #>>'{batch_plan,batch_row_count}'
            )::int <> 2
            OR (
                native_payload_plan
                #>>'{native_execution_profile,uses_sql_temp_tables}'
            )::boolean IS DISTINCT FROM false
            OR native_payload_plan
                #>>'{native_execution_profile,empty_tail_payload_builder}'
                <> 'c_native_ingestion_compact_generation_builder' THEN
            RAISE EXCEPTION
                'A210 native ingestion payload plan mismatch: %',
                native_payload_plan;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_a150_idx'::regclass
        )
        INTO maintenance_status;

        IF maintenance_status->>'api_version' <> 'A200f'
            OR (
                maintenance_status#>>'{semantic_debt,pending_total_tuples}'
            )::int <> 2
            OR (
                maintenance_status#>>'{semantic_debt,api_version}'
            ) <> 'A200c'
            OR (
                maintenance_status#>>'{semantic_debt,debt_ledger_attached}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200c maintenance debt mismatch: %',
                maintenance_status;
        END IF;

        IF (
            maintenance_status
            #>>'{semantic_debt,native_semantic_debt_ingestion_attached}'
        )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_debt_ingestion_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{semantic_debt,native_index_am_counters_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{semantic_debt,native_semantic_debt_counter_mirror_consistent}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_page_storage_available}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{native_semantic_posting_writer_plan,final_c_index_am_posting_writer_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{native_semantic_posting_writer_plan,final_c_index_am_posting_writer_blocker}'
            ) <> 'single_call_c_index_am_posting_writer_not_attached'
            OR (
                maintenance_status
                #>>'{native_semantic_posting_writer_plan,writer_contract_gap}'
            ) <> 'final_c_index_am_posting_writer_not_attached'
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_final_c_index_am_posting_writer_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_final_c_index_am_posting_writer_blocker}'
            ) <> 'single_call_c_index_am_posting_writer_not_attached'
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_writer_contract_gap}'
            ) <> 'final_c_index_am_posting_writer_not_attached'
            OR (
                maintenance_status
                #>>'{semantic_debt,native_semantic_debt_log_snapshot_consistent}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_debt_log_repair_due}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A200c aggregate semantic ingestion boundary mismatch: %',
                maintenance_status;
        END IF;

        IF (
            maintenance_status
            #>>'{native_semantic_ingestion_plan,native_debt_log_record_stream_available}'
        )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{native_semantic_ingestion_plan,current_worker_input_source}'
            ) <> 'sql_debt_ledger'
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_ingestion_plan,direct_native_semantic_posting_ingestion_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_ingestion_plan,native_semantic_page_storage_lifecycle_complete}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_ingestion_plan,lightweight_multi_delta_fold_lifecycle_complete}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_ingestion_plan,sql_ledger_authoritative}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 aggregate native ingestion plan mismatch: %',
                maintenance_status;
        END IF;

        IF (
            maintenance_status
            #>>'{native_semantic_posting_writer_plan,encoded_native_data_plane_apply_ready}'
        )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_c_spi_query_time_encoder_invocation_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_c_spi_query_time_encoder_invocation_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_c_spi_query_time_encoder_failure_accounting_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_c_spi_query_time_encoder_failure_accounting_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_c_spi_posting_writer_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_c_spi_posting_writer_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_lock_owned_worker_posting_writer_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_lock_owned_encoded_posting_writer_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_lock_owned_worker_posting_writer_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_lock_owned_encoded_posting_writer_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{native_semantic_posting_writer_plan,encoded_native_data_plane_apply_blocker}'
            ) <> 'none'
            OR (
                maintenance_status
                #>>'{native_semantic_posting_writer_plan,lock_owned_encoded_data_plane_first_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{native_semantic_posting_writer_plan,fallback_to_semantic_debt_maintain_internal_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_encoded_data_plane_apply_ready}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_encoded_data_plane_apply_blocker}'
            ) <> 'none'
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_semantic_lock_owned_encoded_data_plane_first_attached}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_encoded_data_plane_apply_ready}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_encoded_data_plane_apply_blocker}'
            ) <> 'none'
            OR (
                maintenance_status
                #>>'{maintenance,native_semantic_lock_owned_encoded_data_plane_first_attached}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 aggregate encoded writer data-plane mismatch: %',
                maintenance_status;
        END IF;

        IF (
            maintenance_status
            #>>'{native_semantic_authority_handoff_plan,native_debt_log_selection_ready}'
        )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{native_semantic_authority_handoff_plan,sql_ledger_preflight_ready}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{native_semantic_authority_handoff_plan,native_lifecycle_preconditions_ready}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_status
                #>>'{native_semantic_authority_handoff_plan,native_debt_lifecycle_authority_handoff_ready}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{native_semantic_authority_handoff_plan,handoff_blocker}'
            ) <> 'native_debt_lifecycle_authority_handoff_not_attached'
            OR (
                maintenance_status
                #>>'{native_semantic_authority_handoff_plan,sql_ledger_preflight,resolver}'
            ) <> 'c_semantic_debt_resolve_preflight'
            OR (
                maintenance_status
                #>>'{native_semantic_authority_handoff_plan,sql_ledger_preflight,matched_rows}'
            )::int <> 2
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_debt_lifecycle_authority_handoff_ready}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{segments,delta_segment,native_debt_lifecycle_authority_handoff_blocker}'
            ) <> 'native_debt_lifecycle_authority_handoff_not_attached'
            OR (
                maintenance_status
                #>>'{maintenance,native_debt_lifecycle_authority_handoff_ready}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_status
                #>>'{maintenance,native_debt_lifecycle_authority_handoff_blocker}'
            ) <> 'native_debt_lifecycle_authority_handoff_not_attached'
            THEN
            RAISE EXCEPTION
                'A210 aggregate authority handoff mismatch: %',
                maintenance_status;
        END IF;

        SELECT ii42_model_semantic_debt_resolve(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'doc-new',
            'encoded',
            NULL,
            '{"worker": "smoke", "expected_operation": "replace"}'::jsonb
        )
        INTO resolve_status;

        SELECT state
        INTO pending_state
        FROM a150.semantic_debt
        WHERE index_oid = 'docs_a150_idx'::regclass
            AND doc_key = 'doc-new';

        IF (resolve_status->>'rows_affected')::int <> 0
            OR resolve_status->>'resolver' <> 'c_semantic_debt_resolve'
            OR resolve_status->>'expected_operation' <> 'replace'
            OR pending_state <> 'pending' THEN
            RAISE EXCEPTION 'A200c guarded resolve mismatch: %, state=%',
                resolve_status,
                pending_state;
        END IF;

        SELECT ii42_model_semantic_debt_resolve(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'doc-new',
            'encoded',
            NULL,
            '{"worker": "smoke", "expected_operation": "encode"}'::jsonb
        )
        INTO resolve_status;

        IF (resolve_status->>'rows_affected')::int <> 1
            OR resolve_status->>'resolver' <> 'c_semantic_debt_resolve' THEN
            RAISE EXCEPTION 'A200c encoded resolve mismatch: %',
                resolve_status;
        END IF;

        SELECT ii42_model_semantic_debt_resolve(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'base_doc_ord:0',
            'failed',
            'encoder failed',
            '{"worker": "smoke"}'::jsonb
        )
        INTO resolve_status;

        IF (resolve_status->>'rows_affected')::int <> 1
            OR resolve_status->>'resolver' <> 'c_semantic_debt_resolve' THEN
            RAISE EXCEPTION 'A200c failed resolve mismatch: %',
                resolve_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int <> 1
            OR (debt_status->>'failed_tuples')::int <> 1
            OR debt_status->>'last_semantic_encode_error' <> 'encoder failed'
            OR (debt_status->>'semantic_stale')::boolean
                IS DISTINCT FROM true
            OR (
                debt_status->>'native_semantic_debt_counter_mirror_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status #>>'{native_counter_mirror,pending_total_tuples}'
            )::int <> 0
            OR (
                debt_status #>>'{native_counter_mirror,failed_tuples}'
            )::int <> 1
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (debt_status->>'native_semantic_debt_log_bytes')::int8 <> 0
            OR (
                debt_status #>>'{native_counter_mirror,log_present}'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status
                #>>'{native_semantic_debt_log_consistency,pending_total_tuples}'
            )::int <> 0 THEN
            RAISE EXCEPTION 'A200c resolved debt status mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_semantic_debt_native_log_consistency(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_log_consistency;

        IF (
            debt_log_consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean IS DISTINCT FROM true
            OR (debt_log_consistency->>'pending_total_tuples')::int <> 0
            OR (
                debt_log_consistency->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A200c resolved native debt log consistency mismatch: %',
                debt_log_consistency;
        END IF;

        IF EXISTS (
            SELECT 1
            FROM ii42_model_semantic_debt_native_log_records(
                'a150.semantic_debt'::regclass,
                'docs_a150_idx'::regclass
            )
        ) THEN
            RAISE EXCEPTION 'A200c resolved native debt log records remained';
        END IF;
    END;
    $$;
    '''


def a210_dml_delete_vacuum_setup_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE TABLE docs_dml_delete (
        id serial PRIMARY KEY,
        body text,
        note text
    );
    INSERT INTO docs_dml_delete (body)
    VALUES ('dml delete seed row');

    CREATE INDEX docs_dml_delete_a150_idx
    ON docs_dml_delete
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'dml_delete_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 4,
        auto_rebuild_threshold = 1,
        consistency = 'eventual'
    );

    CREATE TABLE a150.dml_delete_probe (
        doc_key text PRIMARY KEY,
        heap_tid tid NOT NULL
    );

    DO $$
    DECLARE
        due_index regclass;
        due_result text;
        maintain_attempt int;
        overlay_status jsonb;
        probe_index int;
        query_hit_count int;
        probe_ctid tid;
        probe_doc_key text;
        resolve_status jsonb;
        debt_status jsonb;
        target_maintained boolean := false;
    BEGIN
        INSERT INTO docs_dml_delete (body)
        VALUES ('automatic semantic dml encode maintain due')
        RETURNING ctid INTO probe_ctid;

        SELECT doc_key
        INTO probe_doc_key
        FROM a150.semantic_debt
        WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
            AND heap_tid = probe_ctid
            AND operation = 'encode'
            AND state = 'pending'
        ORDER BY updated_at DESC
        LIMIT 1;

        IF probe_doc_key IS NULL THEN
            RAISE EXCEPTION
                'A210 DML encode setup did not record semantic debt';
        END IF;

        SELECT count(*)
        INTO query_hit_count
        FROM ii42_query(
            'docs_dml_delete_a150_idx'::regclass,
            'maintain',
            10
        ) AS h
        JOIN docs_dml_delete d ON d.ctid = h.ctid
        WHERE d.ctid = probe_ctid
            AND d.body = 'automatic semantic dml encode maintain due';

        IF query_hit_count <> 1 THEN
            RAISE EXCEPTION
                'A210 DML insert was not queryable before semantic convergence';
        END IF;

        FOR maintain_attempt IN 1..8 LOOP
            due_index := NULL;
            due_result := NULL;

            SELECT index_oid, result
            INTO due_index, due_result
            FROM ii42_index_maintain_due(10)
            WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
            LIMIT 1;

            IF due_index = 'docs_dml_delete_a150_idx'::regclass THEN
                target_maintained := true;
            END IF;

            SELECT ii42_model_semantic_debt_status(
                'a150.semantic_debt'::regclass,
                'docs_dml_delete_a150_idx'::regclass
            )
            INTO debt_status;

            EXIT WHEN (debt_status->>'pending_total_tuples')::int = 0;
        END LOOP;

        IF target_maintained IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 DML encode debt was not picked by maintain_due: %',
                debt_status;
        END IF;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 DML encode maintain_due convergence mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_dml_delete_a150_idx'::regclass
        )
        INTO overlay_status;

        IF (overlay_status->>'delta_rows')::int < 1
            OR NOT EXISTS (
                SELECT 1
                FROM a150.mutable_overlay
                WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
                    AND doc_key = probe_doc_key
                    AND heap_tid = probe_ctid
                    AND operation = 'delta'
            ) THEN
            RAISE EXCEPTION
                'A210 DML encode maintain_due delta mismatch: %',
                overlay_status;
        END IF;

        UPDATE docs_dml_delete
        SET note = 'automatic semantic dml unchanged update ignored'
        WHERE id = 1
        RETURNING ctid INTO probe_ctid;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_dml_delete_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 DML non-indexed update recorded semantic debt: %',
                debt_status;
        END IF;

        SELECT count(*)
        INTO query_hit_count
        FROM ii42_query(
            'docs_dml_delete_a150_idx'::regclass,
            'seed',
            10
        ) AS h
        JOIN docs_dml_delete d ON d.ctid = h.ctid
        WHERE d.ctid = probe_ctid
            AND d.body = 'dml delete seed row'
            AND d.note = 'automatic semantic dml unchanged update ignored';

        IF query_hit_count <> 1 THEN
            RAISE EXCEPTION
                'A210 DML non-indexed update lost visible lexical hit';
        END IF;

        UPDATE docs_dml_delete
        SET body = 'automatic semantic dml changed update maintain due'
        WHERE id = 1
        RETURNING ctid INTO probe_ctid;

        SELECT doc_key
        INTO probe_doc_key
        FROM a150.semantic_debt
        WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
            AND heap_tid = probe_ctid
            AND operation = 'encode'
            AND state = 'pending'
        ORDER BY updated_at DESC
        LIMIT 1;

        IF probe_doc_key IS NULL THEN
            RAISE EXCEPTION
                'A210 DML changed update did not record semantic debt';
        END IF;

        SELECT count(*)
        INTO query_hit_count
        FROM ii42_query(
            'docs_dml_delete_a150_idx'::regclass,
            'changed',
            10
        ) AS h
        JOIN docs_dml_delete d ON d.ctid = h.ctid
        WHERE d.ctid = probe_ctid
            AND d.body =
                'automatic semantic dml changed update maintain due';

        IF query_hit_count <> 1 THEN
            RAISE EXCEPTION
                'A210 DML changed update was not queryable before semantic convergence';
        END IF;

        target_maintained := false;

        FOR maintain_attempt IN 1..8 LOOP
            due_index := NULL;
            due_result := NULL;

            SELECT index_oid, result
            INTO due_index, due_result
            FROM ii42_index_maintain_due(10)
            WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
            LIMIT 1;

            IF due_index = 'docs_dml_delete_a150_idx'::regclass THEN
                target_maintained := true;
            END IF;

            SELECT ii42_model_semantic_debt_status(
                'a150.semantic_debt'::regclass,
                'docs_dml_delete_a150_idx'::regclass
            )
            INTO debt_status;

            EXIT WHEN (debt_status->>'pending_total_tuples')::int = 0;
        END LOOP;

        IF target_maintained IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 DML changed update debt was not picked by maintain_due: %',
                debt_status;
        END IF;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 DML changed update convergence mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_dml_delete_a150_idx'::regclass
        )
        INTO overlay_status;

        IF (overlay_status->>'delta_rows')::int < 2
            OR NOT EXISTS (
                SELECT 1
                FROM a150.mutable_overlay
                WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
                    AND doc_key = probe_doc_key
                    AND heap_tid = probe_ctid
                    AND operation = 'delta'
            ) THEN
            RAISE EXCEPTION
                'A210 DML changed update delta mismatch: %',
                overlay_status;
        END IF;

        FOR probe_index IN 1..3 LOOP
            INSERT INTO docs_dml_delete (body)
            VALUES (
                'automatic semantic dml delete bridge '
                || probe_index::text
            )
            RETURNING ctid INTO probe_ctid;

            SELECT doc_key
            INTO probe_doc_key
            FROM a150.semantic_debt
            WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
                AND heap_tid = probe_ctid
                AND operation = 'encode'
                AND state = 'pending'
            ORDER BY updated_at DESC
            LIMIT 1;

            IF probe_doc_key IS NULL THEN
                RAISE EXCEPTION
                    'A210 DML delete setup did not record encode debt';
            END IF;

            SELECT ii42_model_semantic_debt_resolve(
                'a150.semantic_debt'::regclass,
                'docs_dml_delete_a150_idx'::regclass,
                probe_doc_key,
                'cleared',
                NULL,
                '{{"worker": "a210-dml-delete-setup-cleanup"}}'::jsonb
            )
            INTO resolve_status;

            IF (resolve_status->>'rows_affected')::int <> 1 THEN
                RAISE EXCEPTION
                    'A210 DML delete setup cleanup mismatch: %',
                    resolve_status;
            END IF;

            INSERT INTO a150.dml_delete_probe (doc_key, heap_tid)
            VALUES (probe_doc_key, probe_ctid);

            DELETE FROM docs_dml_delete WHERE ctid = probe_ctid;

            SELECT count(*)
            INTO query_hit_count
            FROM ii42_query(
                'docs_dml_delete_a150_idx'::regclass,
                'bridge',
                10
            ) AS h
            WHERE h.ctid = probe_ctid;

            IF query_hit_count <> 0 THEN
                RAISE EXCEPTION
                    'A210 DML delete remained query-visible before VACUUM';
            END IF;
        END LOOP;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_dml_delete_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0 THEN
            RAISE EXCEPTION
                'A210 DML delete setup left pending debt: %',
                debt_status;
        END IF;
    END;
    $$;
    '''


def a210_manual_delete_vacuum_setup_sql() -> str:
    return '''
    DO $$
    DECLARE
        deleted_count int;
    BEGIN
        DELETE FROM docs_manual_model
        WHERE body = 'manual semantic change updated';

        GET DIAGNOSTICS deleted_count = ROW_COUNT;
        IF deleted_count <> 1 THEN
            RAISE EXCEPTION
                'A210 manual DELETE expected 1 row, got %',
                deleted_count;
        END IF;
    END;
    $$;
    '''


def a210_manual_delete_vacuum_verify_sql() -> str:
    return '''
    DO $$
    DECLARE
        debt_status jsonb;
        manual_details record;
        manual_maintain_result text;
    BEGIN
        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_manual_model_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR EXISTS (
                SELECT 1
                FROM a150.semantic_debt
                WHERE index_oid = 'docs_manual_model_idx'::regclass
            ) THEN
            RAISE EXCEPTION
                'A210 manual DELETE/VACUUM should not queue semantic debt: %',
                debt_status;
        END IF;

        SELECT *
        INTO manual_details
        FROM ii42_index_details('docs_manual_model_idx'::regclass);

        IF manual_details.consistency <> 'manual'
            OR manual_details.stale IS DISTINCT FROM true
            OR manual_details.pending_deletes < 1 THEN
            RAISE EXCEPTION
                'A210 manual DELETE/VACUUM stale state mismatch: %',
                row_to_json(manual_details);
        END IF;

        SELECT ii42_index_maintain('docs_manual_model_idx'::regclass)
        INTO manual_maintain_result;

        SELECT *
        INTO manual_details
        FROM ii42_index_details('docs_manual_model_idx'::regclass);

        IF manual_maintain_result NOT LIKE '%stale=false%'
            OR manual_details.stale IS DISTINCT FROM false
            OR manual_details.pending_writes <> 0
            OR manual_details.pending_deletes <> 0 THEN
            RAISE EXCEPTION
                'A210 manual DELETE/VACUUM explicit maintenance mismatch: '
                'result=%, details=%',
                manual_maintain_result,
                row_to_json(manual_details);
        END IF;
    END;
    $$;
    '''


def a210_dml_delete_vacuum_verify_sql() -> str:
    return '''
    DO $$
    DECLARE
        probe_doc_key text;
        probe_ctid tid;
        probe_count int;
        delete_count int;
        debt_status jsonb;
        overlay_status jsonb;
        due_index regclass;
        due_result text;
        maintain_attempt int;
        query_hit_count int;
        target_maintained boolean := false;
    BEGIN
        SELECT count(*)
        INTO probe_count
        FROM a150.dml_delete_probe;

        IF probe_count <> 3 THEN
            RAISE EXCEPTION 'A210 DML delete probe row is missing';
        END IF;

        SELECT count(*)
        INTO delete_count
        FROM a150.semantic_debt debt
        JOIN a150.dml_delete_probe probe
            ON probe.doc_key = debt.doc_key
            AND probe.heap_tid = debt.heap_tid
        WHERE debt.index_oid = 'docs_dml_delete_a150_idx'::regclass
            AND debt.operation = 'delete'
            AND debt.state = 'pending'
            AND debt.input_text IS NULL
            AND debt.metadata->>'recorded_by' = 'ii42_ambulkdelete'
            AND debt.metadata->>'recording_scope' = 'index_am_vacuum_delete'
            AND (debt.metadata->>'batch_size')::int >= probe_count;

        IF delete_count <> probe_count THEN
            RAISE EXCEPTION
                'A210 VACUUM delete bridge recorded % semantic delete debts, expected %',
                delete_count,
                probe_count;
        END IF;

        IF EXISTS (
            SELECT 1
            FROM a150.dml_delete_probe probe
            WHERE NOT EXISTS (
                SELECT 1
                FROM a150.semantic_debt debt
                WHERE debt.index_oid = 'docs_dml_delete_a150_idx'::regclass
                    AND debt.doc_key = probe.doc_key
                    AND debt.heap_tid = probe.heap_tid
                    AND debt.operation = 'delete'
                    AND debt.state = 'pending'
            )
        ) THEN
            RAISE EXCEPTION
                'A210 VACUUM delete bridge missed at least one semantic debt';
        END IF;

        IF EXISTS (
            SELECT 1
            FROM a150.semantic_debt
            WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
                AND operation = 'delete'
                AND state = 'pending'
                AND metadata->>'recording_scope' <> 'index_am_vacuum_delete'
        ) THEN
            RAISE EXCEPTION
                'A210 VACUUM delete bridge scope mismatch';
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_dml_delete_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int < probe_count
            OR (debt_status->>'pending_delete_tuples')::int < probe_count
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 VACUUM delete bridge debt status mismatch: %',
                debt_status;
        END IF;

        FOR maintain_attempt IN 1..8 LOOP
            due_index := NULL;
            due_result := NULL;

            SELECT index_oid, result
            INTO due_index, due_result
            FROM ii42_index_maintain_due(10)
            WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
            LIMIT 1;

            IF due_index = 'docs_dml_delete_a150_idx'::regclass THEN
                target_maintained := true;
            END IF;

            SELECT ii42_model_semantic_debt_status(
                'a150.semantic_debt'::regclass,
                'docs_dml_delete_a150_idx'::regclass
            )
            INTO debt_status;

            EXIT WHEN (debt_status->>'pending_total_tuples')::int = 0;
        END LOOP;

        IF target_maintained IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 VACUUM delete debt was not picked by maintain_due: %',
                debt_status;
        END IF;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 VACUUM delete maintain_due convergence mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_dml_delete_a150_idx'::regclass
        )
        INTO overlay_status;

        IF (overlay_status->>'tombstone_rows')::int < probe_count THEN
            RAISE EXCEPTION
                'A210 VACUUM delete maintain_due tombstone mismatch: %',
                overlay_status;
        END IF;

        FOR probe_doc_key, probe_ctid IN
            SELECT doc_key, heap_tid
            FROM a150.dml_delete_probe
            ORDER BY doc_key
        LOOP
            IF NOT EXISTS (
                SELECT 1
                FROM a150.mutable_overlay
                WHERE index_oid = 'docs_dml_delete_a150_idx'::regclass
                    AND doc_key = probe_doc_key
                    AND heap_tid = probe_ctid
                    AND operation = 'tombstone'
            ) THEN
                RAISE EXCEPTION
                    'A210 VACUUM delete maintain_due missed tombstone for %',
                    probe_doc_key;
            END IF;

            SELECT count(*)
            INTO query_hit_count
            FROM ii42_query(
                'docs_dml_delete_a150_idx'::regclass,
                'bridge',
                10
            ) AS h
            WHERE h.ctid = probe_ctid;

            IF query_hit_count <> 0 THEN
                RAISE EXCEPTION
                    'A210 tombstoned DML delete remained query-visible for %',
                    probe_doc_key;
            END IF;
        END LOOP;
    END;
    $$;
    '''


def a200d_semantic_debt_maintain_sql() -> str:
    return '''
    DO $$
    DECLARE
        maintain_status jsonb;
        debt_status jsonb;
        overlay_status jsonb;
        semantic_delta_status jsonb;
        semantic_delta_generation_id text;
        native_generation_rows int;
        due_result text;
        opts jsonb;
        plan_status jsonb;
        debt_log_consistency jsonb;
        native_ingestion_plan jsonb;
        native_ingestion_batch jsonb;
        native_authority_handoff_plan jsonb;
        native_posting_writer_plan jsonb;
        native_posting_writer_apply jsonb;
        native_posting_writer_locked_apply jsonb;
        native_payload_plan jsonb;
        native_posting_writer_guard_error text;
        native_posting_writer_locked boolean;
        maintain_attempt int;
    BEGIN
        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'worker-doc',
            'encode',
            NULL::tid,
            'semantic sparse atoms',
            NULL,
            '{"source": "a200d-direct"}'::jsonb
        );

        FOR maintain_attempt IN 1..20 LOOP
            SELECT ii42_model_semantic_debt_maintain(
                'docs_a150_idx'::regclass,
                10
            )
            INTO maintain_status;
            EXIT WHEN maintain_status->>'reason'
                IS DISTINCT FROM 'maintenance_lock_busy';
            PERFORM pg_sleep(0.05);
        END LOOP;

        IF maintain_status->>'api_version' <> 'A200e'
            OR maintain_status->>'operation' <> 'semantic_debt_maintain'
            OR (maintain_status->>'maintained')::boolean
                IS DISTINCT FROM true
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR (maintain_status->>'failed_rows')::int <> 0
            OR maintain_status->>'semantic_debt_input_source'
                <> 'sql_debt_ledger'
            OR (
                maintain_status->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'maintenance_lock_source'
                <> 'ii42_index_try_maintenance_lock'
            OR (
                maintain_status->>'semantic_delta_native_publish_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_semantic_delta_present_after_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200e direct maintain mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO overlay_status;

        IF (overlay_status->>'delta_rows')::int < 3 THEN
            RAISE EXCEPTION 'A200e direct maintain did not add delta: %',
                overlay_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'base_doc_ord:2',
            'delete',
            NULL::tid,
            NULL,
            2,
            '{"source": "a200d-direct-delete"}'::jsonb
        );

        SELECT ii42_model_semantic_debt_maintain(
            'docs_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        IF (maintain_status->>'tombstone_rows')::int <> 1
            OR (
                maintain_status->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'semantic_delta_native_publish_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_semantic_delta_present_after_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200e delete maintain mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'failed_tuples')::int <> 1
            OR (debt_status->>'encoded_tuples')::int < 2
            OR (debt_status->>'cleared_tuples')::int < 1 THEN
            RAISE EXCEPTION 'A200e resolved debt status mismatch: %',
                debt_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'due-doc',
            'encode',
            NULL::tid,
            'semantic sparse atoms',
            NULL,
            '{"source": "a200d-due"}'::jsonb
        );

        SELECT result
        INTO due_result
        FROM ii42_index_maintain_due(10)
        WHERE index_oid = 'docs_a150_idx'::regclass
        LIMIT 1;

        IF due_result IS NULL
            OR (
                due_result NOT LIKE '%semantic_debt_maintain%'
                AND due_result NOT LIKE '%reason=semantic_delta%'
            ) THEN
            RAISE EXCEPTION 'A200e due maintain mismatch: %', due_result;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0 THEN
            RAISE EXCEPTION 'A200e due debt did not converge: %', debt_status;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_generation_id(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_generation_id;

        PERFORM ii42_index_native_semantic_debt_log_store(
            'docs_a150_idx'::regclass,
            convert_to(
                jsonb_build_object(
                    'api_version',
                    'A210',
                    'kind',
                    'semantic_debt_log_snapshot',
                    'index_oid',
                    '0',
                    'index_name',
                    'docs_a150_idx',
                    'debt_table',
                    'a150.semantic_debt',
                    'generation_id',
                    semantic_delta_generation_id,
                    'pending_total_tuples',
                    0,
                    'pending_encode_tuples',
                    0,
                    'pending_replace_tuples',
                    0,
                    'pending_delete_tuples',
                    0,
                    'pending_encode_bytes_estimate',
                    0,
                    'failed_tuples',
                    0,
                    'rows',
                    '[]'::jsonb
                )::text,
                'UTF8'
            ),
            0
        );

        SELECT ii42_model_semantic_debt_native_log_consistency(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_log_consistency;

        IF (
            debt_log_consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 default bridge stale debt log setup mismatch: %',
                debt_log_consistency;
        END IF;

        SELECT ii42_model_semantic_debt_maintain(
            'docs_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        IF (maintain_status->>'maintained')::boolean IS DISTINCT FROM true
            OR maintain_status->>'reason'
                <> 'native_semantic_debt_log_repaired'
            OR (
                maintain_status
                ->>'native_semantic_debt_log_repaired_before_consume'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_semantic_debt_log_records_consumed'
            )::boolean IS DISTINCT FROM false
            OR (
                maintain_status->>'native_only_semantic_delta'
            )::boolean IS DISTINCT FROM false
            OR maintain_status->>'semantic_debt_input_source'
                <> 'sql_debt_ledger'
            OR (maintain_status->>'processed_rows')::int <> 0 THEN
            RAISE EXCEPTION
                'A210 default bridge repair-only maintain mismatch: %',
                maintain_status;
        END IF;

        PERFORM ii42_index_native_semantic_debt_log_store(
            'docs_a150_idx'::regclass,
            convert_to(
                jsonb_build_object(
                    'api_version',
                    'A210',
                    'kind',
                    'semantic_debt_log_snapshot',
                    'index_oid',
                    '0',
                    'index_name',
                    'docs_a150_idx',
                    'debt_table',
                    'a150.semantic_debt',
                    'generation_id',
                    semantic_delta_generation_id,
                    'pending_total_tuples',
                    0,
                    'pending_encode_tuples',
                    0,
                    'pending_replace_tuples',
                    0,
                    'pending_delete_tuples',
                    0,
                    'pending_encode_bytes_estimate',
                    0,
                    'failed_tuples',
                    0,
                    'rows',
                    '[]'::jsonb
                )::text,
                'UTF8'
            ),
            0
        );

        SELECT result
        INTO due_result
        FROM ii42_index_maintain_due(10)
        WHERE index_oid = 'docs_a150_idx'::regclass
        LIMIT 1;

        IF due_result IS NULL
            OR due_result NOT LIKE '%reason=semantic_delta%'
            OR due_result LIKE '%semantic_delta_no_progress%'
            OR due_result LIKE '%semantic_delta_error%' THEN
            RAISE EXCEPTION
                'A210 default bridge repair-only due mismatch: %',
                due_result;
        END IF;

        SELECT ii42_model_semantic_debt_native_log_consistency(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_log_consistency;

        IF (
            debt_log_consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean IS DISTINCT FROM true
            OR (
                debt_log_consistency->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 default bridge repair-only due left stale log: %',
                debt_log_consistency;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'native-maintain-doc',
            'encode',
            NULL::tid,
            'native semantic maintain pages only',
            NULL,
            '{"source": "a210-native-maintain"}'::jsonb
        );

        BEGIN
            PERFORM ii42_model_semantic_native_posting_writer_apply(
                'docs'::regclass,
                1
            );
            RAISE EXCEPTION
                'A210 native posting writer accepted a non-index relation';
        EXCEPTION WHEN others THEN
            native_posting_writer_guard_error := SQLERRM;
        END;

        IF native_posting_writer_guard_error NOT IN (
            'relation is not an ii42 index',
            '"docs" is not an index'
        ) THEN
            RAISE EXCEPTION
                'A210 native posting writer guard mismatch: %',
                native_posting_writer_guard_error;
        END IF;

        SELECT ii42_model_semantic_native_posting_writer_apply(
            'docs_a150_idx'::regclass,
            10
        )
        INTO native_posting_writer_apply;

        IF native_posting_writer_apply->>'api_version' <> 'A210'
            OR native_posting_writer_apply->>'operation'
                <> 'semantic_native_posting_writer_apply'
            OR (
                native_posting_writer_apply->>'applied'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_apply->>'reason'
                NOT IN (
                    'semantic_debt_processed_and_delta_published',
                    'native_empty_tail_apply_from_encoded_converged',
                    'native_append_merge_apply_from_encoded_converged'
                )
            OR (
                native_posting_writer_apply
                ->>'single_call_c_spi_native_posting_writer_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_apply
                ->>'single_call_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_posting_writer_apply
                ->>'final_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR native_posting_writer_apply
                ->>'final_c_index_am_posting_writer_blocker'
                <> 'single_call_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_apply->>'writer_contract_gap'
                <> 'final_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_apply->>'final_writer_migration_target'
                <> 'single_c_index_am_posting_writer'
            OR native_posting_writer_apply->>'writer_entrypoint'
                <> 'c_spi_native_posting_writer_apply'
            OR native_posting_writer_apply->>'current_orchestration'
                <> 'c_spi_native_posting_writer_over_c_primitives'
            OR native_posting_writer_apply->>'target_orchestration'
                <> 'single_c_index_am_posting_writer'
            OR (
                native_posting_writer_apply->>'caller_must_hold_maintenance_lock'
            )::boolean IS DISTINCT FROM false
            OR (
                native_posting_writer_apply->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_apply->>'maintenance_lock_released'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_apply->>'maintenance_lock_source'
                <> 'c_wrapper_maintenance_lock'
            OR native_posting_writer_apply->>'maintenance_lock_release_route'
                <> 'c_wrapper_pg_try_cleanup'
            OR (
                native_posting_writer_apply
                ->>'c_wrapper_native_page_validation_checked'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_apply
                ->>'c_wrapper_native_page_validation_source'
                <> 'ii42_generation_cache_state_json_after_apply'
            OR (
                native_posting_writer_apply
                ->>'c_wrapper_native_semantic_delta_present'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_apply
                ->>'c_wrapper_native_semantic_delta_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_apply
                #>>'{c_wrapper_native_page_validation,native_semantic_delta,valid}'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_apply
                #>>'{lock_owned_apply,operation}'
                <> 'semantic_native_posting_writer_apply_locked'
            OR native_posting_writer_apply
                #>>'{lock_owned_apply,maintenance_lock_source}'
                <> 'caller_owned_maintenance_lock'
            OR (
                native_posting_writer_apply
                #>>'{lock_owned_apply,lock_owned_native_page_validation_checked}'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_apply
                #>>'{lock_owned_apply,lock_owned_native_page_validation_source}'
                <> 'ii42_generation_cache_state_json_after_lock_owned_apply'
            OR (
                native_posting_writer_apply
                #>>'{lock_owned_apply,lock_owned_native_semantic_delta_present}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_apply
                #>>'{lock_owned_apply,lock_owned_native_semantic_delta_valid}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_apply
                #>>'{lock_owned_apply,lock_owned_native_page_validation,native_semantic_delta,valid}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_apply->>'sql_ledger_authoritative'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_apply->>'sql_ledger_authority_scope'
                <> 'resolve_preflight_repair_and_row_locks'
            OR native_posting_writer_apply->>'sql_ledger_preflight_resolver'
                <> 'c_semantic_debt_resolve_preflight'
            OR (
                native_posting_writer_apply
                ->>'native_record_stream_is_authoritative'
            )::boolean IS DISTINCT FROM false
            OR native_posting_writer_apply
                ->>'native_record_stream_authority_scope'
                <> 'none'
            OR native_posting_writer_apply
                ->>'native_record_selection_authority'
                <> 'sql_debt_ledger'
            OR (
                native_posting_writer_apply
                ->>'native_record_stream_batch_consumed'
            )::boolean IS DISTINCT FROM true
            OR NULLIF(
                native_posting_writer_apply
                    ->>'applied_batch_manifest_sha256',
                ''
            ) IS NULL
            OR native_posting_writer_apply
                ->>'applied_batch_manifest_sha256'
                <> native_posting_writer_apply
                    ->>'before_batch_manifest_sha256'
            OR NULLIF(
                native_posting_writer_apply
                    ->>'after_batch_manifest_sha256',
                ''
            ) IS NULL
            OR native_posting_writer_apply
                ->>'semantic_posting_materialization_target'
                <> 'generation_table_bridge_with_native_mirror'
            OR native_posting_writer_apply
                ->>'semantic_posting_materialization_route'
                NOT IN (
                    'native_semantic_pages_only',
                    'native_semantic_empty_tail_apply_from_encoded',
                    'native_semantic_append_merge_apply_from_encoded'
                )
            OR (
                native_posting_writer_apply->>'writer_ready_after'
            )::boolean IS DISTINCT FROM false
            OR native_posting_writer_apply->>'writer_blocker_after'
                <> 'no_native_records' THEN
            RAISE EXCEPTION
                'A210 native posting writer apply mismatch: %',
                native_posting_writer_apply;
        END IF;

        IF (
            native_posting_writer_apply
            #>>'{lock_owned_apply,lock_owned_encoded_data_plane_attempted}'
        )::boolean IS DISTINCT FROM true
            OR (
                (
                    native_posting_writer_apply
                    #>>'{lock_owned_apply,lock_owned_encoded_data_plane_used}'
                )::boolean IS DISTINCT FROM true
                AND (
                    native_posting_writer_apply
                    #>>'{lock_owned_apply,fallback_to_semantic_debt_maintain_internal}'
                )::boolean IS DISTINCT FROM true
            )
            OR NULLIF(
                native_posting_writer_apply
                    #>>'{lock_owned_apply,lock_owned_encoded_apply_reason}',
                ''
            ) IS NULL THEN
            RAISE EXCEPTION
                'A210 native posting writer encoded data-plane mismatch: %',
                native_posting_writer_apply;
        END IF;

        maintain_status := native_posting_writer_apply->'maintain_result';

        IF maintain_status->>'api_version' = 'A210' THEN
            IF maintain_status->>'operation' <> 'semantic_debt_maintain'
                OR (
                    maintain_status->>'native_only_semantic_delta'
                )::boolean IS DISTINCT FROM true
                OR maintain_status->>'semantic_debt_input_source'
                    <> 'native_semantic_debt_log_batch_state'
                OR (
                    maintain_status->>'native_semantic_debt_log_records_consumed'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintain_status
                    ->>'native_semantic_debt_log_batch_state_consumed'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintain_status
                    ->>'native_maintenance_batch_state_refreshed_before_apply'
                )::boolean IS DISTINCT FROM true
                OR (maintain_status->>'encoded_rows')::int <> 1
                OR maintain_status->>'semantic_delta_materialization_source'
                    NOT IN (
                        'native_semantic_empty_tail_apply_from_encoded',
                        'native_semantic_append_merge_apply_from_encoded'
                    )
                OR (
                    maintain_status
                    #>>'{semantic_delta_publish,operation}'
                ) NOT IN (
                    'semantic_native_ingestion_apply_empty_tail_from_encoded',
                    'semantic_native_ingestion_apply_merge_from_encoded'
                )
                OR (
                    maintain_status
                    #>>'{semantic_delta_publish,applied}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintain_status->>'native_semantic_delta_present_after_publish'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION 'A210 native semantic maintain mismatch: %',
                    maintain_status;
            END IF;
        ELSIF maintain_status->>'api_version' = 'A200e' THEN
            IF maintain_status->>'operation' <> 'semantic_debt_maintain'
                OR (
                    maintain_status->>'native_only_semantic_delta'
                )::boolean IS DISTINCT FROM true
                OR maintain_status->>'semantic_debt_input_source'
                    <> 'native_semantic_debt_log_batch_state'
                OR (
                    maintain_status->>'native_semantic_debt_log_records_consumed'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintain_status
                    ->>'native_semantic_debt_log_batch_state_consumed'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintain_status
                    ->>'native_maintenance_batch_state_refreshed_before_apply'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintain_status
                    #>>'{native_maintenance_batch_state,operation}'
                ) <> 'native_semantic_debt_log_batch_state'
                OR (maintain_status->>'encoded_rows')::int <> 1
                OR (
                    maintain_status
                    #>>'{semantic_delta_publish,operation}'
                ) <> 'semantic_delta_publish_native'
                OR (
                    maintain_status
                    #>>'{semantic_delta_publish,native_only_materialization}'
                )::boolean IS DISTINCT FROM true
                OR maintain_status->>'semantic_delta_materialization_source'
                    <> 'native_semantic_pages_only'
                OR (
                    maintain_status->>'native_semantic_delta_present_after_publish'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION 'A210 native semantic maintain mismatch: %',
                    maintain_status;
            END IF;
        ELSE
            RAISE EXCEPTION 'A210 native semantic maintain version mismatch: %',
                maintain_status;
        END IF;

        SELECT count(*)
        INTO native_generation_rows
        FROM a150.generations
        WHERE generation_id = semantic_delta_generation_id;

        IF native_generation_rows IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION
                'A210 native semantic maintain left generation rows: %',
                native_generation_rows;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF (
            semantic_delta_status->>'native_materialized_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'foreground_uses_native_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR semantic_delta_status->>'foreground_semantic_delta_query_source'
                <> 'native_semantic_delta_pages' THEN
            RAISE EXCEPTION
                'A210 native semantic maintain lifecycle mismatch: %',
                semantic_delta_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'native-maintain-locked-doc',
            'encode',
            NULL::tid,
            'native locked posting writer semantic pages only',
            NULL,
            '{"source": "a210-locked-native-writer"}'::jsonb
        );

        native_posting_writer_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_posting_writer_apply_locked(
                'docs_a150_idx'::regclass,
                10
            );
        EXCEPTION WHEN others THEN
            native_posting_writer_guard_error := SQLERRM;
        END;

        IF native_posting_writer_guard_error
            <> 'ii42 native semantic posting writer locked apply requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 locked native posting writer did not enforce lock: %',
                native_posting_writer_guard_error;
        END IF;

        native_posting_writer_locked :=
            ii42_index_try_maintenance_lock('docs_a150_idx'::regclass);
        IF native_posting_writer_locked IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 locked native posting writer could not acquire lock';
        END IF;

        BEGIN
            SELECT ii42_model_semantic_native_posting_writer_apply_locked(
                'docs_a150_idx'::regclass,
                10
            )
            INTO native_posting_writer_locked_apply;
        EXCEPTION WHEN others THEN
            PERFORM ii42_index_maintenance_unlock(
                'docs_a150_idx'::regclass
            );
            RAISE;
        END;

        PERFORM ii42_index_maintenance_unlock('docs_a150_idx'::regclass);

        IF native_posting_writer_locked_apply->>'api_version' <> 'A210'
            OR native_posting_writer_locked_apply->>'operation'
                <> 'semantic_native_posting_writer_apply_locked'
            OR (
                native_posting_writer_locked_apply->>'applied'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_locked_apply
                ->>'caller_must_hold_maintenance_lock'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_locked_apply->>'maintenance_lock_source'
                <> 'caller_owned_maintenance_lock'
            OR native_posting_writer_locked_apply->>'writer_entrypoint'
                <> 'sql_locked_native_posting_writer_apply'
            OR native_posting_writer_locked_apply->>'current_orchestration'
                <> 'caller_locked_posting_writer_over_c_primitives'
            OR (
                native_posting_writer_locked_apply
                ->>'single_call_c_spi_native_posting_writer_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_locked_apply
                ->>'single_call_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_posting_writer_locked_apply
                ->>'final_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR native_posting_writer_locked_apply
                ->>'final_c_index_am_posting_writer_blocker'
                <> 'single_call_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_locked_apply->>'writer_contract_gap'
                <> 'final_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_locked_apply
                ->>'final_writer_migration_target'
                <> 'single_c_index_am_posting_writer'
            OR (
                native_posting_writer_locked_apply
                ->>'native_record_stream_batch_consumed'
            )::boolean IS DISTINCT FROM true
            OR NULLIF(
                native_posting_writer_locked_apply
                    ->>'applied_batch_manifest_sha256',
                ''
            ) IS NULL
            OR native_posting_writer_locked_apply
                ->>'semantic_posting_materialization_target'
                <> 'generation_table_bridge_with_native_mirror'
            OR native_posting_writer_locked_apply
                ->>'semantic_posting_materialization_route'
                NOT IN (
                    'native_semantic_empty_tail_apply',
                    'native_semantic_append_merge_apply',
                    'native_semantic_empty_tail_apply_from_encoded',
                    'native_semantic_append_merge_apply_from_encoded',
                    'native_semantic_pages_only'
                )
            OR (
                native_posting_writer_locked_apply
                #>>'{maintain_result,native_only_semantic_delta}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 locked native posting writer apply mismatch: %',
                native_posting_writer_locked_apply;
        END IF;

        IF (
            native_posting_writer_locked_apply
            ->>'lock_owned_encoded_data_plane_attempted'
        )::boolean IS DISTINCT FROM true
            OR (
                (
                    native_posting_writer_locked_apply
                    ->>'lock_owned_encoded_data_plane_used'
                )::boolean IS DISTINCT FROM true
                AND (
                    native_posting_writer_locked_apply
                    ->>'fallback_to_semantic_debt_maintain_internal'
                )::boolean IS DISTINCT FROM true
            ) THEN
            RAISE EXCEPTION
                'A210 locked native writer encoded data-plane mismatch: %',
                native_posting_writer_locked_apply;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'native-maintain-repair-doc',
            'encode',
            NULL::tid,
            'native semantic maintain repairs stale debt log',
            NULL,
            '{"source": "a210-native-maintain-repair"}'::jsonb
        );

        PERFORM ii42_index_native_semantic_debt_log_store(
            'docs_a150_idx'::regclass,
            convert_to(
                jsonb_build_object(
                    'api_version',
                    'A210',
                    'kind',
                    'semantic_debt_log_snapshot',
                    'index_oid',
                    '0',
                    'index_name',
                    'docs_a150_idx',
                    'debt_table',
                    'a150.semantic_debt',
                    'generation_id',
                    semantic_delta_generation_id,
                    'pending_total_tuples',
                    0,
                    'pending_encode_tuples',
                    0,
                    'pending_replace_tuples',
                    0,
                    'pending_delete_tuples',
                    0,
                    'pending_encode_bytes_estimate',
                    0,
                    'failed_tuples',
                    0,
                    'rows',
                    '[]'::jsonb
                )::text,
                'UTF8'
            ),
            0
        );

        SELECT ii42_model_semantic_debt_native_log_consistency(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_log_consistency;

        IF (
            debt_log_consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native stale debt log setup mismatch: %',
                debt_log_consistency;
        END IF;

        SELECT ii42_model_semantic_debt_maintain_native(
            'docs_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        IF maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (maintain_status->>'maintained')::boolean
                IS DISTINCT FROM true
            OR (
                maintain_status->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'maintenance_lock_source'
                <> 'ii42_index_try_maintenance_lock'
            OR (
                maintain_status
                ->>'native_semantic_debt_log_repaired_before_consume'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_semantic_debt_log_records_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_only_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'native_posting_writer_entrypoint'
                <> 'sql_locked_native_posting_writer_apply'
            OR maintain_status->>'native_posting_writer_current_orchestration'
                <> 'caller_locked_posting_writer_over_c_primitives'
            OR maintain_status->>'native_posting_writer_target_orchestration'
                <> 'single_c_index_am_posting_writer'
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_append_merge_apply_from_encoded'
            OR (
                maintain_status
                #>>'{native_semantic_debt_log_repair_sync,pending_total_tuples}'
            )::int <> 1
            OR (
                maintain_status
                #>>'{{semantic_delta_publish,operation}}'
            ) <> 'semantic_native_ingestion_apply_merge_from_encoded'
            OR (
                maintain_status
                #>>'{native_posting_writer_apply_locked,operation}'
            ) <> 'semantic_native_posting_writer_apply_locked'
            OR (
                maintain_status
                #>>'{native_posting_writer_apply_locked,lock_owned_encoded_data_plane_used}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_semantic_delta_present_after_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native stale debt log repair maintain mismatch: %',
                maintain_status;
        END IF;

        ALTER INDEX docs_a150_idx SET (
            native_semantic_delta_maintenance = true
        );

        SELECT ii42_index_model_options('docs_a150_idx'::regclass)
        INTO opts;
        SELECT ii42_model_semantic_maintenance_plan(
            'docs_a150_idx'::regclass
        )
        INTO plan_status;

        IF (
            opts->>'native_semantic_delta_maintenance'
        )::boolean IS DISTINCT FROM true
            OR (
                plan_status
                #>>'{maintenance_policy,native_only_semantic_delta_maintenance}'
            )::boolean IS DISTINCT FROM true
            OR (
                plan_status
                #>>'{maintenance_policy,default_worker_route}'
            ) <> 'native_semantic_pages_only' THEN
            RAISE EXCEPTION
                'A210 native semantic maintenance policy mismatch: opts=% plan=%',
                opts,
                plan_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'native-wrapper-doc',
            'encode',
            NULL::tid,
            'native semantic public wrapper pages only',
            NULL,
            '{"source": "a210-native-wrapper"}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_native_ingestion_plan(
            'docs_a150_idx'::regclass
        )
        INTO native_ingestion_plan;

        IF native_ingestion_plan->>'current_worker_input_source'
                <> 'native_semantic_debt_log_batch_state'
            OR (
                native_ingestion_plan
                ->>'native_debt_log_record_stream_can_drive_worker'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'native_record_stream_is_authoritative'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_plan->>'native_record_stream_authority_scope'
                <> 'worker_batch_selection'
            OR native_ingestion_plan->>'native_record_selection_authority'
                <> 'native_semantic_debt_log_batch_state'
            OR (
                native_ingestion_plan->>'sql_ledger_authoritative'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_plan->>'sql_ledger_authority_scope'
                <> 'resolve_preflight_repair_and_row_locks'
            OR (
                native_ingestion_plan
                ->>'direct_native_semantic_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_ingestion_plan
                ->>'native_semantic_page_storage_lifecycle_complete'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_plan
                ->>'lightweight_multi_delta_fold_lifecycle_complete'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_plan->>'semantic_posting_materialization_target'
                <> 'native_semantic_pages_only' THEN
            RAISE EXCEPTION
                'A210 native route ingestion plan mismatch: %',
                native_ingestion_plan;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_batch(
            'docs_a150_idx'::regclass,
            NULL
        )
        INTO native_ingestion_batch;

        IF native_ingestion_batch->>'current_worker_input_source'
                <> 'native_semantic_debt_log_batch_state'
            OR native_ingestion_batch->>'semantic_posting_materialization_target'
                <> 'native_semantic_pages_only'
            OR (
                native_ingestion_batch
                ->>'native_record_stream_is_authoritative'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_batch->>'native_record_stream_authority_scope'
                <> 'worker_batch_selection'
            OR native_ingestion_batch->>'native_record_selection_authority'
                <> 'native_semantic_debt_log_batch_state'
            OR (
                native_ingestion_batch->>'sql_ledger_authoritative'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_batch->>'sql_ledger_authority_scope'
                <> 'resolve_preflight_repair_and_row_locks'
            OR (
                native_ingestion_batch
                #>>'{ingestion_plan,native_semantic_page_storage_lifecycle_complete}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                #>>'{ingestion_plan,lightweight_multi_delta_fold_lifecycle_complete}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch->>'record_stream_batch_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                ->>'c_spi_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_batch
                ->>'c_spi_query_time_encoder_invocation_scope'
                <> 'ii42_model_encode_text_c_over_sql_encode'
            OR (
                native_ingestion_batch
                ->>'c_spi_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR native_ingestion_batch
                ->>'c_spi_query_time_encoder_failure_accounting_scope'
                <> 'ii42_model_try_encode_text_c_over_sql_try_encode'
            OR (
                native_ingestion_batch->>'batch_can_feed_direct_ingestion'
            )::boolean IS DISTINCT FROM false
            OR native_ingestion_batch->>'batch_blocker'
                <> 'direct_native_semantic_posting_ingestion_not_attached'
            OR (native_ingestion_batch->>'batch_row_count')::int <> 1
            OR (native_ingestion_batch->>'encode_rows')::int <> 1
            OR (
                native_ingestion_batch#>>'{records,0,doc_key}'
            ) <> 'native-wrapper-doc'
            OR (
                native_ingestion_batch#>>'{records,0,input_text}'
            ) <> 'native semantic public wrapper pages only' THEN
            RAISE EXCEPTION
                'A210 native route ingestion batch mismatch: %',
                native_ingestion_batch;
        END IF;

        IF (
            native_ingestion_batch
            #>>'{native_ingestion_batch_manifest,native_record_stream_is_authoritative}'
        )::boolean IS DISTINCT FROM true
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,native_record_stream_authority_scope}'
            ) <> 'worker_batch_selection'
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,native_record_selection_authority}'
            ) <> 'native_semantic_debt_log_batch_state'
            OR (
                native_ingestion_batch
                #>>'{native_ingestion_batch_manifest,sql_ledger_authority_scope}'
            ) <> 'resolve_preflight_repair_and_row_locks' THEN
            RAISE EXCEPTION
                'A210 native route batch authority manifest mismatch: %',
                native_ingestion_batch;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_authority_handoff_plan(
            'docs_a150_idx'::regclass,
            NULL
        )
        INTO native_authority_handoff_plan;

        IF (
            native_authority_handoff_plan
            ->>'native_debt_lifecycle_authority_handoff_attached'
        )::boolean IS DISTINCT FROM true
            OR (
                native_authority_handoff_plan
                ->>'native_debt_lifecycle_authority_handoff_ready'
            )::boolean IS DISTINCT FROM true
            OR native_authority_handoff_plan->>'handoff_blocker'
                <> 'none'
            OR (
                native_authority_handoff_plan
                ->>'native_record_stream_is_authoritative'
            )::boolean IS DISTINCT FROM true
            OR native_authority_handoff_plan
                ->>'native_record_stream_authority_scope'
                <> 'worker_batch_selection'
            OR native_authority_handoff_plan
                ->>'native_record_selection_authority'
                <> 'native_semantic_debt_log_batch_state'
            OR (
                native_authority_handoff_plan
                ->>'final_c_index_am_posting_storage_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                ->>'c_spi_query_time_encoder_invocation_attached'
            )::boolean IS DISTINCT FROM true
            OR native_authority_handoff_plan
                ->>'c_spi_query_time_encoder_invocation_scope'
                <> 'ii42_model_encode_text_c_over_sql_encode'
            OR (
                native_authority_handoff_plan
                ->>'c_spi_query_time_encoder_failure_accounting_attached'
            )::boolean IS DISTINCT FROM true
            OR native_authority_handoff_plan
                ->>'c_spi_query_time_encoder_failure_accounting_scope'
                <> 'ii42_model_try_encode_text_c_over_sql_try_encode'
            OR native_authority_handoff_plan
                ->>'remaining_direct_index_am_posting_blocker'
                <> 'final_c_index_am_posting_storage_not_attached'
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,native_record_stream_not_authoritative}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,c_spi_query_time_encoder_invocation_not_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,c_spi_query_time_encoder_failure_accounting_not_attached}'
            )::boolean IS DISTINCT FROM false
            OR (
                native_authority_handoff_plan
                #>>'{authority_handoff_blockers,final_c_index_am_posting_storage_not_attached}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native route authority handoff mismatch: %',
                native_authority_handoff_plan;
        END IF;

        SELECT ii42_model_semantic_native_posting_writer_plan(
            'docs_a150_idx'::regclass,
            NULL
        )
        INTO native_posting_writer_plan;

        IF (
                native_posting_writer_plan
                ->>'native_record_stream_is_authoritative'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'current_c_primitives_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'encoder_batch_contract_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                ->>'single_call_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                native_posting_writer_plan
                ->>'final_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR native_posting_writer_plan
                ->>'final_c_index_am_posting_writer_blocker'
                <> 'single_call_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_plan->>'writer_contract_gap'
                <> 'final_c_index_am_posting_writer_not_attached'
            OR native_posting_writer_plan->>'final_writer_migration_target'
                <> 'single_c_index_am_posting_writer'
            OR (
                native_posting_writer_plan->>'writer_ready'
            )::boolean IS DISTINCT FROM false
            OR native_posting_writer_plan->>'writer_blocker'
                <> 'single_call_c_index_am_posting_writer_not_attached'
            OR (
                native_posting_writer_plan
                ->>'single_call_c_spi_native_posting_writer_attached'
            )::boolean IS DISTINCT FROM true
            OR native_posting_writer_plan
                ->>'single_call_c_spi_native_posting_writer_contract'
                <> 'A210.native_posting_writer_apply.v1'
            OR native_posting_writer_plan
                ->>'native_record_stream_authority_scope'
                <> 'worker_batch_selection'
            OR native_posting_writer_plan
                ->>'native_record_selection_authority'
                <> 'native_semantic_debt_log_batch_state'
            OR native_posting_writer_plan
                ->>'current_native_semantic_lifecycle_route'
                <> 'native_debt_log_to_plpgsql_direct_apply_or_tail_fold'
            OR native_posting_writer_plan->>'current_worker_input_source'
                <> 'native_semantic_debt_log_batch_state'
            OR native_posting_writer_plan
                ->>'semantic_posting_materialization_target'
                <> 'native_semantic_pages_only'
            OR (
                native_posting_writer_plan
                #>>'{sql_ledger_preflight,ready}'
            )::boolean IS DISTINCT FROM true
            OR (
                native_posting_writer_plan
                #>>'{sql_ledger_preflight,matched_rows}'
            )::int <> 1 THEN
            RAISE EXCEPTION
                'A210 native route posting writer plan mismatch: %',
                native_posting_writer_plan;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_payload_plan(
            'docs_a150_idx'::regclass,
            NULL,
            16
        )
        INTO native_payload_plan;

        IF native_payload_plan->>'payload_build_blocker' <> 'none'
            OR (
                native_payload_plan->>'payload_built'
            )::boolean IS DISTINCT FROM true
            OR (
                native_payload_plan->>'payload_covers_batch'
            )::boolean IS DISTINCT FROM true
            OR (
                native_payload_plan->>'direct_store_ready'
            )::boolean IS DISTINCT FROM false
            OR native_payload_plan->>'direct_store_blocker'
                <> 'sql_overlay_not_empty'
            OR (native_payload_plan->>'encoded_rows')::int <> 1
            OR (native_payload_plan->>'payload_bytes')::int <= 0
            OR native_payload_plan->>'payload_validation'
                NOT LIKE '%valid=true%'
            OR (
                native_payload_plan->>'native_doc_map_ready'
            )::boolean IS DISTINCT FROM true
            OR (native_payload_plan->>'native_doc_map_records')::int <> 1
            OR (
                native_payload_plan#>>'{native_doc_map,0,doc_key}'
            ) <> 'native-wrapper-doc'
            OR (
                native_payload_plan
                #>>'{batch_plan,current_worker_input_source}'
            ) <> 'native_semantic_debt_log_batch_state' THEN
            RAISE EXCEPTION
                'A210 native route payload plan mismatch: %',
                native_payload_plan;
        END IF;

        SELECT ii42_model_semantic_debt_maintain(
            'docs_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        IF maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (
                maintain_status->>'native_only_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'semantic_debt_input_source'
                <> 'native_semantic_debt_log_batch_state'
            OR (
                maintain_status->>'native_semantic_debt_log_records_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_semantic_debt_log_batch_state_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'native_posting_writer_entrypoint'
                <> 'sql_locked_native_posting_writer_apply'
            OR maintain_status->>'native_posting_writer_current_orchestration'
                <> 'caller_locked_posting_writer_over_c_primitives'
            OR maintain_status->>'native_posting_writer_target_orchestration'
                <> 'single_c_index_am_posting_writer'
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR (
                maintain_status
                #>>'{{semantic_delta_publish,operation}}'
            ) <> 'semantic_native_ingestion_apply_merge_from_encoded'
            OR (
                maintain_status
                #>>'{native_posting_writer_apply_locked,operation}'
            ) <> 'semantic_native_posting_writer_apply_locked'
            OR (
                maintain_status
                #>>'{native_posting_writer_apply_locked,lock_owned_encoded_data_plane_used}'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_append_merge_apply_from_encoded' THEN
            RAISE EXCEPTION
                'A210 native semantic public wrapper route mismatch: %',
                maintain_status;
        END IF;

        SELECT count(*)
        INTO native_generation_rows
        FROM a150.generations
        WHERE generation_id = semantic_delta_generation_id;

        IF native_generation_rows IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION
                'A210 native semantic public wrapper left generation rows: %',
                native_generation_rows;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'native-due-doc',
            'encode',
            NULL::tid,
            'native semantic due helper pages only',
            NULL,
            '{"source": "a210-native-due"}'::jsonb
        );

        SELECT result
        INTO due_result
        FROM ii42_index_maintain_due(10)
        WHERE index_oid = 'docs_a150_idx'::regclass
        LIMIT 1;

        IF due_result IS NULL
            OR due_result NOT LIKE '%semantic_delta%' THEN
            RAISE EXCEPTION
                'A210 native semantic due helper did not maintain: %',
                due_result;
        END IF;

        SELECT count(*)
        INTO native_generation_rows
        FROM a150.generations
        WHERE generation_id = semantic_delta_generation_id;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF native_generation_rows IS DISTINCT FROM 0
            OR (
                semantic_delta_status->>'native_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status
                ->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status
                ->>'foreground_uses_native_semantic_delta'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native semantic due helper lifecycle mismatch: rows=% status=%',
                native_generation_rows,
                semantic_delta_status;
        END IF;

        PERFORM ii42_index_native_semantic_debt_log_store(
            'docs_a150_idx'::regclass,
            convert_to(
                jsonb_build_object(
                    'api_version',
                    'A210',
                    'kind',
                    'semantic_debt_log_snapshot',
                    'index_oid',
                    '0',
                    'index_name',
                    'docs_a150_idx',
                    'debt_table',
                    'a150.semantic_debt',
                    'generation_id',
                    semantic_delta_generation_id,
                    'pending_total_tuples',
                    0,
                    'pending_encode_tuples',
                    0,
                    'pending_replace_tuples',
                    0,
                    'pending_delete_tuples',
                    0,
                    'pending_encode_bytes_estimate',
                    0,
                    'failed_tuples',
                    0,
                    'rows',
                    '[]'::jsonb
                )::text,
                'UTF8'
            ),
            0
        );

        SELECT ii42_model_semantic_debt_native_log_consistency(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_log_consistency;

        IF (
            debt_log_consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native stale empty debt log setup mismatch: %',
                debt_log_consistency;
        END IF;

        SELECT ii42_model_semantic_debt_maintain_native(
            'docs_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        IF (maintain_status->>'maintained')::boolean IS DISTINCT FROM true
            OR maintain_status->>'reason'
                <> 'native_semantic_debt_log_repaired'
            OR (
                maintain_status->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'maintenance_lock_source'
                <> 'ii42_index_try_maintenance_lock'
            OR (
                maintain_status
                ->>'native_semantic_debt_log_repaired_before_consume'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_semantic_debt_log_records_consumed'
            )::boolean IS DISTINCT FROM false
            OR (maintain_status->>'processed_rows')::int <> 0 THEN
            RAISE EXCEPTION
                'A210 native repair-only maintain mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_semantic_debt_native_log_consistency(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_log_consistency;

        IF (
            debt_log_consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean IS DISTINCT FROM true
            OR (
                debt_log_consistency->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native repair-only debt log remained stale: %',
                debt_log_consistency;
        END IF;
    END;
    $$;
    '''


def a210_direct_native_empty_tail_apply_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    builder_expr = a160_builder_expr()
    payload_hex, query_atoms, query_weights, expected_doc_ords = (
        make_a160_evidence_payload()
    )
    del payload_hex
    del expected_doc_ords
    atom_sql = ','.join(str(atom) for atom in query_atoms)
    weight_sql = ','.join(f'{weight:.6f}' for weight in query_weights)
    return f'''
    CREATE TABLE docs_direct (
        id serial PRIMARY KEY,
        body text
    );
    INSERT INTO docs_direct (body) VALUES
        ('direct base alpha'),
        ('direct base beta');

    CREATE INDEX docs_direct_a150_idx
    ON docs_direct
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'direct_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 4,
        native_semantic_delta_maintenance = true,
        consistency = 'eventual'
    );

    SELECT ii42_sae_generation_upsert(
        'a150.generations'::regclass,
        'direct_generation',
        {builder_expr},
        '{{
            "purpose": "a210-direct-native-empty-tail-base",
            "model_id": "pplx_sae_m150_a150_smoke",
            "atom_space": "a150_smoke",
            "scoring_profile": "bm25sae_v1"
        }}'::jsonb
    );

    CREATE TABLE docs_direct_empty_tail (
        id serial PRIMARY KEY,
        body text
    );
    INSERT INTO docs_direct_empty_tail (body)
    VALUES ('empty native tail base alpha');

    CREATE INDEX docs_direct_empty_tail_a150_idx
    ON docs_direct_empty_tail
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'direct_empty_tail_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 4,
        native_semantic_delta_maintenance = true,
        consistency = 'eventual'
    );

    SELECT ii42_sae_generation_upsert(
        'a150.generations'::regclass,
        'direct_empty_tail_generation',
        {builder_expr},
        '{{
            "purpose": "a210-direct-native-delete-all-tail-base",
            "model_id": "pplx_sae_m150_a150_smoke",
            "atom_space": "a150_smoke",
            "scoring_profile": "bm25sae_v1"
        }}'::jsonb
    );

    CREATE TABLE docs_direct_encoded_tail (
        id serial PRIMARY KEY,
        body text
    );
    INSERT INTO docs_direct_encoded_tail (body)
    VALUES ('encoded native tail base alpha');

    CREATE INDEX docs_direct_encoded_tail_a150_idx
    ON docs_direct_encoded_tail
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'direct_encoded_tail_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 4,
        native_semantic_delta_maintenance = true,
        consistency = 'eventual'
    );

    SELECT ii42_sae_generation_upsert(
        'a150.generations'::regclass,
        'direct_encoded_tail_generation',
        {builder_expr},
        '{{
            "purpose": "a210-direct-native-empty-tail-from-encoded",
            "model_id": "pplx_sae_m150_a150_smoke",
            "atom_space": "a150_smoke",
            "scoring_profile": "bm25sae_v1"
        }}'::jsonb
    );

    CREATE TABLE docs_direct_blocked (
        id serial PRIMARY KEY,
        body text
    );
    INSERT INTO docs_direct_blocked (body)
    VALUES ('blocked base alpha');

    CREATE INDEX docs_direct_blocked_a150_idx
    ON docs_direct_blocked
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'direct_blocked_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 4,
        native_semantic_delta_maintenance = true,
        consistency = 'eventual'
    );

    SELECT ii42_sae_generation_upsert(
        'a150.generations'::regclass,
        'direct_blocked_generation',
        {builder_expr},
        '{{
            "purpose": "a210-direct-native-empty-tail-blocked",
            "model_id": "pplx_sae_m150_a150_smoke",
            "atom_space": "a150_smoke",
            "scoring_profile": "bm25sae_v1"
        }}'::jsonb
    );

    CREATE TABLE docs_direct_limited (
        id serial PRIMARY KEY,
        body text
    );
    INSERT INTO docs_direct_limited (body)
    VALUES ('limited base alpha');

    CREATE INDEX docs_direct_limited_a150_idx
    ON docs_direct_limited
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_a150_smoke',
        model_path = '{escaped_path}',
        generation_table = 'a150.generations',
        generation_id = 'direct_limited_generation',
        atom_space = 'a150_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 1,
        native_semantic_delta_maintenance = true,
        consistency = 'eventual'
    );

    SELECT ii42_sae_generation_upsert(
        'a150.generations'::regclass,
        'direct_limited_generation',
        {builder_expr},
        '{{
            "purpose": "a210-direct-native-empty-tail-batch-limited",
            "model_id": "pplx_sae_m150_a150_smoke",
            "atom_space": "a150_smoke",
            "scoring_profile": "bm25sae_v1"
        }}'::jsonb
    );

    DO $$
    DECLARE
        maintain_status jsonb;
        apply_status jsonb;
        second_apply_status jsonb;
        encoded_apply_batch jsonb;
        encoded_apply_records jsonb;
        encoded_apply_status jsonb;
        encoded_writer_batch jsonb;
        encoded_writer_records jsonb;
        encoded_writer_status jsonb;
        encoded_writer_error text;
        encoded_writer_guard_error text;
        lock_after_encoded_writer_error boolean;
        merge_batch jsonb;
        merge_plan jsonb;
        merge_apply_status jsonb;
        encoded_merge_records jsonb;
        encoded_merge_payload jsonb;
        native_bytes bytea;
        native_payload bytea;
        native_metadata jsonb;
        native_doc_map jsonb;
        native_tombstones jsonb;
        tail_fold_plan jsonb;
        blocked_tail_fold_plan jsonb;
        tail_fold_try_result text;
        tail_fold_result jsonb;
        tail_fold_guard_error text;
        native_apply_guard_error text;
        tail_fold_manifest_status jsonb;
        maintenance_plan_status jsonb;
        payload_plan jsonb;
        overlay_status jsonb;
        debt_status jsonb;
        semantic_delta_status jsonb;
        result_keys text[];
        folded_doc_ids text[];
        folded_query_doc_ids text[];
        folded_metadata jsonb;
        priority_order text[];
        direct_source text;
        delta_generation_id text;
        native_generation_rows int;
        dumped_doc_count int;
        dumped_min_doc_ord int;
        dumped_max_doc_ord int;
        dumped_min_atoms int;
        dumped_min_weights int;
        dumped_lengths_match boolean;
        tombstone_snapshot jsonb;
        cache_state jsonb;
        shared_holder_available boolean;
        shared_resident_published boolean;
        folded_cache_rows int;
        lexical_pressure_ctid tid;
        lexical_pressure_doc_key text;
        dml_cleanup_status jsonb;
    BEGIN
        native_apply_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_debt_maintain_internal(
                'docs_direct_encoded_tail_a150_idx'::regclass,
                1,
                false
            );
        EXCEPTION WHEN others THEN
            native_apply_guard_error := SQLERRM;
        END;

        IF native_apply_guard_error
            <> 'ii42 semantic debt maintain internal requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 semantic debt maintain internal did not enforce lock: %',
                native_apply_guard_error;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_encoded_tail_a150_idx'::regclass,
            'encoded-tail-doc',
            'encode',
            NULL::tid,
            'encoded native tail semantic sparse atoms',
            NULL,
            '{{"source": "a210-direct-native-from-encoded"}}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_direct_encoded_tail_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_native_ingestion_batch(
            'docs_direct_encoded_tail_a150_idx'::regclass,
            10
        )
        INTO encoded_apply_batch;

        SELECT jsonb_agg(
            record.value || jsonb_build_object(
                'batch_manifest_sha256',
                    encoded_apply_batch->>'batch_manifest_sha256',
                'atoms', '[801, 802]'::jsonb,
                'weights', '[1.0, 0.3]'::jsonb
            )
            ORDER BY (record.value->>'row_ordinal')::int4
        )
        INTO encoded_apply_records
        FROM jsonb_array_elements(encoded_apply_batch->'records')
            AS record(value)
        WHERE record.value->>'operation' <> 'delete';

        encoded_writer_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(
                'docs_direct_encoded_tail_a150_idx'::regclass,
                encoded_apply_batch,
                encoded_apply_records,
                16,
                true
            );
        EXCEPTION WHEN others THEN
            encoded_writer_guard_error := SQLERRM;
        END;

        IF encoded_writer_guard_error
            <> 'ii42 encoded native posting writer locked apply requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 locked encoded native writer did not enforce lock: %',
                encoded_writer_guard_error;
        END IF;

        native_apply_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_ingestion_apply_empty_tail_from_encoded(
                'docs_direct_encoded_tail_a150_idx'::regclass,
                encoded_apply_batch,
                encoded_apply_records,
                16
            );
        EXCEPTION WHEN others THEN
            native_apply_guard_error := SQLERRM;
        END;

        IF native_apply_guard_error
            <> 'ii42 encoded native semantic empty-tail apply requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 encoded empty-tail apply did not enforce lock: %',
                native_apply_guard_error;
        END IF;

        IF ii42_index_try_maintenance_lock(
            'docs_direct_encoded_tail_a150_idx'::regclass
        ) IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 encoded empty-tail apply could not acquire lock';
        END IF;

        SELECT ii42_model_semantic_native_ingestion_apply_empty_tail_from_encoded(
            'docs_direct_encoded_tail_a150_idx'::regclass,
            encoded_apply_batch,
            encoded_apply_records,
            16
        )
        INTO encoded_apply_status;

        PERFORM ii42_index_maintenance_unlock(
            'docs_direct_encoded_tail_a150_idx'::regclass
        );

        IF encoded_apply_status->>'api_version' <> 'A210'
            OR encoded_apply_status->>'operation'
                <> 'semantic_native_ingestion_apply_empty_tail_from_encoded'
            OR (
                encoded_apply_status->>'applied'
            )::boolean IS DISTINCT FROM true
            OR encoded_apply_status->>'apply_blocker' <> 'none'
            OR (
                encoded_apply_status->>'encoded_rows'
            )::int <> 1
            OR (
                encoded_apply_status->>'resolved_rows'
            )::int <> 1
            OR encoded_apply_status->>'payload_validation'
                NOT LIKE '%valid=true%'
            OR encoded_apply_status->>'native_status_after'
                NOT LIKE '%present=true%'
            OR (
                encoded_apply_status->>'native_doc_map_records'
            )::int <> 1
            OR (
                encoded_apply_status#>>'{{native_doc_map,0,doc_key}}'
            ) <> 'encoded-tail-doc'
            OR encoded_apply_status->>'worker_handoff_contract'
                <> 'A210.encoded_native_page_apply.v1'
            OR encoded_apply_status->>'batch_manifest_sha256'
                <> encoded_apply_batch->>'batch_manifest_sha256'
            OR (
                encoded_apply_status
                #>>'{{resolve_preflight,resolver}}'
            ) <> 'c_semantic_debt_resolve_preflight'
            OR (
                encoded_apply_status
                #>>'{{resolve_lock,resolver}}'
            ) <> 'c_semantic_debt_resolve_preflight'
            OR (
                encoded_apply_status
                #>>'{{resolve_batch,resolver}}'
            ) <> 'c_semantic_debt_resolve_batch'
            OR (
                encoded_apply_status
                #>>'{{resolve_batch,ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_apply_status
                #>>'{{resolve_batch,resolved_rows}}'
            )::int <> 1
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,worker_handoff_contract}}'
            ) <> 'A210.encoded_native_page_apply.v1'
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,batch_manifest_sha256}}'
            ) <> encoded_apply_batch->>'batch_manifest_sha256'
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,encoded_worker_data_plane_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,resolve_lock_ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,resolve_lock_matched_rows}}'
            )::int <> 1
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,resolve_route}}'
            ) <> 'c_semantic_debt_resolve_batch'
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,resolve_batch_ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,resolve_batch_resolved_rows}}'
            )::int <> 1
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,route}}'
            ) <> 'plpgsql_native_empty_tail_apply_from_encoded'
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,tail_store_route}}'
            ) <> 'c_native_semantic_delta_store'
            OR (
                encoded_apply_status
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 encoded empty-tail apply mismatch: %',
                encoded_apply_status;
        END IF;

        IF COALESCE(
            encoded_apply_status #> '{{metadata,source_batch}}',
            '{{}}'::jsonb
        ) ? 'resolve_batch' THEN
            RAISE EXCEPTION
                'A210 encoded empty-tail metadata recorded late resolve batch: %',
                encoded_apply_status;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_generation_id(
            'docs_direct_encoded_tail_a150_idx'::regclass
        )
        INTO delta_generation_id;

        SELECT count(*)
        INTO native_generation_rows
        FROM a150.generations
        WHERE generation_id = delta_generation_id;

        IF native_generation_rows <> 0 THEN
            RAISE EXCEPTION
                'A210 encoded empty-tail apply wrote delta generation rows: %',
                native_generation_rows;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_encoded_tail_a150_idx'::regclass,
            'encoded-writer-doc',
            'encode',
            NULL::tid,
            'encoded writer semantic sparse atoms',
            NULL,
            '{{"source": "a210-posting-writer-from-encoded"}}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_direct_encoded_tail_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_native_ingestion_batch(
            'docs_direct_encoded_tail_a150_idx'::regclass,
            10
        )
        INTO encoded_writer_batch;

        SELECT jsonb_agg(
            record.value || jsonb_build_object(
                'batch_manifest_sha256',
                    encoded_writer_batch->>'batch_manifest_sha256',
                'atoms', '[811, 812]'::jsonb,
                'weights', '[1.0, 0.25]'::jsonb
            )
            ORDER BY (record.value->>'row_ordinal')::int4
        )
        INTO encoded_writer_records
        FROM jsonb_array_elements(encoded_writer_batch->'records')
            AS record(value)
        WHERE record.value->>'operation' <> 'delete';

        encoded_writer_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_posting_writer_apply_from_encoded(
                'docs_direct_encoded_tail_a150_idx'::regclass,
                '[]'::jsonb,
                10,
                16
            );
            RAISE EXCEPTION
                'A210 encoded writer should reject missing encoded rows';
        EXCEPTION WHEN others THEN
            encoded_writer_error := SQLERRM;
        END;

        IF encoded_writer_error NOT LIKE
            'ii42 encoded native%ingestion rows are missing batch rows:%' THEN
            RAISE EXCEPTION
                'A210 encoded writer unexpected error path: %',
                encoded_writer_error;
        END IF;

        lock_after_encoded_writer_error :=
            ii42_index_try_maintenance_lock(
                'docs_direct_encoded_tail_a150_idx'::regclass
            );
        IF lock_after_encoded_writer_error IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 encoded writer did not release maintenance lock on error';
        END IF;
        PERFORM ii42_index_maintenance_unlock(
            'docs_direct_encoded_tail_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_native_posting_writer_apply_from_encoded(
            'docs_direct_encoded_tail_a150_idx'::regclass,
            encoded_writer_records,
            10,
            16
        )
        INTO encoded_writer_status;

        IF encoded_writer_status->>'api_version' <> 'A210'
            OR encoded_writer_status->>'operation'
                <> 'semantic_native_posting_writer_apply_from_encoded'
            OR (
                encoded_writer_status->>'applied'
            )::boolean IS DISTINCT FROM true
            OR encoded_writer_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (
                encoded_writer_status->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_writer_status->>'maintenance_lock_released'
            )::boolean IS DISTINCT FROM true
            OR encoded_writer_status->>'maintenance_lock_release_route'
                <> 'c_wrapper_pg_try_cleanup'
            OR (
                encoded_writer_status
                ->>'c_wrapper_native_page_validation_checked'
            )::boolean IS DISTINCT FROM true
            OR encoded_writer_status
                ->>'c_wrapper_native_page_validation_source'
                <> 'ii42_generation_cache_state_json_after_apply'
            OR (
                encoded_writer_status
                ->>'c_wrapper_native_semantic_delta_present'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_writer_status
                ->>'c_wrapper_native_semantic_delta_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_writer_status
                #>>'{{c_wrapper_native_page_validation,native_semantic_delta,valid}}'
            )::boolean IS DISTINCT FROM true
            OR encoded_writer_status->>'writer_entrypoint'
                <> 'c_spi_native_posting_writer_apply_from_encoded'
            OR encoded_writer_status->>'encoded_input_contract'
                <> 'A210.native_ingestion_encoded_records.v1'
            OR encoded_writer_status->>'worker_handoff_contract'
                <> 'A210.encoded_native_page_apply.v1'
            OR (
                encoded_writer_status
                ->>'encoded_worker_data_plane_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_writer_status
                ->>'final_c_index_am_posting_writer_attached'
            )::boolean IS DISTINCT FROM false
            OR encoded_writer_status
                ->>'final_c_index_am_posting_writer_blocker'
                <> 'single_call_c_index_am_posting_writer_not_attached'
            OR encoded_writer_status->>'writer_contract_gap'
                <> 'final_c_index_am_posting_writer_not_attached'
            OR encoded_writer_status->>'final_writer_migration_target'
                <> 'single_c_index_am_posting_writer'
            OR (
                encoded_writer_status->>'direct_empty_tail_apply_used'
            )::boolean IS DISTINCT FROM false
            OR (
                encoded_writer_status->>'direct_merge_apply_used'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_writer_status->>'native_record_stream_batch_consumed'
            )::boolean IS DISTINCT FROM true
            OR encoded_writer_status->>'applied_batch_manifest_sha256'
                <> encoded_writer_batch->>'batch_manifest_sha256'
            OR encoded_writer_status->>'before_batch_manifest_sha256'
                <> encoded_writer_batch->>'batch_manifest_sha256'
            OR encoded_writer_status->>'semantic_posting_materialization_route'
                <> 'native_semantic_append_merge_apply_from_encoded'
            OR encoded_writer_status#>>'{{direct_merge_apply,operation}}'
                <> 'semantic_native_ingestion_apply_merge_from_encoded'
            OR encoded_writer_status#>>'{{lock_owned_encoded_apply,operation}}'
                <> 'semantic_native_posting_writer_apply_from_encoded_locked'
            OR (
                encoded_writer_status
                #>>'{{lock_owned_encoded_apply,raise_on_error}}'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_writer_status
                #>>'{{lock_owned_encoded_apply,lock_owned_native_page_validation_checked}}'
            )::boolean IS DISTINCT FROM true
            OR encoded_writer_status
                #>>'{{lock_owned_encoded_apply,lock_owned_native_page_validation_source}}'
                <> 'ii42_generation_cache_state_json_after_lock_owned_apply'
            OR (
                encoded_writer_status
                #>>'{{lock_owned_encoded_apply,lock_owned_native_semantic_delta_present}}'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_writer_status
                #>>'{{lock_owned_encoded_apply,lock_owned_native_semantic_delta_valid}}'
            )::boolean IS DISTINCT FROM true
            OR (
                encoded_writer_status
                #>>'{{lock_owned_encoded_apply,lock_owned_native_page_validation,native_semantic_delta,valid}}'
            )::boolean IS DISTINCT FROM true
            OR encoded_writer_status
                #>>'{{native_execution_profile,worker_handoff_contract}}'
                <> 'A210.encoded_native_page_apply.v1'
            OR (
                encoded_writer_status
                #>>'{{native_execution_profile,encoded_worker_data_plane_attached}}'
            )::boolean IS DISTINCT FROM true
            OR NOT EXISTS (
                SELECT 1
                FROM jsonb_array_elements(
                    encoded_writer_status
                    ->'direct_merge_apply'
                    ->'native_doc_map'
                ) AS row(value)
                WHERE row.value->>'doc_key' = 'encoded-writer-doc'
            ) THEN
            RAISE EXCEPTION
                'A210 posting writer from encoded mismatch: %',
                encoded_writer_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_blocked_a150_idx'::regclass,
            'blocked-replace-doc',
            'replace',
            NULL::tid,
            'blocked replace semantic sparse atoms',
            NULL,
            '{{"source": "a210-direct-native-blocked-replace"}}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_direct_blocked_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_maintenance_plan(
            'docs_direct_blocked_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF maintenance_plan_status->>'reason'
                = 'native_semantic_direct_apply_due'
            OR (
                maintenance_plan_status
                #>>'{{maintenance_priority,native_semantic_direct_apply}}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,due}}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,mode}}'
            ) <> 'none'
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,blocker}}'
            ) <> 'empty_tail_requires_encode_only_full_batch'
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,pending_replace_tuples}}'
            )::int <> 1 THEN
            RAISE EXCEPTION
                'A210 blocked empty-tail direct apply mismatch: %',
                maintenance_plan_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_direct_blocked_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF (
            maintenance_plan_status
            #>>'{{maintenance,native_semantic_direct_apply_candidate}}'
        )::boolean IS DISTINCT FROM false
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_direct_apply_mode}}'
            ) <> 'none'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_direct_apply_blocker}}'
            ) <> 'empty_tail_requires_encode_only_full_batch'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_debt_fallback_candidate}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_debt_fallback_source}}'
            ) <> 'native_semantic_debt_log_batch_state'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,current_semantic_materialization_strategy}}'
            ) <> 'native_semantic_debt_fallback_publish'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,next_semantic_materialization_step}}'
            ) <> 'run_native_semantic_debt_fallback_maintenance' THEN
            RAISE EXCEPTION
                'A210 blocked empty-tail maintenance status mismatch: %',
                maintenance_plan_status;
        END IF;

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_blocked_a150_idx'::regclass
        )
        INTO maintain_status;

        IF maintain_status->>'reason'
                <> 'semantic_debt_processed_and_delta_published'
            OR (
                maintain_status->>'maintained'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_only_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'maintenance_lock_source'
                <> 'ii42_index_try_maintenance_lock'
            OR (
                maintain_status->>'native_semantic_debt_log_records_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_semantic_debt_log_batch_state_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'direct_empty_tail_apply_used'
            )::boolean IS DISTINCT FROM false
            OR (
                maintain_status->>'direct_merge_apply_used'
            )::boolean IS DISTINCT FROM false
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_pages_only'
            OR (
                maintain_status->>'native_semantic_delta_present_after_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 blocked direct apply fallback maintain mismatch: %',
                maintain_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_limited_a150_idx'::regclass,
            'limited-doc-1',
            'encode',
            NULL::tid,
            'limited semantic sparse atoms one',
            NULL,
            '{{"source": "a210-direct-native-batch-limit"}}'::jsonb
        );

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_limited_a150_idx'::regclass,
            'limited-doc-2',
            'encode',
            NULL::tid,
            'limited semantic sparse atoms two',
            NULL,
            '{{"source": "a210-direct-native-batch-limit"}}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_direct_limited_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_maintenance_plan(
            'docs_direct_limited_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF maintenance_plan_status->>'reason'
                = 'native_semantic_direct_apply_due'
            OR (
                maintenance_plan_status
                #>>'{{maintenance_priority,native_semantic_direct_apply}}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,due}}'
            )::boolean IS DISTINCT FROM false
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,mode}}'
            ) <> 'none'
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,blocker}}'
            ) <> 'empty_tail_requires_full_pending_batch'
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,pending_encode_tuples}}'
            )::int <> 2
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,worker_batch_rows}}'
            )::int <> 1 THEN
            RAISE EXCEPTION
                'A210 limited empty-tail direct apply mismatch: %',
                maintenance_plan_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_direct_limited_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF (
            maintenance_plan_status
            #>>'{{maintenance,native_semantic_direct_apply_candidate}}'
        )::boolean IS DISTINCT FROM false
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_direct_apply_mode}}'
            ) <> 'none'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_direct_apply_blocker}}'
            ) <> 'empty_tail_requires_full_pending_batch'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_debt_fallback_candidate}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_debt_fallback_source}}'
            ) <> 'native_semantic_debt_log_batch_state'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,current_semantic_materialization_strategy}}'
            ) <> 'native_semantic_debt_fallback_publish'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,next_semantic_materialization_step}}'
            ) <> 'run_native_semantic_debt_fallback_maintenance' THEN
            RAISE EXCEPTION
                'A210 limited empty-tail maintenance status mismatch: %',
                maintenance_plan_status;
        END IF;

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_limited_a150_idx'::regclass
        )
        INTO maintain_status;

        IF maintain_status->>'reason'
                <> 'semantic_debt_processed_and_delta_published'
            OR (
                maintain_status->>'maintained'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_only_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_semantic_debt_log_records_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_semantic_debt_log_batch_state_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_maintenance_batch_state_refreshed_before_apply'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'direct_empty_tail_apply_used'
            )::boolean IS DISTINCT FROM false
            OR (
                maintain_status->>'direct_merge_apply_used'
            )::boolean IS DISTINCT FROM false
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_pages_only'
            OR (
                maintain_status->>'native_semantic_delta_present_after_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 limited direct apply fallback maintain mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_limited_a150_idx'::regclass
        )
        INTO maintain_status;

        IF maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (
                maintain_status->>'maintained'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_append_merge_apply_from_encoded'
            OR (
                maintain_status
                #>>'{{semantic_delta_publish,operation}}'
            ) <> 'semantic_native_ingestion_apply_merge_from_encoded'
            OR (
                maintain_status->>'native_semantic_delta_present_after_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 limited direct append-merge maintain mismatch: %',
                maintain_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass,
            'direct-doc',
            'encode',
            NULL::tid,
            'semantic sparse atoms',
            NULL,
            '{{"source": "a210-direct-native-empty-tail"}}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_maintenance_plan(
            'docs_direct_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF maintenance_plan_status->>'reason'
                <> 'native_semantic_direct_apply_due'
            OR (
                maintenance_plan_status
                #>>'{{maintenance_priority,native_semantic_direct_apply}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,due}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,mode}}'
            ) <> 'native_semantic_empty_tail_apply'
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,next_implementation_step}}'
            ) <> 'run_native_semantic_empty_tail_apply' THEN
            RAISE EXCEPTION
                'A210 direct empty-tail semantic plan mismatch: %',
                maintenance_plan_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_direct_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF (
            maintenance_plan_status
            #>>'{{maintenance,native_semantic_direct_apply_candidate}}'
        )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_direct_apply_mode}}'
            ) <> 'native_semantic_empty_tail_apply'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_direct_apply_blocker}}'
            ) <> 'none'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,current_semantic_materialization_strategy}}'
            ) <> 'native_semantic_empty_tail_apply'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,next_semantic_materialization_step}}'
            ) <> 'run_native_semantic_empty_tail_apply'
            OR (
                maintenance_plan_status
                #>>'{{shared_holder_readiness,current_semantic_materialization_strategy}}'
            ) <> 'native_semantic_empty_tail_apply' THEN
            RAISE EXCEPTION
                'A210 direct empty-tail maintenance status mismatch: %',
                maintenance_plan_status;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_payload_plan(
            'docs_direct_a150_idx'::regclass,
            10,
            16
        )
        INTO payload_plan;

        IF (
            payload_plan->>'payload_built'
        )::boolean IS DISTINCT FROM true
            OR (
                payload_plan->>'payload_covers_batch'
            )::boolean IS DISTINCT FROM true
            OR (
                payload_plan->>'direct_empty_tail_apply_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                payload_plan->>'direct_empty_tail_apply_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                payload_plan->>'direct_store_ready'
            )::boolean IS DISTINCT FROM true
            OR payload_plan->>'direct_store_blocker' <> 'none'
            OR payload_plan->>'direct_empty_tail_apply_blocker' <> 'none'
            OR (payload_plan->>'encoded_rows')::int <> 1
            OR (payload_plan->>'replace_rows')::int <> 0
            OR (payload_plan->>'delete_rows')::int <> 0
            OR (
                payload_plan->>'native_doc_map_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                payload_plan#>>'{{native_doc_map,0,doc_key}}'
            ) <> 'direct-doc'
            OR payload_plan->>'native_status_before'
                NOT LIKE '%present=false%'
            OR (
                payload_plan
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false
            OR payload_plan
                #>>'{{native_execution_profile,empty_tail_payload_builder}}'
                <> 'c_native_ingestion_compact_generation_builder' THEN
            RAISE EXCEPTION
                'A210 direct native payload readiness mismatch: %',
                payload_plan;
        END IF;

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_empty_tail_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'api_version' <> 'A210'
            OR maintain_status->>'operation' <> 'semantic_debt_maintain'
            OR maintain_status->>'reason'
                <> 'native_empty_tail_apply_from_encoded_converged'
            OR (
                maintain_status->>'maintained'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_only_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_empty_tail_apply_from_encoded' THEN
            RAISE EXCEPTION
                'A210 maintain did not use direct empty-tail apply: %',
                maintain_status;
        END IF;

        IF apply_status->>'api_version' <> 'A210'
            OR apply_status->>'operation'
                <> 'semantic_native_ingestion_apply_empty_tail_from_encoded'
            OR (
                apply_status->>'applied'
            )::boolean IS DISTINCT FROM true
            OR COALESCE(apply_status->>'apply_blocker', 'none') <> 'none'
            OR (
                apply_status->>'direct_empty_tail_apply_attached'
            )::boolean IS DISTINCT FROM true
            OR (apply_status->>'encoded_rows')::int <> 1
            OR (apply_status->>'resolved_rows')::int <> 1
            OR apply_status->>'native_status_after' NOT LIKE '%present=true%'
            OR apply_status->>'payload_validation' NOT LIKE '%valid=true%'
            OR (
                apply_status->>'native_doc_map_records'
            )::int <> 1
            OR (
                apply_status#>>'{{native_doc_map,0,doc_key}}'
            ) <> 'direct-doc'
            OR (
                apply_status
                #>>'{{resolve_preflight,resolver}}'
            ) <> 'c_semantic_debt_resolve_preflight'
            OR (
                apply_status
                #>>'{{resolve_preflight,ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_preflight,locks_requested}}'
            )::boolean IS DISTINCT FROM false
            OR (
                apply_status
                #>>'{{resolve_preflight,locks_acquired}}'
            )::boolean IS DISTINCT FROM false
            OR (
                apply_status
                #>>'{{resolve_preflight,matched_rows}}'
            )::int <> 1
            OR (
                apply_status
                #>>'{{resolve_lock,resolver}}'
            ) <> 'c_semantic_debt_resolve_preflight'
            OR (
                apply_status
                #>>'{{resolve_lock,ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,locks_requested}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,locks_acquired}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,matched_rows}}'
            )::int <> 1
            OR (
                apply_status
                #>>'{{semantic_delta_status,native_direct_materialized_current}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false
            OR apply_status
                #>>'{{native_execution_profile,empty_tail_payload_builder}}'
                <> 'c_native_ingestion_compact_generation_builder' THEN
            RAISE EXCEPTION
                'A210 direct native empty-tail apply mismatch: %',
                apply_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_direct_a150_idx'::regclass
        )
        INTO overlay_status;

        IF (overlay_status->>'delta_rows')::int <> 0
            OR (overlay_status->>'tombstone_rows')::int <> 0 THEN
            RAISE EXCEPTION
                'A210 direct native apply should not write SQL overlay: %',
                overlay_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int <> 1
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 direct native apply debt status mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_direct_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF (
            semantic_delta_status->>'native_materialized_current'
        )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_direct_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_doc_map_ready'
            )::boolean IS DISTINCT FROM true
            OR (semantic_delta_status->>'native_doc_map_records')::int <> 1
            OR semantic_delta_status->>'native_materialization_source'
                <> 'native_semantic_ingestion_encoded_records'
            OR (
                semantic_delta_status->>'foreground_uses_native_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR semantic_delta_status->>'foreground_semantic_delta_query_source'
                <> 'native_semantic_delta_pages'
            OR (
                semantic_delta_status->>'native_semantic_delta_clear_due'
            )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_semantic_tail_status'
            ) NOT LIKE '%present=true%'
            OR (
                semantic_delta_status->>'native_semantic_tail_status'
            ) NOT LIKE '%semantic_delta_valid=true%'
            OR (
                semantic_delta_status->>'native_semantic_tail_status'
            ) NOT LIKE '%semantic_debt_log_present=false%' THEN
            RAISE EXCEPTION
                'A210 direct native materialized status mismatch: %',
                semantic_delta_status;
        END IF;

        SELECT
            count(*)::int,
            min(doc_ord),
            max(doc_ord),
            min(cardinality(atom_ids)),
            min(cardinality(atom_weights)),
            bool_and(cardinality(atom_ids) = cardinality(atom_weights))
        INTO
            dumped_doc_count,
            dumped_min_doc_ord,
            dumped_max_doc_ord,
            dumped_min_atoms,
            dumped_min_weights,
            dumped_lengths_match
        FROM ii42_evidence_atom_dump_docs(
            ii42_native_semantic_delta_payload(
                ii42_index_native_semantic_delta_load(
                    'docs_direct_a150_idx'::regclass
                )
            )
        );

        IF dumped_doc_count <> 1
            OR dumped_min_doc_ord <> 0
            OR dumped_max_doc_ord <> 0
            OR dumped_min_atoms IS NULL
            OR dumped_min_atoms <= 0
            OR dumped_min_weights IS DISTINCT FROM dumped_min_atoms
            OR dumped_lengths_match IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native payload doc-vector dump mismatch: %/%/%/%/%/%',
                dumped_doc_count,
                dumped_min_doc_ord,
                dumped_max_doc_ord,
                dumped_min_atoms,
                dumped_min_weights,
                dumped_lengths_match;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO result_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_direct_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            4
        );

        IF result_keys[1] <> 'direct-doc'
            OR array_position(result_keys, 'direct-doc') IS DISTINCT FROM 1
        THEN
            RAISE EXCEPTION
                'A210 direct native query did not rank direct-doc first: %',
                result_keys;
        END IF;

        SELECT source_kind
        INTO direct_source
        FROM ii42_model_mutable_query_atoms(
            'docs_direct_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            4
        )
        WHERE doc_key = 'direct-doc';

        IF direct_source <> 'delta' THEN
            RAISE EXCEPTION
                'A210 direct native query source mismatch: %',
                direct_source;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_generation_id(
            'docs_direct_a150_idx'::regclass
        )
        INTO delta_generation_id;

        SELECT count(*)
        INTO native_generation_rows
        FROM a150.generations
        WHERE generation_id = delta_generation_id;

        IF native_generation_rows <> 0 THEN
            RAISE EXCEPTION
                'A210 direct native apply should not write delta generation rows: %',
                native_generation_rows;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_empty_tail_a150_idx'::regclass,
            'empty-tail-doc',
            'encode',
            NULL::tid,
            'empty tail first semantic sparse atoms',
            NULL,
            '{{"source": "a210-direct-native-delete-all-seed"}}'::jsonb
        );

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_empty_tail_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_empty_tail_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'reason'
                <> 'native_empty_tail_apply_from_encoded_converged'
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status->>'native_doc_map_records'
            )::int <> 1 THEN
            RAISE EXCEPTION
                'A210 delete-all seed did not use empty-tail apply: %',
                maintain_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_empty_tail_a150_idx'::regclass,
            'empty-tail-doc',
            'delete',
            NULL::tid,
            NULL,
            NULL,
            '{{"source": "a210-direct-native-delete-all"}}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_direct_empty_tail_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_native_ingestion_merge_payload_plan(
            'docs_direct_empty_tail_a150_idx'::regclass,
            10,
            16
        )
        INTO merge_plan;

        IF (merge_plan->>'merge_ready')::boolean IS DISTINCT FROM true
            OR merge_plan->>'merge_blocker' <> 'none'
            OR (merge_plan->>'existing_rows')::int <> 1
            OR (merge_plan->>'encoded_rows')::int <> 0
            OR (merge_plan->>'delete_rows')::int <> 1
            OR (merge_plan->>'payload_rows')::int <> 0
            OR (merge_plan->>'native_doc_map_records')::int <> 0
            OR (merge_plan->>'native_doc_map_ready')::boolean
                IS DISTINCT FROM true
            OR (merge_plan->>'native_tombstone_records')::int <> 1
            OR (merge_plan->>'native_tombstone_only_tail')::boolean
                IS DISTINCT FROM true
            OR merge_plan->>'payload_validation' NOT LIKE '%valid=true%'
            OR merge_plan->>'payload_validation' NOT LIKE '%docs=0%'
            OR merge_plan->>'payload_validation' NOT LIKE '%atoms=0%' THEN
            RAISE EXCEPTION
                'A210 delete-all native merge payload plan mismatch: %',
                merge_plan;
        END IF;

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_empty_tail_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_merge_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 0
            OR (maintain_status->>'tombstone_rows')::int <> 1
            OR (
                apply_status->>'payload_rows'
            )::int <> 0
            OR (
                apply_status->>'native_doc_map_records'
            )::int <> 0
            OR (
                apply_status->>'native_tombstone_records'
            )::int <> 1
            OR (
                apply_status->>'native_tombstone_only_tail'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_preflight,ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_preflight,locks_requested}}'
            )::boolean IS DISTINCT FROM false
            OR (
                apply_status
                #>>'{{resolve_preflight,locks_acquired}}'
            )::boolean IS DISTINCT FROM false
            OR (
                apply_status
                #>>'{{resolve_preflight,matched_rows}}'
            )::int <> 1
            OR (
                apply_status
                #>>'{{resolve_lock,ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,locks_requested}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,locks_acquired}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,matched_rows}}'
            )::int <> 1
            OR (
                apply_status
                #>>'{{semantic_delta_status,native_direct_materialized_current}}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 delete-all native merge apply mismatch: %',
                maintain_status;
        END IF;

        SELECT count(*)::int
        INTO dumped_doc_count
        FROM ii42_evidence_atom_dump_docs(
            ii42_native_semantic_delta_payload(
                ii42_index_native_semantic_delta_load(
                    'docs_direct_empty_tail_a150_idx'::regclass
                )
            )
        );

        IF dumped_doc_count <> 0 THEN
            RAISE EXCEPTION
                'A210 delete-all native payload should be empty: %',
                dumped_doc_count;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_empty_tail_a150_idx'::regclass,
            'empty-tail-doc-2',
            'encode',
            NULL::tid,
            'empty native tail second semantic sparse atoms',
            NULL,
            '{{"source": "a210-direct-native-append-after-empty-tail"}}'::jsonb
        );

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_empty_tail_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_merge_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR (
                apply_status->>'payload_rows'
            )::int <> 1
            OR (
                apply_status->>'native_doc_map_records'
            )::int <> 1
            OR (
                apply_status->>'native_tombstone_records'
            )::int <> 1
            OR (
                apply_status->>'native_tombstone_only_tail'
            )::boolean IS DISTINCT FROM false
            OR (
                apply_status
                #>>'{{resolve_preflight,ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_preflight,locks_requested}}'
            )::boolean IS DISTINCT FROM false
            OR (
                apply_status
                #>>'{{resolve_preflight,locks_acquired}}'
            )::boolean IS DISTINCT FROM false
            OR (
                apply_status
                #>>'{{resolve_preflight,matched_rows}}'
            )::int <> 1
            OR (
                apply_status
                #>>'{{resolve_lock,ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,locks_requested}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,locks_acquired}}'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status
                #>>'{{resolve_lock,matched_rows}}'
            )::int <> 1
            OR (
                apply_status
                #>>'{{semantic_delta_status,native_direct_materialized_current}}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 append after empty native tail mismatch: %',
                maintain_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass,
            'direct-doc-2',
            'encode',
            NULL::tid,
            'second direct semantic sparse atoms',
            NULL,
            '{{"source": "a210-direct-native-merge-plan"}}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_maintenance_plan(
            'docs_direct_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF maintenance_plan_status->>'reason'
                <> 'native_semantic_direct_apply_due'
            OR (
                maintenance_plan_status
                #>>'{{maintenance_priority,native_semantic_direct_apply}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,due}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,mode}}'
            ) <> 'native_semantic_append_merge_apply'
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_direct_apply,next_implementation_step}}'
            ) <> 'run_native_semantic_append_merge_apply' THEN
            RAISE EXCEPTION
                'A210 direct append-merge semantic plan mismatch: %',
                maintenance_plan_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_direct_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF (
            maintenance_plan_status
            #>>'{{maintenance,native_semantic_direct_apply_candidate}}'
        )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_direct_apply_mode}}'
            ) <> 'native_semantic_append_merge_apply'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_direct_apply_blocker}}'
            ) <> 'none'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,current_semantic_materialization_strategy}}'
            ) <> 'native_semantic_append_merge_apply'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,next_semantic_materialization_step}}'
            ) <> 'run_native_semantic_append_merge_apply'
            OR (
                maintenance_plan_status
                #>>'{{shared_holder_readiness,current_semantic_materialization_strategy}}'
            ) <> 'native_semantic_append_merge_apply' THEN
            RAISE EXCEPTION
                'A210 direct append-merge maintenance status mismatch: %',
                maintenance_plan_status;
        END IF;

        native_apply_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_ingestion_apply_empty_tail(
                'docs_direct_a150_idx'::regclass,
                10,
                16
            );
        EXCEPTION WHEN others THEN
            native_apply_guard_error := SQLERRM;
        END;

        IF native_apply_guard_error
            <> 'ii42 native semantic empty-tail apply requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 native empty-tail apply did not enforce lock: %',
                native_apply_guard_error;
        END IF;

        IF ii42_index_try_maintenance_lock(
            'docs_direct_a150_idx'::regclass
        ) IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A210 native empty-tail apply lock failed';
        END IF;

        SELECT ii42_model_semantic_native_ingestion_apply_empty_tail(
            'docs_direct_a150_idx'::regclass,
            10,
            16
        )
        INTO second_apply_status;

        PERFORM ii42_index_maintenance_unlock(
            'docs_direct_a150_idx'::regclass
        );

        IF (
            second_apply_status->>'applied'
        )::boolean IS DISTINCT FROM false
            OR second_apply_status->>'apply_blocker'
                <> 'native_semantic_tail_not_empty' THEN
            RAISE EXCEPTION
                'A210 direct native second apply should be blocked: %',
                second_apply_status;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_merge_payload_plan(
            'docs_direct_a150_idx'::regclass,
            10,
            16
        )
        INTO merge_plan;

        IF merge_plan->>'api_version' <> 'A210'
            OR merge_plan->>'operation'
                <> 'semantic_native_ingestion_merge_payload_plan'
            OR (merge_plan->>'merge_payload_built')::boolean
                IS DISTINCT FROM true
            OR (merge_plan->>'merge_ready')::boolean IS DISTINCT FROM true
            OR merge_plan->>'merge_blocker' <> 'none'
            OR (merge_plan->>'existing_rows')::int <> 1
            OR (merge_plan->>'encoded_rows')::int <> 1
            OR (merge_plan->>'payload_rows')::int <> 2
            OR (merge_plan->>'native_doc_map_records')::int <> 2
            OR (merge_plan->>'native_doc_map_ready')::boolean
                IS DISTINCT FROM true
            OR (
                merge_plan->>'direct_append_merge_apply_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                merge_plan->>'direct_append_merge_apply_candidate'
            )::boolean IS DISTINCT FROM true
            OR (
                merge_plan->>'direct_tail_fold_lifecycle_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                merge_plan
                ->>'native_semantic_c_index_am_posting_ingestion_attached'
            )::boolean IS DISTINCT FROM false
            OR merge_plan#>>'{{native_execution_profile,route}}'
                <> 'plpgsql_native_append_merge'
            OR merge_plan#>>'{{native_execution_profile,target}}'
                <> 'native_semantic_pages'
            OR (
                merge_plan
                #>>'{{native_execution_profile,payload_rows}}'
            )::int <> 2
            OR (
                merge_plan
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false
            OR merge_plan
                #>>'{{native_execution_profile,merge_payload_builder}}'
                <> 'c_native_merge_visibility_compact_builder'
            OR (
                merge_plan
                #>>'{{native_execution_profile,c_index_am_posting_ingestion_attached}}'
            )::boolean IS DISTINCT FROM false
            OR merge_plan->>'payload_validation' NOT LIKE '%valid=true%'
            OR merge_plan#>>'{{native_doc_map,0,doc_key}}' <> 'direct-doc'
            OR merge_plan#>>'{{native_doc_map,1,doc_key}}'
                <> 'direct-doc-2' THEN
            RAISE EXCEPTION
                'A210 native merge payload plan mismatch: %',
                merge_plan;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_batch(
            'docs_direct_a150_idx'::regclass,
            10
        )
        INTO merge_batch;

        SELECT ii42_index_native_semantic_delta_load(
            'docs_direct_a150_idx'::regclass
        )
        INTO native_bytes;
        native_metadata := ii42_native_semantic_delta_metadata(native_bytes);
        native_payload := ii42_native_semantic_delta_payload(native_bytes);
        native_doc_map := COALESCE(
            native_metadata->'native_doc_map',
            '[]'::jsonb
        );
        native_tombstones := COALESCE(
            native_metadata->'native_tombstones',
            '[]'::jsonb
        );

        SELECT jsonb_agg(
            record.value || jsonb_build_object(
                'batch_manifest_sha256',
                    merge_batch->>'batch_manifest_sha256',
                'atoms', '[701, 702]'::jsonb,
                'weights', '[1.0, 0.4]'::jsonb
            )
            ORDER BY (record.value->>'row_ordinal')::int4
        )
        INTO encoded_merge_records
        FROM jsonb_array_elements(merge_batch->'records') AS record(value)
        WHERE record.value->>'operation' <> 'delete';

        SELECT to_jsonb(payload)
        INTO encoded_merge_payload
        FROM
            ii42_model_semantic_native_ingestion_merge_build_payload_from_encoded(
                'docs_direct_a150_idx'::regclass,
                native_payload,
                native_doc_map,
                native_tombstones,
                merge_batch,
                encoded_merge_records,
                16,
                false
            ) AS payload;

        IF encoded_merge_payload->>'generation_validation'
                NOT LIKE '%valid=true%'
            OR (encoded_merge_payload->>'existing_rows')::int <> 1
            OR (encoded_merge_payload->>'encoded_rows')::int <> 1
            OR (encoded_merge_payload->>'delete_rows')::int <> 0
            OR (encoded_merge_payload->>'replace_rows')::int <> 0
            OR (encoded_merge_payload->>'payload_rows')::int <> 2
            OR (
                encoded_merge_payload->>'merged_doc_map_records'
            )::int <> 2
            OR (
                encoded_merge_payload->>'merged_tombstone_records'
            )::int <> 0
            OR (
                encoded_merge_payload#>>'{{merged_doc_map,0,doc_key}}'
            ) <> 'direct-doc'
            OR (
                encoded_merge_payload#>>'{{merged_doc_map,1,doc_key}}'
            ) <> 'direct-doc-2' THEN
            RAISE EXCEPTION
                'A210 encoded native merge payload mismatch: %',
                encoded_merge_payload;
        END IF;

        native_apply_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_ingestion_apply_merge(
                'docs_direct_a150_idx'::regclass,
                10,
                16
            );
        EXCEPTION WHEN others THEN
            native_apply_guard_error := SQLERRM;
        END;

        IF native_apply_guard_error
            <> 'ii42 native semantic merge apply requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 native merge apply did not enforce lock: %',
                native_apply_guard_error;
        END IF;

        IF ii42_index_try_maintenance_lock(
            'docs_direct_a150_idx'::regclass
        ) IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A210 native merge apply lock failed';
        END IF;

        SELECT ii42_model_semantic_native_ingestion_apply_merge(
            'docs_direct_a150_idx'::regclass,
            10,
            16
        )
        INTO merge_apply_status;

        PERFORM ii42_index_maintenance_unlock(
            'docs_direct_a150_idx'::regclass
        );

        IF merge_apply_status->>'api_version' <> 'A210'
            OR merge_apply_status->>'operation'
                <> 'semantic_native_ingestion_apply_merge'
            OR (merge_apply_status->>'applied')::boolean
                IS DISTINCT FROM true
            OR merge_apply_status->>'apply_blocker' <> 'none'
            OR (merge_apply_status->>'existing_rows')::int <> 1
            OR (merge_apply_status->>'encoded_rows')::int <> 1
            OR (merge_apply_status->>'resolved_rows')::int <> 1
            OR (merge_apply_status->>'payload_rows')::int <> 2
            OR (merge_apply_status->>'native_doc_map_records')::int <> 2
            OR merge_apply_status->>'payload_validation' NOT LIKE '%valid=true%'
            OR merge_apply_status#>>'{{native_doc_map,0,doc_key}}'
                <> 'direct-doc'
            OR merge_apply_status#>>'{{native_doc_map,1,doc_key}}'
                <> 'direct-doc-2'
            OR merge_apply_status#>>'{{native_execution_profile,route}}'
                <> 'plpgsql_native_append_merge'
            OR merge_apply_status#>>'{{native_execution_profile,target}}'
                <> 'native_semantic_pages'
            OR merge_apply_status#>>'{{native_execution_profile,tail_store_route}}'
                <> 'c_native_semantic_tail_store'
            OR (
                merge_apply_status->>'native_tail_store_status_after'
            ) NOT LIKE '%semantic_delta_present=true%'
            OR (
                merge_apply_status->>'native_tail_store_status_after'
            ) NOT LIKE '%semantic_tombstone_present=false%'
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,resolved_rows}}'
            )::int <> 1
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,c_index_am_posting_ingestion_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false
            OR merge_apply_status
                #>>'{{native_execution_profile,merge_payload_builder}}'
                <> 'c_native_merge_visibility_compact_builder'
            OR (
                merge_apply_status
                #>>'{{semantic_delta_status,native_direct_materialized_current}}'
            )::boolean IS DISTINCT FROM true
            OR (
                merge_apply_status
                #>>'{{semantic_delta_status,native_semantic_tail_status}}'
            ) NOT LIKE '%semantic_delta_present=true%'
            OR (
                merge_apply_status
                #>>'{{semantic_delta_status,native_semantic_tail_status}}'
            ) NOT LIKE '%semantic_delta_valid=true%' THEN
            RAISE EXCEPTION
                'A210 native merge apply mismatch: %',
                merge_apply_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int <> 2
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native merge apply debt status mismatch: %',
                debt_status;
        END IF;

        SELECT
            count(*)::int,
            min(doc_ord),
            max(doc_ord),
            min(cardinality(atom_ids)),
            min(cardinality(atom_weights)),
            bool_and(cardinality(atom_ids) = cardinality(atom_weights))
        INTO
            dumped_doc_count,
            dumped_min_doc_ord,
            dumped_max_doc_ord,
            dumped_min_atoms,
            dumped_min_weights,
            dumped_lengths_match
        FROM ii42_evidence_atom_dump_docs(
            ii42_native_semantic_delta_payload(
                ii42_index_native_semantic_delta_load(
                    'docs_direct_a150_idx'::regclass
                )
            )
        );

        IF dumped_doc_count <> 2
            OR dumped_min_doc_ord <> 0
            OR dumped_max_doc_ord <> 1
            OR dumped_min_atoms IS NULL
            OR dumped_min_atoms <= 0
            OR dumped_min_weights IS DISTINCT FROM dumped_min_atoms
            OR dumped_lengths_match IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native merge apply doc-vector dump mismatch: %/%/%/%/%/%',
                dumped_doc_count,
                dumped_min_doc_ord,
                dumped_max_doc_ord,
                dumped_min_atoms,
                dumped_min_weights,
                dumped_lengths_match;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass,
            'direct-doc-3',
            'encode',
            NULL::tid,
            'third direct semantic sparse atoms',
            NULL,
            '{{"source": "a210-direct-native-merge-from-encoded"}}'::jsonb
        );
        SELECT ii42_model_semantic_debt_sync_native_counters(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'native_semantic_debt_log_record_count')::int <> 1
            OR (debt_status->>'native_semantic_debt_log_synced')::boolean
                IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 encoded merge debt sync mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass
        )
        INTO debt_status;

        IF (
            debt_status->>'native_semantic_debt_log_present'
        )::boolean IS DISTINCT FROM true
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 encoded merge debt log status mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_semantic_native_ingestion_batch(
            'docs_direct_a150_idx'::regclass,
            10
        )
        INTO merge_batch;

        SELECT jsonb_agg(
            record.value || jsonb_build_object(
                'batch_manifest_sha256',
                    merge_batch->>'batch_manifest_sha256',
                'atoms', '[703, 704]'::jsonb,
                'weights', '[1.0, 0.35]'::jsonb
            )
            ORDER BY (record.value->>'row_ordinal')::int4
        )
        INTO encoded_merge_records
        FROM jsonb_array_elements(merge_batch->'records') AS record(value)
        WHERE record.value->>'operation' <> 'delete';

        native_apply_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_ingestion_apply_merge_from_encoded(
                'docs_direct_a150_idx'::regclass,
                merge_batch,
                encoded_merge_records,
                16
            );
        EXCEPTION WHEN others THEN
            native_apply_guard_error := SQLERRM;
        END;

        IF native_apply_guard_error
            <> 'ii42 encoded native semantic merge apply requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 encoded native merge apply did not enforce lock: %',
                native_apply_guard_error;
        END IF;

        IF ii42_index_try_maintenance_lock(
            'docs_direct_a150_idx'::regclass
        ) IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A210 encoded native merge apply lock failed';
        END IF;

        SELECT ii42_model_semantic_native_ingestion_apply_merge_from_encoded(
            'docs_direct_a150_idx'::regclass,
            merge_batch,
            encoded_merge_records,
            16
        )
        INTO merge_apply_status;

        PERFORM ii42_index_maintenance_unlock(
            'docs_direct_a150_idx'::regclass
        );

        IF merge_apply_status->>'api_version' <> 'A210'
            OR merge_apply_status->>'operation'
                <> 'semantic_native_ingestion_apply_merge_from_encoded'
            OR (merge_apply_status->>'applied')::boolean
                IS DISTINCT FROM true
            OR merge_apply_status->>'apply_blocker' <> 'none'
            OR (merge_apply_status->>'existing_rows')::int <> 2
            OR (merge_apply_status->>'encoded_rows')::int <> 1
            OR (merge_apply_status->>'resolved_rows')::int <> 1
            OR (merge_apply_status->>'payload_rows')::int <> 3
            OR (merge_apply_status->>'native_doc_map_records')::int <> 3
            OR merge_apply_status->>'payload_validation' NOT LIKE '%valid=true%'
            OR merge_apply_status#>>'{{native_doc_map,2,doc_key}}'
                <> 'direct-doc-3'
            OR merge_apply_status->>'worker_handoff_contract'
                <> 'A210.encoded_native_page_apply.v1'
            OR merge_apply_status->>'batch_manifest_sha256'
                <> merge_batch->>'batch_manifest_sha256'
            OR merge_apply_status
                #>>'{{native_execution_profile,worker_handoff_contract}}'
                <> 'A210.encoded_native_page_apply.v1'
            OR merge_apply_status
                #>>'{{native_execution_profile,batch_manifest_sha256}}'
                <> merge_batch->>'batch_manifest_sha256'
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,encoded_worker_data_plane_attached}}'
            )::boolean IS DISTINCT FROM true
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,resolve_lock_ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,resolve_lock_matched_rows}}'
            )::int <> 1
            OR merge_apply_status#>>'{{resolve_batch,resolver}}'
                <> 'c_semantic_debt_resolve_batch'
            OR (
                merge_apply_status#>>'{{resolve_batch,ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                merge_apply_status#>>'{{resolve_batch,resolved_rows}}'
            )::int <> 1
            OR merge_apply_status#>>'{{native_execution_profile,resolve_route}}'
                <> 'c_semantic_debt_resolve_batch'
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,resolve_batch_ready}}'
            )::boolean IS DISTINCT FROM true
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,resolve_batch_resolved_rows}}'
            )::int <> 1
            OR merge_apply_status#>>'{{native_execution_profile,route}}'
                <> 'plpgsql_native_append_merge_from_encoded'
            OR merge_apply_status#>>'{{native_execution_profile,source}}'
                <> 'pre_encoded_native_semantic_debt_log_batch_state'
            OR merge_apply_status#>>'{{native_execution_profile,target}}'
                <> 'native_semantic_pages'
            OR merge_apply_status#>>'{{native_execution_profile,tail_store_route}}'
                <> 'c_native_semantic_tail_store'
            OR (
                merge_apply_status->>'native_tail_store_status_after'
            ) NOT LIKE '%semantic_delta_present=true%'
            OR (
                merge_apply_status->>'native_tail_store_status_after'
            ) NOT LIKE '%semantic_tombstone_present=false%'
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,resolved_rows}}'
            )::int <> 1
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,c_index_am_posting_ingestion_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                merge_apply_status
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false
            OR merge_apply_status
                #>>'{{native_execution_profile,merge_payload_builder}}'
                <> 'c_native_merge_visibility_compact_builder'
            OR (
                merge_apply_status
                #>>'{{semantic_delta_status,native_direct_materialized_current}}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 encoded native merge apply mismatch: %',
                merge_apply_status;
        END IF;

        IF COALESCE(
            merge_apply_status #> '{{metadata,source_batch}}',
            '{{}}'::jsonb
        ) ? 'resolve_batch' THEN
            RAISE EXCEPTION
                'A210 encoded merge metadata recorded late resolve batch: %',
                merge_apply_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int <> 3
            OR (
                debt_status->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 encoded native merge apply debt status mismatch: %',
                debt_status;
        END IF;

        SELECT
            count(*)::int,
            min(doc_ord),
            max(doc_ord),
            min(cardinality(atom_ids)),
            min(cardinality(atom_weights)),
            bool_and(cardinality(atom_ids) = cardinality(atom_weights))
        INTO
            dumped_doc_count,
            dumped_min_doc_ord,
            dumped_max_doc_ord,
            dumped_min_atoms,
            dumped_min_weights,
            dumped_lengths_match
        FROM ii42_evidence_atom_dump_docs(
            ii42_native_semantic_delta_payload(
                ii42_index_native_semantic_delta_load(
                    'docs_direct_a150_idx'::regclass
                )
            )
        );

        IF dumped_doc_count <> 3
            OR dumped_min_doc_ord <> 0
            OR dumped_max_doc_ord <> 2
            OR dumped_min_atoms IS NULL
            OR dumped_min_atoms <= 0
            OR dumped_min_weights IS DISTINCT FROM dumped_min_atoms
            OR dumped_lengths_match IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 encoded native merge doc-vector dump mismatch: %/%/%/%/%/%',
                dumped_doc_count,
                dumped_min_doc_ord,
                dumped_max_doc_ord,
                dumped_min_atoms,
                dumped_min_weights,
                dumped_lengths_match;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass,
            'direct-doc-4',
            'encode',
            NULL::tid,
            'fourth direct semantic sparse atoms',
            NULL,
            '{{"source": "a210-direct-native-maintain-merge"}}'::jsonb
        );

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_merge_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'api_version' <> 'A210'
            OR maintain_status->>'operation' <> 'semantic_debt_maintain'
            OR maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (
                maintain_status->>'maintained'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_append_merge_apply_from_encoded'
            OR (
                apply_status->>'native_doc_map_records'
            )::int <> 4
            OR apply_status#>>'{{native_execution_profile,route}}'
                <> 'plpgsql_native_append_merge_from_encoded'
            OR apply_status#>>'{{native_execution_profile,tail_store_route}}'
                <> 'c_native_semantic_tail_store'
            OR (
                apply_status
                #>>'{{native_execution_profile,payload_rows}}'
            )::int <> 4
            OR (
                apply_status
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false
            OR apply_status
                #>>'{{native_execution_profile,merge_payload_builder}}'
                <> 'c_native_merge_visibility_compact_builder' THEN
            RAISE EXCEPTION
                'A210 direct native maintain merge mismatch: %',
                maintain_status;
        END IF;

        SELECT
            count(*)::int,
            min(doc_ord),
            max(doc_ord),
            min(cardinality(atom_ids)),
            min(cardinality(atom_weights)),
            bool_and(cardinality(atom_ids) = cardinality(atom_weights))
        INTO
            dumped_doc_count,
            dumped_min_doc_ord,
            dumped_max_doc_ord,
            dumped_min_atoms,
            dumped_min_weights,
            dumped_lengths_match
        FROM ii42_evidence_atom_dump_docs(
            ii42_native_semantic_delta_payload(
                ii42_index_native_semantic_delta_load(
                    'docs_direct_a150_idx'::regclass
                )
            )
        );

        IF dumped_doc_count <> 4
            OR dumped_min_doc_ord <> 0
            OR dumped_max_doc_ord <> 3
            OR dumped_min_atoms IS NULL
            OR dumped_min_atoms <= 0
            OR dumped_min_weights IS DISTINCT FROM dumped_min_atoms
            OR dumped_lengths_match IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native maintain merge doc-vector dump mismatch: %/%/%/%/%/%',
                dumped_doc_count,
                dumped_min_doc_ord,
                dumped_max_doc_ord,
                dumped_min_atoms,
                dumped_min_weights,
                dumped_lengths_match;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass,
            'base_doc_ord:0',
            'delete',
            NULL::tid,
            NULL,
            0,
            '{{"source": "a210-direct-native-delete-merge"}}'::jsonb
        );

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_merge_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 0
            OR (maintain_status->>'tombstone_rows')::int <> 1
            OR (
                apply_status->>'native_tombstone_records'
            )::int <> 1
            OR (
                apply_status->>'native_tail_store_status_after'
            ) NOT LIKE '%semantic_tombstone_present=true%'
            OR (
                apply_status->>'native_tombstone_status_after'
            ) NOT LIKE '%present=true%' THEN
            RAISE EXCEPTION
                'A210 direct native delete merge mismatch: %',
                maintain_status;
        END IF;

        SELECT convert_from(
            ii42_index_native_semantic_tombstone_load(
                'docs_direct_a150_idx'::regclass
            ),
            'UTF8'
        )::jsonb
        INTO tombstone_snapshot;

        IF jsonb_array_length(tombstone_snapshot) <> 1
            OR tombstone_snapshot#>>'{{0,doc_key}}' <> 'base_doc_ord:0'
            OR (tombstone_snapshot#>>'{{0,base_doc_ord}}')::int <> 0 THEN
            RAISE EXCEPTION
                'A210 native delete tombstone page snapshot mismatch: %',
                tombstone_snapshot;
        END IF;

        SELECT ii42_generation_cache_state_json(
            'docs_direct_a150_idx'::regclass
        ) INTO cache_state;
        IF cache_state #>> '{{native_semantic_tombstone,present}}' <> 'true'
            OR cache_state #>> '{{native_semantic_tombstone,valid}}'
                <> 'true'
            OR (
                cache_state
                #>> '{{native_semantic_tombstone,record_count}}'
            )::int <> 1 THEN
            RAISE EXCEPTION
                'A210 native delete tombstone cache state mismatch: %',
                cache_state;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO result_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_direct_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            8
        );

        IF array_position(result_keys, 'base_doc_ord:0') IS NOT NULL THEN
            RAISE EXCEPTION
                'A210 native delete tombstone did not suppress base doc: %',
                result_keys;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_direct_a150_idx'::regclass,
            'direct-replace-base-1',
            'replace',
            NULL::tid,
            'replacement direct semantic sparse atoms',
            1,
            '{{"source": "a210-direct-native-replace-merge"}}'::jsonb
        );

        SELECT ii42_model_semantic_debt_maintain(
            'docs_direct_a150_idx'::regclass,
            10
        )
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_merge_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (maintain_status->>'processed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR (maintain_status->>'tombstone_rows')::int <> 1
            OR (
                apply_status->>'native_tombstone_records'
            )::int <> 2
            OR (
                apply_status->>'native_tail_store_status_after'
            ) NOT LIKE '%semantic_tombstone_present=true%'
            OR (
                apply_status->>'native_tombstone_status_after'
            ) NOT LIKE '%present=true%' THEN
            RAISE EXCEPTION
                'A210 direct native replace merge mismatch: %',
                maintain_status;
        END IF;

        SELECT convert_from(
            ii42_index_native_semantic_tombstone_load(
                'docs_direct_a150_idx'::regclass
            ),
            'UTF8'
        )::jsonb
        INTO tombstone_snapshot;

        IF jsonb_array_length(tombstone_snapshot) <> 2
            OR NOT EXISTS (
                SELECT 1
                FROM jsonb_array_elements(tombstone_snapshot) AS entry(value)
                WHERE entry.value->>'doc_key' = 'base_doc_ord:0'
                    AND (entry.value->>'base_doc_ord')::int = 0
            )
            OR NOT EXISTS (
                SELECT 1
                FROM jsonb_array_elements(tombstone_snapshot) AS entry(value)
                WHERE entry.value->>'doc_key' = 'base_doc_ord:1'
                    AND (entry.value->>'base_doc_ord')::int = 1
            ) THEN
            RAISE EXCEPTION
                'A210 native replace tombstone page snapshot mismatch: %',
                tombstone_snapshot;
        END IF;

        SELECT ii42_generation_cache_state_json(
            'docs_direct_a150_idx'::regclass
        ) INTO cache_state;
        IF cache_state #>> '{{native_semantic_tombstone,present}}' <> 'true'
            OR cache_state #>> '{{native_semantic_tombstone,valid}}'
                <> 'true'
            OR (
                cache_state
                #>> '{{native_semantic_tombstone,record_count}}'
            )::int <> 2 THEN
            RAISE EXCEPTION
                'A210 native replace tombstone cache state mismatch: %',
                cache_state;
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO result_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_direct_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            8
        );

        IF array_position(result_keys, 'base_doc_ord:0') IS NOT NULL
            OR array_position(result_keys, 'base_doc_ord:1') IS NOT NULL
            OR array_position(result_keys, 'direct-replace-base-1') IS NULL
        THEN
            RAISE EXCEPTION
                'A210 native replace tombstone/query mismatch: %',
                result_keys;
        END IF;

        ALTER INDEX docs_direct_a150_idx
            SET (auto_rebuild_semantic_pending_docs = 4);

        SELECT ii42_model_semantic_maintenance_plan(
            'docs_direct_a150_idx'::regclass
        )
        INTO maintenance_plan_status;
        SELECT array_agg(value)
        INTO priority_order
        FROM jsonb_array_elements_text(
            maintenance_plan_status#>'{{maintenance_priority,ordering}}'
        ) AS entry(value);

        IF maintenance_plan_status->>'reason'
                <> 'native_semantic_tail_fold_due'
            OR (
                maintenance_plan_status
                ->>'native_semantic_tail_fold_due'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{maintenance_priority,native_semantic_tail_fold}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_tail_fold,due}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_tail_fold,native_doc_map_records}}'
            )::int <> 5
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_tail_fold,semantic_doc_threshold}}'
            )::int <> 4
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_tail_fold,tail_fold_apply_locked_attached}}'
            )::boolean IS DISTINCT FROM true
            OR maintenance_plan_status
                #>>'{{native_semantic_tail_fold,tail_fold_apply_contract}}'
                <> 'A210.native_tail_fold_apply_locked.v1'
            OR maintenance_plan_status
                #>>'{{native_semantic_tail_fold,execution_route}}'
                <> 'ii42_model_semantic_native_tail_fold_apply_locked'
            OR (
                maintenance_plan_status
                #>>'{{native_semantic_tail_fold,single_call_c_index_am_tail_fold_attached}}'
            )::boolean IS DISTINCT FROM false
            OR maintenance_plan_status
                #>>'{{native_semantic_tail_fold,single_call_c_index_am_tail_fold_blocker}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR maintenance_plan_status
                #>>'{{native_semantic_tail_fold,tail_fold_contract_gap}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR maintenance_plan_status
                #>>'{{native_semantic_tail_fold,final_tail_fold_migration_target}}'
                <> 'single_c_index_am_base_native_tombstone_fold' THEN
            RAISE EXCEPTION
                'A210 native semantic tail fold due mismatch: %',
                maintenance_plan_status;
        END IF;
        IF array_position(priority_order, 'native_semantic_tail_fold') IS NULL
            OR array_position(priority_order, 'lexical_delta_publish_due')
                IS NULL
            OR array_position(priority_order, 'covered_delta_fold_due') IS NULL
            OR array_position(priority_order, 'native_semantic_tail_fold')
                > array_position(priority_order, 'lexical_delta_publish_due')
            OR array_position(priority_order, 'native_semantic_tail_fold')
                > array_position(priority_order, 'covered_delta_fold_due') THEN
            RAISE EXCEPTION
                'A210 native tail-fold priority order mismatch: %',
                priority_order;
        END IF;

        PERFORM ii42_index_native_semantic_debt_log_store(
            'docs_direct_a150_idx'::regclass,
            convert_to(
                '[{{"doc_key":"stale-fold-debt-log"}}]',
                'UTF8'
            ),
            1
        );
        SELECT ii42_model_semantic_native_tail_fold_plan(
            'docs_direct_a150_idx'::regclass,
            16
        )
        INTO blocked_tail_fold_plan;

        IF (blocked_tail_fold_plan->>'fold_ready')::boolean IS DISTINCT FROM false
            OR blocked_tail_fold_plan->>'fold_blocker'
                <> 'native_semantic_debt_log_not_converged'
            OR (
                blocked_tail_fold_plan
                ->'native_debt_log_consistency'
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM false
            OR (
                blocked_tail_fold_plan
                #>>'{{native_execution_profile,native_debt_log_consistent}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 stale native debt-log fold blocker mismatch: %',
                blocked_tail_fold_plan;
        END IF;

        PERFORM ii42_model_semantic_debt_sync_configured_native_counters(
            'docs_direct_a150_idx'::regclass
        );

        SELECT ii42_model_semantic_native_tail_fold_plan(
            'docs_direct_a150_idx'::regclass,
            16
        )
        INTO tail_fold_plan;

        IF tail_fold_plan->>'api_version' <> 'A210'
            OR tail_fold_plan->>'operation'
                <> 'semantic_native_tail_fold_plan'
            OR (tail_fold_plan->>'fold_ready')::boolean IS DISTINCT FROM true
            OR tail_fold_plan->>'fold_blocker' <> 'none'
            OR (tail_fold_plan->>'base_rows')::int <> 3
            OR (tail_fold_plan->>'base_rows_kept')::int <> 1
            OR (tail_fold_plan->>'native_rows')::int <> 5
            OR (tail_fold_plan->>'tombstone_rows')::int < 3
            OR (tail_fold_plan->>'payload_rows')::int <> 6
            OR tail_fold_plan->>'payload_format' <> 'EATMH001'
            OR tail_fold_plan->>'payload_validation' NOT LIKE '%valid=true%'
            OR tail_fold_plan#>>'{{native_tail_fold_manifest,format}}'
                <> 'A210.native_tail_fold_manifest.v1'
            OR tail_fold_plan
                #>>'{{native_tail_fold_manifest,manifest_hash_scope}}'
                <> 'A210.native_tail_fold_manifest_without_manifest_sha256'
            OR tail_fold_plan
                #>>'{{native_tail_fold_manifest,manifest_sha256}}'
                IS NULL
            OR (
                tail_fold_plan#>>'{{native_tail_fold_manifest,payload_rows}}'
            )::int <> 6
            OR tail_fold_plan#>>'{{native_tail_fold_manifest,payload_sha256}}'
                <> tail_fold_plan->>'payload_sha256'
            OR tail_fold_plan
                #>>'{{native_tail_fold_manifest,native_tail_bundle_sha256}}'
                IS NULL
            OR tail_fold_plan
                #>>'{{native_tail_fold_manifest,base_generation_profile,payload_format}}'
                <> 'EATMH001'
            OR (
                tail_fold_plan
                #>>'{{native_tail_fold_manifest,base_generation_profile,doc_ids_available}}'
            )::boolean IS DISTINCT FROM true
            OR tail_fold_plan
                #>>'{{native_tail_fold_manifest,native_payload_profile,payload_format}}'
                <> 'EATMH002'
            OR (
                tail_fold_plan
                #>>'{{native_tail_fold_manifest,native_payload_profile,compact}}'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_plan
                #>>'{{native_tail_fold_manifest,native_tail_bundle_bytes}}'
            )::int <= 32
            OR tail_fold_plan#>>'{{native_execution_profile,route}}'
                <> 'plpgsql_native_tail_fold'
            OR tail_fold_plan#>>'{{native_execution_profile,target}}'
                <> 'active_base_generation'
            OR tail_fold_plan#>>'{{native_execution_profile,fold_manifest_format}}'
                <> 'A210.native_tail_fold_manifest.v1'
            OR tail_fold_plan#>>'{{native_execution_profile,fold_manifest_sha256}}'
                <> tail_fold_plan
                    #>>'{{native_tail_fold_manifest,manifest_sha256}}'
            OR tail_fold_plan
                #>>'{{native_execution_profile,fold_input_profile_route}}'
                <> 'c_evidence_atom_profile'
            OR tail_fold_plan
                #>>'{{native_execution_profile,base_generation_profile,payload_format}}'
                <> 'EATMH001'
            OR tail_fold_plan
                #>>'{{native_execution_profile,native_payload_profile,payload_format}}'
                <> 'EATMH002'
            OR (
                tail_fold_plan
                #>>'{{native_execution_profile,payload_rows}}'
            )::int <> 6
            OR (
                tail_fold_plan
                #>>'{{native_execution_profile,heap_scan_required}}'
            )::boolean IS DISTINCT FROM false
            OR (
                tail_fold_plan
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false
            OR (
                tail_fold_plan
                #>>'{{native_execution_profile,legacy_sql_cte_fold_builder_active}}'
            )::boolean IS DISTINCT FROM false
            OR tail_fold_plan
                #>>'{{native_execution_profile,fold_visibility_merge_route}}'
                <> 'c_evidence_atom_fold_generation'
            OR tail_fold_plan
                #>>'{{native_execution_profile,sql_projection_scope}}'
                <> 'jsonb_doc_map_tombstones_to_typed_arrays_only'
            OR tail_fold_plan
                #>>'{{native_execution_profile,fold_payload_builder}}'
                <> 'c_evidence_atom_fold_generation_builder'
            OR tail_fold_plan
                #>>'{{native_execution_profile,tail_payload_load_route}}'
                <> 'c_native_semantic_tail_payload_load'
            OR (
                tail_fold_plan
                #>>'{{native_execution_profile,tail_payload_bundle_bytes}}'
            )::int
                <> (
                    tail_fold_plan
                    #>>'{{native_tail_fold_manifest,native_tail_bundle_bytes}}'
                )::int
            OR tail_fold_plan
                #>>'{{native_execution_profile,tail_payload_bundle_sha256}}'
                <> tail_fold_plan
                    #>>'{{native_tail_fold_manifest,native_tail_bundle_sha256}}'
            OR (
                tail_fold_plan
                ->'native_debt_log_consistency'
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_plan
                #>>'{{native_execution_profile,native_debt_log_consistent}}'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_plan
                #>>'{{native_execution_profile,c_index_am_fold_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                tail_fold_plan
                ->>'single_call_c_index_am_tail_fold_attached'
            )::boolean IS DISTINCT FROM false
            OR tail_fold_plan->>'single_call_c_index_am_tail_fold_blocker'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR tail_fold_plan->>'tail_fold_contract_gap'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR tail_fold_plan->>'final_tail_fold_migration_target'
                <> 'single_c_index_am_base_native_tombstone_fold'
            OR (
                tail_fold_plan
                #>>'{{native_execution_profile,single_call_c_index_am_tail_fold_attached}}'
            )::boolean IS DISTINCT FROM false
            OR tail_fold_plan
                #>>'{{native_execution_profile,single_call_c_index_am_tail_fold_blocker}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR tail_fold_plan
                #>>'{{native_execution_profile,tail_fold_contract_gap}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR tail_fold_plan
                #>>'{{native_execution_profile,final_tail_fold_migration_target}}'
                <> 'single_c_index_am_base_native_tombstone_fold'
            OR tail_fold_plan
                #>>'{{native_execution_profile,next_c_migration_step}}'
                <> 'single_call_c_index_am_base_native_tombstone_fold'
        THEN
            RAISE EXCEPTION
                'A210 native semantic tail fold plan mismatch: %',
                tail_fold_plan;
        END IF;

        tail_fold_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_tail_fold(
                'docs_direct_a150_idx'::regclass,
                16
            );
        EXCEPTION WHEN others THEN
            tail_fold_guard_error := SQLERRM;
        END;

        IF tail_fold_guard_error
            <> 'ii42 native semantic tail fold requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 native tail-fold mutator did not enforce lock: %',
                tail_fold_guard_error;
        END IF;

        tail_fold_guard_error := NULL;
        BEGIN
            PERFORM ii42_model_semantic_native_tail_fold_apply_locked(
                'docs_direct_a150_idx'::regclass,
                16
            );
        EXCEPTION WHEN others THEN
            tail_fold_guard_error := SQLERRM;
        END;

        IF tail_fold_guard_error
            <> 'ii42 native semantic tail fold locked apply requires caller-owned maintenance lock'
        THEN
            RAISE EXCEPTION
                'A210 locked native tail fold did not enforce lock: %',
                tail_fold_guard_error;
        END IF;

        ALTER INDEX docs_direct_a150_idx SET (auto_rebuild_threshold = 1);
        INSERT INTO docs_direct (body)
        VALUES ('lexical rebuild pressure while native semantic tail folds')
        RETURNING ctid INTO lexical_pressure_ctid;

        SELECT doc_key
        INTO lexical_pressure_doc_key
        FROM a150.semantic_debt
        WHERE index_oid = 'docs_direct_a150_idx'::regclass
            AND heap_tid = lexical_pressure_ctid
            AND operation = 'encode'
            AND state = 'pending'
        ORDER BY updated_at DESC
        LIMIT 1;

        IF lexical_pressure_doc_key IS NOT NULL THEN
            SELECT ii42_model_semantic_debt_resolve(
                'a150.semantic_debt'::regclass,
                'docs_direct_a150_idx'::regclass,
                lexical_pressure_doc_key,
                'cleared',
                NULL,
                '{{"worker": "a210-tail-fold-lexical-pressure"}}'::jsonb
            )
            INTO dml_cleanup_status;

            IF (dml_cleanup_status->>'rows_affected')::int <> 1 THEN
                RAISE EXCEPTION
                    'A210 tail-fold lexical pressure cleanup mismatch: %',
                    dml_cleanup_status;
            END IF;
        END IF;

        SELECT ii42_index_try_maintain('docs_direct_a150_idx'::regclass)
        INTO tail_fold_try_result;

        IF tail_fold_try_result LIKE '%reason=online_rebuild%'
            OR tail_fold_try_result LIKE '%mode=online%' THEN
            RAISE EXCEPTION
                'A210 try-maintain let lexical rebuild overtake native tail fold: %',
                tail_fold_try_result;
        END IF;

        tail_fold_result := tail_fold_try_result::jsonb;

        IF tail_fold_result->>'operation'
                = 'semantic_native_posting_writer_apply_locked' THEN
            IF tail_fold_result->>'reason'
                    <> 'native_semantic_tail_fold_converged'
                OR (tail_fold_result->>'applied')::boolean
                    IS DISTINCT FROM true
                OR tail_fold_result->>'semantic_posting_materialization_route'
                    <> 'native_semantic_tail_fold'
                OR tail_fold_result->>'maintenance_lock_source'
                    <> 'caller_owned_maintenance_lock'
                OR (
                    tail_fold_result
                    ->>'lock_owned_native_page_validation_checked'
                )::boolean IS DISTINCT FROM true
                OR tail_fold_result
                    ->>'lock_owned_native_page_validation_source'
                    <> 'ii42_generation_cache_state_json_after_lock_owned_apply'
                OR (
                    tail_fold_result
                    ->>'lock_owned_native_semantic_delta_valid'
                )::boolean IS DISTINCT FROM true
                OR (
                    tail_fold_result
                    #>>'{{lock_owned_native_page_validation,native_semantic_delta,valid}}'
                )::boolean IS DISTINCT FROM true
                OR (
                    tail_fold_result
                    ->>'single_call_c_index_am_posting_writer_attached'
                )::boolean IS DISTINCT FROM false
                OR tail_fold_result->'maintain_result' IS NULL THEN
                RAISE EXCEPTION
                    'A210 try-maintain native-priority writer shape mismatch: %',
                    tail_fold_result;
            END IF;

            tail_fold_result :=
                tail_fold_result->'maintain_result'
                || jsonb_build_object(
                    'maintenance_lock_acquired',
                        (
                            tail_fold_result
                            ->>'maintenance_lock_acquired'
                        )::boolean,
                    'maintenance_lock_source',
                        tail_fold_result->>'maintenance_lock_source',
                    'semantic_delta_materialization_source',
                        tail_fold_result
                        ->>'semantic_posting_materialization_route'
                );
        END IF;

        IF tail_fold_result->>'api_version' <> 'A210'
            OR tail_fold_result->>'operation' <> 'semantic_debt_maintain'
            OR tail_fold_result->>'reason'
                <> 'native_semantic_tail_fold_converged'
            OR (
                tail_fold_result->>'native_tail_fold_used'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result->>'maintenance_lock_acquired'
            )::boolean IS DISTINCT FROM true
            OR tail_fold_result->>'maintenance_lock_source'
                NOT IN (
                    'ii42_index_try_maintenance_lock',
                    'caller_owned_maintenance_lock'
                )
            OR tail_fold_result->>'semantic_delta_materialization_source'
                <> 'native_semantic_tail_fold'
            OR (
                tail_fold_result->>'native_semantic_delta_cleared_after_publish'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'operation'
            ) <> 'semantic_native_tail_fold'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'applied'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'fold_blocker'
            ) <> 'none'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'tail_fold_entrypoint'
            ) <> 'c_spi_native_tail_fold_apply_locked'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'tail_fold_contract_version'
            ) <> 'A210.native_tail_fold_apply_locked.v1'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'caller_must_hold_maintenance_lock'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'single_call_c_spi_native_tail_fold_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'single_call_c_index_am_tail_fold_attached'
            )::boolean IS DISTINCT FROM false
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'single_call_c_index_am_tail_fold_blocker'
            ) <> 'single_call_c_index_am_tail_fold_not_attached'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'tail_fold_contract_gap'
            ) <> 'single_call_c_index_am_tail_fold_not_attached'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'final_tail_fold_migration_target'
            ) <> 'single_c_index_am_base_native_tombstone_fold'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'current_orchestration'
            ) <> 'c_spi_native_tail_fold_apply_over_c_primitives'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'target_orchestration'
            ) <> 'single_c_index_am_tail_fold'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'before_fold_ready'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'before_fold_blocker'
            ) <> 'none'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{manifest_status_after,manifest_valid}}'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{manifest_status_after,validation_reason}}'
            ) <> 'ok'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'base_rows_kept'
            )::int <> 1
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'native_rows'
            )::int <> 5
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'payload_rows'
            )::int <> 6
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{native_tail_fold_manifest,format}}'
            ) <> 'A210.native_tail_fold_manifest.v1'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{native_tail_fold_manifest,manifest_hash_scope}}'
            ) <> 'A210.native_tail_fold_manifest_without_manifest_sha256'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{native_tail_fold_manifest,manifest_sha256}}'
            ) IS NULL
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{native_tail_fold_manifest,payload_rows}}'
            )::int <> 6
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{native_tail_fold_manifest,payload_sha256}}'
            ) <> (
                tail_fold_result->'native_tail_fold_apply'
                ->>'payload_sha256'
            )
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{native_tail_fold_manifest,base_generation_profile,payload_format}}'
            ) <> 'EATMH001'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{native_tail_fold_manifest,native_payload_profile,payload_format}}'
            ) <> 'EATMH002'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{metadata,native_tail_fold_manifest,format}}'
            ) <> 'A210.native_tail_fold_manifest.v1'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'native_status_after'
            )
                NOT LIKE '%present=false%'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'native_tail_clear_route'
            ) <> 'c_native_semantic_tail_clear_via_model_generation_upsert'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'native_tombstone_status_after'
            )
                NOT LIKE '%present=false%'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'native_debt_log_status_after'
            )
                NOT LIKE '%present=false%'
            OR (
                tail_fold_result->'native_tail_fold_apply'
                ->>'debt_rows_deleted'
            )::int <= 0
            OR tail_fold_result#>>'{{native_execution_profile,route}}'
                <> 'plpgsql_native_tail_fold'
            OR tail_fold_result
                #>>'{{native_execution_profile,tail_payload_load_route}}'
                <> 'c_native_semantic_tail_payload_load'
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,tail_payload_bundle_bytes}}'
            )::int <= 32
            OR tail_fold_result
                #>>'{{native_execution_profile,tail_payload_bundle_sha256}}'
                IS NULL
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,payload_rows}}'
            )::int <> 6
            OR (
                tail_fold_result
                ->'native_tail_fold_apply'
                ->'native_debt_log_consistency_before'
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,native_debt_log_consistent}}'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,fold_manifest_format}}'
            ) <> 'A210.native_tail_fold_manifest.v1'
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,fold_manifest_sha256}}'
            ) <> (
                tail_fold_result->'native_tail_fold_apply'
                #>>'{{native_tail_fold_manifest,manifest_sha256}}'
            )
            OR tail_fold_result
                #>>'{{native_execution_profile,fold_input_profile_route}}'
                <> 'c_evidence_atom_profile'
            OR tail_fold_result
                #>>'{{native_execution_profile,base_generation_profile,payload_format}}'
                <> 'EATMH001'
            OR tail_fold_result
                #>>'{{native_execution_profile,native_payload_profile,payload_format}}'
                <> 'EATMH002'
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,uses_sql_temp_tables}}'
            )::boolean IS DISTINCT FROM false
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,legacy_sql_cte_fold_builder_active}}'
            )::boolean IS DISTINCT FROM false
            OR tail_fold_result
                #>>'{{native_execution_profile,fold_visibility_merge_route}}'
                <> 'c_evidence_atom_fold_generation'
            OR tail_fold_result
                #>>'{{native_execution_profile,sql_projection_scope}}'
                <> 'jsonb_doc_map_tombstones_to_typed_arrays_only'
            OR tail_fold_result
                #>>'{{native_execution_profile,fold_payload_builder}}'
                <> 'c_evidence_atom_fold_generation_builder'
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,c_index_am_fold_attached}}'
            )::boolean IS DISTINCT FROM false
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,single_call_c_index_am_tail_fold_attached}}'
            )::boolean IS DISTINCT FROM false
            OR tail_fold_result
                #>>'{{native_execution_profile,single_call_c_index_am_tail_fold_blocker}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR tail_fold_result
                #>>'{{native_execution_profile,tail_fold_contract_gap}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR tail_fold_result
                #>>'{{native_execution_profile,final_tail_fold_migration_target}}'
                <> 'single_c_index_am_base_native_tombstone_fold'
            OR tail_fold_result
                #>>'{{native_execution_profile,next_c_migration_step}}'
                <> 'single_call_c_index_am_base_native_tombstone_fold'
            OR (
                tail_fold_result
                #>>'{{native_execution_profile,tail_clear_route}}'
            ) <> 'c_native_semantic_tail_clear_via_model_generation_upsert'
        THEN
            RAISE EXCEPTION
                'A210 native semantic tail fold apply mismatch: %',
                tail_fold_result;
        END IF;

        SELECT metadata
        INTO folded_metadata
        FROM a150.generations
        WHERE generation_id = 'direct_generation';

        IF folded_metadata->'native_tail_fold_manifest'
            IS DISTINCT FROM tail_fold_result->'native_tail_fold_apply'
                ->'native_tail_fold_manifest' THEN
            RAISE EXCEPTION
                'A210 folded generation manifest mismatch: % / %',
                folded_metadata,
                tail_fold_result->'native_tail_fold_apply';
        END IF;

        SELECT ii42_model_semantic_native_tail_fold_manifest_status(
            'docs_direct_a150_idx'::regclass
        )
        INTO tail_fold_manifest_status;

        IF (
                tail_fold_manifest_status->>'manifest_valid'
            )::boolean IS DISTINCT FROM true
            OR tail_fold_manifest_status->>'validation_reason' <> 'ok'
            OR (
                tail_fold_manifest_status->>'manifest_hash_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_manifest_status->>'payload_hash_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_manifest_status->>'payload_bytes_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_manifest_status->>'payload_rows_valid'
            )::boolean IS DISTINCT FROM true
            OR (
                tail_fold_manifest_status->>'payload_validation_valid'
            )::boolean IS DISTINCT FROM true
            OR tail_fold_manifest_status->>'manifest_sha256'
                <> tail_fold_result->'native_tail_fold_apply'
                    #>>'{{native_tail_fold_manifest,manifest_sha256}}'
            OR tail_fold_manifest_status->>'payload_sha256'
                <> tail_fold_result->'native_tail_fold_apply'
                    ->>'payload_sha256'
            OR (
                tail_fold_manifest_status
                #>>'{{payload_profile,doc_count}}'
            )::int <> 6 THEN
            RAISE EXCEPTION
                'A210 folded generation manifest status mismatch: %',
                tail_fold_manifest_status;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_direct_a150_idx'::regclass
        )
        INTO maintenance_plan_status;

        IF (
                maintenance_plan_status
                #>>'{{maintenance,folded_native_base_manifest_valid}}'
            )::boolean IS DISTINCT FROM true
            OR (
                maintenance_plan_status
                #>>'{{maintenance,folded_native_base_manifest_present}}'
            )::boolean IS DISTINCT FROM true
            OR maintenance_plan_status
                #>>'{{maintenance,folded_native_base_manifest_validation_reason}}'
                <> 'ok'
            OR maintenance_plan_status
                #>>'{{maintenance,folded_native_base_manifest_status,manifest_sha256}}'
                <> tail_fold_manifest_status->>'manifest_sha256'
            OR maintenance_plan_status
                #>>'{{shared_holder_readiness,folded_native_base_manifest_valid}}'
                <> 'true'
            OR maintenance_plan_status
                #>>'{{segments,base_segment,folded_native_base_manifest_valid}}'
                <> 'true'
            OR (
                maintenance_plan_status
                #>>'{{maintenance,native_semantic_final_c_index_am_tail_fold_attached}}'
            )::boolean IS DISTINCT FROM false
            OR maintenance_plan_status
                #>>'{{maintenance,native_semantic_final_c_index_am_tail_fold_blocker}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR maintenance_plan_status
                #>>'{{maintenance,native_semantic_tail_fold_contract_gap}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR maintenance_plan_status
                #>>'{{shared_holder_readiness,native_semantic_final_c_index_am_tail_fold_blocker}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
            OR maintenance_plan_status
                #>>'{{segments,delta_segment,native_semantic_tail_fold_contract_gap}}'
                <> 'single_call_c_index_am_tail_fold_not_attached'
        THEN
            RAISE EXCEPTION
                'A210 folded manifest not surfaced in maintenance status: %',
                maintenance_plan_status;
        END IF;

        SELECT array_agg(doc_id ORDER BY doc_ord)
        INTO folded_doc_ids
        FROM ii42_evidence_atom_dump_docs_with_ids((
            SELECT generation
            FROM a150.generations
            WHERE generation_id = 'direct_generation'
        ));

        IF array_position(folded_doc_ids, 'direct-doc') IS NULL
            OR array_position(folded_doc_ids, 'direct-doc-2') IS NULL
            OR array_position(folded_doc_ids, 'direct-doc-3') IS NULL
            OR array_position(folded_doc_ids, 'direct-doc-4') IS NULL
            OR array_position(folded_doc_ids, 'direct-replace-base-1') IS NULL
            OR array_position(folded_doc_ids, 'doc-c') IS NULL
            OR array_position(folded_doc_ids, 'doc-a') IS NOT NULL
            OR array_position(folded_doc_ids, 'doc-b') IS NOT NULL THEN
            RAISE EXCEPTION
                'A210 native semantic tail fold doc ids mismatch: %',
                folded_doc_ids;
        END IF;

        SELECT ii42_sae_shared_resident_available()
        INTO shared_holder_available;

        PERFORM ii42_sae_generation_cache_clear();

        SELECT ii42_sae_generation_publish_shared(
            'a150.generations'::regclass,
            'direct_generation',
            'evidence_atom'
        )
        INTO shared_resident_published;

        IF shared_holder_available
            AND shared_resident_published IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 folded EATMH001 shared-resident publish failed';
        END IF;

        SELECT array_agg(doc_id ORDER BY rank)
        INTO folded_query_doc_ids
        FROM ii42_evidence_atom_query_by_id_with_ids(
            'a150.generations'::regclass,
            'direct_generation',
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            8
        );

        IF array_position(folded_query_doc_ids, 'direct-doc') IS NULL
            OR array_position(folded_query_doc_ids, 'direct-doc-2') IS NULL
            OR array_position(folded_query_doc_ids, 'direct-doc-4') IS NULL
            OR array_position(
                folded_query_doc_ids,
                'direct-replace-base-1'
            ) IS NULL
        THEN
            RAISE EXCEPTION
                'A210 folded EATMH001 with-id query mismatch: %',
                folded_query_doc_ids;
        END IF;

        SELECT count(*)
        INTO folded_cache_rows
        FROM ii42_sae_generation_cache_state()
        WHERE relation_oid = 'a150.generations'::regclass::oid
          AND generation_id = 'direct_generation'
          AND payload_kind = 'evidence_atom';

        IF shared_resident_published
            AND folded_cache_rows IS DISTINCT FROM 0 THEN
            RAISE EXCEPTION
                'A210 folded EATMH001 shared query rebuilt cache rows=%',
                folded_cache_rows;
        ELSIF NOT shared_resident_published
            AND folded_cache_rows < 1 THEN
            RAISE EXCEPTION
                'A210 folded EATMH001 fallback query did not build cache';
        END IF;

        SELECT array_agg(doc_key ORDER BY rank)
        INTO result_keys
        FROM ii42_model_mutable_query_atoms(
            'docs_direct_a150_idx'::regclass,
            'a150.mutable_overlay'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            8
        );

        IF array_position(result_keys, 'base_doc_ord:0') IS NOT NULL
            OR array_position(result_keys, 'base_doc_ord:1') IS NOT NULL
            OR array_position(result_keys, 'direct-doc') IS NULL
            OR array_position(result_keys, 'direct-doc-2') IS NULL
            OR array_position(result_keys, 'direct-doc-4') IS NULL
            OR array_position(result_keys, 'direct-replace-base-1') IS NULL
        THEN
            RAISE EXCEPTION
                'A210 native semantic tail fold query mismatch: %',
                result_keys;
        END IF;
    END;
    $$;
    '''


def a200e_semantic_hardening_sql() -> str:
    return '''
    ALTER INDEX docs_a170_idx SET (
        semantic_overlay_table = 'a150.mutable_overlay',
        semantic_debt_table = 'a150.semantic_debt',
        semantic_maintenance_max_rows = 2,
        auto_rebuild_semantic_pending_docs = 2,
        auto_rebuild_semantic_delta_bytes = 128,
        native_semantic_delta_maintenance = true,
        consistency = 'eventual'
    );

    DO $$
    DECLARE
        plan_status jsonb;
        maintain_status jsonb;
        apply_status jsonb;
        debt_status jsonb;
        debt_log_consistency jsonb;
        overlay_status jsonb;
        semantic_delta_status jsonb;
        initial_delta_rows int;
        failed_overlay_status jsonb;
        due_index regclass;
        due_result text;
    BEGIN
        PERFORM ii42_index_native_semantic_debt_log_store(
            'docs_a150_idx'::regclass,
            convert_to(
                jsonb_build_object(
                    'api_version',
                    'A210',
                    'kind',
                    'semantic_debt_log_snapshot',
                    'index_oid',
                    '0',
                    'index_name',
                    'docs_a150_idx',
                    'debt_table',
                    'a150.semantic_debt',
                    'generation_id',
                    ii42_model_mutable_semantic_delta_generation_id(
                        'docs_a150_idx'::regclass
                    ),
                    'pending_total_tuples',
                    0,
                    'pending_encode_tuples',
                    0,
                    'pending_replace_tuples',
                    0,
                    'pending_delete_tuples',
                    0,
                    'pending_encode_bytes_estimate',
                    0,
                    'failed_tuples',
                    0,
                    'rows',
                    '[]'::jsonb
                )::text,
                'UTF8'
            ),
            0
        );

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a170_idx'::regclass,
            'a210-priority-pending-doc',
            'encode',
            NULL::tid,
            'ordinary semantic pending debt should rank after native repair',
            NULL,
            '{"source": "a210-native-repair-priority"}'::jsonb
        );

        SELECT index_oid, result
        INTO due_index, due_result
        FROM ii42_index_maintain_due(1)
        LIMIT 1;

        IF due_index IS DISTINCT FROM 'docs_a150_idx'::regclass
            OR due_result IS NULL
            OR due_result NOT LIKE '%reason=semantic_delta%'
            OR due_result LIKE '%semantic_delta_no_progress%'
            OR due_result LIKE '%semantic_delta_error%' THEN
            RAISE EXCEPTION
                'A210 native debt-log repair priority mismatch: index=% result=%',
                due_index,
                due_result;
        END IF;

        SELECT ii42_model_semantic_debt_native_log_consistency(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_log_consistency;

        IF (
            debt_log_consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean IS DISTINCT FROM true
            OR (
                debt_log_consistency->>'native_semantic_debt_log_present'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A210 native repair priority left stale log: %',
                debt_log_consistency;
        END IF;

        SELECT ii42_model_semantic_debt_resolve(
            'a150.semantic_debt'::regclass,
            'docs_a170_idx'::regclass,
            'a210-priority-pending-doc',
            'cleared',
            NULL,
            '{"source": "a210-native-repair-priority-cleanup"}'::jsonb
        )
        INTO maintain_status;

        IF (maintain_status->>'rows_affected')::int <> 1 THEN
            RAISE EXCEPTION
                'A210 native repair priority cleanup mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO overlay_status;
        initial_delta_rows := (overlay_status->>'delta_rows')::int;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'a200e-doc-1',
            'encode',
            NULL::tid,
            'semantic maintenance threshold document one',
            NULL,
            '{"source": "a200e-threshold"}'::jsonb
        );
        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'a200e-doc-2',
            'encode',
            NULL::tid,
            'semantic maintenance threshold document two',
            NULL,
            '{"source": "a200e-threshold"}'::jsonb
        );

        SELECT ii42_model_semantic_maintenance_plan(
            'docs_a150_idx'::regclass
        )
        INTO plan_status;

        IF plan_status->>'api_version' <> 'A200e'
            OR (plan_status->>'maintenance_due')::boolean
                IS DISTINCT FROM true
            OR (plan_status->>'urgent_due')::boolean
                IS DISTINCT FROM true
            OR (plan_status->>'worker_batch_rows')::int <> 2
            OR (
                plan_status#>>'{thresholds,semantic_maintenance_max_rows}'
            )::int <> 2
            OR (
                plan_status#>>'{thresholds,auto_rebuild_semantic_pending_docs}'
            )::int <> 2
            OR (
                plan_status#>>'{thresholds,auto_rebuild_semantic_delta_bytes}'
            )::int <> 128
            OR (
                plan_status#>>'{hardening,wal_backed_debt_table}'
            )::boolean IS DISTINCT FROM true
            OR (
                plan_status#>>'{hardening,wal_backed_overlay_table}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200e semantic maintenance plan mismatch: %',
                plan_status;
        END IF;

        SELECT ii42_model_semantic_debt_maintain('docs_a150_idx'::regclass)
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_merge_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'api_version' <> 'A210'
            OR maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (maintain_status->>'effective_max_rows')::int <> 2
            OR (maintain_status->>'processed_rows')::int <> 2
            OR (maintain_status->>'encoded_rows')::int <> 2
            OR (maintain_status->>'failed_rows')::int <> 0
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_append_merge_apply_from_encoded'
            OR (
                maintain_status->>'native_semantic_delta_present_after_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200e derived batch maintain mismatch: %',
                maintain_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass,
            'base_doc_ord:1',
            'delete',
            NULL::tid,
            NULL,
            1,
            '{"source": "a200e-delete"}'::jsonb
        );

        SELECT ii42_model_semantic_debt_maintain('docs_a150_idx'::regclass)
        INTO maintain_status;

        apply_status := COALESCE(
            maintain_status->'direct_merge_apply',
            maintain_status->'semantic_delta_publish'
        );

        IF maintain_status->>'reason'
                <> 'native_append_merge_apply_from_encoded_converged'
            OR (maintain_status->>'tombstone_rows')::int <> 1
            OR (
                maintain_status->>'native_posting_writer_route_used'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_attempted'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_posting_writer_encoded_data_plane_used'
            )::boolean IS DISTINCT FROM true
            OR (
                apply_status->>'native_tombstone_records'
            )::int <> 1
            OR maintain_status->>'semantic_delta_materialization_source'
                <> 'native_semantic_append_merge_apply_from_encoded'
            OR (
                maintain_status->>'native_semantic_delta_present_after_publish'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200e delete tombstone mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO overlay_status;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;

        IF (overlay_status->>'delta_rows')::int <> initial_delta_rows
            OR (overlay_status->>'tombstone_rows')::int <> 2
            OR (
                semantic_delta_status->>'native_direct_materialized_current'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'foreground_uses_native_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR (
                semantic_delta_status->>'native_tombstone_records'
            )::int <> 1 THEN
            RAISE EXCEPTION
                'A200e native direct state mismatch before vacuum: overlay=% status=%',
                overlay_status,
                semantic_delta_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'a150.semantic_debt'::regclass,
            'docs_a170_idx'::regclass,
            'a200e-runtime-fail',
            'encode',
            NULL::tid,
            'runtime failure should not publish overlay delta',
            NULL,
            '{"source": "a200e-failure"}'::jsonb
        );

        SELECT ii42_model_semantic_debt_maintain('docs_a170_idx'::regclass)
        INTO maintain_status;

        IF (maintain_status->>'failed_rows')::int <> 1
            OR (maintain_status->>'encoded_rows')::int <> 0
            OR maintain_status->>'reason' <> 'all_failed'
            OR (
                maintain_status->>'native_only_semantic_delta'
            )::boolean IS DISTINCT FROM true
            OR maintain_status->>'semantic_debt_input_source'
                <> 'native_semantic_debt_log_batch_state'
            OR (
                maintain_status->>'native_semantic_debt_log_records_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_semantic_debt_log_batch_state_consumed'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status
                ->>'native_maintenance_batch_state_refreshed_before_apply'
            )::boolean IS DISTINCT FROM true
            OR (
                maintain_status->>'semantic_delta_native_publish_attempted'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'A200e failure-safe maintain mismatch: %',
                maintain_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a170_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'failed_tuples')::int <> 1
            OR (debt_status->>'pending_total_tuples')::int <> 0
            OR NULLIF(
                debt_status->>'last_semantic_encode_error',
                ''
            ) IS NULL
            OR (
                debt_status
                ->>'native_semantic_debt_counter_mirror_consistent'
            )::boolean IS DISTINCT FROM true
            OR (
                debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A200e native failure accounting debt mismatch: %',
                debt_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_a170_idx'::regclass
        )
        INTO failed_overlay_status;

        IF (failed_overlay_status->>'delta_rows')::int <> 0 THEN
            RAISE EXCEPTION 'A200e failed encode polluted overlay: %',
                failed_overlay_status;
        END IF;
    END;
    $$;

    VACUUM a150.mutable_overlay;
    VACUUM a150.semantic_debt;

    DO $$
    DECLARE
        plan_status jsonb;
        overlay_status jsonb;
        debt_status jsonb;
    BEGIN
        SELECT ii42_model_semantic_maintenance_plan(
            'docs_a150_idx'::regclass
        )
        INTO plan_status;

        IF (
            plan_status#>>'{hardening,vacuum_safe_overlay_contract}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200e vacuum-safe plan mismatch: %',
                plan_status;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO overlay_status;

        IF (overlay_status->>'tombstone_rows')::int < 2 THEN
            RAISE EXCEPTION 'A200e tombstone lost after vacuum: %',
                overlay_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a170_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'failed_tuples')::int <> 1
            OR (debt_status->>'pending_total_tuples')::int <> 0 THEN
            RAISE EXCEPTION 'A200e failed debt status changed after vacuum: %',
                debt_status;
        END IF;
    END;
    $$;
    '''


def a200f_mutable_compaction_sql() -> str:
    return '''
    DO $$
    DECLARE
        bridge_status jsonb;
        debt_status jsonb;
        plan_status jsonb;
        finalize_status jsonb;
        active_overlay_before int;
        active_overlay_after int;
        retired_overlay_count int;
        retired_debt_count int;
        native_status text;
        semantic_delta_status jsonb;
    BEGIN
        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO plan_status;
        active_overlay_before := (plan_status->>'delta_rows')::int;

        SELECT ii42_model_semantic_debt_record_index(
            'docs_a150_idx'::regclass,
            'a200f-bridge-doc',
            'encode',
            NULL::tid,
            'semantic sparse atoms',
            NULL,
            '{"source": "a200f-bridge"}'::jsonb
        )
        INTO bridge_status;

        IF bridge_status->>'api_version' <> 'A200f'
            OR (
                bridge_status->>'foreground_dml_bridge'
            )::boolean IS DISTINCT FROM true
            OR bridge_status->>'configured_debt_table'
                <> 'a150.semantic_debt'
            OR (
                bridge_status
                #>>'{native_counter_sync,sql_ledger_authoritative}'
            )::boolean IS DISTINCT FROM true
            OR (
                bridge_status
                #>>'{native_counter_sync,native_semantic_debt_log_synced}'
            )::boolean IS DISTINCT FROM false
            OR (
                bridge_status
                #>>'{native_counter_sync,sync_deferred}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200f configured debt bridge mismatch: %',
                bridge_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (debt_status->>'pending_total_tuples')::int < 1 THEN
            RAISE EXCEPTION 'A200f bridge did not add semantic debt: %',
                debt_status;
        END IF;

        PERFORM ii42_model_semantic_debt_maintain('docs_a150_idx'::regclass);

        SELECT ii42_model_mutable_compaction_plan('docs_a150_idx'::regclass)
        INTO plan_status;

        IF plan_status->>'api_version' <> 'A200f'
            OR (
                plan_status->>'configured_foreground_debt_bridge'
            )::boolean IS DISTINCT FROM true
            OR (
                plan_status->>'native_index_am_semantic_pages_attached'
            )::boolean IS DISTINCT FROM true
            OR (
                plan_status->>'finalize_clears_orphan_native_semantic_tail'
            )::boolean IS DISTINCT FROM true
            OR (
                plan_status->>'retired_generation_finalizer_available'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200f compaction plan mismatch: %',
                plan_status;
        END IF;

        ALTER INDEX docs_a150_idx SET (
            generation_id = 'a200f_retired_generation'
        );

        PERFORM ii42_model_mutable_delta_upsert(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass,
            'a200f-retired-delta',
            ARRAY[0, 1]::int4[],
            ARRAY[1.0, 1.0]::real[],
            NULL::tid,
            ARRAY[1, 1]::int2[],
            '{"source": "a200f-retired"}'::jsonb
        );

        PERFORM ii42_model_semantic_debt_record_index(
            'docs_a150_idx'::regclass,
            'a200f-retired-debt',
            'encode',
            NULL::tid,
            'retired generation debt',
            NULL,
            '{"source": "a200f-retired"}'::jsonb
        );

        ALTER INDEX docs_a150_idx SET (generation_id = 'smoke_generation');
        PERFORM ii42_index_native_semantic_debt_set(
            'docs_a150_idx'::regclass,
            9,
            0,
            0,
            0,
            0
        );

        SELECT ii42_model_mutable_compaction_finalize(
            'docs_a150_idx'::regclass,
            'a200f_retired_generation',
            '{"source": "a200f-smoke"}'::jsonb
        )
        INTO finalize_status;

        IF finalize_status->>'api_version' <> 'A200f'
            OR (finalize_status->>'overlay_rows_deleted')::int <> 1
            OR (finalize_status->>'debt_rows_deleted')::int <> 1
            OR (
                finalize_status->>'active_generation_preserved'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A200f compaction finalize mismatch: %',
                finalize_status;
        END IF;
        IF (
            finalize_status
            #>>'{native_counter_sync,native_semantic_debt_counter_mirror_attached}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'A210 finalize native counter sync missing: %',
                finalize_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;

        IF (
            debt_status->>'native_semantic_debt_counter_mirror_consistent'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 finalizer left native semantic debt counters stale: %',
                debt_status;
        END IF;

        SELECT count(*)
        INTO retired_overlay_count
        FROM a150.mutable_overlay
        WHERE generation_id = 'a200f_retired_generation';

        SELECT count(*)
        INTO retired_debt_count
        FROM a150.semantic_debt
        WHERE generation_id = 'a200f_retired_generation';

        IF retired_overlay_count <> 0 OR retired_debt_count <> 0 THEN
            RAISE EXCEPTION
                'A200f retired generation cleanup mismatch: overlay %, debt %',
                retired_overlay_count,
                retired_debt_count;
        END IF;

        SELECT ii42_model_mutable_overlay_status(
            'a150.mutable_overlay'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO plan_status;
        active_overlay_after := (plan_status->>'delta_rows')::int;

        IF active_overlay_after < active_overlay_before THEN
            RAISE EXCEPTION 'A200f finalizer removed active overlay rows: %',
                plan_status;
        END IF;

        PERFORM ii42_model_mutable_semantic_delta_publish(
            'docs_a150_idx'::regclass
        );
        SELECT ii42_index_native_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO native_status;
        IF native_status NOT LIKE '%present=true%' THEN
            RAISE EXCEPTION
                'A200g native semantic tail was not present before finalize: %',
                native_status;
        END IF;

        ALTER INDEX docs_a150_idx SET (
            generation_id = 'a200f_empty_active_generation'
        );

        SELECT ii42_model_mutable_compaction_finalize(
            'docs_a150_idx'::regclass,
            'a200f_retired_generation',
            '{"source": "a200g-native-finalize-smoke"}'::jsonb
        )
        INTO finalize_status;

        IF (
            finalize_status->>'native_semantic_tail_cleared'
        )::boolean IS DISTINCT FROM true
            OR (
                COALESCE(
                    finalize_status
                    #>>'{semantic_delta_finalize,native_semantic_status}',
                    ''
                )
            ) NOT LIKE '%present=false%' THEN
            RAISE EXCEPTION
                'A200g finalizer did not clear orphan native semantic tail: %',
                finalize_status;
        END IF;
        IF (
            finalize_status
            #>>'{native_counter_sync,native_semantic_debt_counter_mirror_attached}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'A210 native-tail finalizer native counter sync missing: %',
                finalize_status;
        END IF;

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO semantic_delta_status;
        IF (
            semantic_delta_status->>'native_semantic_delta_present'
        )::boolean IS DISTINCT FROM false
            OR (
                semantic_delta_status->>'native_semantic_delta_clear_due'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION
                'A200g native semantic tail remained after finalize: %',
                semantic_delta_status;
        END IF;

        ALTER INDEX docs_a150_idx SET (generation_id = 'smoke_generation');
        PERFORM ii42_model_mutable_semantic_delta_publish(
            'docs_a150_idx'::regclass
        );
    END;
    $$;
    '''


def a160_generation_delete_sql() -> str:
    builder_expr = a160_builder_expr()
    return f'''
    DO $$
    DECLARE
        deleted boolean;
        status jsonb;
        semantic_delta_generation_id text;
        semantic_delta_rows int;
        native_status text;
        native_debt_log_status text;
        native_tombstone_status text;
        debt_status jsonb;
    BEGIN
        semantic_delta_generation_id :=
            ii42_model_mutable_semantic_delta_generation_id(
                'docs_a150_idx'::regclass
            );
        PERFORM ii42_model_mutable_semantic_delta_publish(
            'docs_a150_idx'::regclass
        );
        SELECT count(*)::int
        INTO semantic_delta_rows
        FROM ii42_sae_generation_list('a150.generations'::regclass)
        WHERE generation_id = semantic_delta_generation_id
          AND metadata->>'role' = 'semantic_delta';

        IF semantic_delta_rows <> 1 THEN
            RAISE EXCEPTION
                'expected semantic delta generation before delete: rows=%',
                semantic_delta_rows;
        END IF;

        SELECT ii42_index_native_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO native_status;
        IF native_status NOT LIKE '%present=true%' THEN
            RAISE EXCEPTION
                'expected native semantic tail before delete: %',
                native_status;
        END IF;

        PERFORM ii42_index_native_semantic_debt_set(
            'docs_a150_idx'::regclass,
            7,
            0,
            0,
            0,
            0
        );
        PERFORM ii42_index_native_semantic_debt_log_store(
            'docs_a150_idx'::regclass,
            convert_to(
                '[{{"doc_key":"a160-upsert-clear-debt-log"}}]',
                'UTF8'
            ),
            1
        );
        PERFORM ii42_index_native_semantic_tombstone_store(
            'docs_a150_idx'::regclass,
            convert_to(
                '[{{"doc_key":"a160-upsert-clear-tombstone",'
                || '"base_doc_ord":0}}]',
                'UTF8'
            ),
            1
        );
        SELECT ii42_index_native_semantic_debt_log_status(
            'docs_a150_idx'::regclass
        )
        INTO native_debt_log_status;
        SELECT ii42_index_native_semantic_tombstone_status(
            'docs_a150_idx'::regclass
        )
        INTO native_tombstone_status;
        IF native_debt_log_status NOT LIKE '%present=true%'
            OR native_tombstone_status NOT LIKE '%present=true%' THEN
            RAISE EXCEPTION
                'expected native tail segments before base upsert: % / %',
                native_debt_log_status,
                native_tombstone_status;
        END IF;
        PERFORM ii42_model_generation_upsert(
            'docs_a150_idx'::regclass,
            {builder_expr},
            '{{"purpose": "a160-upsert-invalidates-semantic-delta"}}'::jsonb
        );

        SELECT count(*)::int
        INTO semantic_delta_rows
        FROM ii42_sae_generation_list('a150.generations'::regclass)
        WHERE generation_id = semantic_delta_generation_id;

        IF semantic_delta_rows <> 0 THEN
            RAISE EXCEPTION
                'base upsert should invalidate semantic delta generation: rows=%',
                semantic_delta_rows;
        END IF;

        SELECT ii42_index_native_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO native_status;
        IF native_status NOT LIKE '%present=false%' THEN
            RAISE EXCEPTION
                'base upsert should clear native semantic tail: %',
                native_status;
        END IF;
        SELECT ii42_index_native_semantic_debt_log_status(
            'docs_a150_idx'::regclass
        )
        INTO native_debt_log_status;
        SELECT ii42_index_native_semantic_tombstone_status(
            'docs_a150_idx'::regclass
        )
        INTO native_tombstone_status;
        IF native_debt_log_status NOT LIKE '%present=false%'
            OR native_tombstone_status NOT LIKE '%present=false%' THEN
            RAISE EXCEPTION
                'base upsert should clear native semantic tail segments: % / %',
                native_debt_log_status,
                native_tombstone_status;
        END IF;
        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;
        IF (
            debt_status->>'native_semantic_debt_counter_mirror_consistent'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'base upsert left native semantic debt counters stale: %',
                debt_status;
        END IF;

        PERFORM ii42_model_mutable_semantic_delta_publish(
            'docs_a150_idx'::regclass
        );
        PERFORM ii42_index_native_semantic_debt_set(
            'docs_a150_idx'::regclass,
            5,
            0,
            0,
            0,
            0
        );

        SELECT ii42_model_generation_delete('docs_a150_idx'::regclass)
        INTO deleted;

        IF deleted IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'expected generation delete to return true';
        END IF;

        SELECT ii42_model_index_status('docs_a150_idx'::regclass)
        INTO status;

        IF (status->>'generation_exists')::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'generation status should be missing: %', status;
        END IF;

        IF (status->>'is_compatible')::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'deleted generation should be incompatible: %',
                status;
        END IF;

        SELECT count(*)::int
        INTO semantic_delta_rows
        FROM ii42_sae_generation_list('a150.generations'::regclass)
        WHERE generation_id = semantic_delta_generation_id;

        IF semantic_delta_rows <> 0 THEN
            RAISE EXCEPTION
                'semantic delta generation should be deleted: rows=%',
                semantic_delta_rows;
        END IF;

        SELECT ii42_index_native_semantic_delta_status(
            'docs_a150_idx'::regclass
        )
        INTO native_status;
        IF native_status NOT LIKE '%present=false%' THEN
            RAISE EXCEPTION
                'native semantic tail should be cleared after delete: %',
                native_status;
        END IF;
        SELECT ii42_model_semantic_debt_status(
            'a150.semantic_debt'::regclass,
            'docs_a150_idx'::regclass
        )
        INTO debt_status;
        IF (
            debt_status->>'native_semantic_debt_counter_mirror_consistent'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'generation delete left native semantic debt counters stale: %',
                debt_status;
        END IF;
    END;
    $$;
    '''


def a160_generation_file_sql(generation_path: Path) -> str:
    escaped_path = str(generation_path).replace("'", "''")
    payload_hex, query_atoms, query_weights, expected_doc_ords = (
        make_a160_evidence_payload()
    )
    atom_sql = ','.join(str(atom) for atom in query_atoms)
    weight_sql = ','.join(f'{weight:.6f}' for weight in query_weights)
    expected_sql = ','.join(str(doc_ord) for doc_ord in expected_doc_ords)
    return f'''
    SELECT ii42_model_generation_upsert_file(
        'docs_a150_idx'::regclass,
        '{escaped_path}',
        '{{"purpose": "a160-file-smoke"}}'::jsonb
    );

    DO $$
    DECLARE
        actual int[];
        expected int[] := ARRAY[{expected_sql}]::int[];
        status jsonb;
    BEGIN
        SELECT ii42_model_index_status('docs_a150_idx'::regclass)
        INTO status;

        IF status#>>'{{generation_metadata,purpose}}'
            <> 'a160-file-smoke' THEN
            RAISE EXCEPTION 'file generation metadata mismatch: %', status;
        END IF;

        SELECT array_agg(doc_ord ORDER BY rank)
        INTO actual
        FROM ii42_model_query_atoms(
            'docs_a150_idx'::regclass,
            ARRAY[{atom_sql}]::int4[],
            ARRAY[{weight_sql}]::real[],
            3
        );

        IF actual IS DISTINCT FROM expected THEN
            RAISE EXCEPTION 'file A160 query mismatch: expected % actual %',
                expected, actual;
        END IF;
    END;
    $$;
    '''


def main() -> None:
    args = parse_args()
    reset_db(args)
    try:
        with tempfile.TemporaryDirectory(prefix='ii42_a150_') as tmp:
            root = Path(tmp)
            model_path = write_model_checkout(root)
            invalid_model_path = write_invalid_model_checkout(root)
            mismatched_model_path = write_mismatched_model_checkout(root)
            a170_model_path = write_a170_model_checkout(root)
            a170_bad_checksum_path = write_a170_model_checkout(
                root,
                bad_checksum=True,
            )
            a170_bad_path = write_a170_model_checkout(
                root,
                bad_path='../outside.onnx',
            )
            a170_bad_runtime_abi_path = write_a170_model_checkout(
                root,
                runtime_abi='unknown_runtime_abi',
            )
            a170_bad_runtime_io_path = write_a170_model_checkout(
                root,
                bad_runtime_io=True,
            )
            a160_generation_path = write_a160_generation_file(root)
            run_psql(args, args.db, smoke_sql(model_path))
            run_psql(args, args.db, a190_generation_build_job_sql())
            run_psql(args, args.db, a190_text_generation_worker_sql())
            run_psql(args, args.db, a190_text_generation_job_runner_sql())
            run_psql(args, args.db, a190_chunked_text_generation_job_sql())
            run_psql(args, args.db, a190_batch_text_generation_job_sql())
            run_psql(
                args,
                args.db,
                f"SELECT ii42_model_manifest('{a170_model_path}');",
            )
            run_psql(args, args.db, a170_runtime_sql(a170_model_path))
            run_psql(
                args,
                args.db,
                a170_runtime_service_holder_boundary_sql(),
            )
            run_psql_expect_error(
                args,
                args.db,
                '''
                SELECT *
                FROM ii42_model_query_text(
                    'docs_a170_idx'::regclass,
                    'semantic sparse atoms',
                    3
                );
                ''',
                'ii42 SAE runtime service is not available',
            )
            run_psql_expect_error(
                args,
                args.db,
                f"SELECT ii42_model_manifest('{invalid_model_path}');",
                'invalid A150 model manifest',
            )
            run_psql_expect_error(
                args,
                args.db,
                f'''
                SELECT ii42_model_register(
                    'a150.models'::regclass,
                    'registry_model_id',
                    '{mismatched_model_path}',
                    '{{}}'::jsonb
                );
                ''',
                'invalid A150 model manifest',
            )
            run_psql_expect_error(
                args,
                args.db,
                f"SELECT ii42_model_manifest('{a170_bad_checksum_path}');",
                'sha256 mismatch',
            )
            run_psql_expect_error(
                args,
                args.db,
                f"SELECT ii42_model_manifest('{a170_bad_path}');",
                'path must stay inside the checkout',
            )
            run_psql_expect_error(
                args,
                args.db,
                f"SELECT ii42_model_manifest('{a170_bad_runtime_abi_path}');",
                'invalid A150 model manifest',
            )
            run_psql_expect_error(
                args,
                args.db,
                f"SELECT ii42_model_manifest('{a170_bad_runtime_io_path}');",
                'invalid A150 model manifest',
            )
            run_psql_expect_error(
                args,
                args.db,
                '''
                SELECT *
                FROM ii42_model_query_atoms(
                    'docs_a150_idx'::regclass,
                    ARRAY[1]::int4[],
                    ARRAY[1.0]::real[],
                    10
                );
                ''',
                'expected exactly one ii42 generation row',
            )
            run_psql(args, args.db, a160_generation_upsert_sql(
                atom_space='wrong_space',
            ))
            run_psql_expect_error(
                args,
                args.db,
                '''
                SELECT *
                FROM ii42_model_query_atoms(
                    'docs_a150_idx'::regclass,
                    ARRAY[1]::int4[],
                    ARRAY[1.0]::real[],
                    10
                );
                ''',
                'ii42 generation atom_space mismatch',
            )
            run_psql(args, args.db, a160_generation_sql())
            run_psql(args, args.db, a200b_mutable_overlay_sql())
            run_psql(args, args.db, a210_lightweight_fold_payload_state_sql())
            run_psql(args, args.db, a200c_semantic_debt_sql())
            run_psql(args, args.db, a210_manual_delete_vacuum_setup_sql())
            run_psql(
                args,
                args.db,
                'VACUUM (INDEX_CLEANUP ON) docs_manual_model;',
            )
            run_psql(args, args.db, a210_manual_delete_vacuum_verify_sql())
            run_psql(args, args.db, a210_dml_delete_vacuum_setup_sql(
                model_path,
            ))
            run_psql(
                args,
                args.db,
                'VACUUM (INDEX_CLEANUP ON) docs_dml_delete;',
            )
            run_psql(args, args.db, a210_dml_delete_vacuum_verify_sql())
            run_psql(args, args.db, a200d_semantic_debt_maintain_sql())
            run_psql(args, args.db, a210_direct_native_empty_tail_apply_sql(
                model_path,
            ))
            run_psql(args, args.db, a200e_semantic_hardening_sql())
            run_psql(args, args.db, a200f_mutable_compaction_sql())
            run_psql_expect_error(
                args,
                args.db,
                '''
                SELECT *
                FROM ii42_model_query_atoms(
                    'docs_a150_idx'::regclass,
                    ARRAY[1, 2]::int4[],
                    ARRAY[1.0]::real[],
                    10
                );
                ''',
                'atom/weight length mismatch',
            )
            run_psql_expect_error(
                args,
                args.db,
                '''
                SELECT *
                FROM ii42_model_query_atoms(
                    'docs_a150_idx'::regclass,
                    ARRAY[]::int4[],
                    ARRAY[]::real[],
                    10
                );
                ''',
                'must contain at least one atom',
            )
            run_psql_expect_error(
                args,
                args.db,
                '''
                SELECT *
                FROM ii42_model_query_atoms(
                    'docs_a150_idx'::regclass,
                    ARRAY[1]::int4[],
                    ARRAY[1.0]::real[],
                    0
                );
                ''',
                'k must be positive',
            )
            run_psql(args, args.db, a160_generation_delete_sql())
            run_psql(args, args.db, a160_generation_file_sql(
                a160_generation_path,
            ))
            run_psql(args, args.db, a160_generation_delete_sql())
            run_psql_expect_error(
                args,
                args.db,
                '''
                SELECT *
                FROM ii42_model_query_atoms(
                    'docs_a150_idx'::regclass,
                    ARRAY[1]::int4[],
                    ARRAY[1.0]::real[],
                    10
                );
                ''',
                'expected exactly one ii42 generation row',
            )
    finally:
        if not args.keep_db:
            drop_db(args)


if __name__ == '__main__':
    main()
