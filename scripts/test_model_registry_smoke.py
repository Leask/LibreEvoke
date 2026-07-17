#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


DB_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the final-shape ii42 BM25+SAE product smoke test.',
    )
    parser.add_argument('--psql', default='psql')
    parser.add_argument('--admin-db', default='postgres')
    parser.add_argument('--db', default='ii42_model_smoke')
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


def db_cleanup_sql(dbname: str, create: bool) -> str:
    create_sql = ''
    if create:
        create_sql = f'CREATE DATABASE {dbname} TEMPLATE template0;'
    return f'''
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{dbname}' AND pid <> pg_backend_pid();

        DROP DATABASE IF EXISTS {dbname};
        {create_sql}
    '''


def validate_db_name(dbname: str) -> None:
    if DB_NAME_RE.fullmatch(dbname) is None:
        raise ValueError(f'unsafe database name: {dbname!r}')


def reset_db(args: argparse.Namespace) -> None:
    validate_db_name(args.db)
    run_psql(args, args.admin_db, db_cleanup_sql(args.db, create=True))


def drop_db(args: argparse.Namespace) -> None:
    validate_db_name(args.db)
    run_psql(args, args.admin_db, db_cleanup_sql(args.db, create=False))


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
        'dense_runtime_dependency': False,
        'score_inputs': ['bm25', 'sae'],
        'weights': {
            'bm25': 0.35,
            'sae': 0.65,
        },
        'admission_policy': {
            'bm25_candidates': 100,
            'sae_candidates': 100,
            'candidate_union': True,
        },
    }
    path.write_text(
        json.dumps(payload, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return sha256_file(path)


def write_model_checkout(root: Path) -> Path:
    model_path = root / 'pplx_sae_m150_model_smoke'
    (model_path / 'encoder').mkdir(parents=True)
    (model_path / 'sae').mkdir()
    calibration_dir = model_path / 'calibration'
    calibration_dir.mkdir()
    scoring_path = calibration_dir / 'scoring_profile.json'
    scoring_sha = write_scoring_profile(scoring_path)
    manifest = {
        'schema_version': 1,
        'model_id': 'pplx_sae_m150_model_smoke',
        'api_version': 'ii42_model_v1',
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
            'atom_space': 'model_smoke',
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


def evidence_generation_expr() -> str:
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


def smoke_sql(model_path: Path) -> str:
    escaped_path = str(model_path).replace("'", "''")
    generation_expr = evidence_generation_expr()
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA model_smoke;

    SELECT ii42_model_create_table('model_smoke', 'models');
    SELECT ii42_model_register(
        'model_smoke.models'::regclass,
        'pplx_sae_m150_model_smoke',
        '{escaped_path}',
        '{{"purpose": "smoke"}}'::jsonb
    );
    SELECT ii42_sae_generation_create_table('model_smoke', 'generations');
    SELECT ii42_model_mutable_overlay_create_table(
        'model_smoke',
        'mutable_overlay'
    );
    SELECT ii42_model_semantic_debt_create_table(
        'model_smoke',
        'semantic_debt'
    );
    SELECT ii42_model_mutable_identity_create_table(
        'model_smoke',
        'document_identity'
    );

    CREATE TABLE docs (
        id text PRIMARY KEY,
        body text
    );
    INSERT INTO docs (id, body) VALUES
        ('doc-a', 'alpha beta'),
        ('doc-b', 'semantic sparse atoms'),
        ('doc-c', 'optimization graph');

    CREATE INDEX docs_model_idx
    ON docs
    USING ii42 (body)
    WITH (
        model = 'pplx_sae_m150_model_smoke',
        model_path = '{escaped_path}',
        generation_table = 'model_smoke.generations',
        generation_id = 'smoke_generation',
        atom_space = 'model_smoke',
        scoring_profile = 'bm25sae_v1',
        semantic_overlay_table = 'model_smoke.mutable_overlay',
        semantic_debt_table = 'model_smoke.semantic_debt',
        document_identity_table = 'model_smoke.document_identity',
        document_id_column = 'id',
        semantic_maintenance_max_rows = 2,
        auto_rebuild_semantic_pending_docs = 2,
        auto_rebuild_semantic_delta_bytes = 128,
        consistency = 'eventual'
    );

    SELECT ii42_model_generation_upsert(
        'docs_model_idx'::regclass,
        {generation_expr},
        '{{
            "purpose": "model-final-product-smoke",
            "base_doc_ids_authoritative": true
        }}'::jsonb
    );

    SELECT ii42_model_mutable_identity_sync(
        'docs_model_idx'::regclass,
        'docs'::regclass,
        'id'
    );

    DO $$
    DECLARE
        opts jsonb;
        contract jsonb;
        status jsonb;
        debt_status jsonb;
        overlay_status jsonb;
        maintain_status jsonb;
        result_keys text[];
        retired_api text;
    BEGIN
        SELECT ii42_index_model_options('docs_model_idx'::regclass)
        INTO opts;
        IF opts->>'model' <> 'pplx_sae_m150_model_smoke'
            OR opts->>'atom_space' <> 'model_smoke'
            OR opts->>'scoring_profile' <> 'bm25sae_v1'
            OR opts->>'consistency' <> 'eventual'
            OR opts->>'semantic_overlay_table' <> 'model_smoke.mutable_overlay'
            OR opts->>'semantic_debt_table' <> 'model_smoke.semantic_debt'
            OR opts->>'document_identity_table'
                <> 'model_smoke.document_identity'
            OR opts->>'document_id_column' <> 'id' THEN
            RAISE EXCEPTION 'II-42 model options mismatch: %', opts;
        END IF;

        SELECT ii42_model_mutable_maintenance_contract()
        INTO contract;
        IF (
            contract#>>'{{lifecycle_model,single_index_maintenance_lifecycle}}'
        )::boolean IS DISTINCT FROM true
            OR (
                contract#>>'{{lifecycle_model,lexical_and_semantic_share_sparse_posting_lifecycle}}'
            )::boolean IS DISTINCT FROM true
            OR contract#>>'{{product_scope,semantic_encoder_queue_owner}}'
                <> 'shared_holder'
            OR contract
                #>>'{{product_scope,product_query_model_session_owner}}'
                <> 'shared_runtime_service'
            OR contract
                #>>'{{product_scope,query_time_encoder_integration_path}}'
                <> 'sql_and_c_spi_shared_runtime_service'
            OR (
                contract#>>'{{product_scope,index_am_owns_query_encoder}}'
            )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'final lifecycle contract mismatch: %', contract;
        END IF;
        IF contract::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION
                'contract still exposes native semantic lifecycle: %',
                contract;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_model_idx'::regclass
        )
        INTO status;
        IF status->>'implementation_stage'
                <> 'single_sparse_posting_lifecycle'
            OR (
                status#>>'{{semantic_lifecycle,single_sparse_posting_lifecycle}}'
            )::boolean IS DISTINCT FROM true
            OR status::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION 'final maintenance status mismatch: %', status;
        END IF;

        SELECT array_agg(g.doc_id ORDER BY q.rank)
        INTO result_keys
        FROM ii42_model_query_atoms(
            'docs_model_idx'::regclass,
            ARRAY[0, 1, 2]::int4[],
            ARRAY[2.0, 1.0, 0.5]::real[],
            3
        ) AS q
        JOIN ii42_evidence_atom_dump_docs_with_ids(
            (
                SELECT generation
                FROM model_smoke.generations
                WHERE generation_id = 'smoke_generation'
            )
        ) AS g ON g.doc_ord = q.doc_ord;
        IF result_keys IS DISTINCT FROM
            ARRAY['doc-b', 'doc-a', 'doc-c']::text[] THEN
            RAISE EXCEPTION 'base query mismatch: %', result_keys;
        END IF;

        PERFORM ii42_model_mutable_delta_upsert(
            'model_smoke.mutable_overlay'::regclass,
            'docs_model_idx'::regclass,
            'delta-doc',
            ARRAY[0, 1, 2]::int4[],
            ARRAY[3.0, 3.0, 3.0]::real[],
            NULL::tid,
            ARRAY[1, 1, 1]::int2[],
            '{{"purpose": "final-overlay-smoke"}}'::jsonb
        );
        PERFORM ii42_model_mutable_tombstone(
            'model_smoke.mutable_overlay'::regclass,
            'docs_model_idx'::regclass,
            NULL,
            1,
            NULL::tid,
            '{{"purpose": "final-tombstone-smoke"}}'::jsonb
        );
        SELECT ii42_model_mutable_overlay_status(
            'model_smoke.mutable_overlay'::regclass,
            'docs_model_idx'::regclass
        )
        INTO overlay_status;
        IF (overlay_status->>'delta_rows')::int <> 1
            OR (overlay_status->>'tombstone_rows')::int <> 1
            OR overlay_status::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION 'overlay status mismatch: %', overlay_status;
        END IF;

        PERFORM ii42_model_semantic_debt_record(
            'model_smoke.semantic_debt'::regclass,
            'docs_model_idx'::regclass,
            'worker-doc',
            'encode',
            NULL::tid,
            'semantic sparse atoms',
            NULL,
            '{{"source": "final-debt-smoke"}}'::jsonb
        );
        SELECT ii42_model_semantic_debt_maintain(
            'docs_model_idx'::regclass,
            10
        )
        INTO maintain_status;
        IF maintain_status->>'operation' <> 'semantic_debt_maintain'
            OR (maintain_status->>'encoded_rows')::int <> 1
            OR maintain_status->>'semantic_debt_input_source'
                <> 'sql_debt_ledger'
            OR maintain_status::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION 'semantic maintain mismatch: %', maintain_status;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'model_smoke.semantic_debt'::regclass,
            'docs_model_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'encoded_tuples')::int < 1
            OR debt_status->>'semantic_encoder_queue_owner'
                <> 'shared_holder'
            OR debt_status::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION 'semantic debt status mismatch: %', debt_status;
        END IF;

        FOREACH retired_api IN ARRAY ARRAY[
            'ii42_model_semantic_debt_maintain_native(regclass,integer)',
            'ii42_model_mutable_semantic_delta_publish_native(regclass,integer)',
            'ii42_index_native_semantic_delta_status(regclass)',
            'ii42_model_semantic_native_posting_writer_apply(regclass,integer)',
            'ii42_evidence_atom_build_compact_generation_from_docs('
                || 'integer,text[],text[],integer[],integer[],text[],'
                || 'integer[],integer[],real[])',
            'ii42_evidence_atom_merge_compact_generation('
                || 'integer,bytea,integer[],text[],text[],integer[],'
                || 'text[],text[],integer[],text[],integer[],text[],'
                || 'text[],text[],integer[],integer[],text[],text[],'
                || 'text[],integer[],integer[],text[],integer[],'
                || 'integer[],real[])',
            'ii42_evidence_atom_fold_generation('
                || 'integer,bytea,bytea,integer[],text[],integer[],'
                || 'text[],integer[])',
            'ii42_sae_readonly_index_query('
                || 'regclass,text,integer[],real[],integer,tid[])',
            'ii42_sae_readonly_index_candidate_query('
                || 'regclass,text,integer[],real[],integer,integer,'
                || 'integer,tid[])'
        ] LOOP
            IF to_regprocedure(retired_api) IS NOT NULL THEN
                RAISE EXCEPTION 'retired semantic public API still exists: %',
                    retired_api;
            END IF;
        END LOOP;
    END;
    $$;
    '''


def main() -> None:
    args = parse_args()
    reset_db(args)
    try:
        with tempfile.TemporaryDirectory(prefix='ii42_model_') as tmp:
            model_path = write_model_checkout(Path(tmp))
            run_psql(args, args.db, smoke_sql(model_path))
    finally:
        if not args.keep_db:
            drop_db(args)


if __name__ == '__main__':
    main()
