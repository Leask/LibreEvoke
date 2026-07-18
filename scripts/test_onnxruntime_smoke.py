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
REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the optional direct-debug ONNX Runtime ABI smoke.',
    )
    parser.add_argument('--psql', default='psql')
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--admin-db', default='postgres')
    parser.add_argument('--db', default='ii42_onnx_smoke')
    parser.add_argument('--keep-db', action='store_true')
    return parser.parse_args()


def validate_db_name(dbname: str) -> None:
    if DB_NAME_RE.fullmatch(dbname) is None:
        raise ValueError(f'unsafe database name: {dbname}')


def psql_cmd(args: argparse.Namespace, dbname: str) -> list[str]:
    command = [
        args.psql,
        '-X',
        '-q',
        '-t',
        '-A',
        '-d',
        dbname,
        '-v',
        'ON_ERROR_STOP=1',
    ]
    if args.host is not None:
        command.extend(['-h', args.host])
    if args.port is not None:
        command.extend(['-p', str(args.port)])
    return command


def run_psql(args: argparse.Namespace, dbname: str, sql: str) -> str:
    result = subprocess.run(
        psql_cmd(args, dbname),
        input=sql,
        text=True,
        cwd=REPO_ROOT,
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


def reset_db(args: argparse.Namespace) -> None:
    validate_db_name(args.db)
    run_psql(
        args,
        args.admin_db,
        f'''
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{args.db}'
          AND pid <> pg_backend_pid();
        DROP DATABASE IF EXISTS {args.db};
        CREATE DATABASE {args.db} TEMPLATE template0;
        ''',
    )


def drop_db(args: argparse.Namespace) -> None:
    validate_db_name(args.db)
    run_psql(
        args,
        args.admin_db,
        f'''
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{args.db}'
          AND pid <> pg_backend_pid();
        DROP DATABASE IF EXISTS {args.db};
        ''',
    )


def create_tiny_fixture(
    root: Path,
    model_id: str = 'ii42_tiny_onnx',
    runtime_provider: str = 'cpu',
    cuda_device_id: int = 0,
    coreml_flags: int = 0,
) -> Path:
    output = root / model_id
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / 'scripts/create_runtime_fixture.py'),
            '--output',
            str(output),
            '--model-id',
            model_id,
            '--atom-space',
            'ii42_tiny_atoms',
            '--tiny-onnx',
            '--runtime-input-name',
            'tokens',
            '--runtime-atom-ids-name',
            'sparse_ids',
            '--runtime-atom-weights-name',
            'sparse_values',
            '--runtime-max-length',
            '4',
            '--runtime-hash-modulo',
            '1024',
            '--runtime-output-max-atoms',
            '8',
            '--runtime-provider',
            runtime_provider,
            '--runtime-cuda-device-id',
            str(cuda_device_id),
            '--runtime-coreml-flags',
            str(coreml_flags),
            '--overwrite',
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    return output


def create_corrupt_fixture(root: Path) -> Path:
    output = create_tiny_fixture(root, 'ii42_corrupt_onnx')
    manifest_path = output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    encoder = output / manifest['artifacts']['encoder']['path']
    encoder.write_bytes(b'not an ONNX model')
    manifest['artifacts']['encoder']['sha256'] = hashlib.sha256(
        encoder.read_bytes(),
    ).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return output


def smoke_sql(
    model_path: Path,
    second_model_path: Path,
    third_model_path: Path,
    corrupt_model_path: Path,
) -> str:
    escaped_path = str(model_path).replace("'", "''")
    escaped_second_path = str(second_model_path).replace("'", "''")
    escaped_third_path = str(third_model_path).replace("'", "''")
    escaped_corrupt_path = str(corrupt_model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA model_runtime;

    SELECT ii42_model_create_table('model_runtime', 'models');
    SELECT ii42_sae_generation_create_table('model_runtime', 'generations');
    SELECT ii42_model_register(
        'model_runtime.models'::regclass,
        'ii42_tiny_onnx',
        '{escaped_path}',
        '{{"purpose": "model_runtime-onnx-smoke"}}'::jsonb
    );

    CREATE TABLE docs (
        id int PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO docs (id, body) VALUES
        (1, 'alpha cuda'),
        (2, 'semantic gpu'),
        (3, 'optimization graph');

    CREATE INDEX docs_body_idx
    ON docs
    USING ii42 (body)
    WITH (
        sae = true,
        model = 'ii42_tiny_onnx',
        model_path = '{escaped_path}',
        generation_table = 'model_runtime.generations',
        generation_id = 'tiny_generation',
        atom_space = 'ii42_tiny_atoms',
        scoring_profile = 'bm25sae_v1'
    );

    SELECT ii42_model_generation_upsert(
        'docs_body_idx'::regclass,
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
        ),
        '{{"purpose": "model_runtime-onnx-smoke"}}'::jsonb
    );

    DO $$
    DECLARE
        build_info text;
        runtime_status jsonb;
        deployment_status jsonb;
        cache_status jsonb;
        direct_runtime_result jsonb;
        actual int[];
        expected int[] := ARRAY[1, 0, 2]::int[];
    BEGIN
        SELECT ii42_onnxruntime_build_info()
        INTO build_info;

        IF build_info NOT LIKE 'enabled:%' THEN
            RAISE EXCEPTION 'runtime smoke requires runtime-enabled build: %',
                build_info;
        END IF;

        PERFORM set_config('ii42.onnxruntime_session_cache_size', '1', true);

        SELECT ii42_model_runtime_status('docs_body_idx'::regclass)
        INTO runtime_status;

        IF (
            runtime_status#>>'{{runtime,can_execute_in_this_build}}'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'runtime should require shared service: %',
                runtime_status;
        END IF;

        IF (
            runtime_status#>>'{{runtime,runtime_service,shared_memory_available}}'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'smoke server should not have shared service: %',
                runtime_status;
        END IF;

        SELECT ii42_model_deployment_status('docs_body_idx'::regclass)
        INTO deployment_status;

        IF (
            deployment_status->>'text_query_ready'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'text query should need shared runtime service: %',
                deployment_status;
        END IF;

        PERFORM ii42_onnxruntime_cache_clear();

        SELECT ii42_onnxruntime_query_atoms(
            '{escaped_path}',
            'direct runtime io smoke'
        )
        INTO direct_runtime_result;

        IF direct_runtime_result#>>'{{runtime_io,input_ids}}' <> 'tokens'
            OR direct_runtime_result#>>'{{runtime_io,atom_ids}}' <> 'sparse_ids'
            OR direct_runtime_result#>>'{{runtime_io,atom_weights}}' <>
                'sparse_values' THEN
            RAISE EXCEPTION 'ONNX runtime_io mismatch: %',
                direct_runtime_result;
        END IF;

        IF direct_runtime_result#>>'{{provider,requested}}' <> 'cpu'
            OR direct_runtime_result#>>'{{provider,active}}' <> 'cpu' THEN
            RAISE EXCEPTION 'ONNX CPU provider mismatch: %',
                direct_runtime_result;
        END IF;

        IF direct_runtime_result#>>'{{tokenizer,type}}' <>
                'ii42_token_hash_v1'
            OR (direct_runtime_result#>>'{{tokenizer,max_length}}')::int <> 4
            OR (direct_runtime_result#>>'{{tokenizer,token_count}}')::int <> 4
            OR (
                direct_runtime_result#>>'{{output_decoder,max_atoms}}'
            )::int <> 8 THEN
            RAISE EXCEPTION 'ONNX tokenizer/output decoder mismatch: %',
                direct_runtime_result;
        END IF;

        BEGIN
            PERFORM *
            FROM ii42_search(
                'docs_body_idx'::regclass,
                'product text query requires service',
                3
            );
            RAISE EXCEPTION 'product text query should require runtime service';
        EXCEPTION WHEN others THEN
            IF position(
                'SAE runtime service'
                IN SQLERRM
            ) = 0 THEN
                RAISE EXCEPTION 'unexpected ii42_search error: %',
                    SQLERRM;
            END IF;
        END;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_status;

        IF (
            cache_status->>'has_session'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'ONNX session should be cached: %', cache_status;
        END IF;

        IF (cache_status->>'misses')::int < 1 THEN
            RAISE EXCEPTION 'ONNX cache should record a miss: %',
                cache_status;
        END IF;

        IF cache_status#>>'{{provider,requested}}' <> 'cpu'
            OR cache_status#>>'{{provider,active}}' <> 'cpu' THEN
            RAISE EXCEPTION 'ONNX cache provider mismatch: %',
                cache_status;
        END IF;

        PERFORM ii42_onnxruntime_query_atoms(
            '{escaped_path}',
            'direct runtime io smoke again'
        );

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_status;

        IF (cache_status->>'hits')::int < 1 THEN
            RAISE EXCEPTION 'ONNX cache should record a hit: %',
                cache_status;
        END IF;

        PERFORM set_config('ii42.onnxruntime_session_cache_size', '2', true);
        PERFORM ii42_onnxruntime_cache_clear();

        PERFORM ii42_onnxruntime_query_atoms(
            '{escaped_path}',
            'fill first cache slot'
        );
        PERFORM ii42_onnxruntime_query_atoms(
            '{escaped_second_path}',
            'fill second cache slot'
        );
        PERFORM ii42_onnxruntime_query_atoms(
            '{escaped_path}',
            'refresh first cache slot'
        );
        PERFORM ii42_onnxruntime_query_atoms(
            '{escaped_third_path}',
            'evict least recently used cache slot'
        );

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_status;

        IF (cache_status->>'configured_max_sessions')::int <> 2
            OR (cache_status->>'cached_sessions')::int <> 2 THEN
            RAISE EXCEPTION 'ONNX multi-session cache size mismatch: %',
                cache_status;
        END IF;

        IF (cache_status->>'evictions')::int < 1
            OR (cache_status->>'hits')::int < 2 THEN
            RAISE EXCEPTION 'ONNX LRU cache did not record churn: %',
                cache_status;
        END IF;

        IF jsonb_array_length(cache_status->'entries') <> 2 THEN
            RAISE EXCEPTION 'ONNX cache entries should expose two sessions: %',
                cache_status;
        END IF;

        PERFORM set_config('ii42.onnxruntime_session_cache_size', '0', true);
        PERFORM ii42_onnxruntime_cache_clear();

        PERFORM ii42_onnxruntime_query_atoms(
            '{escaped_path}',
            'disabled debug cache still executes tiny onnx'
        );

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_status;

        IF (
            cache_status->>'has_session'
        )::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'ONNX session should not be retained: %',
                cache_status;
        END IF;

        IF (cache_status->>'configured_max_sessions')::int <> 0 THEN
            RAISE EXCEPTION 'ONNX cache GUC was not reflected: %',
                cache_status;
        END IF;

        PERFORM set_config('ii42.onnxruntime_session_cache_size', '1', true);
        PERFORM ii42_onnxruntime_cache_clear();
        PERFORM ii42_onnxruntime_query_atoms(
            '{escaped_path}',
            'healthy cache entry before failed replacement'
        );

        BEGIN
            PERFORM ii42_onnxruntime_query_atoms(
                '{escaped_corrupt_path}',
                'corrupt session must fail atomically'
            );
            RAISE EXCEPTION 'corrupt ONNX fixture unexpectedly loaded';
        EXCEPTION WHEN others THEN
            IF position('CreateSession' IN SQLERRM) = 0 THEN
                RAISE EXCEPTION 'unexpected corrupt-session error: %',
                    SQLERRM;
            END IF;
        END;

        SELECT ii42_onnxruntime_cache_state()
        INTO cache_status;
        IF (cache_status->>'cached_sessions')::int <> 1
            OR cache_status#>>'{{entries,0,model_path}}' <>
                '{escaped_path}' THEN
            RAISE EXCEPTION
                'failed session construction corrupted healthy cache: %',
                cache_status;
        END IF;

        PERFORM ii42_onnxruntime_query_atoms(
            '{escaped_path}',
            'healthy cache entry after failed replacement'
        );
        SELECT ii42_onnxruntime_cache_state()
        INTO cache_status;
        IF (cache_status->>'hits')::int < 1 THEN
            RAISE EXCEPTION
                'healthy cache was not reusable after failed replacement: %',
                cache_status;
        END IF;
    END;
    $$;
    '''


def main() -> None:
    args = parse_args()
    reset_db(args)
    try:
        run_psql(args, args.db, 'CREATE EXTENSION ii42;')
        build_info = run_psql(
            args,
            args.db,
            'SELECT ii42_onnxruntime_build_info();',
        )
        if not build_info.startswith('enabled:'):
            print(
                'direct-debug ONNX Runtime ABI smoke skipped: '
                f'build_info={build_info}',
            )
            return

        with tempfile.TemporaryDirectory(prefix='ii42_') as tmp:
            root = Path(tmp)
            model_path = create_tiny_fixture(root, 'ii42_tiny_onnx')
            second_model_path = create_tiny_fixture(
                root,
                'ii42_tiny_onnx_b',
            )
            third_model_path = create_tiny_fixture(
                root,
                'ii42_tiny_onnx_c',
            )
            corrupt_model_path = create_corrupt_fixture(root)
            reset_db(args)
            run_psql(
                args,
                args.db,
                smoke_sql(
                    model_path,
                    second_model_path,
                    third_model_path,
                    corrupt_model_path,
                ),
            )
            print(json.dumps({
                'status': 'passed',
                'model_path': str(model_path),
            }, sort_keys=True))
    finally:
        if not args.keep_db:
            drop_db(args)


if __name__ == '__main__':
    main()
