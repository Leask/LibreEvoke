#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from test_onnxruntime_smoke import REPO_ROOT, create_tiny_fixture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a medium II-42 BM25+SAE lifecycle/perf smoke.',
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=50_000,
        help='Number of synthetic medium-corpus documents.',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=55433,
        help='Temporary PostgreSQL port.',
    )
    return parser.parse_args()


def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        text=True,
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        **kwargs,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result


def psql(psql_bin: Path, socket_dir: Path, port: int, sql: str) -> str:
    result = run(
        [
            str(psql_bin),
            '-X',
            '-q',
            '-t',
            '-A',
            '-h',
            str(socket_dir),
            '-p',
            str(port),
            '-d',
            'postgres',
            '-v',
            'ON_ERROR_STOP=1',
        ],
        input=sql,
    )
    return result.stdout.strip()


def timed(
    metrics: dict[str, Any],
    label: str,
    psql_bin: Path,
    socket_dir: Path,
    port: int,
    sql: str,
) -> str:
    started = time.perf_counter()
    output = psql(psql_bin, socket_dir, port, sql)
    metrics[f'{label}_ms'] = round((time.perf_counter() - started) * 1000, 3)
    return output


def setup_sql(model_path: Path, docs: int) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA medium;

    SELECT ii42_model_create_table('medium', 'models');
    SELECT ii42_sae_generation_create_table('medium', 'generations');
    SELECT ii42_model_mutable_overlay_create_table(
        'medium',
        'mutable_overlay'
    );
    SELECT ii42_model_semantic_debt_create_table(
        'medium',
        'semantic_debt'
    );
    SELECT ii42_model_mutable_identity_create_table(
        'medium',
        'document_identity'
    );
    SELECT ii42_model_register(
        'medium.models'::regclass,
        'ii42_model_medium_onnx',
        '{escaped_path}',
        '{{"purpose": "model-medium-lifecycle"}}'::jsonb
    );

    CREATE TABLE docs (
        id int PRIMARY KEY,
        body text NOT NULL
    );

    INSERT INTO docs (id, body)
    SELECT
        i,
        concat_ws(
            ' ',
            'document', i,
            CASE i % 6
                WHEN 0 THEN 'cuda graph neural network optimization'
                WHEN 1 THEN 'semantic sparse atoms evidence retrieval'
                WHEN 2 THEN 'postgres maintenance worker eventual consistency'
                WHEN 3 THEN 'bm25 lexical matching exact token ranking'
                WHEN 4 THEN 'policy search memory extraction agent rag'
                ELSE 'scientific article abstract latent concept index'
            END,
            'topic', i % 997,
            'bucket', i % 127
        )
    FROM generate_series(1, {docs}) AS i;

    CREATE INDEX docs_body_idx
    ON docs
    USING ii42 (body)
    WITH (
        model = 'ii42_model_medium_onnx',
        model_path = '{escaped_path}',
        generation_table = 'medium.generations',
        generation_id = 'medium_generation',
        atom_space = 'ii42_tiny_atoms',
        scoring_profile = 'bm25sae_v1',
        consistency = eventual,
        semantic_overlay_table = 'medium.mutable_overlay',
        semantic_debt_table = 'medium.semantic_debt',
        document_identity_table = 'medium.document_identity',
        document_id_column = 'id',
        semantic_maintenance_max_rows = 256,
        auto_rebuild_semantic_pending_docs = 1024
    );

    SELECT ii42_model_mutable_identity_sync(
        'docs_body_idx'::regclass,
        'docs'::regclass,
        'id'
    );
    '''


def publish_generation_sql(docs: int) -> str:
    return f'''
    CREATE TEMP TABLE query_atoms AS
    SELECT
        array_agg(value::int4 ORDER BY ordinality) AS atoms,
        array_agg(ordinality::int4 ORDER BY ordinality) AS ords
    FROM jsonb_array_elements_text(
        ii42_model_encode_text(
            'docs_body_idx'::regclass,
            'cuda graph neural network optimization'
        )->'atoms'
    ) WITH ORDINALITY AS atom(value, ordinality);

    CREATE TABLE doc_atoms (
        doc_id text PRIMARY KEY,
        atom_ids int4[] NOT NULL,
        atom_impacts real[] NOT NULL
    );

    WITH candidates AS (
        SELECT
            d.id,
            atom.atom_id,
            max(atom.impact)::real AS impact,
            min(atom.ord)::int4 AS ord
        FROM docs AS d
        CROSS JOIN query_atoms AS qa
        CROSS JOIN LATERAL (
            VALUES
                (
                    qa.atoms[1],
                    CASE
                        WHEN d.body LIKE '%cuda graph%' THEN 1.0
                        ELSE 0.25
                    END::real,
                    1
                ),
                (
                    qa.atoms[2],
                    CASE
                        WHEN d.body LIKE '%optimization%' THEN 0.9
                        ELSE 0.2
                    END::real,
                    2
                ),
                ((d.id % 1024)::int4, 0.30::real, 3),
                (((d.id * 17) % 1024)::int4, 0.25::real, 4),
                (((d.id * 31) % 1024)::int4, 0.20::real, 5),
                (((d.id * 43) % 1024)::int4, 0.15::real, 6)
        ) AS atom(atom_id, impact, ord)
        WHERE atom.atom_id IS NOT NULL
        GROUP BY d.id, atom.atom_id
    )
    INSERT INTO doc_atoms (doc_id, atom_ids, atom_impacts)
    SELECT
        id::text,
        array_agg(atom_id ORDER BY ord, atom_id),
        array_agg(impact ORDER BY ord, atom_id)
    FROM candidates
    GROUP BY id;

    SELECT ii42_model_generation_upsert_from_table(
        'docs_body_idx'::regclass,
        'doc_atoms'::regclass,
        'doc_id'::name,
        'atom_ids'::name,
        'atom_impacts'::name,
        64,
        NULL::name,
        jsonb_build_object(
            'purpose', 'model-medium-lifecycle',
            'docs', {docs},
            'base_doc_ids_authoritative', true
        )
    );
    '''


def query_sql(query: str = 'cuda graph neural network optimization') -> str:
    escaped_query = query.replace("'", "''")
    return f'''
    WITH hits AS MATERIALIZED (
        SELECT *
        FROM ii42_model_search(
            'docs_body_idx'::regclass,
            '{escaped_query}',
            20
        )
    )
    SELECT jsonb_build_object(
        'count', count(*),
        'top_rank', min(rank),
        'max_score', max(score),
        'candidate_docs', max(candidate_docs),
        'candidate_postings', max(candidate_postings),
        'rerank_doc_terms', max(rerank_doc_terms),
        'memory_bytes', max(memory_bytes)
    )
    FROM hits;
    '''


def mutation_sql(docs: int) -> str:
    inserted_id = docs + 1
    return f'''
    INSERT INTO docs (id, body)
    VALUES (
        {inserted_id},
        'new cuda graph optimization semantic atom document'
    );

    UPDATE docs
    SET body = body || ' updated semantic replacement'
    WHERE id = 1;

    DELETE FROM docs WHERE id = 2;

    SELECT ii42_model_mutable_identity_sync(
        'docs_body_idx'::regclass,
        'docs'::regclass,
        'id'
    );

    SELECT ii42_model_semantic_debt_record_index_batch(
        'docs_body_idx'::regclass,
        ARRAY['{inserted_id}', '1']::text[],
        'encode',
        NULL::tid[],
        ARRAY[
            'new cuda graph optimization semantic atom document',
            'document 1 updated semantic replacement'
        ]::text[],
        NULL::int4[],
        '{{"source": "model-medium-lifecycle"}}'::jsonb
    );

    SELECT ii42_model_semantic_debt_record_index_batch(
        'docs_body_idx'::regclass,
        ARRAY['2']::text[],
        'delete',
        NULL::tid[],
        NULL::text[],
        ARRAY[1]::int4[],
        '{{"source": "model-medium-lifecycle"}}'::jsonb
    );
    '''


def assert_no_backend_local_semantic_delta_sql() -> str:
    return '''
    DO $$
    DECLARE
        status jsonb;
        hit_count int4;
    BEGIN
        PERFORM ii42_model_mutable_delta_upsert(
            'medium.mutable_overlay'::regclass,
            'docs_body_idx'::regclass,
            '6',
            ARRAY[1, 3, 5]::int4[],
            ARRAY[1.0, 0.5, 0.25]::real[],
            NULL::tid,
            ARRAY[1, 1, 1]::int2[],
            '{"source": "model-semantic-delta-offload-probe"}'::jsonb
        );

        SELECT ii42_model_mutable_semantic_delta_status(
            'docs_body_idx'::regclass
        )
        INTO status;

        IF status->>'foreground_semantic_delta_query_source'
                <> 'base_eventual_worker_wakeup'
            OR (
                status
                ->>'foreground_avoids_backend_local_semantic_delta_rebuild'
            )::boolean IS DISTINCT FROM true
            OR status ? 'fallback_local_build_possible'
            OR status ? 'explicit_debug_local_fallback_available' THEN
            RAISE EXCEPTION
                'semantic delta offload policy mismatch: %',
                status;
        END IF;

        SELECT count(*)
        INTO hit_count
        FROM ii42_model_search(
            'docs_body_idx'::regclass,
            'cuda graph neural network optimization',
            5
        );
        IF hit_count <= 0 THEN
            RAISE EXCEPTION
                'product query returned no rows during semantic delta probe';
        END IF;

        DELETE FROM medium.mutable_overlay
        WHERE index_oid = 'docs_body_idx'::regclass::oid
          AND generation_id = 'medium_generation'
          AND doc_key = '6';
    END;
    $$;
    '''


def assert_health_sql(docs: int) -> str:
    return f'''
    DO $$
    DECLARE
        contract jsonb;
        status jsonb;
        encoder_status jsonb;
        debt_status jsonb;
        cache_state jsonb;
        row_count int8;
    BEGIN
        SELECT count(*) INTO row_count FROM docs;
        IF row_count <> {docs} THEN
            RAISE EXCEPTION 'unexpected row count after insert/update/delete: %',
                row_count;
        END IF;

        SELECT ii42_model_mutable_maintenance_contract() INTO contract;
        IF (
            contract#>>'{{lifecycle_model,single_index_maintenance_lifecycle}}'
        )::boolean IS DISTINCT FROM true
            OR (
                contract
                #>>'{{lifecycle_model,lexical_and_semantic_share_sparse_posting_lifecycle}}'
            )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'lifecycle contract mismatch: %', contract;
        END IF;

        SELECT ii42_model_mutable_maintenance_status(
            'docs_body_idx'::regclass
        )
        INTO status;
        IF status->>'implementation_stage'
                <> 'single_sparse_posting_lifecycle'
            OR status::text LIKE '%native_semantic%' THEN
            RAISE EXCEPTION 'maintenance status mismatch: %', status;
        END IF;

        SELECT ii42_model_query_encoder_status('docs_body_idx'::regclass)
        INTO encoder_status;
        IF encoder_status->>'product_query_model_session_owner'
                <> 'shared_runtime_service'
            OR encoder_status->>'query_time_encoder_integration_path'
                <> 'sql_and_c_spi_shared_runtime_service'
            OR encoder_status->>'query_time_encoder_service_policy'
                <> 'product_query_requires_shared_runtime_service' THEN
            RAISE EXCEPTION 'encoder holder mismatch: %', encoder_status;
        END IF;

        SELECT ii42_onnxruntime_cache_state() INTO cache_state;
        IF (cache_state->>'has_session')::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'direct-debug ONNX cache should be empty: %',
                cache_state;
        END IF;

        SELECT ii42_model_semantic_debt_status(
            'medium.semantic_debt'::regclass,
            'docs_body_idx'::regclass
        )
        INTO debt_status;
        IF (debt_status->>'pending_total_tuples')::int <> 0
            OR (debt_status->>'failed_tuples')::int <> 0 THEN
            RAISE EXCEPTION 'semantic debt not healthy: %', debt_status;
        END IF;
    END;
    $$;
    '''


def scalar_json(output: str) -> dict[str, Any]:
    lines = [line for line in output.splitlines() if line.strip()]
    if not lines:
        return {}
    return json.loads(lines[-1])


def main() -> None:
    args = parse_args()
    if args.docs < 1_000:
        raise ValueError('--docs should be at least 1000 for medium smoke')

    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'
    metrics: dict[str, Any] = {'docs': args.docs}

    with tempfile.TemporaryDirectory(prefix='ii42_model_medium_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        model_path = create_tiny_fixture(root, 'ii42_model_medium_onnx')

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as f:
            f.write("\nshared_preload_libraries = 'ii42'\n")
            f.write("ii42.shared_generation_cache_size = '256MB'\n")
            f.write("listen_addresses = ''\n")
            f.write('max_worker_processes = 16\n')
            f.write("ii42.maintenance_timer_interval_ms = '1000ms'\n")

        started = False
        try:
            run([
                str(pg_ctl),
                '-D',
                str(data_dir),
                '-l',
                str(log_path),
                '-o',
                f'-k {socket_dir} -p {args.port}',
                'start',
                '-w',
            ])
            started = True

            timed(
                metrics,
                'setup_and_index_build',
                psql_bin,
                socket_dir,
                args.port,
                setup_sql(model_path, args.docs),
            )
            timed(
                metrics,
                'generation_publish',
                psql_bin,
                socket_dir,
                args.port,
                publish_generation_sql(args.docs),
            )
            first_query = timed(
                metrics,
                'query_first',
                psql_bin,
                socket_dir,
                args.port,
                query_sql(),
            )
            second_query = timed(
                metrics,
                'query_second',
                psql_bin,
                socket_dir,
                args.port,
                query_sql(),
            )
            timed(
                metrics,
                'no_backend_local_semantic_delta_assert',
                psql_bin,
                socket_dir,
                args.port,
                assert_no_backend_local_semantic_delta_sql(),
            )
            timed(
                metrics,
                'mutation_record',
                psql_bin,
                socket_dir,
                args.port,
                mutation_sql(args.docs),
            )
            timed(
                metrics,
                'semantic_debt_maintain',
                psql_bin,
                socket_dir,
                args.port,
                """
                SELECT ii42_model_semantic_debt_maintain(
                    'docs_body_idx'::regclass,
                    256
                );
                """,
            )
            timed(
                metrics,
                'post_mutation_query',
                psql_bin,
                socket_dir,
                args.port,
                query_sql(),
            )
            timed(
                metrics,
                'reindex',
                psql_bin,
                socket_dir,
                args.port,
                'REINDEX INDEX docs_body_idx;',
            )
            timed(
                metrics,
                'health_assert',
                psql_bin,
                socket_dir,
                args.port,
                assert_health_sql(args.docs),
            )
            timed(
                metrics,
                'drop_index',
                psql_bin,
                socket_dir,
                args.port,
                '''
                DO $$
                DECLARE
                    old_index_oid oid := 'docs_body_idx'::regclass::oid;
                    result jsonb;
                BEGIN
                    result := ii42_model_drop_index(
                        'docs_body_idx'::regclass
                    );
                    IF COALESCE(
                        (result->>'index_dropped')::boolean,
                        false
                    ) IS NOT TRUE THEN
                        RAISE EXCEPTION
                            'model index teardown did not report success: %',
                            result;
                    END IF;
                    IF to_regclass('docs_body_idx') IS NOT NULL
                        OR EXISTS (
                            SELECT 1 FROM medium.mutable_overlay
                            WHERE index_oid = old_index_oid
                        )
                        OR EXISTS (
                            SELECT 1 FROM medium.semantic_debt
                            WHERE index_oid = old_index_oid
                        )
                        OR EXISTS (
                            SELECT 1 FROM medium.document_identity
                            WHERE index_oid = old_index_oid
                        ) THEN
                        RAISE EXCEPTION
                            'model index teardown left owned lifecycle state';
                    END IF;
                END;
                $$;
                ''',
            )
            metrics['first_query'] = scalar_json(first_query)
            metrics['second_query'] = scalar_json(second_query)
        except Exception:
            if log_path.exists():
                print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
            raise
        finally:
            if started:
                subprocess.run(
                    [str(pg_ctl), '-D', str(data_dir), 'stop', '-m', 'fast'],
                    text=True,
                    cwd=REPO_ROOT,
                    check=False,
                    capture_output=True,
                )

    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
