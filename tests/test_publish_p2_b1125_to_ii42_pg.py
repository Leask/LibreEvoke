import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import psycopg
from psycopg import sql


def generated_db_name() -> str:
    return f'ii42_p2_publish_smoke_{os.getpid()}_{int(time.time())}'


def admin_execute(admin_dsn: str, query: sql.SQL) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(query)


def create_database(admin_dsn: str, db_name: str) -> None:
    admin_execute(
        admin_dsn,
        sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(
            sql.Identifier(db_name),
        ),
    )


def drop_database(admin_dsn: str, db_name: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = %s
              AND pid <> pg_backend_pid()
            """,
            (db_name,),
        )
        conn.execute(
            sql.SQL('DROP DATABASE IF EXISTS {}').format(
                sql.Identifier(db_name),
            ),
        )


def setup_schema(dsn: str) -> None:
    with psycopg.connect(dsn) as conn:
        with conn.transaction():
            conn.execute('CREATE EXTENSION ii42')
            conn.execute('CREATE SCHEMA ii42_beir15')
            conn.execute("""
                CREATE TABLE ii42_beir15.dataset_manifest (
                    dataset text PRIMARY KEY,
                    table_name text NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE ii42_beir15.docs_smoke (
                    doc_id text PRIMARY KEY,
                    text_content text NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE ii42_beir15.qrels (
                    dataset text NOT NULL,
                    query_id text NOT NULL,
                    doc_id text NOT NULL,
                    score real NOT NULL,
                    PRIMARY KEY (dataset, query_id, doc_id)
                )
            """)
            conn.execute("""
                CREATE UNLOGGED TABLE public.p2_smoke_atoms (
                    doc_id text PRIMARY KEY,
                    atom_ids int4[] NOT NULL,
                    atom_impacts real[] NOT NULL
                )
            """)
            conn.execute("""
                INSERT INTO ii42_beir15.docs_smoke(doc_id, text_content)
                VALUES
                    ('doc-a', 'alpha semantic'),
                    ('doc-b', 'beta semantic'),
                    ('doc-c', 'alpha residual')
            """)
            conn.execute("""
                INSERT INTO public.p2_smoke_atoms(
                    doc_id,
                    atom_ids,
                    atom_impacts
                )
                VALUES
                    ('doc-a', ARRAY[0, 5], ARRAY[1.0, 1.0]::real[]),
                    ('doc-b', ARRAY[1, 6], ARRAY[1.0, 0.8]::real[]),
                    ('doc-c', ARRAY[0, 7], ARRAY[0.5, 0.9]::real[])
            """)
            conn.execute("""
                INSERT INTO ii42_beir15.dataset_manifest(dataset, table_name)
                VALUES ('smoke', 'docs_smoke')
            """)
            conn.execute("""
                INSERT INTO ii42_beir15.qrels(
                    dataset,
                    query_id,
                    doc_id,
                    score
                )
                VALUES ('smoke', 'query-a', 'doc-a', 1.0)
            """)


def test_publish_and_evaluate_p2_product_path(tmp_path: Path) -> None:
    admin_dsn = 'dbname=postgres'
    db_name = generated_db_name()
    create_database(admin_dsn, db_name)
    try:
        dsn = f'dbname={db_name}'
        setup_schema(dsn)
        vocabulary = tmp_path / 'vocabulary.json'
        query_atoms = tmp_path / 'queries.jsonl'
        raw_semantic = tmp_path / 'raw_semantic.json'
        compiled_query = tmp_path / 'compiled_query.json'
        publish_output = tmp_path / 'publish.json'
        eval_output = tmp_path / 'eval.json'
        vocabulary.write_text(
            json.dumps(['alpha', 'beta', 'gamma', 'delta', 'epsilon']) + '\n',
            encoding='utf-8',
        )
        query_atoms.write_text(
            json.dumps(
                {
                    'atom_ids': [0, 5],
                    'atom_impacts': [1.0, 1.0],
                    'id': 'query-a',
                },
            ) + '\n',
            encoding='utf-8',
        )
        raw_semantic.write_text(
            json.dumps({'atom_ids': [0], 'atom_impacts': [1.0]}) + '\n',
            encoding='utf-8',
        )

        subprocess.run(
            [
                sys.executable,
                'scripts/publish_p2_b1125_to_ii42_pg.py',
                '--dsn',
                dsn,
                '--dataset',
                'smoke',
                '--source-table',
                'public.p2_smoke_atoms',
                '--lexical-vocabulary',
                str(vocabulary),
                '--query-atoms',
                str(query_atoms),
                '--model-root',
                str(tmp_path / 'models'),
                '--recreate-index',
                '--publish',
                '--output',
                str(publish_output),
            ],
            check=True,
        )
        published = json.loads(publish_output.read_text(encoding='utf-8'))
        assert published['product'] == 'P2'
        assert published['published'] is True
        assert published['build_plan']['can_publish'] is True
        assert published['source_audit']['identity']['base_rows'] == 3
        assert published['source_audit']['identity']['missing_source_rows'] == 0
        assert published['status']['index_options']['model_only'] is True
        assert published['status']['generation_payload_bytes'] > 0
        assert published['query_calibration_statistics'][
            'document_count'
        ] == 3
        model_path = Path(published['model_path'])
        model_manifest = json.loads(
            (model_path / 'manifest.json').read_text(encoding='utf-8'),
        )
        assert model_manifest['runtime_parameters'][
            'query_compiler_ready'
        ] is True
        assert (
            model_path / 'calibration/query_calibration_stats.npz'
        ).is_file()
        runtime_rms = (
            model_path / 'calibration/query_calibration_rms.f32'
        )
        assert runtime_rms.is_file()
        header = runtime_rms.read_bytes()[:24]
        magic, version, total_dims, document_count = struct.unpack(
            '<8sIIQ',
            header,
        )
        assert magic == b'II42P2R1'
        assert version == 1
        assert total_dims == model_manifest['latent_dims']
        assert document_count == 3
        assert model_manifest['artifacts'][
            'query_calibration_runtime'
        ]['path'] == 'calibration/query_calibration_rms.f32'

        subprocess.run(
            [
                sys.executable,
                'scripts/compile_p2_b1125_query.py',
                '--checkout',
                str(model_path),
                '--text',
                'alpha alpha',
                '--raw-semantic-json',
                str(raw_semantic),
                '--output',
                str(compiled_query),
            ],
            check=True,
        )
        compiled = json.loads(compiled_query.read_text(encoding='utf-8'))
        assert compiled['atom_ids'] == [0, 5]
        assert compiled['atom_impacts'][0] == 2.0
        assert compiled['atom_impacts'][1] > 0.0
        assert compiled['compiler']['query_scale'] >= 3.1408

        with psycopg.connect(dsn) as conn:
            rows = conn.execute("""
                SELECT rank, doc_id, score
                FROM ii42_model_query_atoms_with_ids(
                    'ii42_beir15.docs_smoke_p2_b1125_idx'::regclass,
                    ARRAY[0, 5]::int4[],
                    ARRAY[1.0, 1.0]::real[],
                    3
                )
                ORDER BY rank
            """).fetchall()
            options = conn.execute("""
                SELECT ii42_index_model_options(
                    'ii42_beir15.docs_smoke_p2_b1125_idx'::regclass
                )
            """).fetchone()[0]
            scoring_config = conn.execute("""
                SELECT ii42_model_scoring_config(
                    'ii42_beir15.docs_smoke_p2_b1125_idx'::regclass
                )
            """).fetchone()[0]
            text_query_with_ids = conn.execute("""
                SELECT to_regprocedure(
                    'ii42_model_query_text_with_ids('
                    'regclass,text,integer,tid[])'
                )
            """).fetchone()[0]
        assert rows[0][1] == 'doc-a'
        assert float(rows[0][2]) > float(rows[1][2])
        assert options['model_only'] is True
        assert scoring_config['profile'] == 'p2_unified_sparse_dot_v1'
        assert scoring_config['score_inputs'] == [
            'lexical_postings',
            'semantic_postings',
        ]
        assert scoring_config['score'] == (
            'sum(query_impact * document_impact)'
        )
        assert 'weights' not in scoring_config
        assert text_query_with_ids is not None

        subprocess.run(
            [
                sys.executable,
                'scripts/evaluate_p2_product_pg.py',
                '--dsn',
                dsn,
                '--dataset',
                'smoke',
                '--index-regclass',
                'ii42_beir15.docs_smoke_p2_b1125_idx',
                '--query-atoms-jsonl',
                str(query_atoms),
                '--candidate-k',
                '100',
                '--warmup-queries',
                '1',
                '--output-json',
                str(eval_output),
            ],
            check=True,
        )
        evaluated = json.loads(eval_output.read_text(encoding='utf-8'))
        assert evaluated['summary']['query_count'] == 1
        assert evaluated['summary']['ndcg_at_10'] == 1.0
        assert evaluated['summary']['map_at_100'] == 1.0
        assert evaluated['summary']['recall_at_100'] == 1.0
        assert evaluated['summary']['mrr_at_20'] == 1.0
    finally:
        drop_database(admin_dsn, db_name)
