import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psycopg
from psycopg import sql


def generated_db_name() -> str:
    stamp = int(time.time())
    return f'ii42_p1_publish_smoke_{os.getpid()}_{stamp}'


def admin_execute(admin_dsn: str, query: sql.SQL, params: tuple = ()) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(query, params)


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


def write_atom_jsonl(path: Path) -> None:
    rows = [
        {
            'atom_ids': [0, 3],
            'atom_impacts': [1.0, 0.5],
            'atom_sources': [1, 1],
            'id': 'doc-a',
        },
        {
            'atom_ids': [0, 2],
            'atom_impacts': [0.4, 0.9],
            'atom_sources': [1, 1],
            'id': 'doc-b',
        },
        {
            'atom_ids': [3, 4],
            'atom_impacts': [0.8, 0.7],
            'atom_sources': [1, 1],
            'id': 'doc-c',
        },
    ]
    path.write_text(
        ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows),
        encoding='utf-8',
    )


def setup_minimal_beir_schema(dsn: str) -> None:
    with psycopg.connect(dsn) as conn:
        with conn.transaction():
            conn.execute('CREATE EXTENSION ii42')
            conn.execute('CREATE SCHEMA ii42_beir15')
            conn.execute("""
                CREATE TABLE ii42_beir15.dataset_manifest (
                    dataset text PRIMARY KEY,
                    table_name text NOT NULL,
                    expected_docs bigint NOT NULL,
                    expected_queries bigint,
                    expected_qrels bigint,
                    loaded_docs bigint,
                    loaded_queries bigint,
                    loaded_qrels bigint,
                    vector_lists integer,
                    vector_probes integer,
                    source_path text,
                    status text NOT NULL DEFAULT 'indexed',
                    updated_at timestamptz NOT NULL DEFAULT now()
                )
            """)
            conn.execute("""
                CREATE TABLE ii42_beir15.docs_nfcorpus (
                    doc_id text NOT NULL,
                    text_content text NOT NULL,
                    metadata jsonb NOT NULL DEFAULT '{}'::jsonb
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
                INSERT INTO ii42_beir15.docs_nfcorpus(doc_id, text_content)
                VALUES
                    ('doc-a', 'body doc-a'),
                    ('doc-b', 'body doc-b'),
                    ('doc-c', 'body doc-c')
            """)
            conn.execute("""
                CREATE INDEX docs_nfcorpus_bm25_idx
                ON ii42_beir15.docs_nfcorpus
                USING ii42 (text_content)
            """)
            conn.execute("""
                INSERT INTO ii42_beir15.dataset_manifest (
                    dataset,
                    table_name,
                    expected_docs,
                    loaded_docs,
                    status
                )
                VALUES ('nfcorpus', 'docs_nfcorpus', 3, 3, 'indexed')
            """)
            conn.execute("""
                INSERT INTO ii42_beir15.qrels(dataset, query_id, doc_id, score)
                VALUES ('nfcorpus', 'query-a', 'doc-a', 1.0)
            """)


def test_publish_operator_runs_existing_model_backed_path(
    tmp_path: Path,
) -> None:
    admin_dsn = 'dbname=postgres'
    db_name = generated_db_name()
    create_database(admin_dsn, db_name)
    try:
        dsn = f'dbname={db_name}'
        setup_minimal_beir_schema(dsn)
        atom_jsonl = tmp_path / 'atoms.jsonl'
        output_json = tmp_path / 'publish.json'
        model_root = tmp_path / 'models'
        query_jsonl = tmp_path / 'query_atoms.jsonl'
        eval_json = tmp_path / 'eval.json'
        write_atom_jsonl(atom_jsonl)
        query_jsonl.write_text(
            json.dumps(
                {
                    'atom_ids': [0, 3],
                    'atom_impacts': [1.0, 0.75],
                    'id': 'query-a',
                    'text': 'body doc-a',
                },
                sort_keys=True,
            ) + '\n',
            encoding='utf-8',
        )

        subprocess.run(
            [
                sys.executable,
                'scripts/publish_p1_atoms_to_ii42_pg.py',
                '--dsn',
                dsn,
                '--dataset',
                'nfcorpus',
                '--atom-jsonl',
                str(atom_jsonl),
                '--alpha',
                '0.10',
                '--model-root',
                str(model_root),
                '--publish',
                '--output',
                str(output_json),
            ],
            check=True,
        )

        payload = json.loads(output_json.read_text(encoding='utf-8'))
        assert payload['published'] is True
        assert payload['build_plan']['can_publish'] is True
        assert payload['build_plan']['requires_query_runtime'] is False
        assert payload['deployment_status']['atom_query_ready'] is True
        assert payload['deployment_status']['text_query_ready'] is False
        assert payload['atom_table'] == 'ii42_p1.nfcorpus_p1_a010_atoms'
        assert payload['index_name'] == 'ii42_beir15.docs_nfcorpus_p1_a010_idx'

        with psycopg.connect(dsn) as conn:
            rows = conn.execute("""
                SELECT q.doc_ord, q.rank, q.score
                FROM ii42_model_query_atoms(
                    'ii42_beir15.docs_nfcorpus_p1_a010_idx'::regclass,
                    ARRAY[0, 3]::int4[],
                    ARRAY[1.0, 0.75]::real[],
                    3
                ) AS q
                ORDER BY q.rank
            """).fetchall()
        assert [row[0] for row in rows] == [0, 2, 1]
        assert [row[1] for row in rows] == [1, 2, 3]
        assert float(rows[0][2]) > float(rows[1][2])

        subprocess.run(
            [
                sys.executable,
                'scripts/evaluate_p1_native_atoms_pg.py',
                '--dsn',
                dsn,
                '--dataset',
                'nfcorpus',
                '--index-regclass',
                'ii42_beir15.docs_nfcorpus_p1_a010_idx',
                '--doc-atom-table',
                'ii42_p1.nfcorpus_p1_a010_atoms',
                '--query-atoms-jsonl',
                str(query_jsonl),
                '--k',
                '3',
                '--output-json',
                str(eval_json),
            ],
            check=True,
        )
        eval_payload = json.loads(eval_json.read_text(encoding='utf-8'))
        assert eval_payload['summary']['query_count'] == 1
        assert eval_payload['summary']['ndcg_at_10'] == 1.0
        assert eval_payload['summary']['map_at_100'] == 1.0
        assert eval_payload['summary']['recall_at_100'] == 1.0
        assert eval_payload['summary']['mrr_at_20'] == 1.0

        table_eval_json = tmp_path / 'table_eval.json'
        subprocess.run(
            [
                sys.executable,
                'scripts/evaluate_p1_native_atoms_pg.py',
                '--dsn',
                dsn,
                '--dataset',
                'nfcorpus',
                '--semantic-backend',
                'table',
                '--ensure-atom-gin-index',
                '--query-mode',
                'hybrid',
                '--bm25-index-regclass',
                'ii42_beir15.docs_nfcorpus_bm25_idx',
                '--docs-table',
                'ii42_beir15.docs_nfcorpus',
                '--doc-atom-table',
                'ii42_p1.nfcorpus_p1_a010_atoms',
                '--query-atoms-jsonl',
                str(query_jsonl),
                '--k',
                '3',
                '--output-json',
                str(table_eval_json),
            ],
            check=True,
        )
        table_payload = json.loads(table_eval_json.read_text(encoding='utf-8'))
        assert table_payload['semantic_backend'] == 'table'
        assert table_payload['summary']['query_count'] == 1
        assert table_payload['summary']['ndcg_at_10'] == 1.0
        assert table_payload['summary']['recall_at_100'] == 1.0

        postings_eval_json = tmp_path / 'postings_eval.json'
        subprocess.run(
            [
                sys.executable,
                'scripts/evaluate_p1_native_atoms_pg.py',
                '--dsn',
                dsn,
                '--dataset',
                'nfcorpus',
                '--semantic-backend',
                'postings',
                '--ensure-atom-postings-table',
                '--query-mode',
                'hybrid',
                '--bm25-index-regclass',
                'ii42_beir15.docs_nfcorpus_bm25_idx',
                '--docs-table',
                'ii42_beir15.docs_nfcorpus',
                '--doc-atom-table',
                'ii42_p1.nfcorpus_p1_a010_atoms',
                '--query-atoms-jsonl',
                str(query_jsonl),
                '--k',
                '3',
                '--output-json',
                str(postings_eval_json),
            ],
            check=True,
        )
        postings_payload = json.loads(
            postings_eval_json.read_text(encoding='utf-8'),
        )
        assert postings_payload['semantic_backend'] == 'postings'
        assert postings_payload['summary']['query_count'] == 1
        assert postings_payload['summary']['ndcg_at_10'] == 1.0
        assert postings_payload['summary']['recall_at_100'] == 1.0

        head_eval_json = tmp_path / 'postings_head_eval.json'
        subprocess.run(
            [
                sys.executable,
                'scripts/evaluate_p1_native_atoms_pg.py',
                '--dsn',
                dsn,
                '--dataset',
                'nfcorpus',
                '--semantic-backend',
                'postings_head',
                '--ensure-atom-postings-head-table',
                '--query-mode',
                'hybrid',
                '--bm25-index-regclass',
                'ii42_beir15.docs_nfcorpus_bm25_idx',
                '--docs-table',
                'ii42_beir15.docs_nfcorpus',
                '--doc-atom-table',
                'ii42_p1.nfcorpus_p1_a010_atoms',
                '--query-atoms-jsonl',
                str(query_jsonl),
                '--k',
                '3',
                '--output-json',
                str(head_eval_json),
            ],
            check=True,
        )
        head_payload = json.loads(head_eval_json.read_text(encoding='utf-8'))
        assert head_payload['semantic_backend'] == 'postings_head'
        assert head_payload['postings_head_size'] == 128
        assert head_payload['summary']['query_count'] == 1
        assert head_payload['summary']['ndcg_at_10'] == 1.0
        assert head_payload['summary']['recall_at_100'] == 1.0

        shard_output_json = tmp_path / 'generation_shards.json'
        subprocess.run(
            [
                sys.executable,
                'scripts/publish_p1_atom_shards_to_ii42_pg.py',
                '--dsn',
                dsn,
                '--source-table',
                'ii42_p1.nfcorpus_p1_a010_atoms',
                '--generation-prefix',
                'nfcorpus_p1_a010_shard',
                '--shard-size',
                '2',
                '--output',
                str(shard_output_json),
            ],
            check=True,
        )
        shard_payload = json.loads(
            shard_output_json.read_text(encoding='utf-8'),
        )
        assert shard_payload['generation_ids'] == [
            'nfcorpus_p1_a010_shard_0000',
            'nfcorpus_p1_a010_shard_0001',
        ]

        shard_eval_json = tmp_path / 'generation_shards_eval.json'
        subprocess.run(
            [
                sys.executable,
                'scripts/evaluate_p1_native_atoms_pg.py',
                '--dsn',
                dsn,
                '--dataset',
                'nfcorpus',
                '--semantic-backend',
                'generation_shards',
                '--generation-ids',
                ','.join(shard_payload['generation_ids']),
                '--query-mode',
                'hybrid',
                '--bm25-index-regclass',
                'ii42_beir15.docs_nfcorpus_bm25_idx',
                '--docs-table',
                'ii42_beir15.docs_nfcorpus',
                '--doc-atom-table',
                'ii42_p1.nfcorpus_p1_a010_atoms',
                '--query-atoms-jsonl',
                str(query_jsonl),
                '--k',
                '3',
                '--output-json',
                str(shard_eval_json),
            ],
            check=True,
        )
        shard_eval_payload = json.loads(
            shard_eval_json.read_text(encoding='utf-8'),
        )
        assert shard_eval_payload['semantic_backend'] == 'generation_shards'
        assert shard_eval_payload['generation_ids'] == (
            shard_payload['generation_ids']
        )
        assert shard_eval_payload['summary']['query_count'] == 1
        assert shard_eval_payload['summary']['ndcg_at_10'] == 1.0
        assert shard_eval_payload['summary']['recall_at_100'] == 1.0
    finally:
        drop_database(admin_dsn, db_name)


def test_native_surface_matrix_runs_existing_model_backed_path(
    tmp_path: Path,
) -> None:
    admin_dsn = 'dbname=postgres'
    db_name = generated_db_name()
    create_database(admin_dsn, db_name)
    try:
        dsn = f'dbname={db_name}'
        setup_minimal_beir_schema(dsn)

        atom_root = tmp_path / 'atom_root'
        dataset_root = atom_root / 'nfcorpus'
        dataset_root.mkdir(parents=True)
        doc_atoms = dataset_root / 'documents.p1_atoms.jsonl'
        query_atoms = dataset_root / 'queries.p1_atoms.jsonl'
        write_atom_jsonl(doc_atoms)
        query_atoms.write_text(
            json.dumps(
                {
                    'atom_ids': [0, 3],
                    'atom_impacts': [1.0, 0.75],
                    'id': 'query-a',
                    'text': 'body doc-a',
                },
                sort_keys=True,
            ) + '\n',
            encoding='utf-8',
        )

        output_root = tmp_path / 'matrix'
        subprocess.run(
            [
                sys.executable,
                'scripts/run_m603_p1_native_surface_matrix.py',
                '--dsn',
                dsn,
                '--surface',
                'smoke',
                '--datasets',
                'nfcorpus',
                '--doc-atom-root',
                str(atom_root),
                '--model-root',
                str(tmp_path / 'models'),
                '--output-root',
                str(output_root),
                '--alphas',
                '0.10,0.125',
                '--k',
                '3',
            ],
            check=True,
        )

        payload = json.loads(
            (output_root / 'm603_p1_native_smoke_matrix.json').read_text(
                encoding='utf-8',
            ),
        )
        assert payload['manifest']['schema'] == (
            'm603_p1_native_fixed_alpha_matrix_v1'
        )
        assert len(payload['rows']) == 2
        assert payload['skipped'] == []
        assert payload['macro']['P1-a010']['query_count'] == 1
        assert payload['macro']['P1-a0125']['query_count'] == 1
        assert payload['macro']['P1-a010']['ndcg_at_10'] == 1.0
        assert payload['macro']['P1-a0125']['recall_at_100'] == 1.0
    finally:
        drop_database(admin_dsn, db_name)


def test_native_surface_matrix_runs_table_backed_path(
    tmp_path: Path,
) -> None:
    admin_dsn = 'dbname=postgres'
    db_name = generated_db_name()
    create_database(admin_dsn, db_name)
    try:
        dsn = f'dbname={db_name}'
        setup_minimal_beir_schema(dsn)

        atom_root = tmp_path / 'atom_root'
        dataset_root = atom_root / 'nfcorpus'
        dataset_root.mkdir(parents=True)
        doc_atoms = dataset_root / 'documents.p1_atoms.jsonl'
        query_atoms = dataset_root / 'queries.p1_atoms.jsonl'
        write_atom_jsonl(doc_atoms)
        query_atoms.write_text(
            json.dumps(
                {
                    'atom_ids': [0, 3],
                    'atom_impacts': [1.0, 0.75],
                    'id': 'query-a',
                    'text': 'body doc-a',
                },
                sort_keys=True,
            ) + '\n',
            encoding='utf-8',
        )

        output_root = tmp_path / 'matrix'
        subprocess.run(
            [
                sys.executable,
                'scripts/run_m603_p1_native_surface_matrix.py',
                '--dsn',
                dsn,
                '--surface',
                'smoke',
                '--datasets',
                'nfcorpus',
                '--doc-atom-root',
                str(atom_root),
                '--model-root',
                str(tmp_path / 'models'),
                '--output-root',
                str(output_root),
                '--alphas',
                '0.10',
                '--semantic-backend',
                'table',
                '--ensure-atom-gin-index',
                '--k',
                '3',
            ],
            check=True,
        )

        payload = json.loads(
            (output_root / 'm603_p1_native_smoke_matrix.json').read_text(
                encoding='utf-8',
            ),
        )
        assert len(payload['rows']) == 1
        assert payload['rows'][0]['index_name'] == ''
        assert payload['rows'][0]['summary']['query_count'] == 1
        assert payload['rows'][0]['summary']['ndcg_at_10'] == 1.0
        publish_payload = json.loads(
            (
                output_root
                / 'smoke'
                / 'nfcorpus'
                / 'P1-a010'
                / 'publish.json'
            ).read_text(encoding='utf-8'),
        )
        assert publish_payload['published'] is False
        assert publish_payload['semantic_backend'] == 'table'
    finally:
        drop_database(admin_dsn, db_name)


def test_native_surface_matrix_runs_postings_backed_path(
    tmp_path: Path,
) -> None:
    admin_dsn = 'dbname=postgres'
    db_name = generated_db_name()
    create_database(admin_dsn, db_name)
    try:
        dsn = f'dbname={db_name}'
        setup_minimal_beir_schema(dsn)

        atom_root = tmp_path / 'atom_root'
        dataset_root = atom_root / 'nfcorpus'
        dataset_root.mkdir(parents=True)
        doc_atoms = dataset_root / 'documents.p1_atoms.jsonl'
        query_atoms = dataset_root / 'queries.p1_atoms.jsonl'
        write_atom_jsonl(doc_atoms)
        query_atoms.write_text(
            json.dumps(
                {
                    'atom_ids': [0, 3],
                    'atom_impacts': [1.0, 0.75],
                    'id': 'query-a',
                    'text': 'body doc-a',
                },
                sort_keys=True,
            ) + '\n',
            encoding='utf-8',
        )

        output_root = tmp_path / 'matrix'
        subprocess.run(
            [
                sys.executable,
                'scripts/run_m603_p1_native_surface_matrix.py',
                '--dsn',
                dsn,
                '--surface',
                'smoke',
                '--datasets',
                'nfcorpus',
                '--doc-atom-root',
                str(atom_root),
                '--model-root',
                str(tmp_path / 'models'),
                '--output-root',
                str(output_root),
                '--alphas',
                '0.10',
                '--semantic-backend',
                'postings',
                '--ensure-atom-postings-table',
                '--k',
                '3',
            ],
            check=True,
        )

        payload = json.loads(
            (output_root / 'm603_p1_native_smoke_matrix.json').read_text(
                encoding='utf-8',
            ),
        )
        assert len(payload['rows']) == 1
        assert payload['rows'][0]['summary']['query_count'] == 1
        assert payload['rows'][0]['summary']['ndcg_at_10'] == 1.0
        eval_payload = json.loads(
            (
                output_root
                / 'smoke'
                / 'nfcorpus'
                / 'P1-a010'
                / 'eval.json'
            ).read_text(encoding='utf-8'),
        )
        assert eval_payload['semantic_backend'] == 'postings'
        assert eval_payload['atom_postings_table'] == (
            'ii42_p1.nfcorpus_p1_a010_atoms_postings'
        )
    finally:
        drop_database(admin_dsn, db_name)


def test_native_surface_matrix_runs_postings_head_path(
    tmp_path: Path,
) -> None:
    admin_dsn = 'dbname=postgres'
    db_name = generated_db_name()
    create_database(admin_dsn, db_name)
    try:
        dsn = f'dbname={db_name}'
        setup_minimal_beir_schema(dsn)

        atom_root = tmp_path / 'atom_root'
        dataset_root = atom_root / 'nfcorpus'
        dataset_root.mkdir(parents=True)
        doc_atoms = dataset_root / 'documents.p1_atoms.jsonl'
        query_atoms = dataset_root / 'queries.p1_atoms.jsonl'
        write_atom_jsonl(doc_atoms)
        query_atoms.write_text(
            json.dumps(
                {
                    'atom_ids': [0, 3],
                    'atom_impacts': [1.0, 0.75],
                    'id': 'query-a',
                    'text': 'body doc-a',
                },
                sort_keys=True,
            ) + '\n',
            encoding='utf-8',
        )

        output_root = tmp_path / 'matrix'
        subprocess.run(
            [
                sys.executable,
                'scripts/run_m603_p1_native_surface_matrix.py',
                '--dsn',
                dsn,
                '--surface',
                'smoke',
                '--datasets',
                'nfcorpus',
                '--doc-atom-root',
                str(atom_root),
                '--model-root',
                str(tmp_path / 'models'),
                '--output-root',
                str(output_root),
                '--alphas',
                '0.10',
                '--semantic-backend',
                'postings_head',
                '--ensure-atom-postings-head-table',
                '--k',
                '3',
            ],
            check=True,
        )

        payload = json.loads(
            (output_root / 'm603_p1_native_smoke_matrix.json').read_text(
                encoding='utf-8',
            ),
        )
        assert len(payload['rows']) == 1
        assert payload['rows'][0]['summary']['query_count'] == 1
        assert payload['rows'][0]['summary']['ndcg_at_10'] == 1.0
        eval_payload = json.loads(
            (
                output_root
                / 'smoke'
                / 'nfcorpus'
                / 'P1-a010'
                / 'eval.json'
            ).read_text(encoding='utf-8'),
        )
        assert eval_payload['semantic_backend'] == 'postings_head'
        assert eval_payload['atom_postings_head_table'] == (
            'ii42_p1.nfcorpus_p1_a010_atoms_postings_head'
        )
    finally:
        drop_database(admin_dsn, db_name)


def test_native_surface_matrix_plan_only_allows_missing_atoms(
    tmp_path: Path,
) -> None:
    admin_dsn = 'dbname=postgres'
    db_name = generated_db_name()
    create_database(admin_dsn, db_name)
    try:
        dsn = f'dbname={db_name}'
        setup_minimal_beir_schema(dsn)

        output_root = tmp_path / 'matrix'
        result = subprocess.run(
            [
                sys.executable,
                'scripts/run_m603_p1_native_surface_matrix.py',
                '--dsn',
                dsn,
                '--surface',
                'smoke',
                '--datasets',
                'nfcorpus',
                '--doc-atom-root',
                str(tmp_path / 'missing_atoms'),
                '--model-root',
                str(tmp_path / 'models'),
                '--output-root',
                str(output_root),
                '--alphas',
                '0.10,0.125',
                '--plan-only',
            ],
            capture_output=True,
            check=False,
            text=True,
        )

        assert result.returncode == 0, result.stderr
        payload = json.loads(
            (output_root / 'm603_p1_native_smoke_matrix.json').read_text(
                encoding='utf-8',
            ),
        )
        assert payload['config']['plan_only'] is True
        assert payload['skipped'] == []
        assert [row['status'] for row in payload['rows']] == [
            'planned',
            'planned',
        ]
        assert payload['rows'][0]['missing'] == [
            str(tmp_path / 'missing_atoms/nfcorpus/documents.p1_atoms.jsonl'),
            str(tmp_path / 'missing_atoms/nfcorpus/queries.p1_atoms.jsonl'),
        ]
        with psycopg.connect(dsn) as conn:
            row = conn.execute(
                """
                SELECT count(*)
                FROM pg_namespace
                WHERE nspname = 'ii42_p1'
                """,
            ).fetchone()
        assert row[0] == 0
    finally:
        drop_database(admin_dsn, db_name)
