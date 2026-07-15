import json
import sys
from pathlib import Path
import uuid

import pytest
import psycopg
from psycopg import sql


SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_p2_b1125_native_workflow import (  # noqa: E402
    deployment_is_ready,
    source_route,
)
from evaluate_p2_product_pg import load_queries  # noqa: E402
from prepare_m1916_sparse_npz_pg import (  # noqa: E402
    default_postings_doc_relation,
    drop_empty_surface,
)


def test_deployment_ready_requires_full_native_contract() -> None:
    status = {
        'atom_query_ready': True,
        'generation_ready': True,
        'runtime_ready': True,
        'scoring_ready': True,
        'text_query_ready': True,
        'index_status': {'is_compatible': True},
        'runtime_status': {
            'runtime': {'model_id': 'ii42_p2_test'},
        },
    }

    assert deployment_is_ready(
        status,
        expected_model_id='ii42_p2_test',
    )
    assert not deployment_is_ready(
        status,
        expected_model_id='ii42_p2_other',
    )
    status['text_query_ready'] = False
    assert not deployment_is_ready(
        status,
        expected_model_id='ii42_p2_test',
    )


def test_source_route_reads_frozen_query_metadata(tmp_path: Path) -> None:
    query_atoms = tmp_path / 'queries.jsonl'
    query_atoms.write_text(
        json.dumps({
            'id': 'query-a',
            'metadata': {'route': 'm1934_b1.125_rms_m4'},
        }) + '\n',
        encoding='utf-8',
    )

    assert source_route(query_atoms) == 'm1934_b1.125_rms_m4'


def test_native_text_query_does_not_require_sidecar_atoms(
    tmp_path: Path,
) -> None:
    query_input = tmp_path / 'query_text.jsonl'
    query_input.write_text(
        json.dumps({'id': 'query-a', 'text': 'alpha semantic'}) + '\n',
        encoding='utf-8',
    )

    queries = load_queries(query_input, require_text=True)
    assert queries[0].atom_ids == []
    assert queries[0].atom_impacts == []
    with pytest.raises(ValueError, match='atom_ids must be non-empty'):
        load_queries(query_input)


def test_drop_empty_interrupted_surface() -> None:
    schema = f'ii42_p2_empty_{uuid.uuid4().hex[:10]}'
    atom_relation = f'{schema}.atoms'
    postings_relation = f'{schema}.postings'
    document_relation = default_postings_doc_relation(postings_relation)
    try:
        with psycopg.connect('dbname=postgres') as conn:
            for relation in (
                atom_relation,
                postings_relation,
                document_relation,
            ):
                relation_schema, relation_table = relation.split('.', 1)
                conn.execute(
                    sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
                        sql.Identifier(relation_schema),
                    ),
                )
                conn.execute(
                    sql.SQL('CREATE UNLOGGED TABLE {}.{} (value int4)').format(
                        sql.Identifier(relation_schema),
                        sql.Identifier(relation_table),
                    ),
                )
            assert drop_empty_surface(
                conn,
                atom_relation=atom_relation,
                postings_relation=postings_relation,
            )
            for relation in (
                atom_relation,
                postings_relation,
                document_relation,
            ):
                row = conn.execute(
                    'SELECT to_regclass(%s)',
                    (relation,),
                ).fetchone()
                assert row is not None and row[0] is None
    finally:
        with psycopg.connect('dbname=postgres', autocommit=True) as conn:
            conn.execute(
                sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
                    sql.Identifier(schema),
                ),
            )
