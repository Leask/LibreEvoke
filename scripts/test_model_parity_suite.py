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
from dataclasses import dataclass
from pathlib import Path


DB_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
REPO_ROOT = Path(__file__).resolve().parent.parent


def f32(value: float) -> float:
    return struct.unpack('!f', struct.pack('!f', value))[0]


@dataclass(frozen=True)
class QueryFixture:
    query_id: str
    atoms: list[int]
    weights: list[float]


@dataclass(frozen=True)
class PayloadFixture:
    doc_ids: list[str]
    atom_names: list[str]
    atom_sources: list[int]
    doc_starts: list[int]
    doc_atom_ids: list[int]
    doc_impacts: list[float]
    head_starts: list[int]
    head_doc_ords: list[int]
    head_impacts: list[float]
    queries: list[QueryFixture]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run model-backed query parity checks.',
    )
    parser.add_argument('--psql', default='psql')
    parser.add_argument('--admin-db', default='postgres')
    parser.add_argument('--db', default='ii42_model_parity_smoke')
    parser.add_argument('--docs', type=int, default=64)
    parser.add_argument('--atoms', type=int, default=16)
    parser.add_argument('--queries', type=int, default=8)
    parser.add_argument('--doc-active', type=int, default=4)
    parser.add_argument('--query-active', type=int, default=4)
    parser.add_argument('--top-k', type=int, default=12)
    parser.add_argument('--keep-db', action='store_true')
    return parser.parse_args()


def quote_sql(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def array_sql(values: list[object], cast: str) -> str:
    if not values:
        return f'ARRAY[]::{cast}[]'
    rendered: list[str] = []
    for value in values:
        if isinstance(value, str):
            rendered.append(quote_sql(value))
        elif isinstance(value, float):
            rendered.append(f'{value:.6f}')
        else:
            rendered.append(str(value))
    return f'ARRAY[{", ".join(rendered)}]::{cast}[]'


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
        'admission_policy': {
            'bm25_candidates': 100,
            'sae_candidates': 100,
            'candidate_union': True,
        },
        'fanout_policy': {
            'max_atom_df': 0.05,
            'high_df_action': 'downweight',
        },
    }
    path.write_text(
        json.dumps(payload, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return sha256_file(path)


def psql_cmd(args: argparse.Namespace, dbname: str) -> list[str]:
    return [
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


def validate_db_name(dbname: str) -> None:
    if DB_NAME_RE.fullmatch(dbname) is None:
        raise ValueError(f'unsafe database name: {dbname}')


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


def build_fixture(args: argparse.Namespace) -> PayloadFixture:
    if args.docs <= 0 or args.atoms <= 0:
        raise ValueError('docs and atoms must be positive')
    if args.doc_active <= 0 or args.query_active <= 0:
        raise ValueError('doc-active and query-active must be positive')

    doc_ids = [f'doc-{doc:04d}' for doc in range(args.docs)]
    atom_names = [f'atom:{atom:04d}' for atom in range(args.atoms)]
    atom_sources = [
        1 if atom % 3 == 0 else 0
        for atom in range(args.atoms)
    ]

    doc_starts = [0]
    doc_atom_ids: list[int] = []
    doc_impacts: list[float] = []
    doc_vectors: list[dict[int, float]] = []
    for doc in range(args.docs):
        row: dict[int, float] = {}
        for offset in range(args.doc_active):
            atom = (doc * 7 + offset * 5 + 3) % args.atoms
            raw = ((doc + 11) * (offset + 3) + atom * 13) % 97
            impact = f32(round(0.05 + raw / 100.0, 6))
            row[atom] = max(row.get(atom, 0.0), impact)
        for atom, impact in sorted(row.items()):
            doc_atom_ids.append(atom)
            doc_impacts.append(impact)
        doc_starts.append(len(doc_atom_ids))
        doc_vectors.append(row)

    head_rows: list[list[tuple[int, float]]] = []
    for atom in range(args.atoms):
        docs_for_atom = [
            (doc, row[atom])
            for doc, row in enumerate(doc_vectors)
            if atom in row
        ]
        docs_for_atom.sort(key=lambda item: (-item[1], item[0]))
        head_rows.append(docs_for_atom)

    head_starts = [0]
    head_doc_ords: list[int] = []
    head_impacts: list[float] = []
    for row in head_rows:
        for doc, impact in row:
            head_doc_ords.append(doc)
            head_impacts.append(impact)
        head_starts.append(len(head_doc_ords))

    queries: list[QueryFixture] = []
    for query_ord in range(args.queries):
        atoms: list[int] = []
        for offset in range(args.query_active):
            atom = (query_ord * 11 + offset * 3 + 1) % args.atoms
            if atom not in atoms:
                atoms.append(atom)
        weights = [
            f32(round(1.0 / (index + 1), 6))
            for index in range(len(atoms))
        ]
        queries.append(QueryFixture(
            query_id=f'q-{query_ord:03d}',
            atoms=atoms,
            weights=weights,
        ))

    return PayloadFixture(
        doc_ids=doc_ids,
        atom_names=atom_names,
        atom_sources=atom_sources,
        doc_starts=doc_starts,
        doc_atom_ids=doc_atom_ids,
        doc_impacts=doc_impacts,
        head_starts=head_starts,
        head_doc_ords=head_doc_ords,
        head_impacts=head_impacts,
        queries=queries,
    )


def builder_expr(fixture: PayloadFixture, impact_head_size: int) -> str:
    return '\n'.join([
        'ii42_evidence_atom_build_generation(',
        f'    {impact_head_size},',
        f'    {array_sql(fixture.doc_ids, "text")},',
        f'    {array_sql(fixture.atom_names, "text")},',
        f'    {array_sql(fixture.atom_sources, "int2")},',
        f'    {array_sql(fixture.doc_starts, "int4")},',
        f'    {array_sql(fixture.doc_atom_ids, "int4")},',
        f'    {array_sql(fixture.doc_impacts, "real")},',
        f'    {array_sql(fixture.head_starts, "int4")},',
        f'    {array_sql(fixture.head_doc_ords, "int4")},',
        f'    {array_sql(fixture.head_impacts, "real")}',
        ')',
    ])


def table_builder_expr(impact_head_size: int) -> str:
    return '\n'.join([
        'ii42_evidence_atom_build_generation_from_table(',
        "    'parity.doc_atoms'::regclass,",
        "    'doc_id'::name,",
        "    'atom_ids'::name,",
        "    'atom_impacts'::name,",
        f'    {impact_head_size},',
        "    'atom_sources'::name",
        ')',
    ])


def doc_atom_values_sql(fixture: PayloadFixture) -> str:
    values: list[str] = []
    for doc_ord, doc_id in enumerate(fixture.doc_ids):
        start = fixture.doc_starts[doc_ord]
        end = fixture.doc_starts[doc_ord + 1]
        atom_ids = fixture.doc_atom_ids[start:end]
        impacts = fixture.doc_impacts[start:end]
        sources = [
            fixture.atom_sources[atom_id]
            for atom_id in atom_ids
        ]
        values.append(
            '('
            f'{quote_sql(doc_id)}, '
            f'{array_sql(atom_ids, "int4")}, '
            f'{array_sql(impacts, "real")}, '
            f'{array_sql(sources, "int2")}'
            ')'
        )
    return ',\n        '.join(values)


def expected_ranking(
    fixture: PayloadFixture,
    query: QueryFixture,
    top_k: int,
) -> list[int]:
    scores = [0.0 for _ in fixture.doc_ids]
    for doc_ord in range(len(fixture.doc_ids)):
        start = fixture.doc_starts[doc_ord]
        end = fixture.doc_starts[doc_ord + 1]
        row = {
            fixture.doc_atom_ids[index]: fixture.doc_impacts[index]
            for index in range(start, end)
        }
        for atom, weight in zip(query.atoms, query.weights):
            scores[doc_ord] += row.get(atom, 0.0) * weight

    ranked = [
        (doc_ord, score)
        for doc_ord, score in enumerate(scores)
        if score > 0.0
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return [
        doc_ord
        for doc_ord, score in ranked[:top_k]
    ]


def write_model_checkout(root: Path, fixture: PayloadFixture) -> Path:
    model_path = root / 'model_parity_model'
    model_path.mkdir()
    calibration_dir = model_path / 'calibration'
    calibration_dir.mkdir()
    scoring_path = calibration_dir / 'scoring_profile.json'
    scoring_sha = write_scoring_profile(scoring_path)
    runtime_queries = {
        query.query_id: {
            'atoms': query.atoms,
            'weights': query.weights,
        }
        for query in fixture.queries
    }
    manifest = {
        'schema_version': 1,
        'model_id': 'model_parity_model',
        'api_version': 'ii42_model_v1',
        'encoder_type': 'text_to_sae_atoms',
        'runtime': 'mock',
        'latent_dims': len(fixture.atom_names),
        'query_active': max(len(query.atoms) for query in fixture.queries),
        'doc_active': 0,
        'index_compatibility': {
            'atom_space': 'model_parity',
            'scoring': 'bm25sae_v1',
        },
        'runtime_test_queries': runtime_queries,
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


def setup_sql(model_path: Path, fixture: PayloadFixture, args: argparse.Namespace) -> str:
    escaped_path = str(model_path).replace("'", "''")
    values = ',\n        '.join(
        f'({doc_ord + 1}, {quote_sql(f"body {doc_id}")})'
        for doc_ord, doc_id in enumerate(fixture.doc_ids)
    )
    return f'''
    CREATE EXTENSION ii42;
    CREATE SCHEMA parity;

    SELECT ii42_model_create_table('parity', 'models');
    SELECT ii42_sae_generation_create_table('parity', 'generations');
    SELECT ii42_model_register(
        'parity.models'::regclass,
        'model_parity_model',
        '{escaped_path}',
        '{{"purpose": "model-parity"}}'::jsonb
    );

    CREATE TABLE docs (
        id int PRIMARY KEY,
        body text
    );
    INSERT INTO docs(id, body) VALUES
        {values};

    CREATE TABLE parity.doc_atoms (
        doc_id text PRIMARY KEY,
        atom_ids int4[] NOT NULL,
        atom_impacts real[] NOT NULL,
        atom_sources int2[] NOT NULL
    );
    INSERT INTO parity.doc_atoms(
        doc_id,
        atom_ids,
        atom_impacts,
        atom_sources
    ) VALUES
        {doc_atom_values_sql(fixture)};

    CREATE TABLE parity.bad_doc_atoms (
        doc_id text PRIMARY KEY,
        atom_ids int4[],
        atom_impacts real[],
        atom_sources int2[]
    );
    INSERT INTO parity.bad_doc_atoms VALUES (
        'bad-doc',
        ARRAY[1, 2]::int4[],
        ARRAY[0.5]::real[],
        ARRAY[0, 0]::int2[]
    );

    DO $$
    DECLARE
        status jsonb;
        bad_status jsonb;
    BEGIN
        SELECT ii42_evidence_atom_table_status(
            'parity.doc_atoms'::regclass,
            'doc_id'::name,
            'atom_ids'::name,
            'atom_impacts'::name,
            'atom_sources'::name
        )
        INTO status;

        IF (status->>'is_valid')::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'valid atom table rejected: %', status;
        END IF;
        IF (status->>'document_count')::int <> {len(fixture.doc_ids)} THEN
            RAISE EXCEPTION 'wrong document count: %', status;
        END IF;
        IF (status->>'posting_count')::int <> {len(fixture.doc_atom_ids)} THEN
            RAISE EXCEPTION 'wrong posting count: %', status;
        END IF;

        SELECT ii42_evidence_atom_table_status(
            'parity.bad_doc_atoms'::regclass,
            'doc_id'::name,
            'atom_ids'::name,
            'atom_impacts'::name,
            'atom_sources'::name
        )
        INTO bad_status;

        IF (bad_status->>'is_valid')::boolean IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'invalid atom table accepted: %', bad_status;
        END IF;
        IF (bad_status->>'length_mismatch_rows')::int <> 1 THEN
            RAISE EXCEPTION 'bad length mismatch diagnostics: %',
                bad_status;
        END IF;

    END;
    $$;

    CREATE INDEX docs_body_idx
    ON docs
    USING ii42 (body)
    WITH (
        sae = true,
        model = 'model_parity_model',
        model_path = '{escaped_path}',
        generation_table = 'parity.generations',
        generation_id = 'parity_generation',
        atom_space = 'model_parity',
        scoring_profile = 'bm25sae_v1'
    );

    DO $$
    DECLARE
        build_plan jsonb;
    BEGIN
        SELECT ii42_model_generation_build_plan(
            'docs_body_idx'::regclass,
            'parity.doc_atoms'::regclass,
            'doc_id'::name,
            'atom_ids'::name,
            'atom_impacts'::name,
            {args.docs},
            'atom_sources'::name
        )
        INTO build_plan;

        IF (build_plan->>'can_publish')::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'valid atom table cannot publish: %',
                build_plan;
        END IF;
    END;
    $$;

    SELECT ii42_model_generation_upsert_from_table(
        'docs_body_idx'::regclass,
        'parity.doc_atoms'::regclass,
        'doc_id'::name,
        'atom_ids'::name,
        'atom_impacts'::name,
        {args.docs},
        'atom_sources'::name,
        '{{"purpose": "model-parity"}}'::jsonb
    );

    DO $$
    DECLARE
        index_status jsonb;
    BEGIN
        SELECT ii42_model_index_status('docs_body_idx'::regclass)
        INTO index_status;

        IF index_status#>>'{{generation_metadata,builder}}'
           <> 'ii42_evidence_atom_build_generation_from_table' THEN
            RAISE EXCEPTION 'missing builder metadata: %', index_status;
        END IF;
        IF (
            index_status#>>'{{generation_metadata,atom_table_status,is_valid}}'
        )::boolean IS DISTINCT FROM true THEN
            RAISE EXCEPTION 'missing atom table status metadata: %',
                index_status;
        END IF;
        IF (
            index_status#>>'{{generation_metadata,atom_table_status,posting_count}}'
        )::int <> {len(fixture.doc_atom_ids)} THEN
            RAISE EXCEPTION 'wrong atom table status metadata: %',
                index_status;
        END IF;
    END;
    $$;
    '''


def query_sql(
    fixture: PayloadFixture,
    query: QueryFixture,
    args: argparse.Namespace,
    path: str,
) -> str:
    expr = table_builder_expr(impact_head_size=args.docs)
    atoms = array_sql(query.atoms, 'int4')
    weights = array_sql(query.weights, 'real')
    if path == 'direct':
        source = f'''
            ii42_evidence_atom_query(
                {expr},
                {atoms},
                {weights},
                {args.top_k}
            )
        '''
    elif path == 'by_id':
        source = f'''
            ii42_evidence_atom_query_by_id(
                'parity.generations'::regclass,
                'parity_generation',
                {atoms},
                {weights},
                {args.top_k}
            )
        '''
    elif path == 'atoms':
        source = f'''
            ii42_model_query_atoms(
                'docs_body_idx'::regclass,
                {atoms},
                {weights},
                {args.top_k}
            )
        '''
    elif path == 'text':
        source = f'''
            ii42_model_query_text(
                'docs_body_idx'::regclass,
                {quote_sql(query.query_id)},
                {args.top_k}
            )
        '''
    else:
        raise ValueError(f'unknown path: {path}')

    return f'''
    SELECT COALESCE(array_to_string(array_agg(doc_ord ORDER BY rank), ','), '')
    FROM {source} AS q;
    '''


def run_suite(args: argparse.Namespace) -> None:
    fixture = build_fixture(args)
    reset_db(args)
    try:
        with tempfile.TemporaryDirectory(prefix='ii42_model_parity_') as tmp:
            model_path = write_model_checkout(Path(tmp), fixture)
            run_psql(args, args.db, setup_sql(model_path, fixture, args))
            for query in fixture.queries:
                expected = ','.join(
                    str(doc_ord)
                    for doc_ord in expected_ranking(fixture, query, args.top_k)
                )
                for path in ('direct', 'by_id', 'atoms', 'text'):
                    actual = run_psql(
                        args,
                        args.db,
                        query_sql(fixture, query, args, path),
                    )
                    if actual != expected:
                        raise AssertionError(
                            f'{path} mismatch for {query.query_id}: '
                            f'expected {expected!r}, got {actual!r}',
                        )
    finally:
        if not args.keep_db:
            drop_db(args)


def main() -> None:
    args = parse_args()
    run_suite(args)
    print('Model-backed parity suite passed')


if __name__ == '__main__':
    main()
