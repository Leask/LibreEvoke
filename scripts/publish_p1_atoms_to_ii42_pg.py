#!/usr/bin/env python3
"""Publish P1/M549U atoms through the existing II-42 DB path.

This is an operator wrapper around the product surfaces:
ii42_evidence_atom_table_status, ii42_model_generation_build_plan, and
ii42_model_generation_upsert_from_table.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DSN = 'dbname=postgres'
DEFAULT_BASE_SCHEMA = 'ii42_beir15'
DEFAULT_P1_SCHEMA = 'ii42_p1'
DEFAULT_MODEL_ROOT = Path('/Volumes/Betty/Tmp/ii42-p1-model-checkouts')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Publish one P1 atom JSONL surface to an II-42 index.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--atom-jsonl', type=Path, required=True)
    parser.add_argument('--alpha', type=float, default=0.10)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--p1-schema', default=DEFAULT_P1_SCHEMA)
    parser.add_argument('--model-root', type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument('--model-id', default='')
    parser.add_argument('--atom-space', default='p1_m549u_signed_coordinate_v1')
    parser.add_argument('--atom-table', default='')
    parser.add_argument('--index-name', default='')
    parser.add_argument('--generation-id', default='')
    parser.add_argument('--impact-head-size', type=int, default=128)
    parser.add_argument('--semantic-atom-source', type=int, default=1)
    parser.add_argument('--semantic-atom-scale', type=float, default=1.0)
    parser.add_argument('--append-atoms', action='store_true')
    parser.add_argument(
        '--reuse-loaded-atom-table',
        action='store_true',
        help=(
            'Reuse the resolved atom table instead of loading --atom-jsonl. '
            'Use only after a previous COPY completed successfully; publishing '
            'still goes through ii42_model_generation_upsert_from_table.'
        ),
    )
    parser.add_argument('--skip-empty-atoms', action='store_true')
    parser.add_argument(
        '--skip-build-plan',
        action='store_true',
        help=(
            'Skip the explicit pre-publish build_plan call. Publishing still '
            'uses ii42_model_generation_upsert_from_table, which performs the '
            'authoritative atom-table validation internally. This avoids a '
            'second full-table validation pass for large pre-gated tables.'
        ),
    )
    parser.add_argument('--reuse-checkout', action='store_true')
    parser.add_argument('--recreate-index', action='store_true')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def alpha_label(alpha: float) -> str:
    scaled_100 = int(round(float(alpha) * 100.0))
    if abs(float(alpha) - scaled_100 / 100.0) <= 1.0e-9:
        return f'a{scaled_100:03d}'
    scaled_1000 = int(round(float(alpha) * 1000.0))
    return f'a{scaled_1000:04d}'


def qident(name: str) -> sql.Identifier:
    return sql.Identifier(name)


def run_command(argv: list[str]) -> None:
    print('+', ' '.join(argv), flush=True)
    subprocess.run(argv, cwd=REPO_ROOT, check=True)


def resolved_names(args: argparse.Namespace) -> dict[str, str]:
    dataset_key = safe_name(args.dataset)
    label = alpha_label(args.alpha)
    model_id = args.model_id or f'ii42_p1_m549u_{label}'
    return {
        'atom_table': args.atom_table or f'{dataset_key}_p1_{label}_atoms',
        'generation_id': args.generation_id or f'{dataset_key}_p1_{label}',
        'index_name': args.index_name or f'docs_{dataset_key}_p1_{label}_idx',
        'label': label,
        'model_id': model_id,
    }


def create_checkout(args: argparse.Namespace, model_id: str) -> Path:
    model_path = args.model_root / model_id
    if args.reuse_checkout and (model_path / 'manifest.json').exists():
        return model_path
    sae_weight = max(0.0, 1.0 - args.alpha)
    run_command([
        sys.executable,
        str(REPO_ROOT / 'scripts/create_p1_m549u_checkout.py'),
        '--output',
        str(model_path),
        '--model-id',
        model_id,
        '--atom-space',
        args.atom_space,
        '--bm25-weight',
        f'{args.alpha:.8g}',
        '--sae-weight',
        f'{sae_weight:.8g}',
        '--semantic-atom-source',
        str(args.semantic_atom_source),
        '--semantic-atom-scale',
        f'{args.semantic_atom_scale:.8g}',
        '--impact-head-size',
        str(args.impact_head_size),
        '--overwrite',
    ])
    return model_path


def load_atom_table(args: argparse.Namespace, atom_table: str) -> None:
    command = [
        sys.executable,
        str(REPO_ROOT / 'scripts/load_p1_atom_jsonl_to_pg.py'),
        '--dsn',
        args.dsn,
        '--schema',
        args.p1_schema,
        '--table',
        atom_table,
        '--input',
        str(args.atom_jsonl),
        '--create-schema',
        '--default-source',
        str(args.semantic_atom_source),
    ]
    if not args.append_atoms:
        command.append('--truncate')
    if args.skip_empty_atoms:
        command.append('--skip-empty-atoms')
    run_command(command)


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


def ensure_registry(conn: psycopg.Connection[Any], p1_schema: str) -> None:
    with conn.transaction():
        conn.execute(
            sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
                qident(p1_schema),
            ),
        )
        conn.execute(
            'SELECT ii42_model_create_table(%s, %s)',
            (p1_schema, 'models'),
        )
        conn.execute(
            'SELECT ii42_sae_generation_create_table(%s, %s)',
            (p1_schema, 'generations'),
        )


def register_model(
    conn: psycopg.Connection[Any],
    *,
    p1_schema: str,
    model_id: str,
    model_path: Path,
    args: argparse.Namespace,
) -> None:
    metadata = {
        'alpha': args.alpha,
        'dataset': args.dataset,
        'purpose': 'p1-native-fixed-alpha',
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
            """).format(sql.Literal(f'{p1_schema}.models')),
            (model_id, str(model_path), json.dumps(metadata)),
        )


def ensure_model_index(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_table: str,
    generation_id: str,
    index_name: str,
    model_id: str,
    model_path: Path,
) -> None:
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
                    scoring_profile = 'bm25sae_v1',
                    consistency = 'eventual'
                )
            """).format(
                qident(index_name),
                qident(args.base_schema),
                qident(doc_table),
                sql.Literal(model_id),
                sql.Literal(str(model_path)),
                sql.Literal(f'{args.p1_schema}.generations'),
                sql.Literal(generation_id),
                sql.Literal(args.atom_space),
            ),
        )


def fetch_json(
    conn: psycopg.Connection[Any],
    query: sql.SQL,
    params: tuple[Any, ...] = (),
) -> dict[str, Any]:
    value = conn.execute(query, params).fetchone()[0]
    if not isinstance(value, dict):
        raise TypeError(f'expected json object, got {type(value)!r}')
    return value


def build_plan(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    atom_table: str,
    index_name: str,
) -> dict[str, Any]:
    return fetch_json(
        conn,
        sql.SQL("""
            SELECT ii42_model_generation_build_plan(
                {}::regclass,
                {}::regclass,
                'doc_id'::name,
                'atom_ids'::name,
                'atom_impacts'::name,
                %s,
                'atom_sources'::name
            )
        """).format(
            sql.Literal(f'{args.base_schema}.{index_name}'),
            sql.Literal(f'{args.p1_schema}.{atom_table}'),
        ),
        (args.impact_head_size,),
    )


def publish_generation(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    atom_table: str,
    index_name: str,
) -> None:
    metadata = {
        'alpha': args.alpha,
        'dataset': args.dataset,
        'purpose': 'p1-native-fixed-alpha',
        'source': 'publish_p1_atoms_to_ii42_pg',
    }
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
                    'atom_sources'::name,
                    %s::jsonb
                )
            """).format(
                sql.Literal(f'{args.base_schema}.{index_name}'),
                sql.Literal(f'{args.p1_schema}.{atom_table}'),
            ),
            (args.impact_head_size, json.dumps(metadata)),
        )


def deployment_status(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    index_name: str,
) -> dict[str, Any]:
    status = fetch_json(
        conn,
        sql.SQL("""
            SELECT ii42_index_status({}::regclass)
        """).format(sql.Literal(f'{args.base_schema}.{index_name}')),
    )
    deployment = status.get('deployment')
    return deployment if isinstance(deployment, dict) else status


def run_publish(args: argparse.Namespace) -> dict[str, Any]:
    if not args.atom_jsonl.exists():
        raise FileNotFoundError(args.atom_jsonl)
    if args.impact_head_size <= 0:
        raise ValueError('--impact-head-size must be positive')
    names = resolved_names(args)
    model_path = create_checkout(args, names['model_id'])
    if not args.reuse_loaded_atom_table:
        load_atom_table(args, names['atom_table'])

    with psycopg.connect(args.dsn) as conn:
        conn.execute('SELECT set_config(%s, %s, false)', ('statement_timeout', '0'))
        doc_table = fetch_dataset_table(
            conn,
            base_schema=args.base_schema,
            dataset=args.dataset,
        )
        ensure_registry(conn, args.p1_schema)
        register_model(
            conn,
            p1_schema=args.p1_schema,
            model_id=names['model_id'],
            model_path=model_path,
            args=args,
        )
        ensure_model_index(
            conn,
            args=args,
            doc_table=doc_table,
            generation_id=names['generation_id'],
            index_name=names['index_name'],
            model_id=names['model_id'],
            model_path=model_path,
        )
        if args.skip_build_plan:
            plan = {
                'can_publish': True,
                'reason': 'explicit build_plan skipped by operator request',
                'requires_query_runtime': False,
                'skipped': True,
                'validation': 'ii42_model_generation_upsert_from_table',
            }
        else:
            plan = build_plan(
                conn,
                args=args,
                atom_table=names['atom_table'],
                index_name=names['index_name'],
            )
        if args.publish:
            if plan.get('can_publish') is not True:
                raise RuntimeError(f'build plan cannot publish: {plan}')
            publish_generation(
                conn,
                args=args,
                atom_table=names['atom_table'],
                index_name=names['index_name'],
            )
        status = deployment_status(conn, args=args, index_name=names['index_name'])

    return {
        'alpha': args.alpha,
        'atom_jsonl': str(args.atom_jsonl),
        'atom_table': f'{args.p1_schema}.{names["atom_table"]}',
        'build_plan': plan,
        'dataset': args.dataset,
        'deployment_status': status,
        'generation_id': names['generation_id'],
        'index_name': f'{args.base_schema}.{names["index_name"]}',
        'model_id': names['model_id'],
        'model_path': str(model_path),
        'published': bool(args.publish),
    }


def main() -> int:
    args = parse_args()
    payload = run_publish(args)
    if payload['build_plan'].get('can_publish') is not True:
        print(json.dumps(payload, indent=2, sort_keys=True))
        raise SystemExit(1)
    output = args.output
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
