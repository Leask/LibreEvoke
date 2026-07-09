#!/usr/bin/env python3
"""Run M1142 shared15 table-backed protected-tail replay.

This finite runner loads exported M1129/M1137 atom roots into PostgreSQL atom
tables and evaluates protected-tail policies through native SQL candidate
generation.  It intentionally does not train or tune per dataset.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DSN = 'dbname=postgres'
DEFAULT_ATOM_ROOT = Path('runs/m1142_sae_atom_export_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1142_shared15_table_replay_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M1142 shared15 table-backed replay.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--policies', default='5,20')
    parser.add_argument('--k', type=int, default=2000)
    parser.add_argument('--semantic-candidate-k', type=int, default=2000)
    parser.add_argument('--bm25-candidate-k', type=int, default=2000)
    parser.add_argument('--skip-load-ready', action='store_true')
    parser.add_argument('--skip-eval-ready', action='store_true')
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def qident(name: str) -> sql.Identifier:
    return sql.Identifier(name)


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_ints(value: str) -> list[int]:
    values = [int(item) for item in parse_csv(value)]
    if not values:
        raise ValueError('--policies must not be empty')
    return values


def fetch_doc_tables(args: argparse.Namespace) -> dict[str, str]:
    requested = parse_csv(args.datasets)
    with psycopg.connect(args.dsn) as conn:
        if requested:
            rows = conn.execute(
                sql.SQL("""
                    SELECT dataset, table_name
                    FROM {}.dataset_manifest
                    WHERE dataset = ANY(%s)
                    ORDER BY dataset
                """).format(qident(args.base_schema)),
                (requested,),
            ).fetchall()
        else:
            rows = conn.execute(
                sql.SQL("""
                    SELECT dataset, table_name
                    FROM {}.dataset_manifest
                    WHERE status = 'indexed'
                    ORDER BY dataset
                """).format(qident(args.base_schema)),
            ).fetchall()
    mapping = {str(dataset): str(table) for dataset, table in rows}
    missing = sorted(set(requested) - set(mapping))
    if missing:
        raise ValueError(f'datasets missing from manifest: {missing}')
    return mapping


def table_count(args: argparse.Namespace, table: str) -> int | None:
    relation = f'{args.atom_schema}.{table}'
    with psycopg.connect(args.dsn) as conn:
        exists = conn.execute(
            'SELECT to_regclass(%s) IS NOT NULL',
            (relation,),
        ).fetchone()[0]
        if not exists:
            return None
        count = conn.execute(
            sql.SQL('SELECT count(*) FROM {}.{}').format(
                qident(args.atom_schema),
                qident(table),
            ),
        ).fetchone()[0]
    return int(count)


def run_command(command: list[str]) -> None:
    print('+', ' '.join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def load_table(
    args: argparse.Namespace,
    *,
    atom_jsonl: Path,
    table: str,
) -> dict[str, Any]:
    expected = sum(1 for _ in atom_jsonl.open('rb'))
    existing = table_count(args, table)
    if args.skip_load_ready and existing is not None and existing > 0:
        return {
            'expected_rows': expected,
            'loaded_rows': existing,
            'status': 'skipped_ready',
            'table': f'{args.atom_schema}.{table}',
        }
    run_command([
        sys.executable,
        str(REPO_ROOT / 'scripts/load_p1_atom_jsonl_to_pg.py'),
        '--dsn',
        args.dsn,
        '--schema',
        args.atom_schema,
        '--table',
        table,
        '--input',
        str(atom_jsonl),
        '--create-schema',
        '--truncate',
        '--default-source',
        '1',
        '--skip-empty-atoms',
        '--progress-every',
        '100000',
    ])
    loaded = table_count(args, table)
    return {
        'expected_rows': expected,
        'loaded_rows': loaded,
        'status': 'ok',
        'table': f'{args.atom_schema}.{table}',
    }


def eval_output_path(args: argparse.Namespace, dataset: str, protect_k: int) -> Path:
    return args.output_root / dataset / f'protect{protect_k}_k{args.k}.json'


def run_eval(
    args: argparse.Namespace,
    *,
    dataset: str,
    doc_table: str,
    protect_k: int,
) -> dict[str, Any]:
    output_json = eval_output_path(args, dataset, protect_k)
    output_md = output_json.with_suffix('.md')
    if args.skip_eval_ready and output_json.exists():
        return json.loads(output_json.read_text(encoding='utf-8'))

    dataset_key = safe_name(dataset)
    base_table = f'{args.atom_schema}.{dataset_key}_m1129_atoms'
    tail_table = f'{args.atom_schema}.{dataset_key}_m1137_atoms'
    bm25_index = f'{args.base_schema}.{doc_table}_bm25_idx'
    docs_table = f'{args.base_schema}.{doc_table}'
    run_command([
        sys.executable,
        str(REPO_ROOT / 'scripts/evaluate_m1142_native_protected_tail_pg.py'),
        '--dsn',
        args.dsn,
        '--dataset',
        dataset,
        '--base-schema',
        args.base_schema,
        '--docs-table',
        docs_table,
        '--bm25-index-regclass',
        bm25_index,
        '--base-index-regclass',
        bm25_index,
        '--base-doc-atom-table',
        base_table,
        '--base-query-atoms-jsonl',
        str(args.atom_root / 'm1129' / dataset / 'queries.p1_atoms.jsonl'),
        '--base-semantic-backend',
        'table',
        '--tail-index-regclass',
        bm25_index,
        '--tail-doc-atom-table',
        tail_table,
        '--tail-query-atoms-jsonl',
        str(args.atom_root / 'm1137' / dataset / 'queries.p1_atoms.jsonl'),
        '--tail-semantic-backend',
        'table',
        '--baseline-source-label',
        'M1129-table-m1132-a060-g100',
        '--tail-source-label',
        'M1137-table-m1132-a050-g050',
        '--source-label',
        f'M1142-protect{protect_k}-tail-table-k{args.k}',
        '--surface',
        'm1142_shared15_table_replay',
        '--eval-root',
        str(args.output_root / 'evals'),
        '--output-root',
        str(args.output_root),
        '--output-json',
        str(output_json),
        '--output-md',
        str(output_md),
        '--protect-top-k',
        str(protect_k),
        '--base-order-mode',
        'm1132',
        '--tail-order-mode',
        'm1132',
        '--base-profile-alpha',
        '0.60',
        '--base-profile-gamma',
        '1.00',
        '--tail-profile-alpha',
        '0.50',
        '--tail-profile-gamma',
        '0.50',
        '--semantic-candidate-k',
        str(args.semantic_candidate_k),
        '--bm25-candidate-k',
        str(args.bm25_candidate_k),
        '--k',
        str(args.k),
    ])
    return json.loads(output_json.read_text(encoding='utf-8'))


def metric_mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return sum(values) / len(values) if values else 0.0


def write_outputs(
    args: argparse.Namespace,
    *,
    manifest: dict[str, Any],
    eval_rows: list[dict[str, Any]],
) -> None:
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for row in eval_rows:
        by_policy.setdefault(str(row['protect_top_k']), []).append(row)
    macro = {
        policy: {
            metric: metric_mean(rows, metric)
            for metric in METRICS
        }
        for policy, rows in sorted(by_policy.items(), key=lambda item: int(item[0]))
    }
    payload = {
        'eval_rows': eval_rows,
        'macro': macro,
        'manifest': manifest,
        'schema': 'm1142_shared15_table_replay_summary_v1',
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_json = args.output_root / 'summary.json'
    summary_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    lines = [
        '# M1142 Shared15 Table Replay Summary',
        '',
        '| protect_k | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for policy, metrics in sorted(macro.items(), key=lambda item: int(item[0])):
        lines.append(
            f'| {policy} | '
            f'{metrics["candidate_upper_bound"]:+.6f} | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| dataset | protect_k | guard | dCUB | dRecall@100 | dMAP@100 | '
        'dNDCG@10 | dMRR@20 |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in eval_rows:
        lines.append(
            f'| `{row["dataset"]}` | {row["protect_top_k"]} | '
            f'`{row["guard_status"]}` | '
            f'{row["candidate_upper_bound"]:+.6f} | '
            f'{row["recall_at_100"]:+.6f} | '
            f'{row["map_at_100"]:+.6f} | '
            f'{row["ndcg_at_10"]:+.6f} | '
            f'{row["mrr_at_20"]:+.6f} |'
        )
    (args.output_root / 'summary.md').write_text(
        '\n'.join(lines) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    policies = parse_ints(args.policies)
    doc_tables = fetch_doc_tables(args)
    manifest = {
        'created_at_unix': time.time(),
        'datasets': sorted(doc_tables),
        'loads': [],
        'policies': policies,
        'schema': 'm1142_shared15_table_replay_manifest_v1',
    }
    eval_rows: list[dict[str, Any]] = []
    args.output_root.mkdir(parents=True, exist_ok=True)
    for dataset, doc_table in sorted(doc_tables.items()):
        dataset_key = safe_name(dataset)
        for run_name in ('m1129', 'm1137'):
            table = f'{dataset_key}_{run_name}_atoms'
            atom_jsonl = (
                args.atom_root
                / run_name
                / dataset
                / 'documents.p1_atoms.jsonl'
            )
            load_row = load_table(args, atom_jsonl=atom_jsonl, table=table)
            load_row.update({'dataset': dataset, 'run': run_name})
            manifest['loads'].append(load_row)
        for protect_k in policies:
            result = run_eval(
                args,
                dataset=dataset,
                doc_table=doc_table,
                protect_k=protect_k,
            )
            delta = result['guard']['macro_delta']
            eval_rows.append({
                'candidate_upper_bound': delta['candidate_upper_bound'],
                'dataset': dataset,
                'guard_status': result['guard']['status'],
                'map_at_100': delta['map_at_100'],
                'mrr_at_20': delta['mrr_at_20'],
                'ndcg_at_10': delta['ndcg_at_10'],
                'protect_top_k': protect_k,
                'recall_at_100': delta['recall_at_100'],
            })
            write_outputs(args, manifest=manifest, eval_rows=eval_rows)
    manifest['status'] = 'ok'
    manifest['updated_at_unix'] = time.time()
    write_outputs(args, manifest=manifest, eval_rows=eval_rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
