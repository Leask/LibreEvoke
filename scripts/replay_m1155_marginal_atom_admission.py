#!/usr/bin/env python3
"""M1155 per-atom marginal native replay for admission proxy atoms."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import make_stream_namespace
from audit_m1144_native_tail_gate_features import parse_csv
from audit_m1153_admission_policy_proxy import METRICS
from audit_m1153_admission_policy_proxy import is_safe
from audit_m1153_admission_policy_proxy import utility
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_M1152_ROOT = Path('runs/m1152_admission_proxy_native_replay_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1155_marginal_atom_admission_v1')
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
SCALES = (0.01, 0.05)
MIN_ADMISSION_SCORE = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay individual M1151 atoms through native SQL.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default=DEFAULT_ATOM_SCHEMA)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1152-root', type=Path, default=DEFAULT_M1152_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--max-atoms', type=int, default=8)
    parser.add_argument('--min-admission-score', type=float, default=MIN_ADMISSION_SCORE)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def load_predictions(root: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    payload = load_json(root / 'admission_proxy.json')
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in payload['predictions']:
        key = (str(row['dataset']), str(row['query_id']))
        score = float(row['score'])
        if score < MIN_ADMISSION_SCORE:
            continue
        grouped[key].append({
            'atom_id': int(row['atom_id']),
            'score': score,
        })
    for rows in grouped.values():
        rows.sort(key=lambda row: float(row['score']), reverse=True)
    return dict(grouped)


def load_base_metrics(root: Path) -> dict[tuple[str, str], dict[str, float]]:
    payload = load_json(root / 'native_replay.json')
    out = {}
    for row in payload['query_rows']:
        key = (str(row['dataset']), str(row['query_id']))
        out[key] = {
            metric: float(row['variants']['base'][metric])
            for metric in METRICS
        }
    return out


def moved_single_atom(
    query: QueryAtoms,
    *,
    atom_id: int,
    scale: float,
    score: float,
) -> QueryAtoms:
    weights = {
        int(atom_id): float(weight)
        for atom_id, weight in zip(query.atom_ids, query.atom_impacts)
    }
    weights[atom_id] = weights.get(atom_id, 0.0) + scale * score
    atom_ids = sorted(weights)
    return QueryAtoms(
        query_id=query.query_id,
        text=query.text,
        atom_ids=atom_ids,
        atom_impacts=[weights[atom_id] for atom_id in atom_ids],
    )


def docs_from_ordered(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def metric_delta(
    base: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        metric: candidate[metric] - base[metric]
        for metric in METRICS
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def macro(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        metric: mean([row[metric] for row in rows])
        for metric in METRICS
    }


def best_safe_atom(
    base_metrics: dict[str, float],
    atom_rows: list[dict[str, Any]],
) -> tuple[str, dict[str, float]]:
    best_name = 'base'
    best_metrics = base_metrics
    best_score = 0.0
    for row in atom_rows:
        delta = row['delta']
        if not is_safe(delta):
            continue
        score = utility(delta)
        if score > best_score:
            best_name = row['name']
            best_metrics = row['metrics']
            best_score = score
    return best_name, best_metrics


def run(args: argparse.Namespace) -> dict[str, Any]:
    requested = set(parse_csv(args.datasets))
    predictions = load_predictions(args.m1151_root)
    base_metrics = load_base_metrics(args.m1152_root)
    if requested:
        predictions = {
            key: value
            for key, value in predictions.items()
            if key[0] in requested
        }
    doc_tables = fetch_doc_tables(args)
    if requested:
        doc_tables = {
            dataset: table
            for dataset, table in doc_tables.items()
            if dataset in requested
        }
    query_rows = []
    atom_rows = []
    failures = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, doc_table in sorted(doc_tables.items()):
            query_ids = {
                query_id
                for row_dataset, query_id in predictions
                if row_dataset == dataset
            }
            if not query_ids:
                continue
            base_args = make_stream_namespace(
                args,
                dataset=dataset,
                doc_table=doc_table,
                run_name='m1129',
            )
            id_args = argparse.Namespace(
                limit_queries=0,
                query_id_field='id',
                query_ids_file=None,
            )
            queries = load_query_map(id_args, base_args.query_atoms_jsonl)
            qrels = load_qrels(conn, schema=args.base_schema, dataset=dataset)
            for query_id in sorted(query_ids):
                key = (dataset, query_id)
                if query_id not in queries or query_id not in qrels:
                    continue
                if key not in base_metrics:
                    continue
                query = queries[query_id]
                per_query_atoms = []
                for atom_rank, prediction in enumerate(
                    predictions[key][:args.max_atoms],
                    start=1,
                ):
                    for scale in SCALES:
                        atom_id = int(prediction['atom_id'])
                        score = float(prediction['score'])
                        name = f'a{atom_rank}_s{scale:.2f}'
                        moved = moved_single_atom(
                            query,
                            atom_id=atom_id,
                            scale=scale,
                            score=score,
                        )
                        try:
                            moved_rows = order_rows(
                                stream_feature_rows(
                                    conn,
                                    args=base_args,
                                    backend='table',
                                    doc_ord_map_table='',
                                    query=moved,
                                ),
                                alpha=0.60,
                                gamma=1.00,
                                mode='m1132',
                            )
                            metrics = metrics_for_query(
                                docs_from_ordered(moved_rows),
                                qrels[query_id],
                                candidate_k=args.k,
                            )
                        except psycopg.errors.NumericValueOutOfRange as exc:
                            failures.append({
                                'atom_id': atom_id,
                                'dataset': dataset,
                                'error': str(exc),
                                'query_id': query_id,
                                'scale': scale,
                            })
                            metrics = dict(base_metrics[key])
                        delta = metric_delta(base_metrics[key], metrics)
                        row = {
                            'atom_id': atom_id,
                            'atom_rank': atom_rank,
                            'dataset': dataset,
                            'delta': delta,
                            'is_safe': is_safe(delta),
                            'is_safe_gain': is_safe(delta) and utility(delta) > 0,
                            'metrics': metrics,
                            'name': name,
                            'query_id': query_id,
                            'scale': scale,
                            'score': score,
                        }
                        per_query_atoms.append(row)
                        atom_rows.append(row)
                action, selected_metrics = best_safe_atom(
                    base_metrics[key],
                    per_query_atoms,
                )
                query_rows.append({
                    'base': base_metrics[key],
                    'dataset': dataset,
                    'oracle_single_action': action,
                    'oracle_single_delta': metric_delta(
                        base_metrics[key],
                        selected_metrics,
                    ),
                    'oracle_single_metrics': selected_metrics,
                    'query_id': query_id,
                })
    base_macro = macro([row['base'] for row in query_rows])
    oracle_macro = macro([row['oracle_single_metrics'] for row in query_rows])
    by_scale = {}
    for scale in SCALES:
        rows = [row for row in atom_rows if float(row['scale']) == scale]
        by_scale[f's{scale:.2f}'] = {
            'atom_count': len(rows),
            'safe_gain_rate': mean([float(row['is_safe_gain']) for row in rows]),
            'safe_rate': mean([float(row['is_safe']) for row in rows]),
        }
    action_counts = Counter(row['oracle_single_action'] for row in query_rows)
    return {
        'atom_rows': atom_rows,
        'failures': failures,
        'query_rows': query_rows,
        'schema': 'm1155_marginal_atom_admission_v1',
        'summary': {
            'atom_count': len(atom_rows),
            'base_macro': base_macro,
            'by_scale': by_scale,
            'oracle_single_action_counts': dict(action_counts),
            'oracle_single_delta': metric_delta(base_macro, oracle_macro),
            'oracle_single_macro': oracle_macro,
            'query_count': len(query_rows),
        },
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    delta = summary['oracle_single_delta']
    lines = [
        '# M1155 Marginal Atom Admission',
        '',
        'Native replay of individual M1151 predicted atoms.',
        '',
        f'- query_count: `{summary["query_count"]}`',
        f'- atom_count: `{summary["atom_count"]}`',
        f'- failures: `{len(payload["failures"])}`',
        '',
        '## Marginal Atom Rates',
        '',
        '| Scale | Atom count | Safe rate | Safe-gain rate |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name, row in sorted(summary['by_scale'].items()):
        lines.append(
            f'| `{name}` | {row["atom_count"]} | '
            f'{row["safe_rate"]:.6f} | {row["safe_gain_rate"]:.6f} |'
        )
    lines.extend([
        '',
        '## Oracle Single-Atom Delta',
        '',
        '| dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| ---: | ---: | ---: | ---: | ---: |',
        (
            f'| {delta["candidate_upper_bound"]:+.6f} | '
            f'{delta["recall_at_100"]:+.6f} | '
            f'{delta["map_at_100"]:+.6f} | '
            f'{delta["ndcg_at_10"]:+.6f} | '
            f'{delta["mrr_at_20"]:+.6f} |'
        ),
        '',
        '## Oracle Action Counts',
        '',
    ])
    for action, count in sorted(summary['oracle_single_action_counts'].items()):
        lines.append(f'- `{action}`: `{count}`')
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'marginal_atom_replay.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
