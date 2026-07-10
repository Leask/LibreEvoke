#!/usr/bin/env python3
"""M1151 learned proxy for M1150 admitted atoms."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import make_stream_namespace
from audit_m1144_native_tail_gate_features import parse_csv
from audit_m1146_protected_tail_atom_transcodability import atom_dict
from audit_m1146_protected_tail_atom_transcodability import fetch_atom_rows
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from run_m1142_shared15_table_replay import fetch_doc_tables
from run_m1142_shared15_table_replay import safe_name
from train_m1148_boundary_atom_target_recovery import FEATURE_NAMES
from train_m1148_boundary_atom_target_recovery import RECALL_KS
from train_m1148_boundary_atom_target_recovery import build_feature_rows


DEFAULT_M1150_ROOT = Path('runs/m1150_rank_constrained_atom_admission_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
THRESHOLDS = (
    0.50,
    0.70,
    0.80,
    0.90,
    0.95,
    0.98,
    0.99,
    0.995,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M1151 admission proxy recovery audit.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default=DEFAULT_ATOM_SCHEMA)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1150-root', type=Path, default=DEFAULT_M1150_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--proposal-docs', type=int, default=500)
    return parser.parse_args()


def load_admitted_targets(root: Path) -> dict[tuple[str, str], set[int]]:
    payload = json.loads((root / 'admission_replay.json').read_text())
    targets = {}
    for row in payload['query_rows']:
        key = (str(row['dataset']), str(row['query_id']))
        targets[key] = {
            int(item['atom_id'])
            for item in row.get('accepted_atoms', [])
        }
    return targets


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    targets = load_admitted_targets(args.m1150_root)
    requested = set(parse_csv(args.datasets))
    if requested:
        targets = {
            key: value
            for key, value in targets.items()
            if key[0] in requested
        }
    doc_tables = fetch_doc_tables(args)
    if requested:
        doc_tables = {
            dataset: table
            for dataset, table in doc_tables.items()
            if dataset in requested
        }
    out = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, doc_table in sorted(doc_tables.items()):
            dataset_targets = {
                query_id: atoms
                for (row_dataset, query_id), atoms in targets.items()
                if row_dataset == dataset
            }
            if not dataset_targets:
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
            atom_table = f'{safe_name(dataset)}_m1129_atoms'
            for query_id, target in sorted(dataset_targets.items()):
                query = queries[query_id]
                feature_rows = stream_feature_rows(
                    conn,
                    args=base_args,
                    backend='table',
                    doc_ord_map_table='',
                    query=query,
                )
                ordered = order_rows(
                    feature_rows,
                    alpha=0.60,
                    gamma=1.00,
                    mode='m1132',
                )[:args.proposal_docs]
                doc_ids = {str(row['doc_id']) for row in ordered}
                doc_atoms = fetch_atom_rows(
                    conn,
                    schema=args.atom_schema,
                    table=atom_table,
                    doc_ids=doc_ids,
                )
                out.extend(build_feature_rows(
                    dataset=dataset,
                    doc_atoms=doc_atoms,
                    ordered_rows=ordered,
                    query_atoms=atom_dict(query),
                    query_id=query_id,
                    target=target,
                ))
    return out


def train_predict_lodo(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    datasets = sorted({row['dataset'] for row in rows})
    predictions = []
    for heldout in datasets:
        if len(datasets) == 1:
            train = rows
        else:
            train = [row for row in rows if row['dataset'] != heldout]
        test = [row for row in rows if row['dataset'] == heldout]
        x_train = np.array([row['features'] for row in train], dtype=np.float32)
        y_train = np.array([int(row['is_target']) for row in train])
        if len(set(y_train.tolist())) < 2:
            raise ValueError(f'training split has one class: {heldout}')
        model = make_pipeline(
            StandardScaler(),
            SGDClassifier(
                class_weight='balanced',
                loss='log_loss',
                max_iter=1000,
                random_state=1151,
                tol=1.0e-4,
            ),
        )
        model.fit(x_train, y_train)
        x_test = np.array([row['features'] for row in test], dtype=np.float32)
        probabilities = model.predict_proba(x_test)[:, 1]
        for row, score in zip(test, probabilities):
            predictions.append({
                'atom_id': int(row['atom_id']),
                'dataset': row['dataset'],
                'is_target': bool(row['is_target']),
                'query_id': row['query_id'],
                'score': float(score),
            })
    return predictions


def rank_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    by_query: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        by_query[(str(row['dataset']), str(row['query_id']))].append(row)
    query_rows = []
    for (dataset, query_id), rows in sorted(by_query.items()):
        rows.sort(key=lambda row: float(row['score']), reverse=True)
        target_atoms = {row['atom_id'] for row in rows if row['is_target']}
        query_row = {
            'candidate_atoms': len(rows),
            'dataset': dataset,
            'query_id': query_id,
            'target_atoms': len(target_atoms),
        }
        for k in RECALL_KS:
            selected = rows[:k]
            hits = sum(1 for row in selected if row['is_target'])
            query_row[f'precision_at_{k}'] = hits / len(selected) if selected else 0.0
            if target_atoms:
                query_row[f'recall_at_{k}'] = hits / len(target_atoms)
            else:
                query_row[f'recall_at_{k}'] = 0.0
        query_rows.append(query_row)
    target_query_rows = [row for row in query_rows if row['target_atoms'] > 0]
    summary = {
        'atom_rows': len(predictions),
        'query_count': len(query_rows),
        'target_atom_rows': sum(1 for row in predictions if row['is_target']),
        'target_query_count': len(target_query_rows),
    }
    for k in RECALL_KS:
        summary[f'recall_at_{k}'] = mean([
            row[f'recall_at_{k}'] for row in target_query_rows
        ])
        summary[f'precision_at_{k}'] = mean([
            row[f'precision_at_{k}'] for row in query_rows
        ])
    return {'query_rows': query_rows, 'summary': summary}


def threshold_metrics(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total_targets = sum(1 for row in predictions if row['is_target'])
    query_keys = {(str(row['dataset']), str(row['query_id'])) for row in predictions}
    rows = []
    for threshold in THRESHOLDS:
        selected = [row for row in predictions if float(row['score']) >= threshold]
        true_positive = sum(1 for row in selected if row['is_target'])
        selected_queries = {
            (str(row['dataset']), str(row['query_id']))
            for row in selected
        }
        rows.append({
            'atom_precision': true_positive / len(selected) if selected else 0.0,
            'atom_recall': true_positive / total_targets if total_targets else 0.0,
            'query_accept_rate': (
                len(selected_queries) / len(query_keys) if query_keys else 0.0
            ),
            'selected_atoms': len(selected),
            'threshold': threshold,
            'true_positive_atoms': true_positive,
        })
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = rank_metrics(predictions)
    ranked['threshold_sweep'] = threshold_metrics(predictions)
    return ranked


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M1151 Admission Proxy Recovery',
        '',
        'LODO classifier for M1150 admitted atoms using inference-time',
        'proposal features.',
        '',
        f'- query_count: `{summary["query_count"]}`',
        f'- target_query_count: `{summary["target_query_count"]}`',
        f'- atom_rows: `{summary["atom_rows"]}`',
        f'- target_atom_rows: `{summary["target_atom_rows"]}`',
        '',
        '## Top-K Recovery',
        '',
        '| K | Recall on target queries | Precision on all queries |',
        '| ---: | ---: | ---: |',
    ]
    for k in RECALL_KS:
        lines.append(
            f'| {k} | {summary[f"recall_at_{k}"]:.6f} | '
            f'{summary[f"precision_at_{k}"]:.6f} |'
        )
    lines.extend([
        '',
        '## Threshold Sweep',
        '',
        '| Threshold | Selected atoms | Atom precision | Atom recall | Query accept rate |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['threshold_sweep']:
        lines.append(
            f'| {row["threshold"]:.3f} | {row["selected_atoms"]} | '
            f'{row["atom_precision"]:.6f} | '
            f'{row["atom_recall"]:.6f} | '
            f'{row["query_accept_rate"]:.6f} |'
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = build_rows(args)
    predictions = train_predict_lodo(rows)
    payload = summarize(predictions)
    payload['feature_names'] = FEATURE_NAMES
    payload['predictions'] = predictions
    payload['schema'] = 'm1151_admission_proxy_recovery_v1'
    (args.output_root / 'admission_proxy.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
