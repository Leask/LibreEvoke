#!/usr/bin/env python3
"""M1148 heldout recovery audit for M1147 boundary atom targets.

This is not a native replay yet.  It tests whether inference-time proposal
features can recover the M1147 single-surface target atoms under
leave-one-dataset-out validation.
"""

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


DEFAULT_TEACHER_ROOT = Path(
    'runs/m1147_single_surface_boundary_atom_teacher_v1',
)
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1148_boundary_atom_target_recovery_v1',
)
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
FEATURE_NAMES = (
    'in_query',
    'query_weight',
    'abs_query_weight',
    'support_count_20',
    'support_count_100',
    'support_count_500',
    'impact_sum_20',
    'impact_sum_100',
    'impact_sum_500',
    'impact_max_500',
    'rank_discounted_impact_500',
    'fused_weighted_impact_500',
    'p1_weighted_impact_500',
    'bm25_weighted_impact_500',
)
RECALL_KS = (8, 16, 32, 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train/audit M1148 boundary atom target recovery.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default=DEFAULT_ATOM_SCHEMA)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--teacher-root', type=Path, default=DEFAULT_TEACHER_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--proposal-docs', type=int, default=500)
    parser.add_argument('--target-k', type=int, default=8)
    return parser.parse_args()


def load_teacher_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return [
        row for row in payload['rows']
        if row.get('status') == 'ok'
    ]


def target_atoms(row: dict[str, Any], target_k: int) -> set[int]:
    atoms = row.get('target_atoms_top32') or []
    return {
        int(item['atom_id'])
        for item in atoms[:target_k]
    }


def add_atom_feature(
    features: dict[int, dict[str, float]],
    atom_id: int,
    key: str,
    value: float,
) -> None:
    features.setdefault(atom_id, defaultdict(float))[key] += value


def max_atom_feature(
    features: dict[int, dict[str, float]],
    atom_id: int,
    key: str,
    value: float,
) -> None:
    current = features.setdefault(atom_id, defaultdict(float)).get(key, 0.0)
    if value > current:
        features[atom_id][key] = value


def build_feature_rows(
    *,
    dataset: str,
    doc_atoms: dict[str, dict[int, float]],
    ordered_rows: list[dict[str, Any]],
    query_atoms: dict[int, float],
    query_id: str,
    target: set[int],
) -> list[dict[str, Any]]:
    features: dict[int, dict[str, float]] = {}
    for atom_id, weight in query_atoms.items():
        add_atom_feature(features, atom_id, 'in_query', 1.0)
        add_atom_feature(features, atom_id, 'query_weight', weight)
        add_atom_feature(features, atom_id, 'abs_query_weight', abs(weight))
    for rank, row in enumerate(ordered_rows, start=1):
        doc_id = str(row['doc_id'])
        atoms = doc_atoms.get(doc_id, {})
        fused = float(row.get('fused_score') or 0.0)
        p1 = float(row.get('p1_score') or 0.0)
        bm25 = float(row.get('bm25_score') or 0.0)
        for atom_id, impact in atoms.items():
            if rank <= 20:
                add_atom_feature(features, atom_id, 'support_count_20', 1.0)
                add_atom_feature(features, atom_id, 'impact_sum_20', impact)
            if rank <= 100:
                add_atom_feature(features, atom_id, 'support_count_100', 1.0)
                add_atom_feature(features, atom_id, 'impact_sum_100', impact)
            add_atom_feature(features, atom_id, 'support_count_500', 1.0)
            add_atom_feature(features, atom_id, 'impact_sum_500', impact)
            max_atom_feature(features, atom_id, 'impact_max_500', impact)
            add_atom_feature(
                features,
                atom_id,
                'rank_discounted_impact_500',
                impact / max(rank, 1),
            )
            add_atom_feature(features, atom_id, 'fused_weighted_impact_500',
                             impact * fused)
            add_atom_feature(features, atom_id, 'p1_weighted_impact_500',
                             impact * p1)
            add_atom_feature(features, atom_id, 'bm25_weighted_impact_500',
                             impact * bm25)
    rows = []
    for atom_id, raw in features.items():
        rows.append({
            'atom_id': atom_id,
            'dataset': dataset,
            'features': [float(raw.get(name, 0.0)) for name in FEATURE_NAMES],
            'is_target': atom_id in target,
            'query_id': query_id,
        })
    return rows


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    teacher_rows = load_teacher_rows(args.teacher_root / 'teacher_rows.json')
    requested = set(parse_csv(args.datasets))
    if requested:
        teacher_rows = [
            row for row in teacher_rows if row['dataset'] in requested
        ]
    rows_by_dataset_query = {
        (str(row['dataset']), str(row['query_id'])): row
        for row in teacher_rows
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
            dataset_teacher = {
                query_id: row
                for (row_dataset, query_id), row in rows_by_dataset_query.items()
                if row_dataset == dataset
            }
            if not dataset_teacher:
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
            for query_id, teacher in sorted(dataset_teacher.items()):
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
                    target=target_atoms(teacher, args.target_k),
                ))
    return out


def rank_recall(
    scored_rows: list[tuple[dict[str, Any], float]],
    target_atoms_for_query: set[int],
    k: int,
) -> float:
    if not target_atoms_for_query:
        return 0.0
    ranked = sorted(scored_rows, key=lambda item: item[1], reverse=True)
    selected = {int(row['atom_id']) for row, _score in ranked[:k]}
    return len(selected & target_atoms_for_query) / len(target_atoms_for_query)


def train_predict_lodo(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
                random_state=1050,
                tol=1.0e-4,
            ),
        )
        model.fit(x_train, y_train)
        x_test = np.array([row['features'] for row in test], dtype=np.float32)
        probabilities = model.predict_proba(x_test)[:, 1]
        for row, score in zip(test, probabilities):
            predictions.append({
                'atom_id': row['atom_id'],
                'dataset': row['dataset'],
                'is_target': row['is_target'],
                'query_id': row['query_id'],
                'score': float(score),
            })
    payload = summarize_predictions(predictions)
    payload['predictions'] = predictions
    return payload


def summarize_predictions(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    by_query: dict[tuple[str, str], list[tuple[dict[str, Any], float]]] = (
        defaultdict(list)
    )
    targets_by_query: dict[tuple[str, str], set[int]] = defaultdict(set)
    for row in predictions:
        key = (str(row['dataset']), str(row['query_id']))
        by_query[key].append((row, float(row['score'])))
        if row['is_target']:
            targets_by_query[key].add(int(row['atom_id']))
    query_rows = []
    for key, scored_rows in sorted(by_query.items()):
        dataset, query_id = key
        target = targets_by_query[key]
        row = {
            'candidate_atoms': len(scored_rows),
            'dataset': dataset,
            'query_id': query_id,
            'target_atoms': len(target),
        }
        for k in RECALL_KS:
            row[f'recall_at_{k}'] = rank_recall(scored_rows, target, k)
        query_rows.append(row)
    summary = {
        'atom_rows': len(predictions),
        'query_count': len(query_rows),
        'target_atom_rows': sum(1 for row in predictions if row['is_target']),
    }
    for k in RECALL_KS:
        summary[f'macro_recall_at_{k}'] = sum(
            row[f'recall_at_{k}'] for row in query_rows
        ) / len(query_rows)
    by_dataset = {}
    for dataset in sorted({row['dataset'] for row in query_rows}):
        dataset_rows = [row for row in query_rows if row['dataset'] == dataset]
        by_dataset[dataset] = {
            'query_count': len(dataset_rows),
            **{
                f'recall_at_{k}': sum(
                    row[f'recall_at_{k}'] for row in dataset_rows
                ) / len(dataset_rows)
                for k in RECALL_KS
            },
        }
    summary['by_dataset'] = by_dataset
    return {'query_rows': query_rows, 'summary': summary}


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        '# M1148 Boundary Atom Target Recovery',
        '',
        'Leave-one-dataset-out recovery of M1147 target atoms from',
        'inference-time proposal features over the frozen M1129 surface.',
        '',
        f'- query_count: `{summary["query_count"]}`',
        f'- atom_rows: `{summary["atom_rows"]}`',
        f'- target_atom_rows: `{summary["target_atom_rows"]}`',
        '',
        '## Macro Recall',
        '',
        '| K | Recall |',
        '| ---: | ---: |',
    ]
    for k in RECALL_KS:
        lines.append(f'| {k} | {summary[f"macro_recall_at_{k}"]:.6f} |')
    lines.extend([
        '',
        '## Dataset Recall',
        '',
        '| Dataset | Queries | R@8 | R@16 | R@32 | R@64 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in summary['by_dataset'].items():
        lines.append(
            f'| `{dataset}` | {row["query_count"]} | '
            f'{row["recall_at_8"]:.6f} | '
            f'{row["recall_at_16"]:.6f} | '
            f'{row["recall_at_32"]:.6f} | '
            f'{row["recall_at_64"]:.6f} |'
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = build_rows(args)
    payload = train_predict_lodo(rows)
    payload['feature_names'] = FEATURE_NAMES
    payload['schema'] = 'm1148_boundary_atom_target_recovery_v1'
    (args.output_root / 'target_recovery.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload['summary'])
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
