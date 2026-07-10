#!/usr/bin/env python3
"""M1146 atom-transcodability audit for protected-tail teachers.

M1143 proved per-query oracle headroom for switching between abstain,
protect5, and protect20.  M1144/M1145 showed that local score, rank, and
lexical boundary features cannot recover that oracle safely.  M1146 asks a
different question before training anything new:

Can the protected-tail oracle be expressed as a same-query atom/posting delta,
or is it mainly a cross-checkpoint stream-composition effect?
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from psycopg import sql
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import DEFAULT_INPUT_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_LABEL_ROOT
from audit_m1144_native_tail_gate_features import deltas_for_dataset
from audit_m1144_native_tail_gate_features import make_stream_namespace
from audit_m1144_native_tail_gate_features import parse_csv
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import protected_tail_order
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from run_m1142_shared15_table_replay import fetch_doc_tables
from run_m1142_shared15_table_replay import safe_name


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1146_protected_tail_atom_transcodability_v1',
)
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
ACTIONS = ('protect5', 'protect20')
ACTION_PROTECT_K = {
    'protect5': 5,
    'protect20': 20,
}
FEATURE_NAMES = (
    'query_atom_jaccard',
    'query_atom_cosine',
    'query_delta_l1',
    'inserted_count',
    'displaced_count',
    'base_query_on_base_docs_margin',
    'tail_query_on_tail_docs_margin',
    'tail_minus_base_own_margin',
    'delta_on_base_docs_margin',
    'delta_on_tail_docs_margin',
    'cross_tail_query_on_base_docs_margin',
    'cross_base_query_on_tail_docs_margin',
    'inserted_tail_doc_query_atom_overlap',
    'displaced_tail_doc_query_atom_overlap',
    'inserted_base_doc_query_atom_overlap',
    'displaced_base_doc_query_atom_overlap',
)
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit whether M1143 protected-tail actions are atom '
        'transcodable.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default=DEFAULT_ATOM_SCHEMA)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument('--label-root', type=Path, default=DEFAULT_LABEL_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    return parser.parse_args()


def load_oracle_choices(label_root: Path) -> dict[tuple[str, str], dict[str, str]]:
    payload = json.loads((label_root / 'summary.json').read_text())
    choices = {}
    for dataset_row in payload['datasets']:
        dataset = str(dataset_row['dataset'])
        for query_row in dataset_row['query_rows']:
            query_id = str(query_row['query_id'])
            choices[(dataset, query_id)] = {
                'oracle_recall_gain': str(
                    query_row['oracle_recall_gain_choice'],
                ),
                'oracle_safe': str(query_row['oracle_safe_choice']),
            }
    return choices


def atom_dict(query: Any) -> dict[int, float]:
    return {
        int(atom_id): float(weight)
        for atom_id, weight in zip(query.atom_ids, query.atom_impacts)
    }


def vector_l1_delta(left: dict[int, float], right: dict[int, float]) -> float:
    keys = set(left) | set(right)
    return sum(abs(right.get(key, 0.0) - left.get(key, 0.0)) for key in keys)


def vector_cosine(left: dict[int, float], right: dict[int, float]) -> float:
    keys = set(left) | set(right)
    dot = sum(left.get(key, 0.0) * right.get(key, 0.0) for key in keys)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def vector_jaccard(left: dict[int, float], right: dict[int, float]) -> float:
    left_keys = set(left)
    right_keys = set(right)
    union = left_keys | right_keys
    if not union:
        return 0.0
    return len(left_keys & right_keys) / len(union)


def subtract_vectors(
    left: dict[int, float],
    right: dict[int, float],
) -> dict[int, float]:
    keys = set(left) | set(right)
    return {key: right.get(key, 0.0) - left.get(key, 0.0) for key in keys}


def dot(query_atoms: dict[int, float], doc_atoms: dict[int, float]) -> float:
    if len(query_atoms) > len(doc_atoms):
        query_atoms, doc_atoms = doc_atoms, query_atoms
    return sum(value * doc_atoms.get(key, 0.0) for key, value in query_atoms.items())


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def fetch_atom_rows(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    table: str,
    doc_ids: set[str],
) -> dict[str, dict[int, float]]:
    if not doc_ids:
        return {}
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_id, atom_ids, atom_impacts
            FROM {}.{}
            WHERE doc_id = ANY(%s)
        """).format(sql.Identifier(schema), sql.Identifier(table)),
        (list(doc_ids),),
    ).fetchall()
    return {
        str(doc_id): {
            int(atom_id): float(impact)
            for atom_id, impact in zip(atom_ids, atom_impacts)
        }
        for doc_id, atom_ids, atom_impacts in rows
    }


def score_mean(
    query_atoms: dict[int, float],
    docs: dict[str, dict[int, float]],
    doc_ids: set[str],
) -> float:
    return mean([
        dot(query_atoms, docs[doc_id])
        for doc_id in doc_ids
        if doc_id in docs
    ])


def overlap_mean(
    query_atoms: dict[int, float],
    docs: dict[str, dict[int, float]],
    doc_ids: set[str],
) -> float:
    query_keys = set(query_atoms)
    values = []
    for doc_id in doc_ids:
        doc_atoms = docs.get(doc_id)
        if not doc_atoms:
            continue
        values.append(float(len(query_keys & set(doc_atoms))))
    return mean(values)


def action_docs(
    *,
    base_ordered: list[dict[str, Any]],
    tail_ordered: list[dict[str, Any]],
    protect_k: int,
) -> tuple[set[str], set[str]]:
    base_docs = [str(row['doc_id']) for row in base_ordered]
    tail_docs = [str(row['doc_id']) for row in tail_ordered]
    candidate_docs = protected_tail_order(
        base_docs=base_docs,
        protect_top_k=protect_k,
        tail_docs=tail_docs,
    )
    base_top100 = set(base_docs[:100])
    candidate_top100 = set(candidate_docs[:100])
    return candidate_top100 - base_top100, base_top100 - candidate_top100


def extract_dataset_rows(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    choices: dict[tuple[str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    base_args = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1129',
    )
    tail_args = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1137',
    )
    id_args = argparse.Namespace(
        limit_queries=0,
        query_id_field='id',
        query_ids_file=None,
    )
    base_queries = load_query_map(id_args, base_args.query_atoms_jsonl)
    tail_queries = load_query_map(id_args, tail_args.query_atoms_jsonl)
    deltas = deltas_for_dataset(args.input_root, dataset)
    dataset_key = safe_name(dataset)
    base_atom_table = f'{dataset_key}_m1129_atoms'
    tail_atom_table = f'{dataset_key}_m1137_atoms'
    rows = []
    for query_id in sorted(set(base_queries) & set(tail_queries) & set(deltas)):
        base_query = atom_dict(base_queries[query_id])
        tail_query = atom_dict(tail_queries[query_id])
        query_delta = subtract_vectors(base_query, tail_query)
        query_features = {
            'query_atom_cosine': vector_cosine(base_query, tail_query),
            'query_atom_jaccard': vector_jaccard(base_query, tail_query),
            'query_delta_l1': vector_l1_delta(base_query, tail_query),
        }
        base_feature_rows = stream_feature_rows(
            conn,
            args=base_args,
            backend='table',
            doc_ord_map_table='',
            query=base_queries[query_id],
        )
        tail_feature_rows = stream_feature_rows(
            conn,
            args=tail_args,
            backend='table',
            doc_ord_map_table='',
            query=tail_queries[query_id],
        )
        base_ordered = order_rows(
            base_feature_rows,
            alpha=0.60,
            gamma=1.00,
            mode='m1132',
        )
        tail_ordered = order_rows(
            tail_feature_rows,
            alpha=0.50,
            gamma=0.50,
            mode='m1132',
        )
        oracle_choices = choices.get((dataset, query_id), {})
        for action, protect_k in ACTION_PROTECT_K.items():
            inserted, displaced = action_docs(
                base_ordered=base_ordered,
                tail_ordered=tail_ordered,
                protect_k=protect_k,
            )
            needed = inserted | displaced
            base_doc_atoms = fetch_atom_rows(
                conn,
                schema=args.atom_schema,
                table=base_atom_table,
                doc_ids=needed,
            )
            tail_doc_atoms = fetch_atom_rows(
                conn,
                schema=args.atom_schema,
                table=tail_atom_table,
                doc_ids=needed,
            )
            base_margin = (
                score_mean(base_query, base_doc_atoms, inserted)
                - score_mean(base_query, base_doc_atoms, displaced)
            )
            tail_margin = (
                score_mean(tail_query, tail_doc_atoms, inserted)
                - score_mean(tail_query, tail_doc_atoms, displaced)
            )
            delta_base_margin = (
                score_mean(query_delta, base_doc_atoms, inserted)
                - score_mean(query_delta, base_doc_atoms, displaced)
            )
            delta_tail_margin = (
                score_mean(query_delta, tail_doc_atoms, inserted)
                - score_mean(query_delta, tail_doc_atoms, displaced)
            )
            cross_tail_base_margin = (
                score_mean(tail_query, base_doc_atoms, inserted)
                - score_mean(tail_query, base_doc_atoms, displaced)
            )
            cross_base_tail_margin = (
                score_mean(base_query, tail_doc_atoms, inserted)
                - score_mean(base_query, tail_doc_atoms, displaced)
            )
            row = {
                **query_features,
                'action': action,
                'dataset': dataset,
                'deltas': deltas[query_id][action],
                'displaced_count': float(len(displaced)),
                'inserted_count': float(len(inserted)),
                'labels': {
                    'oracle_recall_gain': (
                        oracle_choices.get('oracle_recall_gain') == action
                    ),
                    'oracle_safe': (
                        oracle_choices.get('oracle_safe') == action
                    ),
                },
                'missing_base_atom_docs': len(needed - set(base_doc_atoms)),
                'missing_tail_atom_docs': len(needed - set(tail_doc_atoms)),
                'query_id': query_id,
                'base_query_on_base_docs_margin': base_margin,
                'tail_query_on_tail_docs_margin': tail_margin,
                'tail_minus_base_own_margin': tail_margin - base_margin,
                'delta_on_base_docs_margin': delta_base_margin,
                'delta_on_tail_docs_margin': delta_tail_margin,
                'cross_tail_query_on_base_docs_margin': cross_tail_base_margin,
                'cross_base_query_on_tail_docs_margin': cross_base_tail_margin,
                'inserted_tail_doc_query_atom_overlap': overlap_mean(
                    tail_query,
                    tail_doc_atoms,
                    inserted,
                ),
                'displaced_tail_doc_query_atom_overlap': overlap_mean(
                    tail_query,
                    tail_doc_atoms,
                    displaced,
                ),
                'inserted_base_doc_query_atom_overlap': overlap_mean(
                    base_query,
                    base_doc_atoms,
                    inserted,
                ),
                'displaced_base_doc_query_atom_overlap': overlap_mean(
                    base_query,
                    base_doc_atoms,
                    displaced,
                ),
            }
            rows.append(row)
    return rows


def safe_auc(labels: list[bool], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    try:
        return float(roc_auc_score(np.array(labels), np.array(scores)))
    except ValueError:
        return None


def group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {'count': len(rows)}
    if not rows:
        return summary
    for name in FEATURE_NAMES:
        summary[f'{name}_mean'] = mean([float(row[name]) for row in rows])
    for name in (
        'tail_query_on_tail_docs_margin',
        'delta_on_base_docs_margin',
        'delta_on_tail_docs_margin',
    ):
        summary[f'{name}_positive_rate'] = mean([
            1.0 if float(row[name]) > 0.0 else 0.0
            for row in rows
        ])
    for metric in METRICS:
        summary[f'd{metric}_mean'] = mean([
            float(row['deltas'][metric])
            for row in rows
        ])
    return summary


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = ('oracle_recall_gain', 'oracle_safe')
    groups: dict[str, Any] = {}
    aucs: dict[str, Any] = {}
    for label_name in labels:
        positives = [row for row in rows if row['labels'][label_name]]
        negatives = [row for row in rows if not row['labels'][label_name]]
        groups[label_name] = {
            'negative': group_summary(negatives),
            'positive': group_summary(positives),
        }
        aucs[label_name] = {}
        label_values = [bool(row['labels'][label_name]) for row in rows]
        for name in FEATURE_NAMES:
            aucs[label_name][name] = safe_auc(
                label_values,
                [float(row[name]) for row in rows],
            )
    by_dataset: dict[str, Any] = {}
    for dataset in sorted({row['dataset'] for row in rows}):
        dataset_rows = [row for row in rows if row['dataset'] == dataset]
        by_dataset[dataset] = {}
        for label_name in labels:
            positives = [
                row for row in dataset_rows if row['labels'][label_name]
            ]
            by_dataset[dataset][label_name] = group_summary(positives)
    action_counts = defaultdict(int)
    for row in rows:
        for label_name in labels:
            if row['labels'][label_name]:
                action_counts[f'{label_name}:{row["action"]}'] += 1
    return {
        'action_positive_counts': dict(sorted(action_counts.items())),
        'aucs': aucs,
        'by_dataset_positive': by_dataset,
        'groups': groups,
        'row_count': len(rows),
    }


def auc_table_lines(summary: dict[str, Any], label_name: str) -> list[str]:
    auc_items = [
        (name, value)
        for name, value in summary['aucs'][label_name].items()
        if value is not None
    ]
    auc_items.sort(key=lambda item: abs(item[1] - 0.5), reverse=True)
    lines = [
        f'### {label_name}',
        '',
        '| Feature | AUC |',
        '| --- | ---: |',
    ]
    for name, value in auc_items[:12]:
        lines.append(f'| `{name}` | {value:.6f} |')
    lines.append('')
    return lines


def metric_row(label: str, group: dict[str, Any]) -> str:
    return (
        f'| {label} | {group.get("count", 0)} | '
        f'{group.get("query_atom_cosine_mean", 0.0):.6f} | '
        f'{group.get("query_atom_jaccard_mean", 0.0):.6f} | '
        f'{group.get("tail_query_on_tail_docs_margin_mean", 0.0):+.6f} | '
        f'{group.get("delta_on_base_docs_margin_mean", 0.0):+.6f} | '
        f'{group.get("delta_on_tail_docs_margin_mean", 0.0):+.6f} | '
        f'{group.get("tail_query_on_tail_docs_margin_positive_rate", 0.0):.6f} | '
        f'{group.get("delta_on_base_docs_margin_positive_rate", 0.0):.6f} |'
    )


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        '# M1146 Protected-Tail Atom Transcodability Audit',
        '',
        'This audit checks whether M1143 protected-tail oracle actions look',
        'like a same-query atom/posting delta, before training another gate.',
        '',
        f'- row_count: `{summary["row_count"]}`',
        f'- positive action counts: `{summary["action_positive_counts"]}`',
        '',
        '## Positive vs Negative Groups',
        '',
        '| Label group | Rows | Query cosine | Query Jaccard | '
        'Tail own margin | Delta/base margin | Delta/tail margin | '
        'Tail margin > 0 | Delta/base > 0 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label_name in ('oracle_recall_gain', 'oracle_safe'):
        lines.append(metric_row(
            f'{label_name} positive',
            summary['groups'][label_name]['positive'],
        ))
        lines.append(metric_row(
            f'{label_name} negative',
            summary['groups'][label_name]['negative'],
        ))
    lines.extend(['', '## Feature AUC', ''])
    lines.extend(auc_table_lines(summary, 'oracle_recall_gain'))
    lines.extend(auc_table_lines(summary, 'oracle_safe'))
    lines.extend([
        '## Interpretation Hints',
        '',
        '- High tail own margin with weak delta/base margin means the teacher',
        '  is likely cross-checkpoint stream composition, not a direct',
        '  same-namespace query delta.',
        '- Strong AUC from delta/base or delta/tail features would justify',
        '  an M1147 atom-delta compiler target.',
        '- Weak AUC across atom-delta features means protected-tail should stay',
        '  as analysis evidence, not a production training route.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    choices = load_oracle_choices(args.label_root)
    doc_tables = fetch_doc_tables(args)
    requested = parse_csv(args.datasets)
    if requested:
        doc_tables = {
            dataset: table
            for dataset, table in doc_tables.items()
            if dataset in set(requested)
        }
    rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, doc_table in sorted(doc_tables.items()):
            rows.extend(extract_dataset_rows(
                args,
                conn=conn,
                dataset=dataset,
                doc_table=doc_table,
                choices=choices,
            ))
    summary = summarize(rows)
    payload = {
        'feature_names': FEATURE_NAMES,
        'rows': rows,
        'schema': 'm1146_protected_tail_atom_transcodability_v1',
        'summary': summary,
    }
    (args.output_root / 'transcodability_rows.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
