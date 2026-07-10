#!/usr/bin/env python3
"""M1166 direct-action witness audit for rebuilding atom teachers.

M1165 showed that the current generated atom proposal pool cannot reproduce
M1163 protected-tail direct actions.  M1166 reconstructs the M1163-selected
native streams and records the top100 entrant/exit witness that makes the
direct action work or fail.  This is the small diagnostic needed before
building a new direct-action generated-atom teacher.
"""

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
from audit_m1163_consensus_event_detector import DEFAULT_M1144_ROOT
from audit_m1163_consensus_event_detector import DEFAULT_M1145_ROOT
from audit_m1163_consensus_event_detector import DEFAULT_OUTPUT_ROOT as DEFAULT_M1163_ROOT
from audit_m1163_consensus_event_detector import action_delta
from audit_m1163_consensus_event_detector import consensus_action
from audit_m1163_consensus_event_detector import row_map
from audit_m1164_event_atom_join_audit import best_detector_policy
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import protected_tail_order
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_OUTPUT_ROOT = Path('runs/m1166_direct_action_witness_teacher_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Extract M1163 direct-action witness rows.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1144-root', type=Path, default=DEFAULT_M1144_ROOT)
    parser.add_argument('--m1145-root', type=Path, default=DEFAULT_M1145_ROOT)
    parser.add_argument('--m1163-root', type=Path, default=DEFAULT_M1163_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument(
        '--limit-selected',
        type=int,
        default=0,
        help='Limit selected actions for smoke runs; 0 means all selected.',
    )
    return parser.parse_args()


def zero_metrics() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def top_docs(rows: list[dict[str, Any]], n: int) -> list[str]:
    return [str(row['doc_id']) for row in rows[:n]]


def rows_by_doc(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in rows}


def qrel_count(docs: set[str], qrels: dict[str, float]) -> float:
    return float(sum(float(qrels.get(doc_id, 0.0)) > 0.0 for doc_id in docs))


def qrel_sum(docs: set[str], qrels: dict[str, float]) -> float:
    return sum(float(qrels.get(doc_id, 0.0)) for doc_id in docs)


def mean_numeric(
    rows: dict[str, dict[str, Any]],
    docs: set[str],
    key: str,
) -> float:
    values = []
    for doc_id in docs:
        value = rows.get(doc_id, {}).get(key)
        if value is not None:
            values.append(float(value))
    return sum(values) / len(values) if values else 0.0


def selected_actions(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    policy = best_detector_policy(args.m1163_root)
    rows44 = row_map(args.m1144_root)
    rows45 = row_map(args.m1145_root)
    requested = set(parse_csv(args.datasets))
    selected = []
    for key in sorted(set(rows44) & set(rows45)):
        if requested and key[0] not in requested:
            continue
        action = consensus_action(
            rows44[key],
            rows45[key],
            mode=str(policy['mode']),
            threshold44=float(policy['threshold44']),
            threshold45=float(policy['threshold45']),
        )
        if action != 'abstain':
            selected.append((key[0], key[1], action))
    if args.limit_selected > 0:
        selected = selected[:args.limit_selected]
    return selected


def action_protect_k(action: str) -> int:
    if action == 'protect5':
        return 5
    if action == 'protect20':
        return 20
    raise ValueError(f'action does not have protect_k: {action}')


def action_class(row: dict[str, Any]) -> str:
    if row['entrant_relevant_count'] > 0 and row['exit_relevant_count'] <= 0:
        return 'clean_relevant_entry'
    if row['entrant_relevant_count'] > 0 and row['exit_relevant_count'] > 0:
        return 'relevant_swap'
    if row['entrant_relevant_count'] <= 0 and row['exit_relevant_count'] > 0:
        return 'relevant_exit_only'
    if row['delta']['recall_at_100'] > 1.0e-12:
        return 'metric_recall_without_qrel_witness'
    if (
        row['delta']['map_at_100'] > 1.0e-12
        or row['delta']['ndcg_at_10'] > 1.0e-12
    ):
        return 'rank_gain_no_top100_recall'
    return 'no_relevant_boundary_change'


def extract_dataset_rows(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    query_actions: list[tuple[str, str]],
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
    query_id_args = argparse.Namespace(
        limit_queries=0,
        query_id_field='id',
        query_ids_file=None,
    )
    base_queries = load_query_map(query_id_args, base_args.query_atoms_jsonl)
    tail_queries = load_query_map(query_id_args, tail_args.query_atoms_jsonl)
    qrels = load_qrels(conn, schema=args.base_schema, dataset=dataset)
    rows44 = row_map(args.m1144_root)
    out = []
    for query_id, action in query_actions:
        if query_id not in base_queries or query_id not in tail_queries:
            continue
        if query_id not in qrels:
            continue
        base_stream = stream_feature_rows(
            conn,
            args=base_args,
            backend='table',
            doc_ord_map_table='',
            query=base_queries[query_id],
        )
        tail_stream = stream_feature_rows(
            conn,
            args=tail_args,
            backend='table',
            doc_ord_map_table='',
            query=tail_queries[query_id],
        )
        base_ordered = order_rows(
            base_stream,
            alpha=0.60,
            gamma=1.00,
            mode='m1132',
        )
        tail_ordered = order_rows(
            tail_stream,
            alpha=0.50,
            gamma=0.50,
            mode='m1132',
        )
        base_docs = top_docs(base_ordered, len(base_ordered))
        tail_docs = top_docs(tail_ordered, len(tail_ordered))
        candidate_docs = protected_tail_order(
            base_docs=base_docs,
            protect_top_k=action_protect_k(action),
            tail_docs=tail_docs,
        )
        base_top100 = set(base_docs[:100])
        candidate_top100 = set(candidate_docs[:100])
        entrants = candidate_top100 - base_top100
        exits = base_top100 - candidate_top100
        qrel = qrels[query_id]
        base_row_by_doc = rows_by_doc(base_ordered)
        tail_row_by_doc = rows_by_doc(tail_ordered)
        candidate_tail_new = candidate_top100 - set(tail_docs[:100])
        row = {
            'action': action,
            'base_top100_relevant_count': qrel_count(base_top100, qrel),
            'candidate_tail_new_count': len(candidate_tail_new),
            'dataset': dataset,
            'delta': action_delta(rows44[(dataset, query_id)], action),
            'entrant_mean_bm25': mean_numeric(
                tail_row_by_doc,
                entrants,
                'bm25_score',
            ),
            'entrant_mean_p1': mean_numeric(
                tail_row_by_doc,
                entrants,
                'p1_score',
            ),
            'entrant_relevant_count': qrel_count(entrants, qrel),
            'entrant_relevant_sum': qrel_sum(entrants, qrel),
            'entrant_source_count_mean': mean_numeric(
                tail_row_by_doc,
                entrants,
                'source_count',
            ),
            'entrant_top100_count': len(entrants),
            'exit_mean_bm25': mean_numeric(
                base_row_by_doc,
                exits,
                'bm25_score',
            ),
            'exit_mean_p1': mean_numeric(
                base_row_by_doc,
                exits,
                'p1_score',
            ),
            'exit_relevant_count': qrel_count(exits, qrel),
            'exit_relevant_sum': qrel_sum(exits, qrel),
            'exit_source_count_mean': mean_numeric(
                base_row_by_doc,
                exits,
                'source_count',
            ),
            'exit_top100_count': len(exits),
            'query_id': query_id,
            'top100_overlap': len(base_top100 & candidate_top100) / 100.0,
        }
        row['class'] = action_class(row)
        out.append(row)
    return out


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = zero_metrics()
    by_class: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        add_metrics(total, row['delta'])
        grouped[row['class']].append(row)
    for label, label_rows in sorted(grouped.items()):
        label_total = zero_metrics()
        for row in label_rows:
            add_metrics(label_total, row['delta'])
        by_class[label] = {
            'action_counts': dict(Counter(row['action'] for row in label_rows)),
            'count': len(label_rows),
            'delta_mean': mean_metrics(label_total, len(label_rows)),
            'mean_entrant_relevant_count': sum(
                row['entrant_relevant_count'] for row in label_rows
            ) / len(label_rows),
            'mean_exit_relevant_count': sum(
                row['exit_relevant_count'] for row in label_rows
            ) / len(label_rows),
            'mean_top100_overlap': sum(
                row['top100_overlap'] for row in label_rows
            ) / len(label_rows),
        }
    return {
        'action_counts': dict(Counter(row['action'] for row in rows)),
        'by_class': by_class,
        'class_counts': dict(Counter(row['class'] for row in rows)),
        'count': len(rows),
        'delta_mean': mean_metrics(total, len(rows)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    selected = selected_actions(args)
    by_dataset: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for dataset, query_id, action in selected:
        by_dataset[dataset].append((query_id, action))
    doc_tables = fetch_doc_tables(args)
    rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, query_actions in sorted(by_dataset.items()):
            if dataset not in doc_tables:
                continue
            rows.extend(extract_dataset_rows(
                args,
                conn=conn,
                dataset=dataset,
                doc_table=doc_tables[dataset],
                query_actions=query_actions,
            ))
    return {
        'query_count': len(rows),
        'rows': rows,
        'schema': 'm1166_direct_action_witness_teacher_v1',
        'selected_count': len(selected),
        'summary': summarize_rows(rows),
    }


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f'{metrics["candidate_upper_bound"]:+.6f} | '
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f}'
    )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M1166 Direct-Action Witness Teacher Audit',
        '',
        'M1166 reconstructs M1163-selected native protected-tail actions and',
        'records top100 entrant/exit witness features for a future generated',
        'atom teacher.',
        '',
        f'- selected_count: `{payload["selected_count"]}`',
        f'- reconstructed_query_count: `{payload["query_count"]}`',
        f'- action_counts: `{summary["action_counts"]}`',
        f'- class_counts: `{summary["class_counts"]}`',
        '',
        '## Overall Delta',
        '',
        '| dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| ---: | ---: | ---: | ---: | ---: |',
        f'| {metric_row(summary["delta_mean"])} |',
        '',
        '## Witness Classes',
        '',
        '| Class | Count | Actions | Mean overlap@100 | Mean entrant rel | '
        'Mean exit rel | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for label, row in summary['by_class'].items():
        lines.append(
            f'| `{label}` | {row["count"]} | `{row["action_counts"]}` | '
            f'{row["mean_top100_overlap"]:.6f} | '
            f'{row["mean_entrant_relevant_count"]:.6f} | '
            f'{row["mean_exit_relevant_count"]:.6f} | '
            f'{metric_row(row["delta_mean"])} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- `clean_relevant_entry` rows are the direct teacher seed for generated',
        '  atom reconstruction.',
        '- `relevant_swap` and `relevant_exit_only` rows need stricter guards; they',
        '  should not be used as positive atom targets without exit penalties.',
        '- `rank_gain_no_top100_recall` rows may be useful for NDCG/MAP but should',
        '  be separated from Recall@100 training.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'direct_action_witness_teacher.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'class_counts': payload['summary']['class_counts'],
        'delta_mean': payload['summary']['delta_mean'],
        'query_count': payload['query_count'],
        'selected_count': payload['selected_count'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
