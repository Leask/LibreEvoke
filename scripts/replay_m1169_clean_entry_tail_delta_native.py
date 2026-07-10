#!/usr/bin/env python3
"""M1169 native replay for clean-entry tail-delta atom additions.

M1168 showed that M1166 clean-entry rows have compact M1137-M1129 query atom
deltas that the old M1151/M1155 proposal pool did not cover.  M1169 tests
whether adding those top positive deltas to the M1129 query can recover native
metrics on the base index, before paying for training.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1166_ROOT = Path('runs/m1166_direct_action_witness_teacher_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1169_clean_entry_tail_delta_native_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)
TOP_NS = (1, 2, 4)
SCALES = (0.25, 0.50, 1.00)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay clean-entry tail-delta atoms through native SQL.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1166-root', type=Path, default=DEFAULT_M1166_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def zero_metrics() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def metric_delta(
    base: dict[str, float],
    current: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(current[metric]) - float(base[metric])
        for metric in METRICS
    }


def docs_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def metrics_for_ordered(
    ordered: list[dict[str, Any]],
    qrels: dict[str, float],
    *,
    k: int,
) -> dict[str, float]:
    return metrics_for_query(docs_from_rows(ordered), qrels, candidate_k=k)


def atom_map(query: QueryAtoms) -> dict[int, float]:
    return {
        int(atom_id): float(weight)
        for atom_id, weight in zip(query.atom_ids, query.atom_impacts)
    }


def positive_delta_atoms(
    base_query: QueryAtoms,
    tail_query: QueryAtoms,
) -> list[tuple[int, float]]:
    base = atom_map(base_query)
    tail = atom_map(tail_query)
    rows = []
    for atom_id in sorted(set(base) | set(tail)):
        delta = tail.get(atom_id, 0.0) - base.get(atom_id, 0.0)
        if delta > 1.0e-12:
            rows.append((atom_id, delta))
    return sorted(rows, key=lambda item: (item[1], item[0]), reverse=True)


def moved_delta_query(
    base_query: QueryAtoms,
    delta_atoms: list[tuple[int, float]],
    *,
    scale: float,
    top_n: int,
) -> QueryAtoms:
    weights = atom_map(base_query)
    for atom_id, delta in delta_atoms[:top_n]:
        weights[atom_id] = weights.get(atom_id, 0.0) + scale * delta
    atom_ids = sorted(atom_id for atom_id, value in weights.items()
                      if abs(value) > 1.0e-12)
    return QueryAtoms(
        query_id=base_query.query_id,
        text=base_query.text,
        atom_ids=atom_ids,
        atom_impacts=[weights[atom_id] for atom_id in atom_ids],
    )


def clean_entry_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    payload = load_json(args.m1166_root / 'direct_action_witness_teacher.json')
    rows = [
        row for row in payload['rows']
        if str(row['class']) == 'clean_relevant_entry'
    ]
    if args.limit_queries > 0:
        rows = rows[:args.limit_queries]
    return rows


def evaluate_dataset(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    rows: list[dict[str, Any]],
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
    out = []
    for witness in rows:
        query_id = str(witness['query_id'])
        if query_id not in base_queries or query_id not in tail_queries:
            continue
        if query_id not in qrels:
            continue
        base_query = base_queries[query_id]
        tail_query = tail_queries[query_id]
        query_qrels = qrels[query_id]
        base_ordered = order_rows(
            stream_feature_rows(
                conn,
                args=base_args,
                backend='table',
                doc_ord_map_table='',
                query=base_query,
            ),
            alpha=0.60,
            gamma=1.00,
            mode='m1132',
        )
        base_metrics = metrics_for_ordered(
            base_ordered,
            query_qrels,
            k=args.k,
        )
        tail_ordered = order_rows(
            stream_feature_rows(
                conn,
                args=tail_args,
                backend='table',
                doc_ord_map_table='',
                query=tail_query,
            ),
            alpha=0.50,
            gamma=0.50,
            mode='m1132',
        )
        tail_metrics = metrics_for_ordered(
            tail_ordered,
            query_qrels,
            k=args.k,
        )
        variants = {
            'tail_full': {
                'delta': metric_delta(base_metrics, tail_metrics),
                'metrics': tail_metrics,
            },
        }
        delta_atoms = positive_delta_atoms(base_query, tail_query)
        for top_n in TOP_NS:
            if len(delta_atoms) < top_n:
                continue
            for scale in SCALES:
                query = moved_delta_query(
                    base_query,
                    delta_atoms,
                    scale=scale,
                    top_n=top_n,
                )
                moved_ordered = order_rows(
                    stream_feature_rows(
                        conn,
                        args=base_args,
                        backend='table',
                        doc_ord_map_table='',
                        query=query,
                    ),
                    alpha=0.60,
                    gamma=1.00,
                    mode='m1132',
                )
                moved_metrics = metrics_for_ordered(
                    moved_ordered,
                    query_qrels,
                    k=args.k,
                )
                name = f'delta_base_top{top_n}_s{scale:.2f}'
                variants[name] = {
                    'delta': metric_delta(base_metrics, moved_metrics),
                    'metrics': moved_metrics,
                }
        out.append({
            'base_metrics': base_metrics,
            'dataset': dataset,
            'direct_delta': {
                metric: float(witness['delta'][metric])
                for metric in METRICS
            },
            'positive_delta_atoms': [
                {'atom_id': atom_id, 'delta': delta}
                for atom_id, delta in delta_atoms[:8]
            ],
            'query_id': query_id,
            'variants': variants,
        })
    return out


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    variant_names = sorted({
        name for row in rows for name in row['variants']
    })
    out = {}
    direct_total = zero_metrics()
    for row in rows:
        add_metrics(direct_total, row['direct_delta'])
    out['direct_protect'] = {
        'delta_mean': mean_metrics(direct_total, len(rows)),
        'query_count': len(rows),
    }
    for name in variant_names:
        total = zero_metrics()
        count = 0
        positive_recall = 0
        for row in rows:
            if name not in row['variants']:
                continue
            delta = row['variants'][name]['delta']
            add_metrics(total, delta)
            count += 1
            if delta['recall_at_100'] > 1.0e-12:
                positive_recall += 1
        out[name] = {
            'delta_mean': mean_metrics(total, count),
            'positive_recall_count': positive_recall,
            'query_count': count,
        }
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = clean_entry_rows(args)
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row['dataset']), []).append(row)
    doc_tables = fetch_doc_tables(args)
    replay_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_rows in sorted(by_dataset.items()):
            if dataset not in doc_tables:
                continue
            replay_rows.extend(evaluate_dataset(
                args,
                conn=conn,
                dataset=dataset,
                doc_table=doc_tables[dataset],
                rows=dataset_rows,
            ))
    return {
        'class': 'clean_relevant_entry',
        'query_count': len(replay_rows),
        'rows': replay_rows,
        'schema': 'm1169_clean_entry_tail_delta_native_v1',
        'summary': aggregate(replay_rows),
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
    lines = [
        '# M1169 Clean-Entry Tail-Delta Native Replay',
        '',
        'M1169 replays top positive M1137-M1129 query atom deltas for M1166',
        '`clean_relevant_entry` rows through the native table path.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        '',
        '| Variant | Queries | Recall+ count | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(payload['summary'].items()):
        positive_count = row.get('positive_recall_count')
        positive_value = str(positive_count) if positive_count is not None else 'n/a'
        lines.append(
            f'| `{name}` | {row["query_count"]} | '
            f'{positive_value} | '
            f'{metric_row(row["delta_mean"])} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If `delta_base_*` approaches `direct_protect`, compact tail-delta',
        '  atoms are a viable new generated-atom teacher.',
        '- If `tail_full` is strong but `delta_base_*` fails, the gain depends on',
        '  the full M1137 doc/query surface rather than portable additions to',
        '  the M1129 base index.',
        '- If both fail, M1166 direct gains are coming from protected-tail',
        '  composition rather than reusable query atom deltas.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'clean_entry_tail_delta_native.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'query_count': payload['query_count'],
        'summary': payload['summary'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
