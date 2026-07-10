#!/usr/bin/env python3
"""M1170 selected-query tail surface router audit.

M1169 showed that clean-entry gains live in the full M1137 surface, not in
portable top-delta additions to the M1129 base surface.  M1170 checks all
M1163-selected queries: should the next branch be a safe surface router between
M1129 base and M1137 tail, rather than query-only generated atoms?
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
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1166_ROOT = Path('runs/m1166_direct_action_witness_teacher_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1170_selected_tail_surface_router_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit selected-query tail_full surface routing.',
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


def utility(delta: dict[str, float]) -> float:
    return (
        float(delta['recall_at_100'])
        + float(delta['map_at_100'])
        + float(delta['ndcg_at_10'])
        + float(delta['mrr_at_20'])
    )


def docs_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def metrics_for_ordered(
    ordered: list[dict[str, Any]],
    qrels: dict[str, float],
    *,
    k: int,
) -> dict[str, float]:
    return metrics_for_query(docs_from_rows(ordered), qrels, candidate_k=k)


def selected_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    payload = load_json(args.m1166_root / 'direct_action_witness_teacher.json')
    rows = payload['rows']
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
        query_qrels = qrels[query_id]
        base_ordered = order_rows(
            stream_feature_rows(
                conn,
                args=base_args,
                backend='table',
                doc_ord_map_table='',
                query=base_queries[query_id],
            ),
            alpha=0.60,
            gamma=1.00,
            mode='m1132',
        )
        tail_ordered = order_rows(
            stream_feature_rows(
                conn,
                args=tail_args,
                backend='table',
                doc_ord_map_table='',
                query=tail_queries[query_id],
            ),
            alpha=0.50,
            gamma=0.50,
            mode='m1132',
        )
        base_metrics = metrics_for_ordered(base_ordered, query_qrels, k=args.k)
        tail_metrics = metrics_for_ordered(tail_ordered, query_qrels, k=args.k)
        tail_delta = metric_delta(base_metrics, tail_metrics)
        direct_delta = {
            metric: float(witness['delta'][metric])
            for metric in METRICS
        }
        out.append({
            'action': str(witness['action']),
            'class': str(witness['class']),
            'dataset': dataset,
            'direct_delta': direct_delta,
            'query_id': query_id,
            'tail_delta': tail_delta,
            'tail_minus_direct': metric_delta(direct_delta, tail_delta),
            'tail_utility_minus_direct': (
                utility(tail_delta) - utility(direct_delta)
            ),
        })
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row['class']].append(row)

    def summarize_rows(subset: list[dict[str, Any]]) -> dict[str, Any]:
        direct_total = zero_metrics()
        tail_total = zero_metrics()
        gap_total = zero_metrics()
        tail_better = 0
        tail_recall_better = 0
        for row in subset:
            add_metrics(direct_total, row['direct_delta'])
            add_metrics(tail_total, row['tail_delta'])
            add_metrics(gap_total, row['tail_minus_direct'])
            if row['tail_utility_minus_direct'] > 1.0e-12:
                tail_better += 1
            if (
                row['tail_delta']['recall_at_100']
                > row['direct_delta']['recall_at_100'] + 1.0e-12
            ):
                tail_recall_better += 1
        return {
            'action_counts': dict(Counter(row['action'] for row in subset)),
            'count': len(subset),
            'direct_delta_mean': mean_metrics(direct_total, len(subset)),
            'tail_better_count': tail_better,
            'tail_delta_mean': mean_metrics(tail_total, len(subset)),
            'tail_minus_direct_mean': mean_metrics(gap_total, len(subset)),
            'tail_recall_better_count': tail_recall_better,
        }

    return {
        'action_counts': dict(Counter(row['action'] for row in rows)),
        'by_class': {
            label: summarize_rows(subset)
            for label, subset in sorted(grouped.items())
        },
        'class_counts': dict(Counter(row['class'] for row in rows)),
        'count': len(rows),
        'overall': summarize_rows(rows),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = selected_rows(args)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row['dataset'])].append(row)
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
        'query_count': len(replay_rows),
        'rows': replay_rows,
        'schema': 'm1170_selected_tail_surface_router_v1',
        'summary': summarize(replay_rows),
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
        '# M1170 Selected Tail Surface Router Audit',
        '',
        'M1170 compares full M1137 tail stream against M1163 direct',
        'protected-tail action on the same selected queries.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- class_counts: `{payload["summary"]["class_counts"]}`',
        '',
        '## Overall',
        '',
        '| View | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            '| direct_protect | '
            f'{metric_row(payload["summary"]["overall"]["direct_delta_mean"])} |'
        ),
        (
            '| tail_full | '
            f'{metric_row(payload["summary"]["overall"]["tail_delta_mean"])} |'
        ),
        (
            '| tail_minus_direct | '
            f'{metric_row(payload["summary"]["overall"]["tail_minus_direct_mean"])} |'
        ),
        '',
        '## By Class',
        '',
        '| Class | Count | Tail better | Tail recall better | Direct dRecall | '
        'Tail dRecall | Tail-Direct dMAP | Tail-Direct dNDCG | '
        'Tail-Direct dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, row in payload['summary']['by_class'].items():
        lines.append(
            f'| `{label}` | {row["count"]} | {row["tail_better_count"]} | '
            f'{row["tail_recall_better_count"]} | '
            f'{row["direct_delta_mean"]["recall_at_100"]:+.6f} | '
            f'{row["tail_delta_mean"]["recall_at_100"]:+.6f} | '
            f'{row["tail_minus_direct_mean"]["map_at_100"]:+.6f} | '
            f'{row["tail_minus_direct_mean"]["ndcg_at_10"]:+.6f} | '
            f'{row["tail_minus_direct_mean"]["mrr_at_20"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If tail_full dominates direct_protect on selected rows, the next',
        '  useful branch is a safe surface router.',
        '- If tail_full only helps clean-entry but hurts other classes, the',
        '  router should be class-conditioned and guarded by M1167-style',
        '  clean-entry detection.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'selected_tail_surface_router.json').write_text(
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
