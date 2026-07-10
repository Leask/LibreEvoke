#!/usr/bin/env python3
"""M1152 bounded native replay for M1151 admission proxy atoms."""

from __future__ import annotations

import argparse
import json
import sys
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
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1152_admission_proxy_native_replay_v1')
TOP_ATOMS = (1, 2, 4, 8)
SCALES = (0.01, 0.02, 0.05)
MIN_ADMISSION_SCORE = 1e-6
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1151 admission proxy atoms through native SQL.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument(
        '--min-admission-score',
        type=float,
        default=MIN_ADMISSION_SCORE,
        help='Skip proxy atoms below this score before native replay.',
    )
    return parser.parse_args()


def load_predictions(root: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    payload = json.loads((root / 'admission_proxy.json').read_text())
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in payload['predictions']:
        key = (str(row['dataset']), str(row['query_id']))
        grouped[key].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: float(row['score']), reverse=True)
    return dict(grouped)


def moved_query(
    query: QueryAtoms,
    predictions: list[dict[str, Any]],
    *,
    min_score: float,
    scale: float,
    top_atoms: int,
) -> QueryAtoms:
    weights = {
        int(atom_id): float(weight)
        for atom_id, weight in zip(query.atom_ids, query.atom_impacts)
    }
    for row in predictions[:top_atoms]:
        atom_id = int(row['atom_id'])
        score = float(row['score'])
        if score < min_score:
            continue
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
    return {key: candidate[key] - base[key] for key in METRICS}


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    variants = sorted({
        variant for row in rows for variant in row['variants']
    })
    macro = {}
    for variant in variants:
        macro[variant] = {
            key: mean([float(row['variants'][variant][key]) for row in rows])
            for key in METRICS
        }
    return {'macro': macro}


def run(args: argparse.Namespace) -> dict[str, Any]:
    predictions = load_predictions(args.m1151_root)
    requested = set(parse_csv(args.datasets))
    doc_tables = fetch_doc_tables(args)
    if requested:
        doc_tables = {
            dataset: table
            for dataset, table in doc_tables.items()
            if dataset in requested
        }
    query_rows = []
    variant_failures = []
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
                if query_id not in queries or query_id not in qrels:
                    continue
                query = queries[query_id]
                base_rows = order_rows(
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
                base_metrics = metrics_for_query(
                    docs_from_ordered(base_rows),
                    qrels[query_id],
                    candidate_k=args.k,
                )
                variants = {'base': base_metrics}
                for top_atoms in TOP_ATOMS:
                    for scale in SCALES:
                        name = f'top{top_atoms}_s{scale:.2f}'
                        moved = moved_query(
                            query,
                            predictions[(dataset, query_id)],
                            min_score=args.min_admission_score,
                            scale=scale,
                            top_atoms=top_atoms,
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
                            moved_metrics = metrics_for_query(
                                docs_from_ordered(moved_rows),
                                qrels[query_id],
                                candidate_k=args.k,
                            )
                        except psycopg.errors.NumericValueOutOfRange as exc:
                            variant_failures.append({
                                'dataset': dataset,
                                'query_id': query_id,
                                'variant': name,
                                'error': str(exc),
                            })
                            moved_metrics = dict(base_metrics)
                        variants[name] = moved_metrics
                        variants[f'delta_{name}'] = metric_delta(
                            base_metrics,
                            moved_metrics,
                        )
                query_rows.append({
                    'dataset': dataset,
                    'query_id': query_id,
                    'variants': variants,
                })
    return {
        'query_rows': query_rows,
        'schema': 'm1152_admission_proxy_native_replay_v1',
        'summary': summarize(query_rows),
        'variant_failures': variant_failures,
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['macro']
    delta_names = sorted(name for name in macro if name.startswith('delta_'))
    lines = [
        '# M1152 Admission Proxy Native Replay',
        '',
        'Bounded native replay of M1151 learned admission proxy atoms.',
        '',
        f'- query_count: `{len(payload["query_rows"])}`',
        f'- variant_failures: `{len(payload.get("variant_failures", []))}`',
        '',
        '| Variant | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in delta_names:
        row = macro[name]
        lines.append(
            f'| `{name.removeprefix("delta_")}` | '
            f'{row["candidate_upper_bound"]:+.6f} | '
            f'{row["recall_at_100"]:+.6f} | '
            f'{row["map_at_100"]:+.6f} | '
            f'{row["ndcg_at_10"]:+.6f} | '
            f'{row["mrr_at_20"]:+.6f} |'
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'native_replay.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload['summary']['macro'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
