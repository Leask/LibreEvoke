#!/usr/bin/env python3
"""M1150 rank-constrained admission for predicted boundary atoms.

M1149 showed that naive batch addition of M1148 predicted atoms spends rank
quality.  M1150 tests a stricter oracle: admit predicted atoms one at a time
only when the native metrics do not regress.
"""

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
from replay_m1149_boundary_atom_target_native import load_predictions
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1148_ROOT = Path('runs/m1148_boundary_atom_target_recovery_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1150_rank_constrained_atom_admission_v1')
DEFAULT_SCALES = (0.02, 0.05, 0.10)
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)
GUARD_METRICS = METRICS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit rank-constrained atom admission.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1148-root', type=Path, default=DEFAULT_M1148_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--candidate-atoms', type=int, default=16)
    parser.add_argument('--max-admit', type=int, default=8)
    parser.add_argument('--scales', default=','.join(str(v) for v in DEFAULT_SCALES))
    parser.add_argument('--epsilon', type=float, default=1.0e-12)
    return parser.parse_args()


def parse_float_csv(value: str) -> list[float]:
    values = [float(item) for item in parse_csv(value)]
    if not values:
        raise ValueError('--scales must not be empty')
    return values


def docs_from_ordered(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def query_weights(query: QueryAtoms) -> dict[int, float]:
    return {
        int(atom_id): float(weight)
        for atom_id, weight in zip(query.atom_ids, query.atom_impacts)
    }


def make_query(query: QueryAtoms, weights: dict[int, float]) -> QueryAtoms:
    atom_ids = sorted(weights)
    return QueryAtoms(
        query_id=query.query_id,
        text=query.text,
        atom_ids=atom_ids,
        atom_impacts=[weights[atom_id] for atom_id in atom_ids],
    )


def candidate_weights(
    current: dict[int, float],
    *,
    atom_id: int,
    delta: float,
) -> dict[int, float]:
    moved = dict(current)
    moved[atom_id] = moved.get(atom_id, 0.0) + delta
    return moved


def eval_query(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
    qrels: dict[str, float],
) -> tuple[dict[str, float], list[str]]:
    ordered = order_rows(
        stream_feature_rows(
            conn,
            args=args,
            backend='table',
            doc_ord_map_table='',
            query=query,
        ),
        alpha=0.60,
        gamma=1.00,
        mode='m1132',
    )
    docs = docs_from_ordered(ordered)
    return metrics_for_query(docs, qrels, candidate_k=args.k), docs


def metric_delta(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {key: right[key] - left[key] for key in METRICS}


def passes_guard(
    current: dict[str, float],
    candidate: dict[str, float],
    *,
    epsilon: float,
) -> bool:
    return all(
        candidate[key] + epsilon >= current[key]
        for key in GUARD_METRICS
    )


def utility(
    current: dict[str, float],
    candidate: dict[str, float],
) -> float:
    delta = metric_delta(current, candidate)
    return (
        10.0 * delta['recall_at_100']
        + 3.0 * delta['map_at_100']
        + 2.0 * delta['ndcg_at_10']
        + delta['mrr_at_20']
        + delta['candidate_upper_bound']
    )


def has_progress(
    current: dict[str, float],
    candidate: dict[str, float],
    *,
    epsilon: float,
) -> bool:
    return any(candidate[key] > current[key] + epsilon for key in METRICS)


def admit_query(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    base_args: argparse.Namespace,
    predictions: list[dict[str, Any]],
    query: QueryAtoms,
    qrels: dict[str, float],
    scales: list[float],
) -> dict[str, Any]:
    base_metrics, base_docs = eval_query(
        conn,
        args=base_args,
        query=query,
        qrels=qrels,
    )
    current_metrics = dict(base_metrics)
    current_weights = query_weights(query)
    accepted = []
    rejected = []
    seen_atoms: set[int] = set()
    for prediction in predictions[:args.candidate_atoms]:
        if len(accepted) >= args.max_admit:
            break
        atom_id = int(prediction['atom_id'])
        if atom_id in seen_atoms:
            continue
        seen_atoms.add(atom_id)
        best: dict[str, Any] | None = None
        for scale in scales:
            moved_weights = candidate_weights(
                current_weights,
                atom_id=atom_id,
                delta=scale * float(prediction['score']),
            )
            moved_query = make_query(query, moved_weights)
            moved_metrics, moved_docs = eval_query(
                conn,
                args=base_args,
                query=moved_query,
                qrels=qrels,
            )
            if not passes_guard(
                current_metrics,
                moved_metrics,
                epsilon=args.epsilon,
            ):
                continue
            if not has_progress(
                current_metrics,
                moved_metrics,
                epsilon=args.epsilon,
            ):
                continue
            candidate = {
                'atom_id': atom_id,
                'delta': metric_delta(current_metrics, moved_metrics),
                'docs': moved_docs,
                'metrics': moved_metrics,
                'scale': scale,
                'score': float(prediction['score']),
                'utility': utility(current_metrics, moved_metrics),
                'weights': moved_weights,
            }
            if best is None or candidate['utility'] > best['utility']:
                best = candidate
        if best is None:
            rejected.append({
                'atom_id': atom_id,
                'score': float(prediction['score']),
            })
            continue
        current_weights = best['weights']
        current_metrics = best['metrics']
        accepted.append({
            'atom_id': best['atom_id'],
            'delta': best['delta'],
            'scale': best['scale'],
            'score': best['score'],
            'utility': best['utility'],
        })
    return {
        'accepted_atoms': accepted,
        'admitted': current_metrics,
        'admitted_delta': metric_delta(base_metrics, current_metrics),
        'base': base_metrics,
        'base_top100': base_docs[:100],
        'rejected_atoms': rejected,
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row['dataset'])].append(row)
    dataset_summary = {}
    for dataset, dataset_rows in sorted(by_dataset.items()):
        dataset_summary[dataset] = summarize_rows(dataset_rows)
    macro = {
        'base': {
            key: mean([
                summary['base'][key]
                for summary in dataset_summary.values()
            ])
            for key in METRICS
        },
        'admitted': {
            key: mean([
                summary['admitted'][key]
                for summary in dataset_summary.values()
            ])
            for key in METRICS
        },
        'admitted_delta': {
            key: mean([
                summary['admitted_delta'][key]
                for summary in dataset_summary.values()
            ])
            for key in METRICS
        },
        'accepted_atom_mean': mean([
            summary['accepted_atom_mean']
            for summary in dataset_summary.values()
        ]),
        'queries_with_accept_rate': mean([
            summary['queries_with_accept_rate']
            for summary in dataset_summary.values()
        ]),
    }
    return {'by_dataset': dataset_summary, 'macro': macro}


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'accepted_atom_mean': mean([
            float(len(row['accepted_atoms']))
            for row in rows
        ]),
        'admitted': {
            key: mean([float(row['admitted'][key]) for row in rows])
            for key in METRICS
        },
        'admitted_delta': {
            key: mean([float(row['admitted_delta'][key]) for row in rows])
            for key in METRICS
        },
        'base': {
            key: mean([float(row['base'][key]) for row in rows])
            for key in METRICS
        },
        'query_count': len(rows),
        'queries_with_accept_rate': mean([
            1.0 if row['accepted_atoms'] else 0.0
            for row in rows
        ]),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    predictions = load_predictions(args.m1148_root)
    requested = set(parse_csv(args.datasets))
    doc_tables = fetch_doc_tables(args)
    if requested:
        doc_tables = {
            dataset: table
            for dataset, table in doc_tables.items()
            if dataset in requested
        }
    scales = parse_float_csv(args.scales)
    query_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, doc_table in sorted(doc_tables.items()):
            event_query_ids = {
                query_id
                for pred_dataset, query_id in predictions
                if pred_dataset == dataset
            }
            if not event_query_ids:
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
            for query_id in sorted(event_query_ids):
                if query_id not in queries or query_id not in qrels:
                    continue
                row = admit_query(
                    conn,
                    args=args,
                    base_args=base_args,
                    predictions=predictions[(dataset, query_id)],
                    query=queries[query_id],
                    qrels=qrels[query_id],
                    scales=scales,
                )
                row['dataset'] = dataset
                row['query_id'] = query_id
                query_rows.append(row)
    return {
        'config': {
            'candidate_atoms': args.candidate_atoms,
            'max_admit': args.max_admit,
            'scales': scales,
        },
        'query_rows': query_rows,
        'schema': 'm1150_rank_constrained_atom_admission_v1',
        'summary': summarize(query_rows),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['macro']
    delta = macro['admitted_delta']
    lines = [
        '# M1150 Rank-Constrained Atom Admission',
        '',
        'Bounded oracle admission over M1148 predicted atoms.  An atom is',
        'accepted only when native metrics do not regress from the current',
        'query state.',
        '',
        f'- query_count: `{len(payload["query_rows"])}`',
        f'- candidate_atoms: `{payload["config"]["candidate_atoms"]}`',
        f'- max_admit: `{payload["config"]["max_admit"]}`',
        f'- scales: `{payload["config"]["scales"]}`',
        f'- accepted_atom_mean: `{macro["accepted_atom_mean"]:.6f}`',
        f'- queries_with_accept_rate: '
        f'`{macro["queries_with_accept_rate"]:.6f}`',
        '',
        '## Macro Delta vs Base',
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
        '## Dataset Delta',
        '',
        '| Dataset | Queries | Accept rate | Atoms/query | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['summary']['by_dataset'].items():
        d = row['admitted_delta']
        lines.append(
            f'| `{dataset}` | {row["query_count"]} | '
            f'{row["queries_with_accept_rate"]:.6f} | '
            f'{row["accepted_atom_mean"]:.6f} | '
            f'{d["candidate_upper_bound"]:+.6f} | '
            f'{d["recall_at_100"]:+.6f} | '
            f'{d["map_at_100"]:+.6f} | '
            f'{d["ndcg_at_10"]:+.6f} | '
            f'{d["mrr_at_20"]:+.6f} |'
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'admission_replay.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload['summary']['macro'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
