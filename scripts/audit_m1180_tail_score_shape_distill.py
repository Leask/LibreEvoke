#!/usr/bin/env python3
"""M1180 tail score-shape distillation audit.

M1178/M1179 showed that qrel pairwise rank distillation over shallow
base/direct features is not clean.  M1180 asks a simpler shape question:
can a non-linear model predict the M1137 tail surface ordering from deployable
base/direct features under leave-one-dataset-out validation?

If this fails, the useful tail shape is not recoverable as a scorer over
existing features, and the next branch must change the posting compiler/output
shape itself.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.tree import DecisionTreeRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1178_pairwise_rank_distill_baseline import DEFAULT_M1177_ROOT
from audit_m1178_pairwise_rank_distill_baseline import METRICS
from audit_m1178_pairwise_rank_distill_baseline import group_docs
from audit_m1178_pairwise_rank_distill_baseline import metric_delta
from audit_m1178_pairwise_rank_distill_baseline import metric_row
from audit_m1178_pairwise_rank_distill_baseline import read_jsonl
from audit_m1178_pairwise_rank_distill_baseline import zero_metrics
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query


DEFAULT_OUTPUT_ROOT = Path('runs/m1180_tail_score_shape_distill_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit tail score-shape distillation feasibility.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--m1177-root', type=Path, default=DEFAULT_M1177_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--max-depth', type=int, default=5)
    parser.add_argument('--min-samples-leaf', type=int, default=32)
    return parser.parse_args()


def reciprocal_rank(value: Any) -> float:
    rank = int(float(value or 0.0))
    if rank <= 0 or rank >= 101:
        return 0.0
    return 1.0 / rank


def safe_log1p(value: Any) -> float:
    numeric = float(value or 0.0)
    if numeric >= 0.0:
        return math.log1p(numeric)
    return -math.log1p(abs(numeric))


def doc_vector(row: dict[str, Any]) -> list[float]:
    direct_rr = reciprocal_rank(row['direct_rank'])
    base_rr = reciprocal_rank(row['base_rank'])
    base_p1_rr = reciprocal_rank(row['base_p1_rank'])
    bm25 = float(row['base_bm25_score'])
    p1 = float(row['base_p1_score'])
    source_count = float(row['base_source_count'])
    return [
        direct_rr,
        base_rr,
        base_p1_rr,
        reciprocal_rank(row['base_bm25_rank']),
        safe_log1p(bm25),
        safe_log1p(p1),
        source_count,
        direct_rr * safe_log1p(bm25),
        direct_rr * safe_log1p(p1),
        base_rr * base_p1_rr,
        safe_log1p(bm25) - safe_log1p(p1),
    ]


def tail_rr(row: dict[str, Any]) -> float:
    return reciprocal_rank(row['tail_rank'])


def direct_rr(row: dict[str, Any]) -> float:
    return reciprocal_rank(row['direct_rank'])


def direct_order(docs: dict[str, dict[str, Any]]) -> list[str]:
    return [
        doc_id for doc_id, _row in sorted(
            docs.items(),
            key=lambda item: (int(item[1]['direct_rank']), item[0]),
        )
    ]


def tail_order(docs: dict[str, dict[str, Any]]) -> list[str]:
    return [
        doc_id for doc_id, _row in sorted(
            docs.items(),
            key=lambda item: (int(item[1]['tail_rank']), item[0]),
        )
    ]


def predicted_order(
    model: Any,
    docs: dict[str, dict[str, Any]],
    *,
    mode: str,
) -> list[str]:
    scored = []
    for doc_id, row in docs.items():
        pred = float(model.predict([doc_vector(row)])[0])
        if mode == 'tail_rr':
            score = pred
        elif mode == 'direct_plus_delta':
            score = direct_rr(row) + pred
        else:
            raise ValueError(f'unknown mode: {mode}')
        scored.append((doc_id, score, int(row['direct_rank'])))
    return [
        doc_id for doc_id, _score, _rank in sorted(
            scored,
            key=lambda item: (item[1], -item[2], item[0]),
            reverse=True,
        )
    ]


def train_matrix(
    doc_rows: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    heldout: str,
    target: str,
) -> tuple[np.ndarray, np.ndarray]:
    x_rows = []
    y_rows = []
    for (dataset, _query_id), docs in doc_rows.items():
        if dataset == heldout:
            continue
        for row in docs.values():
            x_rows.append(doc_vector(row))
            if target == 'tail_rr':
                y_rows.append(tail_rr(row))
            elif target == 'tail_delta_rr':
                y_rows.append(tail_rr(row) - direct_rr(row))
            else:
                raise ValueError(f'unknown target: {target}')
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.float32),
    )


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def qrels_cache(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    datasets: set[str],
) -> dict[str, dict[str, dict[str, float]]]:
    return {
        dataset: load_qrels(conn, schema=schema, dataset=dataset)
        for dataset in sorted(datasets)
    }


def summarize(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    direct_total = zero_metrics()
    tail_total = zero_metrics()
    pred_total = zero_metrics()
    pred_gap_total = zero_metrics()
    tail_gap_total = zero_metrics()
    by_dataset_gap: dict[str, dict[str, float]] = defaultdict(zero_metrics)
    dataset_counts = Counter(str(row['dataset']) for row in per_query)
    for row in per_query:
        add_metrics(direct_total, row['direct_metrics'])
        add_metrics(tail_total, row['tail_metrics'])
        add_metrics(pred_total, row['pred_metrics'])
        add_metrics(pred_gap_total, row['pred_minus_direct'])
        add_metrics(tail_gap_total, row['tail_minus_direct'])
        add_metrics(by_dataset_gap[str(row['dataset'])], row['pred_minus_direct'])
    min_dataset_delta = {
        metric: min(
            by_dataset_gap[dataset][metric] / count
            for dataset, count in dataset_counts.items()
        )
        for metric in METRICS
    } if dataset_counts else zero_metrics()
    return {
        'dataset_counts': dict(dataset_counts),
        'direct_mean': mean_metrics(direct_total, len(per_query)),
        'min_dataset_delta': min_dataset_delta,
        'pred_mean': mean_metrics(pred_total, len(per_query)),
        'pred_minus_direct_mean': mean_metrics(pred_gap_total, len(per_query)),
        'query_count': len(per_query),
        'row_floor_clean': all(
            value >= -1.0e-12 for value in min_dataset_delta.values()
        ),
        'tail_mean': mean_metrics(tail_total, len(per_query)),
        'tail_minus_direct_mean': mean_metrics(tail_gap_total, len(per_query)),
    }


def evaluate_variant(
    *,
    args: argparse.Namespace,
    conn: psycopg.Connection[Any],
    doc_rows: dict[tuple[str, str], dict[str, dict[str, Any]]],
    mode: str,
    target: str,
) -> dict[str, Any]:
    datasets = {dataset for dataset, _query_id in doc_rows}
    qrels_by_dataset = qrels_cache(
        conn,
        schema=args.base_schema,
        datasets=datasets,
    )
    per_query = []
    for heldout in sorted(datasets):
        x_train, y_train = train_matrix(
            doc_rows,
            heldout=heldout,
            target=target,
        )
        model = DecisionTreeRegressor(
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            random_state=1180,
        )
        model.fit(x_train, y_train)
        for key, docs in sorted(doc_rows.items()):
            dataset, query_id = key
            if dataset != heldout:
                continue
            qrels = qrels_by_dataset[dataset].get(query_id, {})
            if not qrels:
                continue
            direct_docs = direct_order(docs)
            tail_docs = tail_order(docs)
            pred_docs = predicted_order(model, docs, mode=mode)
            direct_metrics = metrics_for_query(
                direct_docs,
                qrels,
                candidate_k=len(direct_docs),
            )
            tail_metrics = metrics_for_query(
                tail_docs,
                qrels,
                candidate_k=len(tail_docs),
            )
            pred_metrics = metrics_for_query(
                pred_docs,
                qrels,
                candidate_k=len(pred_docs),
            )
            per_query.append({
                'dataset': dataset,
                'direct_metrics': direct_metrics,
                'pred_metrics': pred_metrics,
                'pred_minus_direct': metric_delta(direct_metrics, pred_metrics),
                'query_id': query_id,
                'tail_metrics': tail_metrics,
                'tail_minus_direct': metric_delta(direct_metrics, tail_metrics),
            })
    return summarize(per_query)


def run(args: argparse.Namespace) -> dict[str, Any]:
    listwise_rows = read_jsonl(args.m1177_root / 'listwise_docs.jsonl')
    doc_rows = group_docs(listwise_rows)
    variants = {
        'predict_tail_rr': {
            'mode': 'tail_rr',
            'target': 'tail_rr',
        },
        'predict_tail_delta_rr': {
            'mode': 'direct_plus_delta',
            'target': 'tail_delta_rr',
        },
    }
    results = {}
    with psycopg.connect(args.dsn) as conn:
        for name, config in variants.items():
            results[name] = evaluate_variant(
                args=args,
                conn=conn,
                doc_rows=doc_rows,
                mode=str(config['mode']),
                target=str(config['target']),
            )
    return {
        'results': results,
        'schema': 'm1180_tail_score_shape_distill_v1',
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1180 Tail Score-Shape Distillation Audit',
        '',
        'M1180 trains non-linear LODO regressors to imitate M1137 tail ordering',
        'from deployable base/direct features.  This tests whether the useful',
        'tail shape can be recovered as a scorer over existing features, before',
        'moving to a heavier posting compiler objective.',
        '',
        '| Variant | Clean | dCUB | dRecall | dMAP | dNDCG | dMRR | Tail dMAP | Tail dNDCG |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['results'].items():
        tail_gap = row['tail_minus_direct_mean']
        lines.append(
            f'| `{name}` | `{row["row_floor_clean"]}` | '
            f'{metric_row(row["pred_minus_direct_mean"])} | '
            f'{tail_gap["map_at_100"]:+.6f} | '
            f'{tail_gap["ndcg_at_10"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If a variant is clean and positive, the tail shape may be recoverable',
        '  without changing posting generation.',
        '- If both variants are non-clean or weak, the useful tail geometry is not',
        '  present in the current base/direct feature space; the next step must',
        '  operate on the posting compiler/output shape itself.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'tail_score_shape_distill.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        name: {
            'pred_minus_direct_mean': row['pred_minus_direct_mean'],
            'row_floor_clean': row['row_floor_clean'],
            'tail_minus_direct_mean': row['tail_minus_direct_mean'],
        }
        for name, row in payload['results'].items()
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
