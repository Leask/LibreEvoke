#!/usr/bin/env python3
"""M1178 small pairwise rank-distillation baseline.

M1177 exported rank-teacher and harm-penalty pairs.  M1178 tests whether those
pairs can train a tiny leave-one-dataset-out scorer using only base/direct
features.  This is a signal test for the objective, not the final native index
route.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query


DEFAULT_M1177_ROOT = Path('runs/m1177_tail_rank_distill_supervision_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1178_pairwise_rank_distill_baseline_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train LODO pairwise rank-distillation baseline.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--m1177-root', type=Path, default=DEFAULT_M1177_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--max-train-pairs', type=int, default=60000)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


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
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(right[metric]) - float(left[metric])
        for metric in METRICS
    }


def reciprocal_rank(value: Any) -> float:
    rank = int(float(value or 0.0))
    if rank <= 0 or rank >= 101:
        return 0.0
    return 1.0 / rank


def doc_vector(row: dict[str, Any]) -> list[float]:
    """Deployable base/direct features only; tail features are teacher-only."""
    return [
        reciprocal_rank(row['direct_rank']),
        reciprocal_rank(row['base_rank']),
        reciprocal_rank(row['base_p1_rank']),
        float(row['base_bm25_score']),
        float(row['base_p1_score']),
        float(row['base_source_count']),
        float(row['base_bm25_score']) * reciprocal_rank(row['direct_rank']),
        float(row['base_p1_score']) * reciprocal_rank(row['direct_rank']),
    ]


def group_docs(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (str(row['dataset']), str(row['query_id']))
        grouped[key][str(row['doc_id'])] = row
    return grouped


def build_pair_matrix(
    pair_rows: list[dict[str, Any]],
    doc_rows: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    heldout: str,
    max_pairs: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_rows = []
    y_rows = []
    train_pairs = [
        row for row in pair_rows
        if str(row['dataset']) != heldout
    ]
    if max_pairs > 0 and len(train_pairs) > max_pairs:
        train_pairs = sorted(
            train_pairs,
            key=lambda row: float(row.get('weight', 0.0)),
            reverse=True,
        )[:max_pairs]
    for pair in train_pairs:
        key = (str(pair['dataset']), str(pair['query_id']))
        docs = doc_rows.get(key, {})
        pos = docs.get(str(pair['pos_doc_id']))
        neg = docs.get(str(pair['neg_doc_id']))
        if pos is None or neg is None:
            continue
        diff = np.asarray(doc_vector(pos)) - np.asarray(doc_vector(neg))
        x_rows.append(diff)
        y_rows.append(1)
        x_rows.append(-diff)
        y_rows.append(0)
    if not x_rows:
        return np.zeros((0, 8), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int32),
    )


def direct_order(docs: dict[str, dict[str, Any]]) -> list[str]:
    return [
        doc_id for doc_id, _row in sorted(
            docs.items(),
            key=lambda item: (int(item[1]['direct_rank']), item[0]),
        )
    ]


def model_order(
    model: Any,
    docs: dict[str, dict[str, Any]],
) -> list[str]:
    scored = []
    for doc_id, row in docs.items():
        score = float(model.decision_function([doc_vector(row)])[0])
        scored.append((doc_id, score, int(row['direct_rank'])))
    return [
        doc_id for doc_id, _score, _rank in sorted(
            scored,
            key=lambda item: (item[1], -item[2], item[0]),
            reverse=True,
        )
    ]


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


def evaluate(
    *,
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    doc_rows: dict[tuple[str, str], dict[str, dict[str, Any]]],
    pair_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    datasets = {dataset for dataset, _query_id in doc_rows}
    qrels_by_dataset = qrels_cache(
        conn,
        schema=args.base_schema,
        datasets=datasets,
    )
    per_query = []
    for heldout in sorted(datasets):
        x_train, y_train = build_pair_matrix(
            pair_rows,
            doc_rows,
            heldout=heldout,
            max_pairs=args.max_train_pairs,
        )
        if len(set(y_train.tolist())) < 2:
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=1178),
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
            rerank_docs = model_order(model, docs)
            direct_metrics = metrics_for_query(
                direct_docs,
                qrels,
                candidate_k=len(direct_docs),
            )
            rerank_metrics = metrics_for_query(
                rerank_docs,
                qrels,
                candidate_k=len(rerank_docs),
            )
            per_query.append({
                'dataset': dataset,
                'delta': metric_delta(direct_metrics, rerank_metrics),
                'direct_metrics': direct_metrics,
                'query_id': query_id,
                'rerank_metrics': rerank_metrics,
            })
    return summarize(per_query)


def summarize(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    direct_total = zero_metrics()
    rerank_total = zero_metrics()
    delta_total = zero_metrics()
    by_dataset_delta: dict[str, dict[str, float]] = defaultdict(zero_metrics)
    dataset_counts = Counter(str(row['dataset']) for row in per_query)
    for row in per_query:
        add_metrics(direct_total, row['direct_metrics'])
        add_metrics(rerank_total, row['rerank_metrics'])
        add_metrics(delta_total, row['delta'])
        add_metrics(by_dataset_delta[str(row['dataset'])], row['delta'])
    min_dataset_delta = {
        metric: min(
            by_dataset_delta[dataset][metric] / count
            for dataset, count in dataset_counts.items()
        )
        for metric in METRICS
    } if dataset_counts else zero_metrics()
    return {
        'dataset_counts': dict(dataset_counts),
        'direct_mean': mean_metrics(direct_total, len(per_query)),
        'min_dataset_delta': min_dataset_delta,
        'query_count': len(per_query),
        'rerank_mean': mean_metrics(rerank_total, len(per_query)),
        'rerank_minus_direct_mean': mean_metrics(delta_total, len(per_query)),
        'row_floor_clean': all(
            value >= -1.0e-12 for value in min_dataset_delta.values()
        ),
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
        '# M1178 Pairwise Rank-Distillation Baseline',
        '',
        'M1178 trains a tiny leave-one-dataset-out pairwise scorer from M1177',
        'pairs using only base/direct features.  It evaluates reranking over the',
        'M1177 union candidate set, not a full native index matrix.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- dataset_counts: `{payload["dataset_counts"]}`',
        f'- row_floor_clean: `{payload["row_floor_clean"]}`',
        '',
        '| View | CUB | Recall | MAP | NDCG | MRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        f'| direct_union | {metric_row(payload["direct_mean"])} |',
        f'| pairwise_rerank | {metric_row(payload["rerank_mean"])} |',
        (
            '| rerank_minus_direct | '
            f'{metric_row(payload["rerank_minus_direct_mean"])} |'
        ),
        '',
        '## Interpretation',
        '',
        '- A clean positive result would justify scaling the objective.',
        '- A non-clean or weak result means the pair export is useful evidence,',
        '  but this shallow feature/scorer is insufficient for the final route.',
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    listwise_rows = read_jsonl(args.m1177_root / 'listwise_docs.jsonl')
    pair_rows = read_jsonl(args.m1177_root / 'pair_examples.jsonl')
    doc_rows = group_docs(listwise_rows)
    with psycopg.connect(args.dsn) as conn:
        payload = evaluate(
            conn=conn,
            args=args,
            doc_rows=doc_rows,
            pair_rows=pair_rows,
        )
    payload['schema'] = 'm1178_pairwise_rank_distill_baseline_v1'
    (args.output_root / 'pairwise_rank_distill_baseline.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
