#!/usr/bin/env python3
"""M1145 candidate-boundary feature audit for protected-tail gating.

M1144 used query-level summary features and could not recover much of the
M1143 oracle.  M1145 builds action-specific features from the actual top100
boundary: tail documents inserted by an action versus base documents displaced
by that action.  It trains a binary action/no-action model under
leave-one-dataset-out validation, then uses a thresholded abstain-first policy.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from psycopg import sql
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import DEFAULT_INPUT_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_LABEL_ROOT
from audit_m1144_native_tail_gate_features import METRICS
from audit_m1144_native_tail_gate_features import deltas_for_dataset
from audit_m1144_native_tail_gate_features import load_labels
from audit_m1144_native_tail_gate_features import make_stream_namespace
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import protected_tail_order
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1145_candidate_boundary_tail_gate_v1',
)
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
ACTIONS = ('abstain', 'protect5', 'protect20')
ACTION_PROTECT_K = {
    'protect5': 5,
    'protect20': 20,
}
FEATURE_NAMES = (
    'protect_k',
    'inserted_count',
    'displaced_count',
    'inserted_tail_rank_min',
    'inserted_tail_rank_mean',
    'inserted_tail_score_mean',
    'inserted_tail_p1_mean',
    'inserted_tail_bm25_mean',
    'inserted_tail_source_count_mean',
    'displaced_base_rank_mean',
    'displaced_base_score_mean',
    'displaced_base_p1_mean',
    'displaced_base_bm25_mean',
    'inserted_minus_displaced_score',
    'inserted_minus_displaced_p1',
    'inserted_minus_displaced_bm25',
    'inserted_lexical_coverage_mean',
    'displaced_lexical_coverage_mean',
    'inserted_minus_displaced_lexical_coverage',
    'inserted_query_term_hits_mean',
    'displaced_query_term_hits_mean',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1145 candidate-boundary tail gate features.',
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


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r'[a-z0-9]+', text.lower())
        if len(token) > 1
    ]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in rows}


def fetch_texts(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    table: str,
    doc_ids: set[str],
) -> dict[str, str]:
    if not doc_ids:
        return {}
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_id, text_content
            FROM {}.{}
            WHERE doc_id = ANY(%s)
        """).format(sql.Identifier(schema), sql.Identifier(table)),
        (list(doc_ids),),
    ).fetchall()
    return {
        str(doc_id): str(text or '')
        for doc_id, text in rows
    }


def lexical_stats(
    *,
    query_terms: set[str],
    doc_ids: set[str],
    texts: dict[str, str],
) -> tuple[float, float]:
    if not doc_ids or not query_terms:
        return 0.0, 0.0
    coverages = []
    hits = []
    for doc_id in doc_ids:
        doc_terms = set(tokenize(texts.get(doc_id, '')))
        hit_count = len(query_terms & doc_terms)
        hits.append(float(hit_count))
        coverages.append(hit_count / len(query_terms))
    return mean(coverages), mean(hits)


def numeric_mean(
    rows_by_doc: dict[str, dict[str, Any]],
    doc_ids: set[str],
    key: str,
) -> float:
    values = []
    for doc_id in doc_ids:
        row = rows_by_doc.get(doc_id)
        if not row:
            continue
        value = row.get(key)
        if value is not None:
            values.append(float(value))
    return mean(values)


def rank_mean(
    ordered_docs: list[str],
    doc_ids: set[str],
) -> float:
    ranks = [
        float(index + 1)
        for index, doc_id in enumerate(ordered_docs)
        if doc_id in doc_ids
    ]
    return mean(ranks)


def rank_min(
    ordered_docs: list[str],
    doc_ids: set[str],
) -> float:
    ranks = [
        float(index + 1)
        for index, doc_id in enumerate(ordered_docs)
        if doc_id in doc_ids
    ]
    return min(ranks) if ranks else 0.0


def action_features(
    *,
    base_ordered: list[dict[str, Any]],
    tail_ordered: list[dict[str, Any]],
    protect_k: int,
    query_terms: set[str],
    texts: dict[str, str],
) -> dict[str, float]:
    base_docs = [str(row['doc_id']) for row in base_ordered]
    tail_docs = [str(row['doc_id']) for row in tail_ordered]
    candidate_docs = protected_tail_order(
        base_docs=base_docs,
        protect_top_k=protect_k,
        tail_docs=tail_docs,
    )
    base_top100 = set(base_docs[:100])
    candidate_top100 = set(candidate_docs[:100])
    inserted = candidate_top100 - base_top100
    displaced = base_top100 - candidate_top100
    base_rows = row_map(base_ordered)
    tail_rows = row_map(tail_ordered)
    inserted_lex, inserted_hits = lexical_stats(
        query_terms=query_terms,
        doc_ids=inserted,
        texts=texts,
    )
    displaced_lex, displaced_hits = lexical_stats(
        query_terms=query_terms,
        doc_ids=displaced,
        texts=texts,
    )
    inserted_score = numeric_mean(tail_rows, inserted, 'fused_score')
    displaced_score = numeric_mean(base_rows, displaced, 'fused_score')
    inserted_p1 = numeric_mean(tail_rows, inserted, 'p1_score')
    displaced_p1 = numeric_mean(base_rows, displaced, 'p1_score')
    inserted_bm25 = numeric_mean(tail_rows, inserted, 'bm25_score')
    displaced_bm25 = numeric_mean(base_rows, displaced, 'bm25_score')
    return {
        'displaced_base_bm25_mean': displaced_bm25,
        'displaced_base_p1_mean': displaced_p1,
        'displaced_base_rank_mean': rank_mean(base_docs, displaced),
        'displaced_base_score_mean': displaced_score,
        'displaced_count': float(len(displaced)),
        'displaced_lexical_coverage_mean': displaced_lex,
        'displaced_query_term_hits_mean': displaced_hits,
        'inserted_count': float(len(inserted)),
        'inserted_lexical_coverage_mean': inserted_lex,
        'inserted_minus_displaced_bm25': inserted_bm25 - displaced_bm25,
        'inserted_minus_displaced_lexical_coverage': (
            inserted_lex - displaced_lex
        ),
        'inserted_minus_displaced_p1': inserted_p1 - displaced_p1,
        'inserted_minus_displaced_score': inserted_score - displaced_score,
        'inserted_query_term_hits_mean': inserted_hits,
        'inserted_tail_bm25_mean': inserted_bm25,
        'inserted_tail_p1_mean': inserted_p1,
        'inserted_tail_rank_mean': rank_mean(tail_docs, inserted),
        'inserted_tail_rank_min': rank_min(tail_docs, inserted),
        'inserted_tail_score_mean': inserted_score,
        'inserted_tail_source_count_mean': numeric_mean(
            tail_rows,
            inserted,
            'source_count',
        ),
        'protect_k': float(protect_k),
    }


def load_dataset_rows(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    labels: dict[tuple[str, str], str],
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
    rows = []
    schema, table_name = base_args.docs_table.split('.', 1)
    for query_id in sorted(set(base_queries) & set(tail_queries) & set(deltas)):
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
        all_needed = set()
        for protect_k in ACTION_PROTECT_K.values():
            base_docs = [str(row['doc_id']) for row in base_ordered]
            tail_docs = [str(row['doc_id']) for row in tail_ordered]
            candidate_docs = protected_tail_order(
                base_docs=base_docs,
                protect_top_k=protect_k,
                tail_docs=tail_docs,
            )
            all_needed.update(set(candidate_docs[:100]) ^ set(base_docs[:100]))
        texts = fetch_texts(
            conn,
            schema=schema,
            table=table_name,
            doc_ids=all_needed,
        )
        query_terms = set(tokenize(base_queries[query_id].text))
        oracle_action = labels.get((dataset, query_id), 'abstain')
        action_features_map = {}
        for action, protect_k in ACTION_PROTECT_K.items():
            action_features_map[action] = action_features(
                base_ordered=base_ordered,
                tail_ordered=tail_ordered,
                protect_k=protect_k,
                query_terms=query_terms,
                texts=texts,
            )
        rows.append({
            'action_features': action_features_map,
            'action_label': oracle_action,
            'dataset': dataset,
            'deltas': deltas[query_id],
            'query_id': query_id,
        })
    return rows


def train_predict_lodo(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [dict(row) for row in rows]
    datasets = sorted({row['dataset'] for row in out})
    for heldout in datasets:
        train_samples = []
        train_labels = []
        for row in out:
            if row['dataset'] == heldout:
                continue
            for action in ('protect5', 'protect20'):
                train_samples.append([
                    row['action_features'][action][name]
                    for name in FEATURE_NAMES
                ])
                train_labels.append(int(row['action_label'] == action))
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight='balanced', max_iter=1000),
        )
        model.fit(np.array(train_samples), np.array(train_labels))
        for row in [item for item in out if item['dataset'] == heldout]:
            probabilities = {}
            for action in ('protect5', 'protect20'):
                x = np.array([[
                    row['action_features'][action][name]
                    for name in FEATURE_NAMES
                ]])
                probabilities[action] = float(model.predict_proba(x)[0][1])
            action = max(probabilities, key=probabilities.get)
            row['predicted_action'] = action
            row['predicted_confidence'] = probabilities[action]
            row['action_probabilities'] = probabilities
    return out


def macro_by_dataset_fn(
    rows: list[dict[str, Any]],
    *,
    action_fn: Any,
) -> dict[str, float]:
    datasets = sorted({row['dataset'] for row in rows})
    total = {key: 0.0 for key in METRICS}
    for dataset in datasets:
        dataset_rows = [row for row in rows if row['dataset'] == dataset]
        dataset_total = {key: 0.0 for key in METRICS}
        for row in dataset_rows:
            action = action_fn(row)
            delta = row['deltas'][action]
            for key in METRICS:
                dataset_total[key] += float(delta[key])
        for key in METRICS:
            total[key] += dataset_total[key] / len(dataset_rows)
    return {key: value / len(datasets) for key, value in total.items()}


def threshold_action(row: dict[str, Any], threshold: float) -> str:
    if float(row['predicted_confidence']) >= threshold:
        return str(row['predicted_action'])
    return 'abstain'


def threshold_sweep(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sweep = []
    for value in range(5, 96, 5):
        threshold = value / 100.0
        metrics = macro_by_dataset_fn(
            rows,
            action_fn=lambda row, threshold=threshold: threshold_action(
                row,
                threshold,
            ),
        )
        actions = [threshold_action(row, threshold) for row in rows]
        non_abstain = sum(1 for action in actions if action != 'abstain')
        correct = sum(
            1
            for row, action in zip(rows, actions)
            if action != 'abstain' and action == row['action_label']
        )
        guarded = (
            metrics['candidate_upper_bound'] >= -1.0e-12
            and metrics['ndcg_at_10'] >= -1.0e-12
            and metrics['mrr_at_20'] >= -1.0e-12
            and metrics['recall_at_100'] > 0.0
        )
        sweep.append({
            'action_precision': correct / non_abstain if non_abstain else 0.0,
            'guarded': guarded,
            'macro_delta': metrics,
            'non_abstain': non_abstain,
            'threshold': threshold,
        })
    guarded_rows = [row for row in sweep if row['guarded']]
    best_guarded = None
    if guarded_rows:
        best_guarded = max(
            guarded_rows,
            key=lambda row: row['macro_delta']['recall_at_100'],
        )
    return {'best_guarded': best_guarded, 'rows': sweep}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter(row['action_label'] for row in rows)
    raw_predictions = Counter(row['predicted_action'] for row in rows)
    raw_metrics = macro_by_dataset_fn(
        rows,
        action_fn=lambda row: row['predicted_action'],
    )
    oracle_metrics = macro_by_dataset_fn(
        rows,
        action_fn=lambda row: row['action_label'],
    )
    sweep = threshold_sweep(rows)
    return {
        'label_counts': dict(labels),
        'macro_delta_oracle_label': oracle_metrics,
        'macro_delta_raw_prediction': raw_metrics,
        'prediction_counts_raw': dict(raw_predictions),
        'query_count': len(rows),
        'threshold_sweep': sweep,
    }


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    best = summary['threshold_sweep']['best_guarded']
    lines = [
        '# M1145 Candidate Boundary Tail Gate Audit',
        '',
        'Action-specific binary gate over boundary candidates inserted into',
        'top100 versus base top100 documents displaced by that action.',
        '',
        '## Counts',
        '',
        f'- query_count: {summary["query_count"]}',
        f'- labels: `{summary["label_counts"]}`',
        f'- raw_predictions: `{summary["prediction_counts_raw"]}`',
    ]
    if best is not None:
        lines.extend([
            f'- best_guarded_threshold: {best["threshold"]:.2f}',
            f'- best_guarded_non_abstain: {best["non_abstain"]}',
            f'- best_guarded_action_precision: '
            f'{best["action_precision"]:.6f}',
            f'- best_guarded_recall: '
            f'{best["macro_delta"]["recall_at_100"]:+.6f}',
        ])
    lines.extend([
        '',
        '## Macro Delta',
        '',
        '| source | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name in ('macro_delta_oracle_label', 'macro_delta_raw_prediction'):
        metrics = summary[name]
        lines.append(
            f'| {name} | '
            f'{metrics["candidate_upper_bound"]:+.6f} | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} |'
        )
    if best is not None:
        metrics = best['macro_delta']
        lines.append(
            f'| best_guarded_threshold | '
            f'{metrics["candidate_upper_bound"]:+.6f} | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} |'
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    labels = load_labels(args.label_root)
    doc_tables = fetch_doc_tables(args)
    rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, doc_table in sorted(doc_tables.items()):
            rows.extend(
                load_dataset_rows(
                    args,
                    conn=conn,
                    dataset=dataset,
                    doc_table=doc_table,
                    labels=labels,
                ),
            )
    predicted = train_predict_lodo(rows)
    summary = summarize(predicted)
    payload = {
        'feature_names': FEATURE_NAMES,
        'rows': predicted,
        'schema': 'm1145_candidate_boundary_tail_gate_v1',
        'summary': summary,
    }
    (args.output_root / 'features_predictions.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
