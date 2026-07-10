#!/usr/bin/env python3
"""M1144 deployable-feature audit for protected-tail query gating.

M1143 showed oracle headroom for choosing abstain/protect5/protect20 per
query.  M1144 checks whether native stream features available at query time can
predict that action under leave-one-dataset-out validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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

from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import protected_tail_order
from evaluate_m1142_native_protected_tail_pg import stream_args
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from run_m1142_shared15_table_replay import DEFAULT_ATOM_ROOT
from run_m1142_shared15_table_replay import fetch_doc_tables
from run_m1142_shared15_table_replay import safe_name


DEFAULT_INPUT_ROOT = Path(
    'runs/m1142_shared15_table_replay_partial_k5000_v1',
)
DEFAULT_LABEL_ROOT = Path(
    'runs/m1143_protected_tail_query_gate_audit_v1',
)
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1144_native_tail_gate_features_v1',
)
DEFAULT_DSN = 'dbname=postgres'
DEFAULT_BASE_SCHEMA = 'ii42_shared15'
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)
ACTIONS = ('abstain', 'protect5', 'protect20')
FEATURE_NAMES = (
    'base_count',
    'tail_count',
    'overlap_20',
    'overlap_100',
    'overlap_500',
    'overlap_1000',
    'tail_new_top100',
    'p5_changed_top100',
    'p20_changed_top100',
    'p5_top100_overlap',
    'p20_top100_overlap',
    'tail_top20_mean_bm25',
    'tail_new100_mean_bm25',
    'tail_new100_mean_p1',
    'tail_new100_mean_source_count',
    'base_top20_mean_bm25',
    'base_top20_mean_p1',
    'tail_top1_bm25_minus_base_top1_bm25',
    'tail_top1_p1_minus_base_top1_p1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1144 native tail gate features.',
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


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def load_eval(root: Path, dataset: str, protect_k: int) -> dict[str, Any]:
    path = root / dataset / f'protect{protect_k}_k5000.json'
    return json.loads(path.read_text(encoding='utf-8'))


def rows_by_query(payload: dict[str, Any], section: str) -> dict[str, Any]:
    rows = payload[section]['query_rows']
    return {str(row['query_id']): row for row in rows}


def metric_delta(
    base_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate_metrics.get(key, 0.0))
        - float(base_metrics.get(key, 0.0))
        for key in METRICS
    }


def load_labels(label_root: Path) -> dict[tuple[str, str], str]:
    payload = json.loads((label_root / 'summary.json').read_text())
    labels = {}
    for dataset_row in payload['datasets']:
        dataset = str(dataset_row['dataset'])
        for query_row in dataset_row['query_rows']:
            labels[(dataset, str(query_row['query_id']))] = str(
                query_row['oracle_recall_gain_choice'],
            )
    return labels


def mean_numeric(rows: list[dict[str, Any]], key: str) -> float:
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None:
            values.append(float(value))
    return sum(values) / len(values) if values else 0.0


def top_docs(rows: list[dict[str, Any]], n: int) -> list[str]:
    return [str(row['doc_id']) for row in rows[:n]]


def overlap_ratio(left: list[str], right: list[str], n: int) -> float:
    left_set = set(left[:n])
    right_set = set(right[:n])
    denom = max(1, min(len(left_set), len(right_set), n))
    return len(left_set & right_set) / denom


def rows_for_docs(
    ordered_rows: list[dict[str, Any]],
    doc_ids: set[str],
) -> list[dict[str, Any]]:
    return [
        row
        for row in ordered_rows
        if str(row['doc_id']) in doc_ids
    ]


def feature_row(
    *,
    base_ordered: list[dict[str, Any]],
    tail_ordered: list[dict[str, Any]],
) -> dict[str, float]:
    base_docs = top_docs(base_ordered, len(base_ordered))
    tail_docs = top_docs(tail_ordered, len(tail_ordered))
    base_top100 = set(base_docs[:100])
    p5_docs = protected_tail_order(
        base_docs=base_docs,
        protect_top_k=5,
        tail_docs=tail_docs,
    )
    p20_docs = protected_tail_order(
        base_docs=base_docs,
        protect_top_k=20,
        tail_docs=tail_docs,
    )
    tail_new100 = set(tail_docs[:100]) - base_top100
    p5_top100 = set(p5_docs[:100])
    p20_top100 = set(p20_docs[:100])
    tail_new_rows = rows_for_docs(tail_ordered, tail_new100)
    base_top20_rows = base_ordered[:20]
    tail_top20_rows = tail_ordered[:20]
    base_top1 = base_ordered[0] if base_ordered else {}
    tail_top1 = tail_ordered[0] if tail_ordered else {}
    return {
        'base_count': float(len(base_ordered)),
        'base_top20_mean_bm25': mean_numeric(base_top20_rows, 'bm25_score'),
        'base_top20_mean_p1': mean_numeric(base_top20_rows, 'p1_score'),
        'overlap_100': overlap_ratio(base_docs, tail_docs, 100),
        'overlap_1000': overlap_ratio(base_docs, tail_docs, 1000),
        'overlap_20': overlap_ratio(base_docs, tail_docs, 20),
        'overlap_500': overlap_ratio(base_docs, tail_docs, 500),
        'p20_changed_top100': float(len(p20_top100 - base_top100)),
        'p20_top100_overlap': len(p20_top100 & base_top100) / 100.0,
        'p5_changed_top100': float(len(p5_top100 - base_top100)),
        'p5_top100_overlap': len(p5_top100 & base_top100) / 100.0,
        'tail_count': float(len(tail_ordered)),
        'tail_new100_mean_bm25': mean_numeric(tail_new_rows, 'bm25_score'),
        'tail_new100_mean_p1': mean_numeric(tail_new_rows, 'p1_score'),
        'tail_new100_mean_source_count': mean_numeric(
            tail_new_rows,
            'source_count',
        ),
        'tail_new_top100': float(len(tail_new100)),
        'tail_top1_bm25_minus_base_top1_bm25': (
            float(tail_top1.get('bm25_score') or 0.0)
            - float(base_top1.get('bm25_score') or 0.0)
        ),
        'tail_top1_p1_minus_base_top1_p1': (
            float(tail_top1.get('p1_score') or 0.0)
            - float(base_top1.get('p1_score') or 0.0)
        ),
        'tail_top20_mean_bm25': mean_numeric(tail_top20_rows, 'bm25_score'),
    }


def make_stream_namespace(
    args: argparse.Namespace,
    *,
    dataset: str,
    doc_table: str,
    run_name: str,
) -> argparse.Namespace:
    dataset_key = safe_name(dataset)
    checkpoint_args = argparse.Namespace(
        base_schema=args.base_schema,
        bm25_candidate_k=args.bm25_candidate_k,
        bm25_index_regclass=f'{args.base_schema}.{doc_table}_bm25_idx',
        bm25_normalizer='zscore',
        dataset=dataset,
        docs_table=f'{args.base_schema}.{doc_table}',
        dsn=args.dsn,
        fusion='score',
        k=args.k,
        limit_queries=0,
        query_id_field='id',
        query_ids_file=None,
        rrf_k=60.0,
        semantic_candidate_k=args.semantic_candidate_k,
        semantic_normalizer='zscore',
    )
    atom_table = f'{args.atom_schema}.{dataset_key}_{run_name}_atoms'
    query_path = args.atom_root / run_name / dataset / 'queries.p1_atoms.jsonl'
    if run_name == 'm1129':
        return stream_args(
            checkpoint_args,
            doc_atom_table=atom_table,
            index_regclass=f'{args.base_schema}.{doc_table}_bm25_idx',
            query_atoms_jsonl=query_path,
            semantic_weight=0.875,
            bm25_weight=0.125,
        )
    return stream_args(
        checkpoint_args,
        doc_atom_table=atom_table,
        index_regclass=f'{args.base_schema}.{doc_table}_bm25_idx',
        query_atoms_jsonl=query_path,
        semantic_weight=0.875,
        bm25_weight=0.125,
    )


def deltas_for_dataset(
    root: Path,
    dataset: str,
) -> dict[str, dict[str, dict[str, float]]]:
    protect5 = load_eval(root, dataset, 5)
    protect20 = load_eval(root, dataset, 20)
    base_rows = rows_by_query(protect5, 'baseline')
    p5_rows = rows_by_query(protect5, 'candidate')
    p20_rows = rows_by_query(protect20, 'candidate')
    deltas = {}
    for query_id in sorted(set(base_rows) & set(p5_rows) & set(p20_rows)):
        base_metrics = base_rows[query_id]['metrics']
        deltas[query_id] = {
            'abstain': {key: 0.0 for key in METRICS},
            'protect5': metric_delta(base_metrics, p5_rows[query_id]['metrics']),
            'protect20': metric_delta(
                base_metrics,
                p20_rows[query_id]['metrics'],
            ),
        }
    return deltas


def extract_dataset_rows(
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
    base_queries = load_query_map(
        argparse.Namespace(query_id_field='id', query_ids_file=None,
                           limit_queries=0),
        base_args.query_atoms_jsonl,
    )
    tail_queries = load_query_map(
        argparse.Namespace(query_id_field='id', query_ids_file=None,
                           limit_queries=0),
        tail_args.query_atoms_jsonl,
    )
    deltas = deltas_for_dataset(args.input_root, dataset)
    rows = []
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
        features = feature_row(
            base_ordered=base_ordered,
            tail_ordered=tail_ordered,
        )
        rows.append({
            'action_label': labels.get((dataset, query_id), 'abstain'),
            'dataset': dataset,
            'deltas': deltas[query_id],
            'features': features,
            'query_id': query_id,
        })
    return rows


def metric_mean(rows: list[dict[str, Any]], action_key: str) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRICS}
    total = {key: 0.0 for key in METRICS}
    for row in rows:
        action = row[action_key]
        delta = row['deltas'][action]
        for key in METRICS:
            total[key] += float(delta[key])
    return {key: value / len(rows) for key, value in total.items()}


def macro_by_dataset(rows: list[dict[str, Any]], action_key: str) -> dict[str, float]:
    return macro_by_dataset_fn(
        rows,
        action_fn=lambda row: str(row[action_key]),
    )


def macro_by_dataset_fn(
    rows: list[dict[str, Any]],
    *,
    action_fn: Any,
) -> dict[str, float]:
    datasets = sorted({row['dataset'] for row in rows})
    if not datasets:
        return {key: 0.0 for key in METRICS}
    total = {key: 0.0 for key in METRICS}
    for dataset in datasets:
        dataset_rows = [row for row in rows if row['dataset'] == dataset]
        metrics = {key: 0.0 for key in METRICS}
        for row in dataset_rows:
            action = action_fn(row)
            delta = row['deltas'][action]
            for key in METRICS:
                metrics[key] += float(delta[key])
        metrics = {
            key: value / len(dataset_rows)
            for key, value in metrics.items()
        }
        for key in METRICS:
            total[key] += metrics[key]
    return {key: value / len(datasets) for key, value in total.items()}


def train_predict_lodo(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [dict(row) for row in rows]
    datasets = sorted({row['dataset'] for row in rows})
    for heldout in datasets:
        train_rows = [row for row in out if row['dataset'] != heldout]
        test_rows = [row for row in out if row['dataset'] == heldout]
        x_train = np.array([
            [row['features'][name] for name in FEATURE_NAMES]
            for row in train_rows
        ])
        y_train = np.array([row['action_label'] for row in train_rows])
        x_test = np.array([
            [row['features'][name] for name in FEATURE_NAMES]
            for row in test_rows
        ])
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
            ),
        )
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)
        classes = list(model.classes_)
        for row, pred, prob in zip(test_rows, predictions, probabilities):
            row['predicted_action'] = str(pred)
            row['predicted_confidence'] = float(max(prob))
            row['class_probabilities'] = {
                str(cls): float(value)
                for cls, value in zip(classes, prob)
            }
    return out


def threshold_action(row: dict[str, Any], threshold: float) -> str:
    action = str(row['predicted_action'])
    if action == 'abstain':
        return 'abstain'
    if float(row['predicted_confidence']) >= threshold:
        return action
    return 'abstain'


def threshold_sweep(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sweep = []
    for value in range(34, 96, 2):
        threshold = value / 100.0
        metrics = macro_by_dataset_fn(
            rows,
            action_fn=lambda row, threshold=threshold: threshold_action(
                row,
                threshold,
            ),
        )
        actions = [
            threshold_action(row, threshold)
            for row in rows
        ]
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
    return {
        'best_guarded': best_guarded,
        'rows': sweep,
    }


def summarize_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter(row['action_label'] for row in rows)
    predictions = Counter(row['predicted_action'] for row in rows)
    accuracy = sum(
        1
        for row in rows
        if row['action_label'] == row['predicted_action']
    ) / max(1, len(rows))
    action_precision = {}
    for action in ACTIONS:
        selected = [
            row
            for row in rows
            if row['predicted_action'] == action
        ]
        if not selected:
            action_precision[action] = 0.0
            continue
        action_precision[action] = sum(
            1
            for row in selected
            if row['action_label'] == action
        ) / len(selected)
    return {
        'action_precision': action_precision,
        'accuracy': accuracy,
        'label_counts': dict(labels),
        'macro_delta_predicted': macro_by_dataset(rows, 'predicted_action'),
        'macro_delta_oracle_label': macro_by_dataset(rows, 'action_label'),
        'prediction_counts': dict(predictions),
        'query_count': len(rows),
        'threshold_sweep': threshold_sweep(rows),
    }


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    best_guarded = summary['threshold_sweep']['best_guarded']
    lines = [
        '# M1144 Native Tail Gate Feature Audit',
        '',
        'Leave-one-dataset-out multinomial logistic regression over native',
        'stream features.  Labels are M1143 oracle_recall_gain choices.',
        '',
        '## Counts',
        '',
        f'- query_count: {summary["query_count"]}',
        f'- labels: `{summary["label_counts"]}`',
        f'- predictions: `{summary["prediction_counts"]}`',
        f'- accuracy: {summary["accuracy"]:.6f}',
        f'- action_precision: `{summary["action_precision"]}`',
    ]
    if best_guarded is not None:
        metrics = best_guarded['macro_delta']
        lines.extend([
            f'- best_guarded_threshold: {best_guarded["threshold"]:.2f}',
            f'- best_guarded_non_abstain: {best_guarded["non_abstain"]}',
            f'- best_guarded_action_precision: '
            f'{best_guarded["action_precision"]:.6f}',
            f'- best_guarded_recall: {metrics["recall_at_100"]:+.6f}',
        ])
    lines.extend([
        '',
        '## Macro Delta',
        '',
        '| source | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name in ('macro_delta_oracle_label', 'macro_delta_predicted'):
        metrics = summary[name]
        lines.append(
            f'| {name} | '
            f'{metrics["candidate_upper_bound"]:+.6f} | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} |'
        )
    if best_guarded is not None:
        metrics = best_guarded['macro_delta']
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
    doc_tables = fetch_doc_tables(
        argparse.Namespace(
            base_schema=args.base_schema,
            datasets=args.datasets,
            dsn=args.dsn,
        ),
    )
    rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, doc_table in sorted(doc_tables.items()):
            rows.extend(
                extract_dataset_rows(
                    args,
                    conn=conn,
                    dataset=dataset,
                    doc_table=doc_table,
                    labels=labels,
                ),
            )
    predicted = train_predict_lodo(rows)
    summary = summarize_predictions(predicted)
    payload = {
        'feature_names': FEATURE_NAMES,
        'rows': predicted,
        'schema': 'm1144_native_tail_gate_features_v1',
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
