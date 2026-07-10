#!/usr/bin/env python3
"""M1253 signed-sum harm anatomy.

M1252 showed that signed_sum_s1 is macro-positive but has per-dataset and
query-level regressions.  M1253 asks whether those regressions have observable
qrels-free structure before training or tuning a guard.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1251_query_delta_transfer_ablation import top8_atoms
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1253_signed_sum_harm_anatomy_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit qrels-free anatomy of signed_sum policy harm.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def selected_predictions(
    example: dict[str, Any],
    allowed: set[int],
) -> list[tuple[int, float, float, int]]:
    rows = []
    for atom_id, score, action_rows in top8_atoms(example, allowed):
        delta = sum(value for _score, value in action_rows)
        rows.append((atom_id, score, delta, len(action_rows)))
    return rows


def prediction_features(rows: list[tuple[int, float, float, int]]) -> dict[str, float]:
    if not rows:
        return {
            'abs_delta_max': 0.0,
            'abs_delta_sum': 0.0,
            'delta_neg_count': 0.0,
            'delta_neg_sum': 0.0,
            'delta_pos_count': 0.0,
            'delta_pos_sum': 0.0,
            'delta_sum': 0.0,
            'mean_presence': 0.0,
            'score_max': 0.0,
            'score_sum': 0.0,
            'selected_count': 0.0,
        }
    deltas = [float(delta) for _atom_id, _score, delta, _presence in rows]
    scores = [float(score) for _atom_id, score, _delta, _presence in rows]
    presence = [float(p) for _atom_id, _score, _delta, p in rows]
    pos = [delta for delta in deltas if delta > 0.0]
    neg = [delta for delta in deltas if delta < 0.0]
    return {
        'abs_delta_max': max(abs(delta) for delta in deltas),
        'abs_delta_sum': sum(abs(delta) for delta in deltas),
        'delta_neg_count': float(len(neg)),
        'delta_neg_sum': sum(neg),
        'delta_pos_count': float(len(pos)),
        'delta_pos_sum': sum(pos),
        'delta_sum': sum(deltas),
        'mean_presence': sum(presence) / len(presence),
        'score_max': max(scores),
        'score_sum': sum(scores),
        'selected_count': float(len(rows)),
    }


def evaluate_row(
    conn: psycopg.Connection[Any],
    *,
    allowed: set[int],
    example: dict[str, Any],
) -> dict[str, Any]:
    raw = selected_predictions(example, allowed)
    predictions = [
        (atom_id, score, delta)
        for atom_id, score, delta, _presence in raw
    ]
    if predictions:
        query = generated_query(
            example['context']['query'],
            predictions,
            scale=1.0,
        )
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=example['context']['eval_args'],
            doc_ord_map_table=example['doc_ord_map_table'],
            query=query,
        )
        docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        metrics = metrics_for_query(
            docs,
            example['context']['qrels'],
            candidate_k=1000,
        )
    else:
        metrics = example['baseline_metrics']
    delta = metric_delta(example['baseline_metrics'], metrics)
    features = prediction_features(raw)
    return {
        'dataset': example['dataset'],
        'delta': delta,
        'features': features,
        'metrics': metrics,
        'negative_labels': {
            'any_negative': any(value < 0.0 for value in delta.values()),
            'cub_negative': delta['candidate_upper_bound'] < 0.0,
            'rank_negative': any(
                delta[key] < 0.0
                for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10')
            ),
            'recall_negative': delta['recall_at_100'] < 0.0,
        },
        'query_id': f'{example["dataset"]}:{example["query_id"]}',
        'score_delta': score_delta(delta),
    }


def bucket_value(feature: str, value: float) -> str:
    if feature == 'delta_sum':
        if value < -1.0e-9:
            return 'negative'
        if value > 1.0e-9:
            return 'positive'
        return 'zero'
    if feature in ('delta_neg_count', 'delta_pos_count'):
        if value <= 0:
            return '0'
        if value <= 2:
            return '1-2'
        return '3+'
    if feature == 'mean_presence':
        if value < 1.5:
            return 'singleish'
        if value < 2.5:
            return 'mixed'
        return 'consensus'
    return 'all'


def bucket_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for feature in (
            'delta_sum',
            'delta_neg_count',
            'delta_pos_count',
            'mean_presence',
        ):
            bucket = bucket_value(feature, float(row['features'][feature]))
            grouped.setdefault(f'{feature}:{bucket}', []).append(row)
    return grouped


def summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    labels = Counter()
    for row in rows:
        for key, value in row['negative_labels'].items():
            labels[key] += int(value)
    mean_delta = {
        key: sum(float(row['delta'][key]) for row in rows) / count
        for key in METRIC_KEYS
    }
    return {
        'count': count,
        'label_rates': {
            key: value / count for key, value in labels.items()
        },
        'mean_delta': mean_delta,
        'mean_score_delta': sum(float(row['score_delta']) for row in rows) / count,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1253 Signed-Sum Harm Anatomy',
        '',
        'M1253 checks whether signed_sum_s1 regressions have qrels-free',
        'observable structure.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Buckets',
        '',
        '| Bucket | Count | AnyNeg | CubNeg | RankNeg | RecallNeg | MeanScoreDelta |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(payload['buckets'].items()):
        rates = row['label_rates']
        lines.append(
            f'| `{name}` | {row["count"]} | '
            f'{rates.get("any_negative", 0.0):.4f} | '
            f'{rates.get("cub_negative", 0.0):.4f} | '
            f'{rates.get("rank_negative", 0.0):.4f} | '
            f'{rates.get("recall_negative", 0.0):.4f} | '
            f'{row["mean_score_delta"]:.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpret(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    buckets = payload['buckets']
    neg = buckets.get('delta_sum:negative', {})
    pos = buckets.get('delta_sum:positive', {})
    neg_score = float(neg.get('mean_score_delta', 0.0))
    pos_score = float(pos.get('mean_score_delta', 0.0))
    if pos_score > neg_score + 0.01:
        return (
            'Signed delta direction is informative.  A direction-aware guard or '
            'asymmetric scale is worth a bounded smoke replay.'
        )
    recall_bucket = buckets.get('delta_neg_count:3+', {})
    if float(recall_bucket.get('mean_score_delta', 0.0)) < 0.0:
        return (
            'High negative-delta count is risky.  Test a simple qrels-free guard '
            'before promoting signed_sum.'
        )
    return (
        'No strong qrels-free harm separator is visible.  Use signed_sum as a '
        'training signal rather than a guarded policy.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    rows = []
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = []
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        for heldout in datasets:
            train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
            train_atoms = [
                row
                for dataset_row in train_rows
                for row in dataset_row['atom_rows']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            allowed = allowed_atoms(contrast)
            for example in test_examples:
                rows.append(evaluate_row(conn, allowed=allowed, example=example))
    buckets = {
        name: summarize_bucket(group)
        for name, group in bucket_rows(rows).items()
    }
    output_json = args.output_json or (
        args.output_root / 'm1253_signed_sum_harm_anatomy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1253_signed_sum_harm_anatomy.md'
    )
    payload = {
        'buckets': buckets,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_count': len(rows),
        'schema': 'm1253_signed_sum_harm_anatomy_v1',
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'query_count': payload['query_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
