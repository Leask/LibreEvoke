#!/usr/bin/env python3
"""M1256 reserve1 row anatomy.

M1255 showed that exactly one low-tail reserve atom improves the macro frontier
over true reserve0.  M1256 asks whether the row-level help/harm from that single
low atom is observable from qrels-free features.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1255_corrected_low_reserve_native import corrected_low_tail_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1256_reserve1_row_anatomy_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit per-row reserve1 help/harm observability.',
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


def query_key(example: dict[str, Any]) -> str:
    return f'{example["dataset"]}:{example["query_id"]}'


def evaluate_query(
    conn: psycopg.Connection[Any],
    *,
    example: dict[str, Any],
    predictions: list[tuple[int, float, float]],
) -> dict[str, float]:
    if not predictions:
        return dict(example['baseline_metrics'])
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
    return metrics_for_query(
        docs,
        example['context']['qrels'],
        candidate_k=1000,
    )


def tail_features(
    tail: list[tuple[int, float, float]],
    *,
    base_count: int,
    allowed_count: int,
) -> dict[str, float]:
    if not tail:
        return {
            'allowed_count': float(allowed_count),
            'base_count': float(base_count),
            'tail_abs_delta': 0.0,
            'tail_delta': 0.0,
            'tail_present': 0.0,
            'tail_score': 0.0,
        }
    _atom_id, score, delta = tail[0]
    return {
        'allowed_count': float(allowed_count),
        'base_count': float(base_count),
        'tail_abs_delta': abs(float(delta)),
        'tail_delta': float(delta),
        'tail_present': 1.0,
        'tail_score': float(score),
    }


def delta_bucket(value: float) -> str:
    if value < -1.0e-9:
        return 'negative'
    if value > 1.0e-9:
        return 'positive'
    return 'zero'


def count_bucket(value: float) -> str:
    if value < 8:
        return '<8'
    if value == 8:
        return '8'
    return '>8'


def quantile_thresholds(values: list[float]) -> dict[str, float]:
    clean = sorted(value for value in values if value > 0.0)
    if not clean:
        return {'p25': 0.0, 'p50': 0.0, 'p75': 0.0}
    def pick(q: float) -> float:
        index = int(round((len(clean) - 1) * q))
        return clean[index]
    return {'p25': pick(0.25), 'p50': pick(0.50), 'p75': pick(0.75)}


def quantile_bucket(value: float, thresholds: dict[str, float]) -> str:
    if value <= 0.0:
        return 'zero'
    if value <= thresholds['p25']:
        return 'q1'
    if value <= thresholds['p50']:
        return 'q2'
    if value <= thresholds['p75']:
        return 'q3'
    return 'q4'


def bucket_rows(
    rows: list[dict[str, Any]],
    *,
    abs_thresholds: dict[str, float],
    score_thresholds: dict[str, float],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        features = row['features']
        grouped[f'tail_present:{int(features["tail_present"])}'].append(row)
        grouped[f'tail_delta:{delta_bucket(features["tail_delta"])}'].append(row)
        grouped[f'base_count:{count_bucket(features["base_count"])}'].append(row)
        grouped[
            'tail_abs_delta:'
            f'{quantile_bucket(features["tail_abs_delta"], abs_thresholds)}'
        ].append(row)
        grouped[
            'tail_score:'
            f'{quantile_bucket(features["tail_score"], score_thresholds)}'
        ].append(row)
    return dict(grouped)


def summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    labels = Counter()
    for row in rows:
        for key, value in row['labels'].items():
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
        'mean_score_delta': sum(
            float(row['score_delta']) for row in rows
        ) / count,
    }


def summarize_query_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(row['selected_count']) for row in rows) / len(rows)
        ),
        'query_count': len(rows),
    }


def per_dataset_summary(
    rows: list[dict[str, Any]],
    *,
    reserve0_summary: dict[str, dict[str, Any]],
    reserve1_summary: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row['dataset']].append(row)
    out = {}
    for dataset, dataset_rows in grouped.items():
        delta = metric_delta(
            reserve0_summary[dataset],
            reserve1_summary[dataset],
        )
        out[dataset] = {
            'delta_reserve1_vs_reserve0': delta,
            'negative_metric_count': sum(
                1 for key in METRIC_KEYS
                if float(delta[key]) < 0.0
            ),
            'query_count': len(dataset_rows),
            'score_delta': score_delta(delta),
        }
    return dict(sorted(out.items()))


def row_snapshot(row: dict[str, Any]) -> dict[str, Any]:
    return {
        'dataset': row['dataset'],
        'delta': row['delta'],
        'features': row['features'],
        'query_id': row['query_id'],
        'score_delta': row['score_delta'],
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    sources = payload['surface']['sources']
    delta = metric_delta(
        sources['m1256_reserve0_s1']['summary'],
        sources['m1256_reserve1_s1']['summary'],
    )
    lines = [
        '# M1256 Reserve1 Row Anatomy',
        '',
        'M1256 compares corrected `reserve1_s1` against true `reserve0_s1`',
        'at query level.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Reserve1 vs Reserve0',
        '',
        '| dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
        f'| {fmt_delta(delta)} | {score_delta(delta):.6f} |',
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
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    buckets = payload['buckets']
    present = buckets.get('tail_present:1', {})
    absent = buckets.get('tail_present:0', {})
    present_score = float(present.get('mean_score_delta', 0.0))
    absent_score = float(absent.get('mean_score_delta', 0.0))
    positive = buckets.get('tail_delta:positive', {})
    negative = buckets.get('tail_delta:negative', {})
    if present_score > absent_score + 0.001:
        return (
            'Tail presence is informative.  Reserve1 benefit is concentrated '
            'where the low-tail atom exists, so a source/objective feature is '
            'worth testing.'
        )
    if positive and negative:
        pos_score = float(positive.get('mean_score_delta', 0.0))
        neg_score = float(negative.get('mean_score_delta', 0.0))
        if pos_score > neg_score + 0.001:
            return (
                'Tail delta sign is informative.  Use it as a source feature '
                'before considering any policy replay.'
            )
    return (
        'No strong qrels-free row separator is visible.  Keep reserve1 as a '
        'macro-positive source target, not a guarded default.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    rows = []
    reserve0_rows = []
    reserve1_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        folds = []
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
            fold = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            }
            for example in test_examples:
                base = all_ranked_predictions(example, allowed)[:8]
                tail = corrected_low_tail_predictions(
                    example,
                    allowed,
                    exclude={atom_id for atom_id, _score, _delta in base},
                    top_n=1,
                )
                metrics0 = evaluate_query(conn, example=example, predictions=base)
                metrics1 = evaluate_query(
                    conn,
                    example=example,
                    predictions=[*base, *tail],
                )
                delta = metric_delta(metrics0, metrics1)
                features = tail_features(
                    tail,
                    base_count=len(base),
                    allowed_count=len(allowed),
                )
                row = {
                    'dataset': example['dataset'],
                    'delta': delta,
                    'features': features,
                    'labels': {
                        'any_negative': any(value < 0.0 for value in delta.values()),
                        'cub_negative': delta['candidate_upper_bound'] < 0.0,
                        'rank_negative': any(
                            delta[key] < 0.0
                            for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10')
                        ),
                        'recall_negative': delta['recall_at_100'] < 0.0,
                    },
                    'metrics0': metrics0,
                    'metrics1': metrics1,
                    'query_id': query_key(example),
                    'score_delta': score_delta(delta),
                }
                rows.append(row)
                reserve0_rows.append({
                    'dataset': example['dataset'],
                    'metrics': metrics0,
                    'query_id': query_key(example),
                    'selected_count': len(base),
                })
                reserve1_rows.append({
                    'dataset': example['dataset'],
                    'metrics': metrics1,
                    'query_id': query_key(example),
                    'selected_count': len(base) + len(tail),
                })
            folds.append(fold)
    reserve0_summary = summarize_query_rows(reserve0_rows)
    reserve1_summary = summarize_query_rows(reserve1_rows)
    dataset_reserve0 = {
        dataset: summarize_query_rows([
            row for row in reserve0_rows if row['dataset'] == dataset
        ])
        for dataset in datasets
    }
    dataset_reserve1 = {
        dataset: summarize_query_rows([
            row for row in reserve1_rows if row['dataset'] == dataset
        ])
        for dataset in datasets
    }
    abs_thresholds = quantile_thresholds([
        float(row['features']['tail_abs_delta']) for row in rows
    ])
    score_thresholds = quantile_thresholds([
        float(row['features']['tail_score']) for row in rows
    ])
    buckets = {
        name: summarize_bucket(group)
        for name, group in bucket_rows(
            rows,
            abs_thresholds=abs_thresholds,
            score_thresholds=score_thresholds,
        ).items()
    }
    output_json = args.output_json or (
        args.output_root / 'm1256_reserve1_row_anatomy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1256_reserve1_row_anatomy.md'
    )
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
        'm1256_reserve0_s1': source_row(
            baseline=baseline,
            name='m1256_reserve0_s1',
            summary=reserve0_summary,
        ),
        'm1256_reserve1_s1': source_row(
            baseline=baseline,
            name='m1256_reserve1_s1',
            summary=reserve1_summary,
        ),
    }
    payload = {
        'buckets': buckets,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'per_dataset': per_dataset_summary(
            rows,
            reserve0_summary=dataset_reserve0,
            reserve1_summary=dataset_reserve1,
        ),
        'query_count': len(rows),
        'schema': 'm1256_reserve1_row_anatomy_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
        'thresholds': {
            'tail_abs_delta': abs_thresholds,
            'tail_score': score_thresholds,
        },
        'top_best': [
            row_snapshot(row)
            for row in sorted(rows, key=lambda item: item['score_delta'], reverse=True)[:20]
        ],
        'top_worst': [
            row_snapshot(row)
            for row in sorted(rows, key=lambda item: item['score_delta'])[:20]
        ],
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
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
