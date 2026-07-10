#!/usr/bin/env python3
"""M1211 abstain-aware ordered-risk policy audit.

M1210 showed that ordered high/mid/low risk is nearly tied with M1191, but its
oracle_best4 surface is much larger because baseline abstain is often the best
choice.  M1211 adds that missing decision:

1. Abstain and keep baseline if any delta appears risky/unhelpful.
2. Otherwise choose high/mid/low through the M1210 ordered-risk cascade.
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

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1210_ordered_risk_scale_policy import collect_dataset_examples
from audit_m1210_ordered_risk_scale_policy import feature_matrix
from audit_m1210_ordered_risk_scale_policy import feature_names
from audit_m1210_ordered_risk_scale_policy import fit_probability
from audit_m1210_ordered_risk_scale_policy import harm_label
from audit_m1210_ordered_risk_scale_policy import make_model
from audit_m1210_ordered_risk_scale_policy import metric_row
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1210_ordered_risk_scale_policy import source_row
from audit_m1210_ordered_risk_scale_policy import summarize_action
from audit_m1210_ordered_risk_scale_policy import summarize_oracle
from audit_m1210_ordered_risk_scale_policy import summarize_rows
from audit_m1210_ordered_risk_scale_policy import variants
from audit_m676_generated_posting_delta_feasibility import metric_delta
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1211_abstain_ordered_risk_policy_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Abstain-aware ordered-risk scale policy.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--harm-modes',
                        default='utility_or_cub,rank_metric,any_metric')
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--threshold-grid-size', type=int, default=10)
    return parser.parse_args()


def metric_utility(metrics: dict[str, float]) -> float:
    return (
        5.0 * float(metrics['recall_at_100'])
        + 3.0 * float(metrics['map_at_100'])
        + 2.0 * float(metrics['ndcg_at_10'])
        + 2.0 * float(metrics['mrr_at_20'])
        + float(metrics['candidate_upper_bound'])
    )


def best_delta_action(example: dict[str, Any]) -> str:
    return max(
        ACTION_NAMES,
        key=lambda action: example['utilities'][action],
    )


def abstain_label(example: dict[str, Any], mode: str) -> int:
    best = best_delta_action(example)
    baseline = example['baseline_metrics']
    best_metrics = example['metrics'][best]
    if mode == 'utility':
        return int(
            example['utilities']['baseline']
            >= example['utilities'][best]
        )
    if mode == 'utility_or_cub':
        return int(
            example['utilities']['baseline'] >= example['utilities'][best]
            or baseline['candidate_upper_bound']
            > best_metrics['candidate_upper_bound']
        )
    if mode == 'rank_metric':
        return int(any(
            baseline[key] > best_metrics[key]
            for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10')
        ))
    if mode == 'any_metric':
        return int(any(
            baseline[key] > best_metrics[key]
            for key in METRIC_KEYS
        ))
    raise ValueError(f'unknown harm mode: {mode}')


def train_probability(
    train: list[dict[str, Any]],
    names: list[str],
    labels: list[int],
) -> np.ndarray:
    y_train = np.array(labels, dtype=np.int64)
    if len(set(y_train.tolist())) < 2:
        return np.full(len(train), float(np.mean(y_train)))
    model = make_model()
    model.fit(feature_matrix(train, names), y_train)
    return model.predict_proba(feature_matrix(train, names))[:, 1]


def choose_action(
    *,
    abstain_risk: float,
    high_risk: float,
    mid_risk: float,
    abstain_threshold: float,
    high_threshold: float,
    mid_threshold: float,
) -> str:
    if abstain_risk >= abstain_threshold:
        return 'baseline'
    if high_risk < high_threshold:
        return 'high'
    if mid_risk < mid_threshold:
        return 'mid'
    return 'low'


def summarize_policy(
    examples: list[dict[str, Any]],
    abstain_prob: np.ndarray,
    high_prob: np.ndarray,
    mid_prob: np.ndarray,
    abstain_threshold: float,
    high_threshold: float,
    mid_threshold: float,
) -> dict[str, Any]:
    rows = []
    for index, example in enumerate(examples):
        action = choose_action(
            abstain_risk=float(abstain_prob[index]),
            high_risk=float(high_prob[index]),
            mid_risk=float(mid_prob[index]),
            abstain_threshold=abstain_threshold,
            high_threshold=high_threshold,
            mid_threshold=mid_threshold,
        )
        rows.append(metric_row(action=action, example=example))
    return summarize_rows(rows)


def select_thresholds(
    examples: list[dict[str, Any]],
    abstain_prob: np.ndarray,
    high_prob: np.ndarray,
    mid_prob: np.ndarray,
    *,
    grid_size: int,
) -> tuple[float, float, float, dict[str, Any]]:
    baseline = summarize_action(examples, 'baseline')
    grid = np.linspace(0.05, 0.95, grid_size)
    best_score = -1.0e9
    best_thresholds = (0.5, 0.5, 0.5)
    best_summary = {}
    for abstain_threshold in grid:
        for high_threshold in grid:
            for mid_threshold in grid:
                summary = summarize_policy(
                    examples,
                    abstain_prob,
                    high_prob,
                    mid_prob,
                    float(abstain_threshold),
                    float(high_threshold),
                    float(mid_threshold),
                )
                values = metric_delta(baseline, summary)
                score = score_delta(values)
                if score > best_score:
                    best_score = score
                    best_thresholds = (
                        float(abstain_threshold),
                        float(high_threshold),
                        float(mid_threshold),
                    )
                    best_summary = {
                        'delta': values,
                        'score': score,
                        'summary': summary,
                    }
    return (*best_thresholds, best_summary)


def cross_validated_policy(
    examples: list[dict[str, Any]],
    *,
    grid_size: int,
    mode: str,
    names: list[str],
) -> dict[str, Any]:
    datasets = sorted({example['dataset'] for example in examples})
    all_rows = []
    folds = []
    for heldout in datasets:
        train = [e for e in examples if e['dataset'] != heldout]
        test = [e for e in examples if e['dataset'] == heldout]
        abstain_labels = [abstain_label(e, mode) for e in train]
        high_labels = [
            harm_label(e, action='high', alternatives=('mid', 'low'), mode=mode)
            for e in train
        ]
        mid_labels = [
            harm_label(e, action='mid', alternatives=('low',), mode=mode)
            for e in train
        ]
        train_abstain = train_probability(train, names, abstain_labels)
        train_high = train_probability(train, names, high_labels)
        train_mid = train_probability(train, names, mid_labels)
        abstain_t, high_t, mid_t, train_info = select_thresholds(
            train,
            train_abstain,
            train_high,
            train_mid,
            grid_size=grid_size,
        )
        test_abstain, abstain_info = fit_probability(
            train,
            test,
            names,
            abstain_labels,
        )
        test_high, high_info = fit_probability(train, test, names, high_labels)
        test_mid, mid_info = fit_probability(train, test, names, mid_labels)
        fold_rows = []
        for index, example in enumerate(test):
            action = choose_action(
                abstain_risk=float(test_abstain[index]),
                high_risk=float(test_high[index]),
                mid_risk=float(test_mid[index]),
                abstain_threshold=abstain_t,
                high_threshold=high_t,
                mid_threshold=mid_t,
            )
            fold_rows.append(metric_row(action=action, example=example))
        all_rows.extend(fold_rows)
        folds.append({
            'abstain_model': abstain_info,
            'abstain_threshold': abstain_t,
            'action_counts': dict(Counter(row['action'] for row in fold_rows)),
            'heldout_dataset': heldout,
            'high_model': high_info,
            'high_threshold': high_t,
            'mid_model': mid_info,
            'mid_threshold': mid_t,
            'query_count': len(test),
            'train_selection': train_info,
        })
    return {
        'folds': folds,
        'summary': summarize_rows(all_rows),
    }


def fmt_delta(values: dict[str, float]) -> str:
    return (
        f'{values["recall_at_100"]:+.6f} | '
        f'{values["map_at_100"]:+.6f} | '
        f'{values["ndcg_at_10"]:+.6f} | '
        f'{values["mrr_at_20"]:+.6f} | '
        f'{values["candidate_upper_bound"]:+.6f}'
    )


def action_mix(summary: dict[str, Any]) -> str:
    rates = summary.get('action_rates', {})
    return ' / '.join(
        f'{name} {rates.get(name, 0.0):.3f}'
        for name in ('baseline', 'high', 'mid', 'low')
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1211 Abstain-Aware Ordered-Risk Policy',
        '',
        'M1211 adds baseline abstain before the high/mid/low ordered-risk',
        'cascade from M1210.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Action Mix | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f'| `{row["variant"]}` | '
            f'{action_mix(row["summary"])} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    policies = [
        row for name, row in payload['surface']['sources'].items()
        if name.startswith('abstain_ordered_')
    ]
    if not policies:
        return 'No learned abstain policies were evaluated.'
    best = max(policies, key=lambda row: row['score'])
    if best['negative_metric_count'] == 0 and best['score'] > 0.0301:
        return (
            'Abstain-aware ordering beats the previous local-policy frontier. '
            'Run a row-level harm audit and broader replay before promotion.'
        )
    if best['negative_metric_count'] == 0:
        return (
            'Abstain-aware ordering is safe but does not exceed the M1210/M1191 '
            'frontier.  This suggests the oracle abstain gap is not learnable '
            'from the current qrels-free features.'
        )
    return (
        'Abstain-aware ordering is not safe.  Stop local policy tuning and move '
        'to a different proposal generator.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    dataset_names = parse_csv(args.datasets)
    action_variants = variants()
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in dataset_names:
            dataset_rows.append(collect_dataset_examples(
                conn,
                args=args,
                dataset=dataset,
                action_variants=action_variants,
            ))
    examples = [
        example
        for dataset_row in dataset_rows
        for example in dataset_row['examples']
    ]
    names = feature_names(examples)
    baseline = summarize_action(examples, 'baseline')
    fixed = {
        'baseline': baseline,
        'high_top3_s0.10': summarize_action(examples, 'high'),
        'mid_top3_s0.075': summarize_action(examples, 'mid'),
        'low_top1_s0.10': summarize_action(examples, 'low'),
        'oracle_best3_actions': summarize_oracle(examples, ACTION_NAMES),
        'oracle_best4_with_baseline': summarize_oracle(
            examples,
            ('baseline', *ACTION_NAMES),
        ),
    }
    sources = {
        name: source_row(baseline=baseline, name=name, summary=summary)
        for name, summary in fixed.items()
    }
    for mode in parse_csv(args.harm_modes):
        cv = cross_validated_policy(
            examples,
            grid_size=args.threshold_grid_size,
            mode=mode,
            names=names,
        )
        name = f'abstain_ordered_{mode}_logistic'
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=cv['summary'],
        )
        sources[name]['folds'] = cv['folds']
    output_json = args.output_json or (
        args.output_root / 'm1211_abstain_ordered_risk_policy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1211_abstain_ordered_risk_policy.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': dataset_names,
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1211_abstain_ordered_risk_policy_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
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
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
