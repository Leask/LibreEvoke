#!/usr/bin/env python3
"""M1214 action-value selector audit.

M1210-M1213 showed a repeated pattern: the action families have high oracle
ceilings, while qrels-free harm classifiers cannot safely exploit them.  M1214
tests the narrowest next step before changing the proposal generator:

1. Train held-out action-value regressors, not binary harm classifiers.
2. Predict per-action protected score and CUB deltas.
3. Select among baseline/high/mid/low with optional abstain and CUB guards.

This is still an audit, not a production model.  Qrels are used only for
fold-training labels and train-fold threshold selection.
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import collect_dataset_examples
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import metric_row
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1210_ordered_risk_scale_policy import source_row
from audit_m1210_ordered_risk_scale_policy import summarize_action
from audit_m1210_ordered_risk_scale_policy import summarize_oracle
from audit_m1210_ordered_risk_scale_policy import summarize_rows
from audit_m1213_fused_tail_fallback_policy import policy_variants
from audit_m676_generated_posting_delta_feasibility import metric_delta
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1214_action_value_selector_v1')
ALL_ACTIONS = ('baseline', *ACTION_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Action-value selector over M1213 action family.',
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


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def action_metrics(example: dict[str, Any], action: str) -> dict[str, float]:
    if action == 'baseline':
        return example['baseline_metrics']
    return example['metrics'][action]


def action_delta(example: dict[str, Any], action: str) -> dict[str, float]:
    return metric_delta(
        example['baseline_metrics'],
        action_metrics(example, action),
    )


def action_target(
    example: dict[str, Any],
    action: str,
    target: str,
) -> float:
    delta = action_delta(example, action)
    if target == 'protected_score':
        return score_delta(delta)
    if target == 'cub':
        return float(delta['candidate_upper_bound'])
    if target == 'rank_score':
        return (
            3.0 * float(delta['map_at_100'])
            + 2.0 * float(delta['ndcg_at_10'])
            + 2.0 * float(delta['mrr_at_20'])
            + 5.0 * float(delta['recall_at_100'])
        )
    raise ValueError(f'unknown target: {target}')


def build_action_features(
    example: dict[str, Any],
    action: str,
) -> dict[str, float]:
    features = dict(example['features'])
    for name in ALL_ACTIONS:
        features[f'action_is_{name}'] = float(action == name)
    features['action_take_cost'] = {
        'baseline': 0.0,
        'high': 1.0,
        'mid': 0.75,
        'low': 0.25,
    }[action]
    features['action_order'] = {
        'baseline': 0.0,
        'low': 1.0,
        'mid': 2.0,
        'high': 3.0,
    }[action]
    for k in (10, 50, 95, 100):
        if action == 'baseline':
            base_overlap = 1.0
        else:
            base_overlap = finite(
                example['features'].get(f'{action}_base_overlap_at_{k}'),
            )
        features[f'action_base_overlap_at_{k}'] = base_overlap
    return features


def action_feature_rows(
    examples: list[dict[str, Any]],
    target: str,
) -> tuple[list[dict[str, float]], list[float]]:
    rows = []
    labels = []
    for example in examples:
        for action in ALL_ACTIONS:
            rows.append(build_action_features(example, action))
            labels.append(action_target(example, action, target))
    return rows, labels


def feature_names(rows: list[dict[str, float]]) -> list[str]:
    return sorted({name for row in rows for name in row})


def feature_matrix(
    rows: list[dict[str, float]],
    names: list[str],
) -> np.ndarray:
    return np.array([
        [finite(row.get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def make_regressor(seed: int) -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        HistGradientBoostingRegressor(
            l2_regularization=0.01,
            learning_rate=0.05,
            max_iter=160,
            max_leaf_nodes=15,
            min_samples_leaf=12,
            random_state=seed,
        ),
    )


def fit_regressor(
    train: list[dict[str, Any]],
    *,
    target: str,
) -> tuple[Any, list[str], dict[str, Any]]:
    rows, labels = action_feature_rows(train, target)
    names = feature_names(rows)
    y = np.array(labels, dtype=np.float64)
    if len(y) == 0 or float(np.nanstd(y)) == 0.0:
        constant = float(np.nanmean(y)) if len(y) else 0.0
        return None, names, {
            'constant': constant,
            'reason': 'constant_target',
            'target_mean': constant,
            'target_std': 0.0,
        }
    model = make_regressor(1214 + len(target))
    model.fit(feature_matrix(rows, names), y)
    return model, names, {
        'reason': 'fit',
        'target_mean': float(np.mean(y)),
        'target_std': float(np.std(y)),
    }


def predict_action_values(
    model: Any,
    names: list[str],
    examples: list[dict[str, Any]],
    *,
    fallback: float = 0.0,
) -> list[dict[str, float]]:
    result = []
    for example in examples:
        rows = [build_action_features(example, action) for action in ALL_ACTIONS]
        if model is None:
            pred = np.full(len(ALL_ACTIONS), fallback, dtype=np.float64)
        else:
            pred = model.predict(feature_matrix(rows, names))
        result.append({
            action: float(value)
            for action, value in zip(ALL_ACTIONS, pred, strict=True)
        })
    return result


def choose_action(
    score_pred: dict[str, float],
    cub_pred: dict[str, float],
    *,
    score_margin: float,
    cub_floor: float,
) -> str:
    candidates = ['baseline']
    for action in ACTION_NAMES:
        if (
            score_pred[action] >= score_margin
            and cub_pred[action] >= cub_floor
        ):
            candidates.append(action)
    return max(candidates, key=lambda action: score_pred[action])


def predicted_rows(
    examples: list[dict[str, Any]],
    score_pred: list[dict[str, float]],
    cub_pred: list[dict[str, float]],
    *,
    score_margin: float,
    cub_floor: float,
) -> list[dict[str, Any]]:
    rows = []
    for index, example in enumerate(examples):
        action = choose_action(
            score_pred[index],
            cub_pred[index],
            score_margin=score_margin,
            cub_floor=cub_floor,
        )
        rows.append(metric_row(action=action, example=example))
    return rows


def select_thresholds(
    train: list[dict[str, Any]],
    score_pred: list[dict[str, float]],
    cub_pred: list[dict[str, float]],
) -> tuple[float, float, dict[str, Any]]:
    baseline = summarize_action(train, 'baseline')
    best_score = -1.0e18
    best_margin = 0.0
    best_cub_floor = -1.0e18
    best_summary: dict[str, Any] = {}
    for score_margin in (
        -0.02, -0.01, -0.005, 0.0, 0.0025, 0.005, 0.01, 0.02,
    ):
        for cub_floor in (
            -0.01, -0.0025, -0.001, -0.00025, 0.0, 0.00025,
        ):
            rows = predicted_rows(
                train,
                score_pred,
                cub_pred,
                score_margin=score_margin,
                cub_floor=cub_floor,
            )
            summary = summarize_rows(rows)
            delta = metric_delta(baseline, summary)
            score = score_delta(delta)
            if score > best_score:
                best_score = score
                best_margin = float(score_margin)
                best_cub_floor = float(cub_floor)
                best_summary = {
                    'delta': delta,
                    'score': score,
                    'summary': summary,
                }
    return best_margin, best_cub_floor, best_summary


def oracle_match_rate(
    examples: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    actions: tuple[str, ...],
) -> float:
    matches = 0
    for example, row in zip(examples, rows, strict=True):
        best = max(actions, key=lambda action: example['utilities'][action])
        matches += int(row['action'] == best)
    return matches / len(rows) if rows else 0.0


def cross_validated_action_value_policy(
    examples: list[dict[str, Any]],
) -> dict[str, Any]:
    datasets = sorted({example['dataset'] for example in examples})
    all_rows = []
    folds = []
    for heldout in datasets:
        train = [e for e in examples if e['dataset'] != heldout]
        test = [e for e in examples if e['dataset'] == heldout]
        score_model, score_names, score_info = fit_regressor(
            train,
            target='protected_score',
        )
        cub_model, cub_names, cub_info = fit_regressor(train, target='cub')
        train_score_pred = predict_action_values(
            score_model,
            score_names,
            train,
            fallback=score_info.get('constant', 0.0),
        )
        train_cub_pred = predict_action_values(
            cub_model,
            cub_names,
            train,
            fallback=cub_info.get('constant', 0.0),
        )
        score_margin, cub_floor, train_selection = select_thresholds(
            train,
            train_score_pred,
            train_cub_pred,
        )
        test_score_pred = predict_action_values(
            score_model,
            score_names,
            test,
            fallback=score_info.get('constant', 0.0),
        )
        test_cub_pred = predict_action_values(
            cub_model,
            cub_names,
            test,
            fallback=cub_info.get('constant', 0.0),
        )
        fold_rows = predicted_rows(
            test,
            test_score_pred,
            test_cub_pred,
            score_margin=score_margin,
            cub_floor=cub_floor,
        )
        all_rows.extend(fold_rows)
        folds.append({
            'action_counts': dict(Counter(row['action'] for row in fold_rows)),
            'cub_floor': cub_floor,
            'cub_model': cub_info,
            'heldout_dataset': heldout,
            'oracle4_match_rate': oracle_match_rate(
                test,
                fold_rows,
                ALL_ACTIONS,
            ),
            'query_count': len(test),
            'score_margin': score_margin,
            'score_model': score_info,
            'train_selection': train_selection,
        })
    return {
        'folds': folds,
        'oracle4_match_rate': oracle_match_rate(
            examples,
            all_rows,
            ALL_ACTIONS,
        ),
        'summary': summarize_rows(all_rows),
    }


def action_mix(summary: dict[str, Any]) -> str:
    rates = summary.get('action_rates', {})
    return ' / '.join(
        f'{name} {rates.get(name, 0.0):.3f}'
        for name in ALL_ACTIONS
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1214 Action-Value Selector',
        '',
        'M1214 tests whether the M1213 oracle gap is learnable with an',
        'action-value selector rather than another harm classifier.',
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
    sources = payload['surface']['sources']
    learned = sources['action_value_score_cub_hgb']
    m1210_score = 0.030049
    if (
        learned['negative_metric_count'] == 0
        and learned['score'] > m1210_score
    ):
        return (
            'Action-value selection beats the M1210 learned frontier while '
            'keeping all macro metrics non-negative.  Promote to broader '
            'replay before changing proposal generation.'
        )
    if learned['negative_metric_count'] == 0:
        return (
            'Action-value selection is safe but does not beat the M1210/M1191 '
            'frontier.  The current local selector route remains capped.'
        )
    return (
        'Action-value selection is not safe.  Stop local selector tuning and '
        'switch to proposal generation or a stronger retrieval objective.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    action_variants = policy_variants(args.fallback_scale)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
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
    action_rows, _ = action_feature_rows(examples, 'protected_score')
    names = feature_names(action_rows)
    baseline = summarize_action(examples, 'baseline')
    fixed = {
        'baseline': baseline,
        'high_top3_s0.10': summarize_action(examples, 'high'),
        'mid_top3_s0.075': summarize_action(examples, 'mid'),
        'low_fused_tail': summarize_action(examples, 'low'),
        'oracle_best3_actions': summarize_oracle(examples, ACTION_NAMES),
        'oracle_best4_with_baseline': summarize_oracle(
            examples,
            ALL_ACTIONS,
        ),
    }
    sources = {
        name: source_row(baseline=baseline, name=name, summary=summary)
        for name, summary in fixed.items()
    }
    learned = cross_validated_action_value_policy(examples)
    name = 'action_value_score_cub_hgb'
    sources[name] = source_row(
        baseline=baseline,
        name=name,
        summary=learned['summary'],
    )
    sources[name]['folds'] = learned['folds']
    sources[name]['oracle4_match_rate'] = learned['oracle4_match_rate']
    output_json = args.output_json or (
        args.output_root / 'm1214_action_value_selector.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1214_action_value_selector.md'
    )
    payload = {
        'config': {
            'fallback_scale': args.fallback_scale,
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1214_action_value_selector_v1',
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
