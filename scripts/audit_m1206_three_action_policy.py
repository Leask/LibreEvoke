#!/usr/bin/env python3
"""M1206 three-action policy audit from M1190 cache.

M1190/M1191 showed that top3/top1 posting deltas have a real oracle ceiling,
but binary accept/veto control misses part of the frontier.  M1206 tests a
small deployable step without rerunning native DB queries: train a global
leave-one-dataset-out policy to choose baseline, conservative top1, or
aggressive top3 from qrels-free query-time features.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_INPUT = Path(
    'runs/m1190_qrels_free_risk_feature_gate_v1/'
    'm1190_qrels_free_risk_feature_gate.json'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1206_three_action_policy_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)
CLASS_NAMES = ('baseline', 'conservative', 'aggressive')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train/evaluate three-action policy from M1190 cache.',
    )
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--models', default='logistic,logistic_balanced')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def feature_names(examples: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for example in examples
        for name in example['features']
    })


def feature_matrix(
    examples: list[dict[str, Any]],
    names: list[str],
) -> np.ndarray:
    return np.array([
        [finite(example['features'].get(name)) for name in names]
        for example in examples
    ], dtype=np.float64)


def metric_utility(metrics: dict[str, float]) -> float:
    return (
        5.0 * float(metrics['recall_at_100'])
        + 3.0 * float(metrics['map_at_100'])
        + 2.0 * float(metrics['ndcg_at_10'])
        + 2.0 * float(metrics['mrr_at_20'])
        + float(metrics['candidate_upper_bound'])
    )


def best_class(example: dict[str, Any]) -> int:
    choices = [
        (0, metric_utility(example['baseline_metrics'])),
        (1, metric_utility(example['conservative_metrics'])),
        (2, metric_utility(example['aggressive_metrics'])),
    ]
    return max(choices, key=lambda item: item[1])[0]


def make_model(name: str) -> Any:
    if name == 'logistic_balanced':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1206,
            ),
        )
    if name == 'logistic':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=1206),
        )
    if name == 'hgb':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            HistGradientBoostingClassifier(
                l2_regularization=0.05,
                learning_rate=0.05,
                max_iter=120,
                max_leaf_nodes=15,
                random_state=1206,
            ),
        )
    raise ValueError(f'unknown model: {name}')


def examples_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        example
        for dataset_row in payload['dataset_rows']
        for example in dataset_row['examples']
    ]


def metrics_for_choice(example: dict[str, Any], choice: int) -> dict[str, float]:
    return example[f'{CLASS_NAMES[choice]}_metrics']


def summarize_metrics(metrics_rows: list[dict[str, float]]) -> dict[str, Any]:
    summary = {
        key: (
            sum(float(row[key]) for row in metrics_rows) / len(metrics_rows)
            if metrics_rows else 0.0
        )
        for key in METRIC_KEYS
    }
    summary['query_count'] = len(metrics_rows)
    return summary


def delta(
    baseline: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(summary[key]) - float(baseline[key])
        for key in METRIC_KEYS
    }


def score_delta(values: dict[str, float]) -> float:
    score = (
        5.0 * values['recall_at_100']
        + 3.0 * values['map_at_100']
        + 2.0 * values['ndcg_at_10']
        + 2.0 * values['mrr_at_20']
        + values['candidate_upper_bound']
    )
    if values['candidate_upper_bound'] < 0.0:
        score -= 10.0 * abs(values['candidate_upper_bound'])
    for key in ('map_at_100', 'ndcg_at_10', 'mrr_at_20'):
        if values[key] < 0.0:
            score -= 5.0 * abs(values[key])
    return score


def summarize_choices(
    examples: list[dict[str, Any]],
    choices: list[int],
) -> dict[str, Any]:
    metrics_rows = [
        metrics_for_choice(example, choice)
        for example, choice in zip(examples, choices, strict=False)
    ]
    summary = summarize_metrics(metrics_rows)
    counts = Counter(CLASS_NAMES[choice] for choice in choices)
    summary['choice_rates'] = {
        name: counts[name] / len(choices) if choices else 0.0
        for name in CLASS_NAMES
    }
    return summary


def fixed_sources(
    examples: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    return {
        'baseline': summarize_choices(examples, [0] * len(examples)),
        'conservative': summarize_choices(examples, [1] * len(examples)),
        'aggressive': summarize_choices(examples, [2] * len(examples)),
        'oracle_best3': summarize_choices(
            examples,
            [best_class(example) for example in examples],
        ),
    }


def cross_validated_policy(
    examples: list[dict[str, Any]],
    *,
    model_name: str,
    names: list[str],
) -> dict[str, Any]:
    datasets = sorted({example['dataset'] for example in examples})
    all_examples: list[dict[str, Any]] = []
    all_choices: list[int] = []
    folds = []
    for heldout in datasets:
        train = [e for e in examples if e['dataset'] != heldout]
        test = [e for e in examples if e['dataset'] == heldout]
        y_train = np.array([best_class(example) for example in train])
        if len(set(y_train.tolist())) < 2:
            predicted = [int(Counter(y_train.tolist()).most_common(1)[0][0])] * len(test)
            reason = 'single_class_train'
        else:
            model = make_model(model_name)
            model.fit(feature_matrix(train, names), y_train)
            predicted = model.predict(feature_matrix(test, names)).astype(int).tolist()
            reason = 'fit'
        all_examples.extend(test)
        all_choices.extend(predicted)
        folds.append({
            'choice_counts': dict(Counter(
                CLASS_NAMES[choice] for choice in predicted
            )),
            'heldout_dataset': heldout,
            'query_count': len(test),
            'reason': reason,
        })
    return {
        'choices': all_choices,
        'folds': folds,
        'summary': summarize_choices(all_examples, all_choices),
    }


def source_row(
    *,
    baseline: dict[str, Any],
    name: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    values = delta(baseline, summary)
    return {
        'delta_vs_baseline': values,
        'negative_metric_count': sum(1 for value in values.values() if value < 0.0),
        'score': score_delta(values),
        'summary': summary,
        'variant': name,
    }


def per_dataset_rows(
    examples: list[dict[str, Any]],
    global_choices: dict[str, list[int]],
) -> list[dict[str, Any]]:
    rows = []
    for dataset in sorted({example['dataset'] for example in examples}):
        subset = [example for example in examples if example['dataset'] == dataset]
        baseline = summarize_choices(subset, [0] * len(subset))
        sources = {}
        for name, choices in global_choices.items():
            ds_choices = [
                choice
                for example, choice in zip(examples, choices, strict=False)
                if example['dataset'] == dataset
            ]
            summary = summarize_choices(subset, ds_choices)
            sources[name] = source_row(
                baseline=baseline,
                name=name,
                summary=summary,
            )
        rows.append({
            'dataset': dataset,
            'query_count': len(subset),
            'sources': sources,
        })
    return rows


def fmt_delta(values: dict[str, float]) -> str:
    return (
        f'{values["recall_at_100"]:+.6f} | '
        f'{values["map_at_100"]:+.6f} | '
        f'{values["ndcg_at_10"]:+.6f} | '
        f'{values["mrr_at_20"]:+.6f} | '
        f'{values["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1206 Three-Action Policy',
        '',
        'M1206 trains a leave-one-dataset-out qrels-free policy to choose',
        'between baseline, conservative top1, and aggressive top3 posting',
        'deltas from the M1190 cache.  No native DB query is rerun.',
        '',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score | Choice rates |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in rows:
        rates = row['summary'].get('choice_rates', {})
        rate_text = ', '.join(
            f'{name}={rates.get(name, 0.0):.3f}'
            for name in CLASS_NAMES
        )
        lines.append(
            f'| `{row["variant"]}` | {row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} | {rate_text} |'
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
    best_model = max(
        (row for name, row in sources.items() if name.startswith('cv_')),
        key=lambda row: row['score'],
    )
    aggressive = sources['aggressive']
    if (
        best_model['score'] > aggressive['score']
        and best_model['negative_metric_count'] == 0
    ):
        return (
            'The three-action policy improves the fixed aggressive frontier. '
            'Carry it forward to native/broader replay and row-level audit.'
        )
    return (
        'The three-action policy does not beat the fixed top3/top1 damage-veto '
        'frontier.  The oracle ceiling remains real, but this feature-only '
        'multi-class formulation is not enough.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    payload_in = json.loads(args.input_json.read_text(encoding='utf-8'))
    examples = examples_from_payload(payload_in)
    names = feature_names(examples)
    fixed = fixed_sources(examples)
    baseline = fixed['baseline']
    sources = {
        name: source_row(baseline=baseline, name=name, summary=summary)
        for name, summary in fixed.items()
    }
    model_choices: dict[str, list[int]] = {}
    for model_name in parse_csv(args.models):
        cv = cross_validated_policy(
            examples,
            model_name=model_name,
            names=names,
        )
        name = f'cv_{model_name}'
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=cv['summary'],
        )
        sources[name]['folds'] = cv['folds']
        model_choices[name] = cv['choices']
    global_choices = {
        'baseline': [0] * len(examples),
        'conservative': [1] * len(examples),
        'aggressive': [2] * len(examples),
        'oracle_best3': [best_class(example) for example in examples],
        **model_choices,
    }
    output_json = args.output_json or (
        args.output_root / 'm1206_three_action_policy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1206_three_action_policy.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1206_three_action_policy_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
    }
    payload['dataset_rows'] = per_dataset_rows(examples, global_choices)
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
