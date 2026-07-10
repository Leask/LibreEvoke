#!/usr/bin/env python3
"""M1271 movement-aware action-value ranker smoke.

M1270 showed that a binary safe-action detector abstains safely but recovers no
lift.  M1271 trains action-value regressors over native doc/rank movement
features and selects the highest predicted positive action per query.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1269_doc_movement_observability import build_records
from audit_m1267_anchor_oracle_capacity import summarize_policy
from replay_m1266_raw_uniform_interpolation import parse_mixes
from replay_m1266_raw_uniform_interpolation import variant_name
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1270_movement_action_detector_smoke import action_rows
from train_m1270_movement_action_detector_smoke import baseline_summary
from train_m1270_movement_action_detector_smoke import ensure_selected_counts
from train_m1270_movement_action_detector_smoke import feature_names
from train_m1270_movement_action_detector_smoke import score_choices

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_OUTPUT_ROOT = Path('runs/m1271_movement_action_value_ranker_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train movement-aware action value ranker smoke.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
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
    parser.add_argument('--mixes', default='0,0.25,0.5,0.75,1.0')
    return parser.parse_args()


def matrix(rows: list[dict[str, Any]], names: list[str]) -> list[list[float]]:
    return [
        [float(row['features'].get(name, 0.0)) for name in names]
        for row in rows
    ]


def train_regressor(
    rows: list[dict[str, Any]],
    names: list[str],
    *,
    model_name: str,
) -> Any:
    targets = [float(row['score_delta']) for row in rows]
    if model_name == 'ridge':
        model = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            Ridge(alpha=1.0),
        )
    elif model_name == 'hgb':
        model = make_pipeline(
            SimpleImputer(strategy='median'),
            HistGradientBoostingRegressor(
                l2_regularization=0.1,
                learning_rate=0.05,
                max_iter=100,
                max_leaf_nodes=8,
                random_state=1271,
            ),
        )
    else:
        raise ValueError(f'unknown model: {model_name}')
    model.fit(matrix(rows, names), targets)
    return model


def predict_values(
    model: Any,
    rows: list[dict[str, Any]],
    names: list[str],
) -> list[float]:
    return [float(value) for value in model.predict(matrix(rows, names))]


def choices_from_threshold(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    values: dict[tuple[str, str], float],
    *,
    raw_variant: str,
    threshold: float,
) -> dict[str, str]:
    by_query: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        by_query.setdefault(candidate['query_id'], []).append(candidate)
    choices = {}
    for record in records:
        best_variant = raw_variant
        best_value = threshold
        for candidate in by_query.get(record['query_id'], []):
            value = values[(candidate['query_id'], candidate['variant'])]
            if value >= best_value:
                best_value = value
                best_variant = candidate['variant']
        choices[record['query_id']] = best_variant
    return choices


def thresholds(values: list[float]) -> list[float]:
    if not values:
        return [float('inf')]
    unique = sorted(set(values))
    output = [float('inf'), 0.0]
    if len(unique) <= 24:
        output.extend(unique)
    else:
        for index in range(1, 20):
            offset = int(index * (len(unique) - 1) / 20)
            output.append(unique[offset])
    return sorted(set(output))


def select_threshold(
    baseline: dict[str, Any],
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    values: dict[tuple[str, str], float],
    *,
    raw_variant: str,
) -> tuple[float, dict[str, Any]]:
    raw_choices = {record['query_id']: raw_variant for record in records}
    best_threshold = float('inf')
    best_result = score_choices(
        baseline,
        records,
        raw_choices,
        raw_variant=raw_variant,
    )
    for threshold in thresholds(list(values.values())):
        choices = choices_from_threshold(
            records,
            candidates,
            values,
            raw_variant=raw_variant,
            threshold=threshold,
        )
        result = score_choices(
            baseline,
            records,
            choices,
            raw_variant=raw_variant,
        )
        surface = result['surface']
        if surface['negative_metric_count'] != 0:
            continue
        if result['mean_score_vs_raw'] < 0.0:
            continue
        if surface['score'] > best_result['surface']['score']:
            best_threshold = threshold
            best_result = result
    return best_threshold, best_result


def lodo_model_choices(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    names: list[str],
    *,
    model_name: str,
    raw_variant: str,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    datasets = sorted({str(record['dataset']) for record in records})
    all_choices = {}
    folds = []
    for dataset in datasets:
        train_records = [record for record in records if record['dataset'] != dataset]
        test_records = [record for record in records if record['dataset'] == dataset]
        train_candidates = [
            row for row in candidates if row['dataset'] != dataset
        ]
        test_candidates = [
            row for row in candidates if row['dataset'] == dataset
        ]
        train_baseline = baseline_summary(train_records)
        model = train_regressor(train_candidates, names, model_name=model_name)
        train_values = {
            (row['query_id'], row['variant']): value
            for row, value in zip(
                train_candidates,
                predict_values(model, train_candidates, names),
                strict=True,
            )
        }
        threshold, train_result = select_threshold(
            train_baseline,
            train_records,
            train_candidates,
            train_values,
            raw_variant=raw_variant,
        )
        test_values = {
            (row['query_id'], row['variant']): value
            for row, value in zip(
                test_candidates,
                predict_values(model, test_candidates, names),
                strict=True,
            )
        }
        choices = choices_from_threshold(
            test_records,
            test_candidates,
            test_values,
            raw_variant=raw_variant,
            threshold=threshold,
        )
        all_choices.update(choices)
        folds.append({
            'heldout_dataset': dataset,
            'model': model_name,
            'selected_count': sum(
                1 for value in choices.values() if value != raw_variant
            ),
            'threshold': threshold,
            'train_score': train_result['surface']['score'],
        })
    return all_choices, folds


def oracle_choices(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    raw_variant: str,
) -> dict[str, str]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in candidates:
        grouped.setdefault(row['query_id'], []).append(row)
    choices = {}
    for record in records:
        best_variant = raw_variant
        best_score = 0.0
        for candidate in grouped.get(record['query_id'], []):
            if not candidate['label']:
                continue
            if float(candidate['score_delta']) > best_score:
                best_score = float(candidate['score_delta'])
                best_variant = candidate['variant']
        choices[record['query_id']] = best_variant
    return choices


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1271 Movement Action-Value Ranker Smoke',
        '',
        'M1271 trains regressors to predict action score_delta from native',
        'doc/rank movement features, then accepts only the highest predicted',
        'action above a train-fold threshold.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Policies',
        '',
        '| Policy | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score | MeanScoreVsRaw | WinsVsRaw | LossesVsRaw |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['policies'].items():
        surface = row['surface']
        lines.append(
            f'| `{name}` | {surface["negative_metric_count"]} | '
            f'{fmt_delta(surface["delta_vs_baseline"])} | '
            f'{surface["score"]:.6f} | {row["mean_score_vs_raw"]:.6f} | '
            f'{row["win_count_vs_raw"]} | {row["loss_count_vs_raw"]} |'
        )
    lines.extend(['', '## Folds', ''])
    lines.append('| Model | Dataset | Threshold | Selected | TrainScore |')
    lines.append('| --- | --- | ---: | ---: | ---: |')
    for row in payload['folds']:
        lines.append(
            f'| `{row["model"]}` | `{row["heldout_dataset"]}` | '
            f'{row["threshold"]:.6f} | {row["selected_count"]} | '
            f'{row["train_score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    raw_score = payload['policies']['raw']['surface']['score']
    candidates = [
        (name, row)
        for name, row in payload['policies'].items()
        if name not in ('raw', 'oracle_safe_action')
    ]
    passing = [
        (name, row)
        for name, row in candidates
        if row['surface']['negative_metric_count'] == 0
        and row['surface']['score'] > raw_score
        and row['mean_score_vs_raw'] >= 0.0
    ]
    if not passing:
        return (
            'No action-value ranker beats raw under the smoke gate.  Do not '
            'scale this model family; the next step needs stronger loss or '
            'additional observability.'
        )
    best_name, best = max(
        passing,
        key=lambda item: item[1]['surface']['score'],
    )
    oracle = payload['policies']['oracle_safe_action']['surface']['score']
    recovered = (
        (best['surface']['score'] - raw_score)
        / max(oracle - raw_score, 1.0e-9)
    )
    if recovered < 0.25:
        return (
            f'{best_name} beats raw but recovers too little oracle lift '
            f'({recovered:.3f}).  Keep it as a diagnostic, not a route.'
        )
    return (
        f'{best_name} passes hard-row smoke and recovers {recovered:.3f} of '
        'oracle lift.  It is eligible for a bounded full shared15 replay.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    mixes = parse_mixes(args.mixes)
    raw_variant = variant_name(0.0)
    _dataset_rows, records = build_records(args, mixes)
    ensure_selected_counts(records, raw_variant=raw_variant)
    baseline = baseline_summary(records)
    candidates = action_rows(records, raw_variant=raw_variant)
    names = feature_names(candidates)
    raw_choices = {record['query_id']: raw_variant for record in records}
    oracle = oracle_choices(records, candidates, raw_variant=raw_variant)
    policies = {
        'raw': score_choices(
            baseline,
            records,
            raw_choices,
            raw_variant=raw_variant,
        ),
        'oracle_safe_action': score_choices(
            baseline,
            records,
            oracle,
            raw_variant=raw_variant,
        ),
    }
    folds = []
    for model_name in ('ridge', 'hgb'):
        choices, model_folds = lodo_model_choices(
            records,
            candidates,
            names,
            model_name=model_name,
            raw_variant=raw_variant,
        )
        policies[f'{model_name}_action_value'] = score_choices(
            baseline,
            records,
            choices,
            raw_variant=raw_variant,
        )
        folds.extend(model_folds)
    output_json = args.output_json or (
        args.output_root / 'm1271_movement_action_value_ranker_smoke.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1271_movement_action_value_ranker_smoke.md'
    )
    payload = {
        'candidate_label_count': {
            'safe': sum(int(row['label']) for row in candidates),
            'unsafe': sum(1 - int(row['label']) for row in candidates),
        },
        'created_at_unix': time.time(),
        'datasets': parse_csv(args.datasets),
        'elapsed_seconds': time.monotonic() - started,
        'feature_names': names,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'policies': policies,
        'query_count': len(records),
        'schema': 'm1271_movement_action_value_ranker_smoke_v1',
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
        'candidate_label_count': payload['candidate_label_count'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'folds': payload['folds'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'policies': payload['policies'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
