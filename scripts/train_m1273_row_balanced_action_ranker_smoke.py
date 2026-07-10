#!/usr/bin/env python3
"""M1273 row-balanced action ranker smoke.

M1270/M1271 showed that pointwise action classification/regression does not
transfer.  M1273 trains a query-local pairwise action ranker.  Raw/no-op is
included as an action with score 0, so inference is an argmax rather than a
post-hoc probability threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1267_anchor_oracle_capacity import summarize_policy
from audit_m1269_doc_movement_observability import build_records
from replay_m1266_raw_uniform_interpolation import parse_mixes
from replay_m1266_raw_uniform_interpolation import variant_name
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1270_movement_action_detector_smoke import action_rows
from train_m1270_movement_action_detector_smoke import baseline_summary
from train_m1270_movement_action_detector_smoke import ensure_selected_counts
from train_m1270_movement_action_detector_smoke import feature_names
from train_m1270_movement_action_detector_smoke import score_choices
from train_m1271_movement_action_value_ranker_smoke import oracle_choices

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_OUTPUT_ROOT = Path('runs/m1273_row_balanced_action_ranker_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train row-balanced pairwise action ranker smoke.',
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


def matrix(rows: list[dict[str, float]], names: list[str]) -> list[list[float]]:
    return [[float(row.get(name, 0.0)) for name in names] for row in rows]


def feature_diff(
    left: dict[str, float],
    right: dict[str, float],
    names: list[str],
) -> dict[str, float]:
    return {
        name: float(left.get(name, 0.0)) - float(right.get(name, 0.0))
        for name in names
    }


def grouped_actions(
    candidates: list[dict[str, Any]],
    *,
    raw_variant: str,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        grouped[row['query_id']].append(row)
    for query_id in list(grouped):
        grouped[query_id].append({
            'dataset': grouped[query_id][0]['dataset'],
            'features': {},
            'label': 1,
            'query_id': query_id,
            'score_delta': 0.0,
            'variant': raw_variant,
        })
    return grouped


def action_utility(row: dict[str, Any]) -> float:
    score = float(row['score_delta'])
    if str(row['variant']).endswith('mix0'):
        return 0.0
    if int(row['label']):
        return max(score, 1.0e-6)
    return -max(abs(score), 1.0e-6)


def pairwise_rows(
    candidates: list[dict[str, Any]],
    names: list[str],
    *,
    raw_variant: str,
) -> tuple[list[dict[str, float]], list[int], list[float]]:
    rows: list[dict[str, float]] = []
    labels: list[int] = []
    weights: list[float] = []
    for actions in grouped_actions(candidates, raw_variant=raw_variant).values():
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for left_index, left in enumerate(actions):
            for right in actions[left_index + 1:]:
                if abs(action_utility(left) - action_utility(right)) <= 1.0e-9:
                    continue
                pairs.append((left, right))
        if not pairs:
            continue
        weight = 1.0 / (2.0 * len(pairs))
        for left, right in pairs:
            left_wins = action_utility(left) > action_utility(right)
            rows.append(feature_diff(left['features'], right['features'], names))
            labels.append(1 if left_wins else 0)
            weights.append(weight)
            rows.append(feature_diff(right['features'], left['features'], names))
            labels.append(0 if left_wins else 1)
            weights.append(weight)
    return rows, labels, weights


def train_pairwise_ranker(
    candidates: list[dict[str, Any]],
    names: list[str],
    *,
    raw_variant: str,
) -> tuple[Pipeline, dict[str, Any]]:
    rows, labels, weights = pairwise_rows(
        candidates,
        names,
        raw_variant=raw_variant,
    )
    if not rows:
        raise ValueError('no pairwise action rows generated')
    if len(set(labels)) < 2:
        raise ValueError('pairwise action labels are single-class')
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
        ('scaler', StandardScaler(with_mean=False)),
        ('logistic', LogisticRegression(
            class_weight='balanced',
            fit_intercept=False,
            max_iter=2000,
            random_state=1273,
        )),
    ])
    model.fit(
        matrix(rows, names),
        labels,
        logistic__sample_weight=weights,
    )
    stats = {
        'negative_pair_count': sum(1 for label in labels if label == 0),
        'pair_count': len(labels),
        'positive_pair_count': sum(1 for label in labels if label == 1),
        'query_group_count': len(grouped_actions(
            candidates,
            raw_variant=raw_variant,
        )),
    }
    return model, stats


def action_scores(
    model: Pipeline,
    candidates: list[dict[str, Any]],
    names: list[str],
) -> dict[tuple[str, str], float]:
    values = model.decision_function(matrix([
        row['features'] for row in candidates
    ], names))
    return {
        (row['query_id'], row['variant']): float(value)
        for row, value in zip(candidates, values, strict=True)
    }


def choices_from_model(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    scores: dict[tuple[str, str], float],
    *,
    raw_variant: str,
) -> dict[str, str]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        grouped[row['query_id']].append(row)
    choices = {}
    for record in records:
        best_variant = raw_variant
        best_score = 0.0
        for row in grouped.get(record['query_id'], []):
            score = scores[(row['query_id'], row['variant'])]
            if score > best_score:
                best_score = score
                best_variant = row['variant']
        choices[record['query_id']] = best_variant
    return choices


def lodo_policy(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    names: list[str],
    *,
    raw_variant: str,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    datasets = sorted({str(record['dataset']) for record in records})
    all_choices: dict[str, str] = {}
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
        model, stats = train_pairwise_ranker(
            train_candidates,
            names,
            raw_variant=raw_variant,
        )
        train_scores = action_scores(model, train_candidates, names)
        train_choices = choices_from_model(
            train_records,
            train_candidates,
            train_scores,
            raw_variant=raw_variant,
        )
        train_result = score_choices(
            train_baseline,
            train_records,
            train_choices,
            raw_variant=raw_variant,
        )
        test_scores = action_scores(model, test_candidates, names)
        test_choices = choices_from_model(
            test_records,
            test_candidates,
            test_scores,
            raw_variant=raw_variant,
        )
        all_choices.update(test_choices)
        folds.append({
            'heldout_dataset': dataset,
            'selected_count': sum(
                1 for value in test_choices.values() if value != raw_variant
            ),
            'train_mean_score_vs_raw': train_result['mean_score_vs_raw'],
            'train_negative_metric_count_vs_raw': (
                train_result['negative_metric_count_vs_raw']
            ),
            'train_score': train_result['surface']['score'],
            **stats,
        })
    return all_choices, folds


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1273 Row-Balanced Action Ranker Smoke',
        '',
        'M1273 trains a query-local pairwise action ranker.  Raw/no-op is',
        'part of each action list, so inference chooses an argmax instead of',
        'using a post-hoc threshold.',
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
    lines.extend([
        '',
        '## Folds',
        '',
        '| Dataset | Selected | TrainScore | TrainMeanScoreVsRaw | TrainNegMetricsVsRaw | PairCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['folds']:
        lines.append(
            f'| `{row["heldout_dataset"]}` | {row["selected_count"]} | '
            f'{row["train_score"]:.6f} | '
            f'{row["train_mean_score_vs_raw"]:.6f} | '
            f'{row["train_negative_metric_count_vs_raw"]} | '
            f'{row["pair_count"]} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    raw_score = payload['policies']['raw']['surface']['score']
    oracle_score = payload['policies']['oracle_safe_action']['surface']['score']
    model = payload['policies']['row_balanced_pairwise_action']
    model_score = model['surface']['score']
    if model['negative_metric_count_vs_raw'] > 0:
        return (
            'The row-balanced action ranker regresses macro metrics vs raw.  '
            'Do not scale this objective.'
        )
    if model['mean_score_vs_raw'] < 0.0:
        return (
            'The ranker preserves macro metric signs but loses query-level '
            'score.  It is not deployable; use this as evidence to redesign '
            'the action source or add stronger listwise constraints.'
        )
    if model_score <= raw_score:
        return (
            'The ranker does not beat raw.  Stop this model family unless the '
            'action source is changed.'
        )
    recovered = (model_score - raw_score) / max(oracle_score - raw_score, 1.0e-9)
    if recovered < 0.25:
        return (
            f'The ranker beats raw but recovers only {recovered:.3f} of oracle '
            'lift.  Treat it as a diagnostic, not a full-route candidate.'
        )
    return (
        f'The ranker recovers {recovered:.3f} of oracle lift without macro '
        'regression.  It is eligible for a bounded full shared15 replay.'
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
    choices, folds = lodo_policy(
        records,
        candidates,
        names,
        raw_variant=raw_variant,
    )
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
        'row_balanced_pairwise_action': score_choices(
            baseline,
            records,
            choices,
            raw_variant=raw_variant,
        ),
    }
    output_json = args.output_json or (
        args.output_root / 'm1273_row_balanced_action_ranker_smoke.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1273_row_balanced_action_ranker_smoke.md'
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
        'schema': 'm1273_row_balanced_action_ranker_smoke_v1',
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
