#!/usr/bin/env python3
"""M1265 observability audit for uniform-vs-raw calibration.

M1264 showed that uniform L1 weighting improves macro metrics but loses
average query-level score against raw signed-sum.  This audit asks whether the
uniform-help / uniform-harm split is observable from source geometry before
any learned blend or native promotion.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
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
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1263_fixed_atom_weight_calibration import transform_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1265_uniform_blend_observability_v1')
RAW = 'raw_s1'
UNIFORM = 'uniform_l1_s1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit observability of uniform-vs-raw calibration.',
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


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.pstdev(values)


def entropy_from_abs(values: list[float]) -> float:
    total = sum(abs(value) for value in values)
    if total <= 0.0 or len(values) <= 1:
        return 0.0
    entropy = 0.0
    for value in values:
        probability = abs(value) / total
        if probability > 0.0:
            entropy -= probability * math.log(probability)
    return entropy / math.log(len(values))


def top_share(values: list[float], count: int) -> float:
    total = sum(abs(value) for value in values)
    if total <= 0.0:
        return 0.0
    return sum(sorted((abs(value) for value in values), reverse=True)[:count]) / total


def auc_score(values: list[tuple[float, int]]) -> float:
    positives = [value for value, label in values if label == 1]
    negatives = [value for value, label in values if label == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def feature_stats(
    records: list[dict[str, Any]],
    feature: str,
) -> dict[str, Any]:
    values = [
        (float(record['features'][feature]), int(record['score_delta'] > 0.0))
        for record in records
    ]
    auc = auc_score(values)
    oriented_auc = max(auc, 1.0 - auc)
    benefits = [
        float(record['features'][feature])
        for record in records
        if float(record['score_delta']) > 0.0
    ]
    harms = [
        float(record['features'][feature])
        for record in records
        if float(record['score_delta']) < 0.0
    ]
    pooled = stdev(benefits + harms)
    effect = 0.0
    if pooled > 0.0:
        effect = (mean(benefits) - mean(harms)) / pooled
    return {
        'auc': auc,
        'benefit_mean': mean(benefits),
        'effect': effect,
        'feature': feature,
        'harm_mean': mean(harms),
        'oriented_auc': oriented_auc,
    }


def metric_zero() -> dict[str, float]:
    return {key: 0.0 for key in METRIC_KEYS}


def metric_add(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {key: float(left[key]) + float(right[key]) for key in METRIC_KEYS}


def metric_divide(row: dict[str, float], denominator: float) -> dict[str, float]:
    if denominator <= 0.0:
        return metric_zero()
    return {key: float(value) / denominator for key, value in row.items()}


def candidate_thresholds(values: list[float]) -> list[float]:
    unique = sorted(set(values))
    if len(unique) <= 32:
        return unique
    thresholds = []
    for index in range(1, 20):
        offset = int(index * (len(unique) - 1) / 20)
        thresholds.append(unique[offset])
    return sorted(set(thresholds))


def threshold_policy_result(
    records: list[dict[str, Any]],
    *,
    direction: str,
    feature: str,
    threshold: float,
) -> dict[str, Any]:
    metric_sum = metric_zero()
    selected = 0
    losses = 0
    wins = 0
    for record in records:
        value = float(record['features'][feature])
        use_uniform = value >= threshold
        if direction == 'le':
            use_uniform = value <= threshold
        if not use_uniform:
            continue
        selected += 1
        delta = record['metric_delta']
        metric_sum = metric_add(metric_sum, delta)
        score = float(record['score_delta'])
        wins += int(score > 0.0)
        losses += int(score < 0.0)
    metrics = metric_divide(metric_sum, len(records))
    return {
        'direction': direction,
        'feature': feature,
        'metric_delta': metrics,
        'negative_metric_count': sum(1 for value in metrics.values() if value < 0.0),
        'selected_count': selected,
        'selected_rate': selected / len(records) if records else 0.0,
        'score': score_delta(metrics),
        'threshold': threshold,
        'uniform_losses': losses,
        'uniform_wins': wins,
    }


def best_threshold_policy(
    records: list[dict[str, Any]],
    *,
    features: list[str],
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for feature in features:
        values = [float(record['features'][feature]) for record in records]
        for threshold in candidate_thresholds(values):
            for direction in ('ge', 'le'):
                result = threshold_policy_result(
                    records,
                    direction=direction,
                    feature=feature,
                    threshold=threshold,
                )
                if best is None or result['score'] > best['score']:
                    best = result
    if best is None:
        return {
            'direction': 'ge',
            'feature': features[0],
            'metric_delta': metric_zero(),
            'negative_metric_count': 0,
            'score': 0.0,
            'selected_count': 0,
            'selected_rate': 0.0,
            'threshold': 0.0,
            'uniform_losses': 0,
            'uniform_wins': 0,
        }
    return best


def lodo_threshold_audit(
    records: list[dict[str, Any]],
    *,
    features: list[str],
    group_name: str,
) -> dict[str, Any]:
    datasets = sorted({str(record['dataset']) for record in records})
    fold_rows = []
    total_metrics = metric_zero()
    total_selected = 0
    total_wins = 0
    total_losses = 0
    for dataset in datasets:
        train = [record for record in records if record['dataset'] != dataset]
        test = [record for record in records if record['dataset'] == dataset]
        selected_policy = best_threshold_policy(train, features=features)
        fold_result = threshold_policy_result(
            test,
            direction=selected_policy['direction'],
            feature=selected_policy['feature'],
            threshold=float(selected_policy['threshold']),
        )
        fold_result['heldout_dataset'] = dataset
        fold_result['train_score'] = selected_policy['score']
        fold_rows.append(fold_result)
        weight = len(test) / len(records)
        total_metrics = metric_add(
            total_metrics,
            {key: float(value) * weight for key, value in fold_result[
                'metric_delta'
            ].items()},
        )
        total_selected += int(fold_result['selected_count'])
        total_wins += int(fold_result['uniform_wins'])
        total_losses += int(fold_result['uniform_losses'])
    return {
        'folds': fold_rows,
        'group': group_name,
        'metric_delta': total_metrics,
        'negative_metric_count': sum(
            1 for value in total_metrics.values() if value < 0.0
        ),
        'score': score_delta(total_metrics),
        'selected_count': total_selected,
        'selected_rate': total_selected / len(records) if records else 0.0,
        'uniform_losses': total_losses,
        'uniform_wins': total_wins,
    }


def selected_geometry(
    selected: list[tuple[int, float, float]],
    contrast: dict[int, dict[str, float]],
) -> dict[str, float]:
    deltas = [float(delta) for _atom_id, _score, delta in selected]
    scores = [float(score) for _atom_id, score, _delta in selected]
    abs_values = [abs(delta) for delta in deltas]
    total_abs = sum(abs_values)
    positive_abs = sum(delta for delta in deltas if delta > 0.0)
    negative_abs = sum(abs(delta) for delta in deltas if delta < 0.0)
    prior_positive = 0.0
    prior_negative = 0.0
    prior_contrast = 0.0
    for atom_id, _score, _delta in selected:
        row = contrast.get(int(atom_id), {})
        prior_positive += float(row.get('positive_abs', 0.0))
        prior_negative += float(row.get('negative_abs', 0.0))
        prior_contrast += float(row.get('contrast_abs', 0.0))
    return {
        'abs_cv': stdev(abs_values) / (mean(abs_values) + 1.0e-9),
        'abs_entropy': entropy_from_abs(deltas),
        'abs_mean': mean(abs_values),
        'abs_std': stdev(abs_values),
        'l1_total': total_abs,
        'negative_abs_share': negative_abs / (total_abs + 1.0e-9),
        'negative_count': sum(1 for delta in deltas if delta < 0.0),
        'positive_abs_share': positive_abs / (total_abs + 1.0e-9),
        'positive_count': sum(1 for delta in deltas if delta > 0.0),
        'prior_contrast_sum': prior_contrast,
        'prior_negative_sum': prior_negative,
        'prior_positive_sum': prior_positive,
        'prior_target_share': prior_positive / (
            prior_positive + prior_negative + 1.0e-9
        ),
        'score_entropy': entropy_from_abs(scores),
        'score_mean': mean(scores),
        'score_std': stdev(scores),
        'selected_count': len(selected),
        'signed_abs_ratio': sum(deltas) / (total_abs + 1.0e-9),
        'top1_abs_share': top_share(deltas, 1),
        'top2_abs_share': top_share(deltas, 2),
        'top3_abs_share': top_share(deltas, 3),
    }


def predictions_from_selected(
    examples: list[dict[str, Any]],
    selected_by_key: dict[str, list[tuple[int, float, float]]],
    *,
    variant: str,
) -> dict[str, list[tuple[int, float, float]]]:
    output = {}
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        output[key] = transform_predictions(selected_by_key[key], variant=variant)
    return output


def build_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    records = []
    with psycopg.connect(args.dsn) as conn:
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
            selected_by_key = {}
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                selected_by_key[key] = all_ranked_predictions(
                    example,
                    allowed,
                )[:8]
            raw_result = evaluate_predictions(
                conn,
                examples=test_examples,
                predictions=predictions_from_selected(
                    test_examples,
                    selected_by_key,
                    variant='raw',
                ),
                scale=1.0,
            )
            uniform_result = evaluate_predictions(
                conn,
                examples=test_examples,
                predictions=predictions_from_selected(
                    test_examples,
                    selected_by_key,
                    variant='uniform_l1',
                ),
                scale=1.0,
            )
            raw_by_id = {row['query_id']: row for row in raw_result['rows']}
            uniform_by_id = {
                row['query_id']: row for row in uniform_result['rows']
            }
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                raw_metrics = raw_by_id[key]['metrics']
                uniform_metrics = uniform_by_id[key]['metrics']
                delta = metric_delta(raw_metrics, uniform_metrics)
                records.append({
                    'dataset': example['dataset'],
                    'features': selected_geometry(
                        selected_by_key[key],
                        contrast,
                    ),
                    'metric_delta': delta,
                    'query_id': key,
                    'score_delta': score_delta(delta),
                })
    return records


def summarize_outcome(records: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = metric_zero()
    wins = 0
    losses = 0
    ties = 0
    for record in records:
        metrics = metric_add(metrics, record['metric_delta'])
        score = float(record['score_delta'])
        wins += int(score > 0.0)
        losses += int(score < 0.0)
        ties += int(score == 0.0)
    metrics = metric_divide(metrics, len(records))
    return {
        'metric_delta': metrics,
        'negative_metric_count': sum(1 for value in metrics.values() if value < 0.0),
        'score': score_delta(metrics),
        'uniform_losses': losses,
        'uniform_ties': ties,
        'uniform_wins': wins,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1265 Uniform Blend Observability',
        '',
        'M1265 audits whether uniform-vs-raw calibration gain/harm is',
        'observable from source geometry before any learned blend.',
        '',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Uniform vs Raw Baseline',
        '',
        '| Wins | Losses | Ties | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    baseline = payload['uniform_vs_raw']
    lines.append(
        f'| {baseline["uniform_wins"]} | {baseline["uniform_losses"]} | '
        f'{baseline["uniform_ties"]} | '
        f'{fmt_delta(baseline["metric_delta"])} | {baseline["score"]:.6f} |'
    )
    lines.extend([
        '',
        '## Top Feature Separability',
        '',
        '| Feature | OrientedAUC | AUC | Effect | BenefitMean | HarmMean |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['feature_stats'][:12]:
        lines.append(
            f'| `{row["feature"]}` | {row["oriented_auc"]:.4f} | '
            f'{row["auc"]:.4f} | {row["effect"]:.4f} | '
            f'{row["benefit_mean"]:.6f} | {row["harm_mean"]:.6f} |'
        )
    lines.extend([
        '',
        '## LODO Threshold Audit',
        '',
        '| Group | SelectedRate | Wins | Losses | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['lodo_thresholds']:
        lines.append(
            f'| `{row["group"]}` | {row["selected_rate"]:.3f} | '
            f'{row["uniform_wins"]} | {row["uniform_losses"]} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["metric_delta"])} | {row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    best_auc = payload['feature_stats'][0]['oriented_auc']
    best_lodo = max(payload['lodo_thresholds'], key=lambda row: row['score'])
    if best_lodo['score'] <= 0.0:
        return (
            'Uniform gain/harm is not deployably observable from these source '
            'geometry features.  Keep uniform_l1 as a training regularizer or '
            'teacher only; do not build a uniform/raw query-time gate.'
        )
    if best_auc < 0.60:
        return (
            'A LODO threshold has positive score, but feature separability is '
            'weak.  Treat this as an audit signal, not a deployable policy.'
        )
    if best_lodo['negative_metric_count'] > 0:
        return (
            'Uniform gain/harm has partial observability, but the selected '
            'threshold still regresses at least one macro metric.  Do not '
            'promote; use it to design a learned calibration objective.'
        )
    return (
        'Uniform gain/harm has a plausible observable split.  It can proceed to '
        'a bounded native blend smoke, but only with row-level checks.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    records = build_records(args)
    feature_names = sorted(records[0]['features']) if records else []
    geometry_features = [
        name for name in feature_names
        if not name.startswith('prior_')
    ]
    prior_features = feature_names
    stats = sorted(
        [feature_stats(records, feature) for feature in feature_names],
        key=lambda row: row['oriented_auc'],
        reverse=True,
    )
    lodo = [
        lodo_threshold_audit(
            records,
            features=geometry_features,
            group_name='geometry_only',
        ),
        lodo_threshold_audit(
            records,
            features=prior_features,
            group_name='geometry_plus_train_prior',
        ),
    ]
    output_json = args.output_json or (
        args.output_root / 'm1265_uniform_blend_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1265_uniform_blend_observability.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_stats': stats,
        'lodo_thresholds': lodo,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_count': len(records),
        'schema': 'm1265_uniform_blend_observability_v1',
        'uniform_vs_raw': summarize_outcome(records),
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
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'lodo_thresholds': payload['lodo_thresholds'],
        'markdown': payload['outputs']['markdown'],
        'top_features': payload['feature_stats'][:5],
        'uniform_vs_raw': payload['uniform_vs_raw'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
