#!/usr/bin/env python3
"""M1270 movement-aware nonraw action detector smoke.

M1269 showed that doc/rank movement features separate useful nonraw choices
from false-positive nonraw choices better than source-geometry features.  M1270
trains an abstain-first action detector over candidate nonraw mixes.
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
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1269_doc_movement_observability import build_records
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m1267_anchor_oracle_capacity import summarize_policy
from replay_m1266_raw_uniform_interpolation import parse_mixes
from replay_m1266_raw_uniform_interpolation import variant_name
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_OUTPUT_ROOT = Path('runs/m1270_movement_action_detector_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train movement-aware nonraw action detector smoke.',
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


def baseline_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(record['baseline_metrics'][key]) for record in records)
        / len(records)
        for key in METRIC_KEYS
    } | {'query_count': len(records)}


def ensure_selected_counts(
    records: list[dict[str, Any]],
    *,
    raw_variant: str,
) -> None:
    for record in records:
        for variant, payload in record['variants'].items():
            if 'selected_count' not in payload:
                payload['selected_count'] = 0 if variant == raw_variant else 8


def action_rows(
    records: list[dict[str, Any]],
    *,
    raw_variant: str,
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        raw_metrics = record['variants'][raw_variant]['metrics']
        for variant, payload in record['variants'].items():
            if variant == raw_variant:
                continue
            delta = metric_delta(raw_metrics, payload['metrics'])
            safe = all(float(value) >= 0.0 for value in delta.values())
            score = score_delta(delta)
            features = {
                key: float(value)
                for key, value in payload['movement_features'].items()
                if not key.startswith('relevant_')
                and key != 'net_relevant_top100'
            }
            rows.append({
                'dataset': record['dataset'],
                'features': features,
                'label': int(safe and score > 0.0),
                'query_id': record['query_id'],
                'score_delta': score,
                'variant': variant,
            })
    return rows


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({
        feature
        for row in rows
        for feature in row['features']
    })


def matrix(rows: list[dict[str, Any]], names: list[str]) -> list[list[float]]:
    return [[float(row['features'].get(name, 0.0)) for name in names] for row in rows]


def train_model(rows: list[dict[str, Any]], names: list[str]) -> Any:
    labels = [int(row['label']) for row in rows]
    if len(set(labels)) == 1:
        return labels[0]
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=2000,
            random_state=1270,
        ),
    )
    model.fit(matrix(rows, names), labels)
    return model


def predict_prob(model: Any, rows: list[dict[str, Any]], names: list[str]) -> list[float]:
    if isinstance(model, int):
        return [float(model) for _row in rows]
    probabilities = model.predict_proba(matrix(rows, names))
    classes = list(model[-1].classes_)
    if 1 not in classes:
        return [0.0 for _row in rows]
    index = classes.index(1)
    return [float(row[index]) for row in probabilities]


def choices_from_threshold(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    probabilities: dict[tuple[str, str], float],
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
        best_probability = threshold
        for candidate in by_query.get(record['query_id'], []):
            probability = probabilities[(candidate['query_id'], candidate['variant'])]
            if probability >= best_probability:
                best_probability = probability
                best_variant = candidate['variant']
        choices[record['query_id']] = best_variant
    return choices


def score_choices(
    baseline: dict[str, Any],
    records: list[dict[str, Any]],
    choices: dict[str, str],
    *,
    raw_variant: str,
) -> dict[str, Any]:
    return summarize_policy(
        baseline,
        records,
        choices=choices,
        name='movement_detector',
        raw_variant=raw_variant,
    )


def candidate_thresholds(values: list[float]) -> list[float]:
    if not values:
        return [1.1]
    unique = sorted(set(values))
    thresholds = [1.1]
    if len(unique) <= 24:
        thresholds.extend(unique)
    else:
        for index in range(1, 20):
            offset = int(index * (len(unique) - 1) / 20)
            thresholds.append(unique[offset])
    return sorted(set(thresholds))


def select_threshold(
    baseline: dict[str, Any],
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    probabilities: dict[tuple[str, str], float],
    *,
    raw_variant: str,
) -> tuple[float, dict[str, Any]]:
    best_threshold = 1.1
    best_result = score_choices(
        baseline,
        records,
        {record['query_id']: raw_variant for record in records},
        raw_variant=raw_variant,
    )
    for threshold in candidate_thresholds(list(probabilities.values())):
        choices = choices_from_threshold(
            records,
            candidates,
            probabilities,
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


def lodo_policy(
    baseline: dict[str, Any],
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    names: list[str],
    *,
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
        model = train_model(train_candidates, names)
        train_baseline = baseline_summary(train_records)
        train_probs = {
            (row['query_id'], row['variant']): probability
            for row, probability in zip(
                train_candidates,
                predict_prob(model, train_candidates, names),
                strict=True,
            )
        }
        threshold, train_result = select_threshold(
            train_baseline,
            train_records,
            train_candidates,
            train_probs,
            raw_variant=raw_variant,
        )
        test_probs = {
            (row['query_id'], row['variant']): probability
            for row, probability in zip(
                test_candidates,
                predict_prob(model, test_candidates, names),
                strict=True,
            )
        }
        choices = choices_from_threshold(
            test_records,
            test_candidates,
            test_probs,
            raw_variant=raw_variant,
            threshold=threshold,
        )
        selected = sum(1 for value in choices.values() if value != raw_variant)
        all_choices.update(choices)
        folds.append({
            'heldout_dataset': dataset,
            'selected_count': selected,
            'threshold': threshold,
            'train_score': train_result['surface']['score'],
        })
    return all_choices, folds


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1270 Movement-Aware Action Detector Smoke',
        '',
        'M1270 trains an abstain-first detector over candidate nonraw mix',
        'actions using native doc/rank movement features.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Policy Result',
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
        '| Dataset | Threshold | Selected | TrainScore |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in payload['folds']:
        lines.append(
            f'| `{row["heldout_dataset"]}` | {row["threshold"]:.6f} | '
            f'{row["selected_count"]} | {row["train_score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    model = payload['policies']['movement_detector']['surface']
    raw = payload['policies']['raw']['surface']
    model_vs_raw = payload['policies']['movement_detector']
    if model_vs_raw['negative_metric_count_vs_raw'] > 0:
        return (
            'The movement-aware detector still regresses a macro metric.  Do '
            'not scale this implementation.'
        )
    if model['score'] <= raw['score']:
        return (
            'The movement-aware detector abstains safely but does not improve '
            'over raw.  It needs a better action proposal or loss.'
        )
    return (
        'The movement-aware detector passes hard-row smoke.  Run a bounded full '
        'shared15 replay with row-level checks.'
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
    choices, folds = lodo_policy(
        baseline,
        records,
        candidates,
        names,
        raw_variant=raw_variant,
    )
    raw_choices = {record['query_id']: raw_variant for record in records}
    policies = {
        'raw': score_choices(
            baseline,
            records,
            raw_choices,
            raw_variant=raw_variant,
        ),
        'movement_detector': score_choices(
            baseline,
            records,
            choices,
            raw_variant=raw_variant,
        ),
    }
    output_json = args.output_json or (
        args.output_root / 'm1270_movement_action_detector_smoke.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1270_movement_action_detector_smoke.md'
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
        'schema': 'm1270_movement_action_detector_smoke_v1',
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
