#!/usr/bin/env python3
"""M1268 smoke for a safe raw/uniform mix calibrator.

M1267 showed a strong qrels-oracle capacity for choosing among raw/uniform
interpolation anchors.  M1268 tests whether current qrels-free source geometry
features can recover part of that safe oracle on hard rows with LODO
validation.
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
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1265_uniform_blend_observability import selected_geometry
from audit_m1267_anchor_oracle_capacity import choose_safe_if_better_than_raw
from audit_m1267_anchor_oracle_capacity import summarize_policy
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1266_raw_uniform_interpolation import blend_predictions
from replay_m1266_raw_uniform_interpolation import parse_mixes
from replay_m1266_raw_uniform_interpolation import variant_name
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1268_safe_mix_calibrator_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a smoke LODO safe-mix calibrator.',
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


def predictions_from_selected(
    examples: list[dict[str, Any]],
    selected_by_key: dict[str, list[tuple[int, float, float]]],
    *,
    mix: float,
) -> dict[str, list[tuple[int, float, float]]]:
    output = {}
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        output[key] = blend_predictions(selected_by_key[key], mix=mix)
    return output


def build_records(
    args: argparse.Namespace,
    mixes: list[float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    datasets = parse_csv(args.datasets)
    records = []
    dataset_rows = []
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
        baseline = {
            key: sum(
                float(example['baseline_metrics'][key])
                for example in all_examples
            ) / len(all_examples)
            for key in (
                'candidate_upper_bound',
                'map_at_100',
                'mrr_at_20',
                'ndcg_at_10',
                'recall_at_100',
            )
        } | {'query_count': len(all_examples)}
        for heldout in datasets:
            train_atoms = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] != heldout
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
            rows_by_variant = {}
            for mix in mixes:
                name = variant_name(mix)
                result = evaluate_predictions(
                    conn,
                    examples=test_examples,
                    predictions=predictions_from_selected(
                        test_examples,
                        selected_by_key,
                        mix=mix,
                    ),
                    scale=1.0,
                )
                rows_by_variant[name] = {
                    row['query_id']: row for row in result['rows']
                }
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                records.append({
                    'baseline_metrics': example['baseline_metrics'],
                    'dataset': example['dataset'],
                    'features': selected_geometry(
                        selected_by_key[key],
                        contrast,
                    ),
                    'query_id': key,
                    'variants': {
                        name: {
                            'metrics': rows_by_variant[name][key]['metrics'],
                            'selected_count': rows_by_variant[name][key][
                                'selected_count'
                            ],
                        }
                        for name in rows_by_variant
                    },
                })
    return baseline, records


def feature_matrix(
    records: list[dict[str, Any]],
    feature_names: list[str],
) -> list[list[float]]:
    return [
        [float(record['features'][name]) for name in feature_names]
        for record in records
    ]


def train_model(
    train_rows: list[dict[str, Any]],
    labels: dict[str, str],
    feature_names: list[str],
) -> Any:
    y_train = [labels[row['query_id']] for row in train_rows]
    if len(set(y_train)) == 1:
        return y_train[0]
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=2000,
            random_state=1268,
        ),
    )
    model.fit(feature_matrix(train_rows, feature_names), y_train)
    return model


def predict_model(
    model: Any,
    rows: list[dict[str, Any]],
    feature_names: list[str],
) -> list[str]:
    if isinstance(model, str):
        return [model for _row in rows]
    return list(model.predict(feature_matrix(rows, feature_names)))


def lodo_predictions(
    records: list[dict[str, Any]],
    labels: dict[str, str],
    feature_names: list[str],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    datasets = sorted({str(record['dataset']) for record in records})
    choices = {}
    folds = []
    for dataset in datasets:
        train_rows = [row for row in records if row['dataset'] != dataset]
        test_rows = [row for row in records if row['dataset'] == dataset]
        model = train_model(train_rows, labels, feature_names)
        predicted = predict_model(model, test_rows, feature_names)
        correct = 0
        nonraw_pred = 0
        nonraw_label = 0
        for row, prediction in zip(test_rows, predicted, strict=True):
            choices[row['query_id']] = prediction
            correct += int(prediction == labels[row['query_id']])
            nonraw_pred += int(not prediction.endswith('mix0'))
            nonraw_label += int(not labels[row['query_id']].endswith('mix0'))
        folds.append({
            'accuracy': correct / len(test_rows) if test_rows else 0.0,
            'heldout_dataset': dataset,
            'nonraw_label_count': nonraw_label,
            'nonraw_pred_count': nonraw_pred,
            'query_count': len(test_rows),
        })
    return choices, folds


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1268 Safe Mix Calibrator Smoke',
        '',
        'M1268 trains a simple LODO logistic calibrator to imitate the',
        'M1267 safe oracle mix on hard rows.',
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
        '## Fold Diagnostics',
        '',
        '| Dataset | Accuracy | NonRawLabel | NonRawPred | QueryCount |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['folds']:
        lines.append(
            f'| `{row["heldout_dataset"]}` | {row["accuracy"]:.3f} | '
            f'{row["nonraw_label_count"]} | {row["nonraw_pred_count"]} | '
            f'{row["query_count"]} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    model = payload['policies']['model_lodo_safe_mix']['surface']
    raw_score = payload['raw_score']
    oracle_score = payload['policies']['oracle_safe_mix']['surface']['score']
    if model['negative_metric_count'] > 0:
        return (
            'The learned safe-mix calibrator regresses at least one macro '
            'metric on hard-row smoke.  Do not scale this feature/model family.'
        )
    if model['score'] <= raw_score:
        return (
            'The learned safe-mix calibrator does not beat raw.  The oracle '
            'capacity is not recoverable from current features.'
        )
    recovered = (model['score'] - raw_score) / max(oracle_score - raw_score, 1e-9)
    if recovered < 0.25:
        return (
            'The learned calibrator beats raw but recovers too little oracle '
            'lift.  Treat this as insufficient for full shared15.'
        )
    return (
        'The learned calibrator recovers a meaningful share of oracle lift on '
        'hard rows.  It is eligible for a full shared15 replay with row checks.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    mixes = parse_mixes(args.mixes)
    variants = [variant_name(mix) for mix in mixes]
    raw_variant = variant_name(0.0)
    baseline, records = build_records(args, mixes)
    labels = {
        record['query_id']: choose_safe_if_better_than_raw(
            record,
            variants,
            raw_variant,
        )
        for record in records
    }
    feature_names = sorted(records[0]['features'])
    choices, folds = lodo_predictions(records, labels, feature_names)
    raw_choices = {record['query_id']: raw_variant for record in records}
    policies = {
        'raw': summarize_policy(
            baseline,
            records,
            choices=raw_choices,
            name='raw',
            raw_variant=raw_variant,
        ),
        'oracle_safe_mix': summarize_policy(
            baseline,
            records,
            choices=labels,
            name='oracle_safe_mix',
            raw_variant=raw_variant,
        ),
        'model_lodo_safe_mix': summarize_policy(
            baseline,
            records,
            choices=choices,
            name='model_lodo_safe_mix',
            raw_variant=raw_variant,
        ),
    }
    output_json = args.output_json or (
        args.output_root / 'm1268_safe_mix_calibrator_smoke.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1268_safe_mix_calibrator_smoke.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': parse_csv(args.datasets),
        'elapsed_seconds': time.monotonic() - started,
        'feature_names': feature_names,
        'folds': folds,
        'label_counts': {
            label: sum(1 for value in labels.values() if value == label)
            for label in sorted(set(labels.values()))
        },
        'mixes': mixes,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'policies': policies,
        'query_count': len(records),
        'raw_score': policies['raw']['surface']['score'],
        'schema': 'm1268_safe_mix_calibrator_smoke_v1',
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
        'folds': payload['folds'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'label_counts': payload['label_counts'],
        'markdown': payload['outputs']['markdown'],
        'policies': payload['policies'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
