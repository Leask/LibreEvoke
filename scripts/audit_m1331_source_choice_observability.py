#!/usr/bin/env python3
"""M1331 qrels-free source-choice observability audit.

M1330 showed that a query-level oracle can choose among existing rank/candidate
sources and remove full-shared15 row harm. This script asks the narrower
deployment question: can that source choice be predicted from query-time
observable source statistics?

This is an audit, not a native replay or selector promotion.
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1255_corrected_low_reserve_native import corrected_low_tail_predictions
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1317_two_stage_native import prefix_only_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_ORACLE_JSON = Path(
    'runs/m1330_rank_source_oracle_shared15_v1/m1325_rank_source_oracle.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1331_source_choice_observability_v1')

SOURCE_FAMILY = {
    'baseline': 'baseline',
    'm1324_candidate_self_low_reserve1': 'candidate_self',
    'm1324_rank_fill_fs0p5': 'rank_fill',
    'm1324_rank_prefix_uniform_l1': 'rank_prefix',
    'm1327_cw0p2_rank_fill_fs0p5': 'rank_fill',
    'm1327_cw0p2_rank_prefix_uniform_l1': 'rank_prefix',
}

FAMILY_ORDER = [
    'baseline',
    'candidate_self',
    'rank_prefix',
    'rank_fill',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit query-time observability of M1330 source choices.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--oracle-json', type=Path, default=DEFAULT_ORACLE_JSON)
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


def safe_div(num: float, den: float) -> float:
    if den == 0:
        return 0.0
    return num / den


def numeric(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(out) or math.isinf(out):
        return 0.0
    return out


def load_oracle_labels(path: Path) -> dict[str, dict[str, str]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows = payload['query_rows']['oracle_best_nonnegative_else_baseline']
    labels = {}
    for row in rows:
        variant = str(row['variant'])
        family = SOURCE_FAMILY.get(variant, 'other')
        labels[str(row['query_id'])] = {
            'family': family,
            'variant': variant,
        }
    return labels


def prediction_stats(
    features: dict[str, float],
    prefix: str,
    predictions: list[tuple[int, float, float]],
) -> set[int]:
    atom_ids = {int(atom_id) for atom_id, _score, _delta in predictions}
    scores = [numeric(score) for _atom_id, score, _delta in predictions]
    deltas = [numeric(delta) for _atom_id, _score, delta in predictions]
    abs_deltas = [abs(value) for value in deltas]
    count = len(predictions)
    features[f'{prefix}_count'] = float(count)
    features[f'{prefix}_score_sum'] = sum(scores)
    features[f'{prefix}_score_mean'] = safe_div(sum(scores), count)
    features[f'{prefix}_score_max'] = max(scores) if scores else 0.0
    features[f'{prefix}_delta_sum'] = sum(deltas)
    features[f'{prefix}_delta_mean'] = safe_div(sum(deltas), count)
    features[f'{prefix}_delta_abs_sum'] = sum(abs_deltas)
    features[f'{prefix}_delta_abs_mean'] = safe_div(sum(abs_deltas), count)
    features[f'{prefix}_delta_abs_max'] = max(abs_deltas) if abs_deltas else 0.0
    features[f'{prefix}_delta_pos_count'] = float(sum(1 for value in deltas if value > 0))
    features[f'{prefix}_delta_neg_count'] = float(sum(1 for value in deltas if value < 0))
    return atom_ids


def action_stats(
    features: dict[str, float],
    example: dict[str, Any],
) -> dict[str, set[int]]:
    action_sets = {}
    for action in ('high', 'mid', 'low'):
        rows = [
            row for row in example['query_delta_rows'].get(action, [])
            if row.get('kind') == 'added'
        ]
        atom_ids = {int(row['atom_id']) for row in rows}
        deltas = [numeric(row.get('delta')) for row in rows]
        abs_deltas = [abs(value) for value in deltas]
        action_sets[action] = atom_ids
        features[f'action_{action}_count'] = float(len(rows))
        features[f'action_{action}_delta_sum'] = sum(deltas)
        features[f'action_{action}_delta_mean'] = safe_div(sum(deltas), len(rows))
        features[f'action_{action}_delta_abs_sum'] = sum(abs_deltas)
        features[f'action_{action}_delta_abs_mean'] = safe_div(sum(abs_deltas), len(rows))
        features[f'action_{action}_delta_abs_max'] = max(abs_deltas) if abs_deltas else 0.0
        features[f'action_{action}_delta_pos_count'] = float(
            sum(1 for value in deltas if value > 0),
        )
        features[f'action_{action}_delta_neg_count'] = float(
            sum(1 for value in deltas if value < 0),
        )
    for left, right in (('high', 'mid'), ('high', 'low'), ('mid', 'low')):
        overlap = len(action_sets[left] & action_sets[right])
        union = len(action_sets[left] | action_sets[right])
        features[f'action_{left}_{right}_overlap'] = float(overlap)
        features[f'action_{left}_{right}_jaccard'] = safe_div(overlap, union)
    features['action_total_unique_count'] = float(len(set().union(*action_sets.values())))
    return action_sets


def add_overlap_features(
    features: dict[str, float],
    left_name: str,
    left: set[int],
    right_name: str,
    right: set[int],
) -> None:
    overlap = len(left & right)
    union = len(left | right)
    features[f'{left_name}_{right_name}_overlap'] = float(overlap)
    features[f'{left_name}_{right_name}_jaccard'] = safe_div(overlap, union)
    features[f'{left_name}_{right_name}_left_share'] = safe_div(overlap, len(left))
    features[f'{left_name}_{right_name}_right_share'] = safe_div(overlap, len(right))


def feature_row_for_query(
    *,
    all_predictions: list[tuple[int, float, float]],
    example: dict[str, Any],
    fill_predictions: list[tuple[int, float, float]],
    labels: dict[str, dict[str, str]],
    low_predictions: list[tuple[int, float, float]],
    prefix_predictions: list[tuple[int, float, float]],
) -> dict[str, Any] | None:
    key = f'{example["dataset"]}:{example["query_id"]}'
    label = labels.get(key)
    if label is None:
        return None
    features: dict[str, float] = {}
    action_sets = action_stats(features, example)
    all_set = prediction_stats(features, 'all_top8', all_predictions)
    low_set = prediction_stats(features, 'low_reserve1', low_predictions)
    prefix_set = prediction_stats(features, 'rank_prefix', prefix_predictions)
    fill_set = prediction_stats(features, 'rank_fill', fill_predictions)
    for name, atom_set in action_sets.items():
        add_overlap_features(features, f'action_{name}', atom_set, 'all_top8', all_set)
        add_overlap_features(features, f'action_{name}', atom_set, 'low_reserve1', low_set)
        add_overlap_features(features, f'action_{name}', atom_set, 'rank_prefix', prefix_set)
    add_overlap_features(features, 'all_top8', all_set, 'low_reserve1', low_set)
    add_overlap_features(features, 'all_top8', all_set, 'rank_prefix', prefix_set)
    add_overlap_features(features, 'low_reserve1', low_set, 'rank_prefix', prefix_set)
    add_overlap_features(features, 'rank_prefix', prefix_set, 'rank_fill', fill_set)
    return {
        'dataset': example['dataset'],
        'features': features,
        'label_family': label['family'],
        'label_variant': label['variant'],
        'query_id': key,
    }


def build_feature_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    labels: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    datasets = parse_csv(args.datasets)
    dataset_rows = [
        collect_cub_examples(conn, args=args, dataset=dataset)
        for dataset in datasets
    ]
    support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
    feature_rows = []
    folds = []
    for heldout in datasets:
        train_dataset_rows = [
            row for row in dataset_rows if row['dataset'] != heldout
        ]
        test_dataset_rows = [
            row for row in dataset_rows if row['dataset'] == heldout
        ]
        train_atoms = [
            row
            for dataset_row in train_dataset_rows
            for row in dataset_row['atom_rows']
        ]
        train_examples = [
            row
            for dataset_row in train_dataset_rows
            for row in dataset_row['examples']
        ]
        test_examples = [
            row
            for dataset_row in test_dataset_rows
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(train_atoms)
        fold_allowed = allowed_atoms(contrast)
        train_rows = candidate_rows(train_examples, fold_allowed, contrast)
        test_rows = candidate_rows(test_examples, fold_allowed, contrast)
        names = feature_names(train_rows)
        model = train_model(train_rows, names)
        train_targets, train_harms = target_harm_by_rows(train_rows)
        train_probs = predict_prob(model, train_rows, names)
        threshold, train_summary = choose_threshold(
            train_rows,
            train_probs,
            harms=train_harms,
            max_per_query=3,
            targets=train_targets,
        )
        test_probs = predict_prob(model, test_rows, names)
        prefix_rows = selected_rows_by_threshold(
            test_rows,
            test_probs,
            max_per_query=3,
            threshold=threshold,
        )
        prefix_predictions = prefix_only_predictions(
            prefix_rows,
            geometry='uniform_l1',
        )
        fill_predictions = build_two_tier_predictions(
            prefix_rows,
            test_rows,
            support_maps,
            fill_scale=0.5,
            fill_to=4,
            prefix_geometry='uniform_l1',
        )
        fold_rows = []
        for example in test_examples:
            key = f'{example["dataset"]}:{example["query_id"]}'
            all_predictions = all_ranked_predictions(example, fold_allowed)[:8]
            tail_predictions = corrected_low_tail_predictions(
                example,
                fold_allowed,
                exclude={atom_id for atom_id, _score, _delta in all_predictions},
                top_n=1,
            )
            row = feature_row_for_query(
                all_predictions=all_predictions,
                example=example,
                fill_predictions=fill_predictions.get(key, []),
                labels=labels,
                low_predictions=[*all_predictions, *tail_predictions],
                prefix_predictions=prefix_predictions.get(key, []),
            )
            if row is None:
                continue
            feature_rows.append(row)
            fold_rows.append(row)
        folds.append({
            'allowed_atom_count': len(fold_allowed),
            'feature_row_count': len(fold_rows),
            'heldout_dataset': heldout,
            'prefix_selected_count': sum(len(value) for value in prefix_rows.values()),
            'query_count': len(test_examples),
            'threshold': threshold,
            'train_summary': train_summary,
        })
    return feature_rows, folds


def feature_names_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    names = set()
    for row in rows:
        names.update(row['features'])
    return sorted(names)


def matrix_for_rows(
    rows: list[dict[str, Any]],
    names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.array([
        [numeric(row['features'].get(name, 0.0)) for name in names]
        for row in rows
    ], dtype=float)
    y = np.array([row['label_family'] for row in rows])
    datasets = np.array([row['dataset'] for row in rows])
    return x, y, datasets


def class_recalls(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> dict[str, float]:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    recalls = {}
    for index, label in enumerate(labels):
        denom = matrix[index].sum()
        recalls[label] = safe_div(float(matrix[index, index]), float(denom))
    return recalls


def evaluate_predictions(
    *,
    labels: list[str],
    model_name: str,
    rows: list[dict[str, Any]],
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, Any]:
    datasets = sorted({row['dataset'] for row in rows})
    per_dataset = {}
    for dataset in datasets:
        mask = np.array([row['dataset'] == dataset for row in rows])
        per_dataset[dataset] = {
            'accuracy': float(accuracy_score(y_true[mask], y_pred[mask])),
            'balanced_accuracy': float(
                balanced_accuracy_score(y_true[mask], y_pred[mask]),
            ),
            'macro_f1': float(f1_score(
                y_true[mask],
                y_pred[mask],
                average='macro',
                labels=labels,
                zero_division=0,
            )),
            'query_count': int(mask.sum()),
        }
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'class_recalls': class_recalls(y_true, y_pred, labels),
        'macro_f1': float(f1_score(
            y_true,
            y_pred,
            average='macro',
            labels=labels,
            zero_division=0,
        )),
        'model': model_name,
        'per_dataset': per_dataset,
    }


def fit_predict_lodo(
    rows: list[dict[str, Any]],
    *,
    labels: list[str],
    names: list[str],
    model_name: str,
) -> np.ndarray:
    x, y, datasets = matrix_for_rows(rows, names)
    predictions = np.empty_like(y)
    for heldout in sorted(set(datasets)):
        train_mask = datasets != heldout
        test_mask = datasets == heldout
        if model_name == 'logistic_balanced':
            model = make_pipeline(
                SimpleImputer(strategy='median'),
                StandardScaler(),
                LogisticRegression(
                    class_weight='balanced',
                    max_iter=3000,
                    random_state=1331,
                ),
            )
        elif model_name == 'hgb_balanced':
            weights = class_weights(y[train_mask])
            model = make_pipeline(
                SimpleImputer(strategy='median'),
                HistGradientBoostingClassifier(
                    l2_regularization=0.05,
                    max_iter=200,
                    max_leaf_nodes=15,
                    random_state=1331,
                ),
            )
            model.fit(x[train_mask], y[train_mask], histgradientboostingclassifier__sample_weight=weights)
            predictions[test_mask] = model.predict(x[test_mask])
            continue
        else:
            raise ValueError(f'unknown model: {model_name}')
        model.fit(x[train_mask], y[train_mask])
        predictions[test_mask] = model.predict(x[test_mask])
    return predictions


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = Counter(y.tolist())
    total = len(y)
    class_count = max(1, len(counts))
    return np.array([
        total / (class_count * counts[label])
        for label in y
    ], dtype=float)


def majority_predictions(rows: list[dict[str, Any]]) -> np.ndarray:
    y = np.array([row['label_family'] for row in rows])
    datasets = np.array([row['dataset'] for row in rows])
    predictions = np.empty_like(y)
    for heldout in sorted(set(datasets)):
        train = y[datasets != heldout]
        majority = Counter(train.tolist()).most_common(1)[0][0]
        predictions[datasets == heldout] = majority
    return predictions


def constant_predictions(rows: list[dict[str, Any]], value: str) -> np.ndarray:
    return np.array([value for _row in rows])


def label_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row['label_family'] for row in rows)
    by_dataset = {}
    for dataset in sorted({row['dataset'] for row in rows}):
        by_dataset[dataset] = dict(Counter(
            row['label_family']
            for row in rows
            if row['dataset'] == dataset
        ))
    return {
        'by_dataset': by_dataset,
        'overall': dict(sorted(counts.items())),
    }


def interpretation(results: dict[str, Any]) -> str:
    model_rows = [
        row for row in results['models'].values()
        if row['model'] not in ('lodo_majority', 'constant_rank_prefix')
    ]
    best = max(model_rows, key=lambda row: row['macro_f1'])
    majority = results['models']['lodo_majority']
    if (
        best['macro_f1'] >= majority['macro_f1'] + 0.08
        and best['balanced_accuracy'] >= majority['balanced_accuracy'] + 0.08
    ):
        return (
            'Source-family labels show some qrels-free observability. A small '
            'risk7 policy replay is justified before full shared15.'
        )
    return (
        'Current query-time source statistics do not make the M1330 oracle '
        'choice sufficiently observable. Do not train a vanilla selector; move '
        'the signal into source/objective construction.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1331 Source-Choice Observability',
        '',
        'M1331 tests whether M1330 strict oracle source families can be',
        'predicted from query-time source/action statistics under',
        'leave-one-dataset-out validation.',
        '',
        f'- Oracle labels: `{payload["oracle_json"]}`',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        '',
        '## Label Distribution',
        '',
        '| Family | Queries |',
        '| --- | ---: |',
    ]
    for label, count in payload['label_distribution']['overall'].items():
        lines.append(f'| `{label}` | {count} |')
    lines.extend([
        '',
        '## LODO Metrics',
        '',
        '| Model | Accuracy | BalancedAcc | MacroF1 | BaselineRecall | CandidateRecall | PrefixRecall | FillRecall |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['models'].items():
        recalls = row['class_recalls']
        lines.append(
            f'| `{name}` | {row["accuracy"]:.4f} | '
            f'{row["balanced_accuracy"]:.4f} | {row["macro_f1"]:.4f} | '
            f'{recalls.get("baseline", 0.0):.4f} | '
            f'{recalls.get("candidate_self", 0.0):.4f} | '
            f'{recalls.get("rank_prefix", 0.0):.4f} | '
            f'{recalls.get("rank_fill", 0.0):.4f} |'
        )
    lines.extend([
        '',
        '## Per-Dataset MacroF1',
        '',
        '| Dataset | Logistic | HGB | Majority |',
        '| --- | ---: | ---: | ---: |',
    ])
    datasets = sorted(payload['datasets'])
    for dataset in datasets:
        logistic = payload['models']['logistic_balanced']['per_dataset'][dataset]
        hgb = payload['models']['hgb_balanced']['per_dataset'][dataset]
        majority = payload['models']['lodo_majority']['per_dataset'][dataset]
        lines.append(
            f'| `{dataset}` | {logistic["macro_f1"]:.4f} | '
            f'{hgb["macro_f1"]:.4f} | {majority["macro_f1"]:.4f} |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    labels_map = load_oracle_labels(args.oracle_json)
    with psycopg.connect(args.dsn) as conn:
        rows, folds = build_feature_rows(conn, args=args, labels=labels_map)
    labels = [label for label in FAMILY_ORDER if any(
        row['label_family'] == label for row in rows
    )]
    names = feature_names_from_rows(rows)
    y_true = np.array([row['label_family'] for row in rows])
    models = {}
    predictions = {
        'constant_rank_prefix': constant_predictions(rows, 'rank_prefix'),
        'hgb_balanced': fit_predict_lodo(
            rows,
            labels=labels,
            model_name='hgb_balanced',
            names=names,
        ),
        'lodo_majority': majority_predictions(rows),
        'logistic_balanced': fit_predict_lodo(
            rows,
            labels=labels,
            model_name='logistic_balanced',
            names=names,
        ),
    }
    for name, y_pred in predictions.items():
        models[name] = evaluate_predictions(
            labels=labels,
            model_name=name,
            rows=rows,
            y_pred=y_pred,
            y_true=y_true,
        )
    output_json = args.output_json or (
        args.output_root / 'm1331_source_choice_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1331_source_choice_observability.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': parse_csv(args.datasets),
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'folds': folds,
        'label_distribution': label_distribution(rows),
        'models': models,
        'oracle_json': str(args.oracle_json),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_count': len(rows),
        'schema': 'm1331_source_choice_observability_v1',
    }
    payload['interpretation'] = interpretation(payload)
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
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
