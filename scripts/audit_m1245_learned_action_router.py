#!/usr/bin/env python3
"""M1245 learned action-router observability.

M1244 showed a strong oracle action-source upper bound.  M1245 tests whether
the action source can be predicted from query-time features with LODO
validation.  This is still an audit; no native replay is launched.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from audit_m1228_native_rank_context_observability import build_native_feature_map
from audit_m1244_action_source_router_upper_bound import action_selected
from audit_m1244_action_source_router_upper_bound import all_action_baseline
from audit_m1244_action_source_router_upper_bound import finalize_stats
from audit_m1244_action_source_router_upper_bound import query_key
from audit_m1244_action_source_router_upper_bound import score_action_rows
from audit_m1244_action_source_router_upper_bound import update_selected_stats
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1245_learned_action_router_v1')
LABELS = ('none', *ACTION_NAMES)
FEATURE_GROUPS = ('action_curve', 'action_curve_native')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit learned action-source router.',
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


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for row in rows
        for name in row['features']
    })


def feature_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([
        [finite(row['features'].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def action_curve_features(
    example: dict[str, Any],
    allowed: set[int],
) -> dict[str, float]:
    features: dict[str, float] = {}
    for action in ACTION_NAMES:
        rows = score_action_rows(example, allowed, action=action)
        scores = [score for score, _atom_id in rows[:16]]
        total = sum(scores)
        features[f'{action}_count'] = float(len(rows))
        features[f'{action}_sum16'] = total
        features[f'{action}_max'] = scores[0] if scores else 0.0
        for idx in range(8):
            value = scores[idx] if idx < len(scores) else 0.0
            features[f'{action}_score_{idx + 1}'] = value
            features[f'{action}_norm_{idx + 1}'] = (
                value / scores[0] if scores and scores[0] > 0.0 else 0.0
            )
    high_sum = features.get('high_sum16', 0.0)
    mid_sum = features.get('mid_sum16', 0.0)
    low_sum = features.get('low_sum16', 0.0)
    features['high_minus_low_sum'] = high_sum - low_sum
    features['mid_minus_low_sum'] = mid_sum - low_sum
    features['high_mid_sum_diff'] = abs(high_sum - mid_sum)
    return features


def label_for_example(example: dict[str, Any], allowed: set[int]) -> str:
    targets = top_cub_target_rows(example, allowed, top_n=8)
    winner = str(example.get('winner', ''))
    if targets and winner in ACTION_NAMES:
        return winner
    return 'none'


def query_rows(
    examples: list[dict[str, Any]],
    allowed: set[int],
    native_features: dict[str, dict[str, float]],
    *,
    group: str,
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        key = query_key(example)
        features = action_curve_features(example, allowed)
        if group == 'action_curve_native':
            features.update({
                f'native_{name}': float(value)
                for name, value in native_features.get(key, {}).items()
            })
        features['bias'] = 1.0
        rows.append({
            'dataset': example['dataset'],
            'features': features,
            'label': label_for_example(example, allowed),
            'query_id': example['query_id'],
        })
    return rows


def make_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1245,
        ),
    )


def train_predict(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> tuple[list[str], dict[str, Any]]:
    names = feature_names(train_rows)
    x_train = feature_matrix(train_rows, names)
    x_test = feature_matrix(test_rows, names)
    y_train = [row['label'] for row in train_rows]
    y_test = [row['label'] for row in test_rows]
    if len(set(y_train)) < 2:
        pred = [Counter(y_train).most_common(1)[0][0] for _row in test_rows]
        return pred, {'reason': 'single_class_train'}
    model = make_model()
    model.fit(x_train, y_train)
    pred = model.predict(x_test).tolist()
    return pred, {
        'accuracy': accuracy_score(y_test, pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, pred),
        'feature_count': len(names),
        'label_counts': dict(Counter(y_train)),
        'reason': 'fit',
    }


def action_map_from_predictions(
    rows: list[dict[str, Any]],
    predictions: list[str],
) -> dict[str, str]:
    out = {}
    for row, pred in zip(rows, predictions, strict=True):
        if pred in ACTION_NAMES:
            out[f'{row["dataset"]}:{row["query_id"]}'] = pred
    return out


def evaluate_router(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    *,
    action_by_query: dict[str, str],
    name: str,
    stats: dict[str, dict[str, float]],
) -> None:
    targets, harms = target_harm_by_examples(examples, allowed)
    for budget in (4, 8, 12):
        selected = action_selected(
            examples,
            allowed,
            action_by_query=action_by_query,
            budget_by_query={key: budget for key in targets},
        )
        update_selected_stats(
            harms=harms,
            name=f'{name}_top{budget}',
            selected=selected,
            stats=stats,
            targets=targets,
        )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (
            item[1]['precision'] - item[1]['harm_precision'],
            item[1]['target_recall'],
        ),
        reverse=True,
    )
    lines = [
        '# M1245 Learned Action Router',
        '',
        'M1245 predicts action source and applies predicted-action topK atom',
        'selection with LODO validation.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap:.4f} | {row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Fold Diagnostics', ''])
    lines.append('| Dataset | Group | Accuracy | BalancedAccuracy |')
    lines.append('| --- | --- | ---: | ---: |')
    for fold in payload['folds']:
        for group, info in fold['groups'].items():
            lines.append(
                f'| `{fold["heldout_dataset"]}` | `{group}` | '
                f'{float(info.get("accuracy", 0.0)):.4f} | '
                f'{float(info.get("balanced_accuracy", 0.0)):.4f} |'
            )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    baseline = payload['summary'].get('all_actions_top8', {})
    base_gap = (
        float(baseline.get('precision', 0.0))
        - float(baseline.get('harm_precision', 0.0))
    )
    base_recall = float(baseline.get('target_recall', 0.0))
    best_name = ''
    best_gap_gain = 0.0
    for name, row in payload['summary'].items():
        if not name.startswith('router_'):
            continue
        gap = float(row['precision']) - float(row['harm_precision'])
        recall = float(row['target_recall'])
        gap_gain = gap - base_gap
        if gap_gain > best_gap_gain and recall >= base_recall - 0.05:
            best_gap_gain = gap_gain
            best_name = name
    if best_name:
        return (
            f'{best_name} improves action routing enough to justify native '
            'replay smoke.'
        )
    return (
        'Learned action routing does not recover the M1244 oracle action upper '
        'bound.  Do not deepen this classifier without stronger supervision or '
        'features.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        native_features = build_native_feature_map(conn, dataset_rows)
    stats: dict[str, dict[str, float]] = {}
    folds = []
    for heldout in datasets:
        train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_rows
            for row in dataset_row['atom_rows']
        ]
        train_examples = [
            row
            for dataset_row in train_rows
            for row in dataset_row['examples']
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
            'groups': {},
            'heldout_dataset': heldout,
            'query_count': len(test_examples),
        }
        for group in FEATURE_GROUPS:
            train_group = query_rows(
                train_examples,
                allowed,
                native_features,
                group=group,
            )
            test_group = query_rows(
                test_examples,
                allowed,
                native_features,
                group=group,
            )
            pred, info = train_predict(train_group, test_group)
            action_by_query = action_map_from_predictions(test_group, pred)
            evaluate_router(
                test_examples,
                allowed,
                contrast,
                action_by_query=action_by_query,
                name=f'router_{group}',
                stats=stats,
            )
            fold['groups'][group] = info
        # Evaluate all-action baseline once per heldout fold.
        targets, harms = target_harm_by_examples(test_examples, allowed)
        for budget in (4, 8):
            update_selected_stats(
                harms=harms,
                name=f'all_actions_top{budget}',
                selected=all_action_baseline(
                    test_examples,
                    allowed,
                    contrast,
                    budget=budget,
                ),
                stats=stats,
                targets=targets,
            )
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1245_learned_action_router.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1245_learned_action_router.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1245_learned_action_router_v1',
        'summary': finalize_stats(stats),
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
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
