#!/usr/bin/env python3
"""M1243 learned variable-budget predictor.

M1241 proved oracle variable budgets are valuable.  M1242 showed simple
qrels-free score-curve rules are too weak.  M1243 tests a learned deployable
budget predictor with leave-one-dataset-out validation.

The predictor chooses only the per-query budget.  Atom ordering remains the
existing source_abs ordering.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1228_native_rank_context_observability import build_native_feature_map
from audit_m1241_oracle_variable_budget_upper_bound import select_by_budget
from audit_m1241_oracle_variable_budget_upper_bound import update_policy_stats
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1243_learned_variable_budget_predictor_v1')
FEATURE_GROUPS = ('curve_only', 'curve_native')
MAX_BUDGET = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit learned variable-budget predictor.',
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


def key_for(dataset: str, query_id: str) -> str:
    return f'{dataset}:{query_id}'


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


def source_curve_features(atom_rows: list[dict[str, Any]]) -> dict[str, float]:
    scores = sorted(
        [score_rule(row, 'source_abs') for row in atom_rows if row],
        reverse=True,
    )
    positives = [score for score in scores if score > 0.0]
    top = positives[:MAX_BUDGET]
    total = sum(top)
    features: dict[str, float] = {
        'candidate_count': float(len(atom_rows)),
        'positive_score_count': float(len(positives)),
        'top16_score_sum': total,
    }
    for idx in range(MAX_BUDGET):
        value = top[idx] if idx < len(top) else 0.0
        prev = top[idx - 1] if idx > 0 and idx - 1 < len(top) else value
        features[f'score_{idx + 1}'] = value
        features[f'norm_score_{idx + 1}'] = (
            value / top[0] if top and top[0] > 0.0 else 0.0
        )
        features[f'gap_{idx + 1}'] = max(prev - value, 0.0)
    cumulative = 0.0
    for idx, value in enumerate(top, start=1):
        cumulative += value
        features[f'cum_share_{idx}'] = cumulative / total if total else 0.0
    return features


def build_atom_rows_by_query(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
) -> dict[str, list[dict[str, Any]]]:
    rows = candidate_rows(examples, allowed, contrast)
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(key_for(row['dataset'], row['query_id']), []).append(row)
    return out


def query_rows(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    native_features: dict[str, dict[str, float]],
    *,
    group: str,
) -> list[dict[str, Any]]:
    targets, harms = target_harm_by_examples(examples, allowed)
    by_query = build_atom_rows_by_query(examples, allowed, contrast)
    rows = []
    for example in examples:
        key = key_for(example['dataset'], example['query_id'])
        target = targets.get(key, set())
        harm = harms.get(key, set())
        safe_count = len(target - harm)
        atom_rows = by_query.get(key, [])
        features = source_curve_features(atom_rows)
        if group == 'curve_native':
            features.update({
                f'native_{name}': float(value)
                for name, value in native_features.get(key, {}).items()
            })
        features['bias'] = 1.0
        rows.append({
            'dataset': example['dataset'],
            'features': features,
            'query_id': example['query_id'],
            'safe_count': safe_count,
            'target': target,
            'harm': harm,
        })
    return rows


def make_presence_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1243,
        ),
    )


def make_count_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestRegressor(
            max_depth=6,
            min_samples_leaf=4,
            n_estimators=200,
            random_state=1243,
        ),
    )


def train_predict(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> tuple[list[float], list[float], dict[str, Any]]:
    names = feature_names(train_rows)
    x_train = feature_matrix(train_rows, names)
    x_test = feature_matrix(test_rows, names)
    y_presence = np.array([int(row['safe_count'] > 0) for row in train_rows])
    y_count = np.array([float(row['safe_count']) for row in train_rows])
    if len(set(y_presence.tolist())) < 2:
        presence_scores = [
            float(y_presence.mean()) if len(y_presence) else 0.0
            for _row in test_rows
        ]
        presence_info = {'presence_reason': 'single_class_train'}
    else:
        presence_model = make_presence_model()
        presence_model.fit(x_train, y_presence)
        presence_scores = presence_model.predict_proba(x_test)[:, 1].tolist()
        labels = [int(row['safe_count'] > 0) for row in test_rows]
        try:
            auc = roc_auc_score(labels, presence_scores)
        except ValueError:
            auc = math.nan
        presence_info = {'presence_auc': auc, 'presence_reason': 'fit'}
    count_model = make_count_model()
    count_model.fit(x_train, y_count)
    count_scores = count_model.predict(x_test).tolist()
    count_labels = [float(row['safe_count']) for row in test_rows]
    info = {
        **presence_info,
        'count_mae': mean_absolute_error(count_labels, count_scores),
        'feature_count': len(names),
        'train_positive_rate': float(y_presence.mean()) if len(y_presence) else 0.0,
    }
    return presence_scores, count_scores, info


def budget_maps(
    rows: list[dict[str, Any]],
    presence_scores: list[float],
    count_scores: list[float],
    *,
    train_positive_rate: float,
) -> dict[str, dict[str, int]]:
    threshold = sorted(presence_scores, reverse=True)
    if threshold:
        keep = max(1, int(round(len(threshold) * train_positive_rate)))
        presence_threshold = threshold[min(keep - 1, len(threshold) - 1)]
    else:
        presence_threshold = 1.0
    maps: dict[str, dict[str, int]] = {
        'learned_count_round': {},
        'learned_count_plus1': {},
        'learned_count_x2': {},
        'learned_presence_top8': {},
        'learned_presence_count_plus1': {},
    }
    for row, presence, count in zip(
        rows,
        presence_scores,
        count_scores,
        strict=True,
    ):
        key = key_for(row['dataset'], row['query_id'])
        rounded = max(0, min(MAX_BUDGET, int(round(count))))
        present = presence >= presence_threshold
        maps['learned_count_round'][key] = rounded
        maps['learned_count_plus1'][key] = min(MAX_BUDGET, rounded + 1)
        maps['learned_count_x2'][key] = min(MAX_BUDGET, rounded * 2)
        maps['learned_presence_top8'][key] = 8 if present else 0
        maps['learned_presence_count_plus1'][key] = (
            min(MAX_BUDGET, rounded + 1) if present else 0
        )
    return maps


def evaluate_budget_maps(
    atom_rows: list[dict[str, Any]],
    *,
    maps: dict[str, dict[str, int]],
    harms: dict[str, set[int]],
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    scores = [score_rule(row, 'source_abs') for row in atom_rows]
    for name, budgets in maps.items():
        selected = select_by_budget(atom_rows, scores, budgets)
        update_policy_stats(
            harms=harms,
            name=name,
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
        '# M1243 Learned Variable-Budget Predictor',
        '',
        'M1243 predicts query-level atom budget from source score-curve',
        'features with LODO validation.',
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
    lines.append('| Dataset | Group | PresenceAUC | CountMAE |')
    lines.append('| --- | --- | ---: | ---: |')
    for fold in payload['folds']:
        for group, info in fold['groups'].items():
            lines.append(
                f'| `{fold["heldout_dataset"]}` | `{group}` | '
                f'{float(info.get("presence_auc", 0.0)):.4f} | '
                f'{float(info.get("count_mae", 0.0)):.4f} |'
            )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    baseline = payload['summary'].get('fixed_top8', {})
    base_gap = (
        float(baseline.get('precision', 0.0))
        - float(baseline.get('harm_precision', 0.0))
    )
    base_recall = float(baseline.get('target_recall', 0.0))
    best_name = ''
    best_gap_gain = 0.0
    for name, row in payload['summary'].items():
        if name == 'fixed_top8':
            continue
        gap = float(row['precision']) - float(row['harm_precision'])
        recall = float(row['target_recall'])
        gap_gain = gap - base_gap
        if gap_gain > best_gap_gain and recall >= base_recall - 0.05:
            best_gap_gain = gap_gain
            best_name = name
    if best_name:
        return (
            f'{best_name} improves gap while preserving recall.  This learned '
            'budget line should move to full shared15/native replay.'
        )
    return (
        'The learned budget predictor does not recover M1241 oracle behavior. '
        'Do not train this shape deeper without stronger supervision/features.'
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
        label_allowed = allowed_atoms(contrast)
        atom_rows = candidate_rows(test_examples, label_allowed, contrast)
        targets, harms = target_harm_by_examples(test_examples, label_allowed)
        fixed_maps = {
            'fixed_top8': {key: 8 for key in targets},
        }
        evaluate_budget_maps(
            atom_rows,
            harms=harms,
            maps=fixed_maps,
            stats=stats,
            targets=targets,
        )
        fold = {
            'groups': {},
            'heldout_dataset': heldout,
            'query_count': len(test_examples),
        }
        for group in FEATURE_GROUPS:
            train_group = query_rows(
                train_examples,
                label_allowed,
                contrast,
                native_features,
                group=group,
            )
            test_group = query_rows(
                test_examples,
                label_allowed,
                contrast,
                native_features,
                group=group,
            )
            presence, counts, info = train_predict(train_group, test_group)
            maps = budget_maps(
                test_group,
                presence,
                counts,
                train_positive_rate=float(info.get('train_positive_rate', 0.0)),
            )
            maps = {f'{group}_{name}': budgets for name, budgets in maps.items()}
            evaluate_budget_maps(
                atom_rows,
                harms=harms,
                maps=maps,
                stats=stats,
                targets=targets,
            )
            fold['groups'][group] = info
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1243_learned_variable_budget_predictor.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1243_learned_variable_budget_predictor.md'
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
        'schema': 'm1243_learned_variable_budget_predictor_v1',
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
