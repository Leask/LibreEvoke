#!/usr/bin/env python3
"""M1313 context separability audit for M1309 oracle movement.

M1311/M1312 ruled out post-hoc source selectors and global atom priors over
the current movement family.  M1313 asks whether richer query-local context
features expose the missing move/harm signal before any native replay.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from replay_m1225_cub_specific_atom_native import mean_cub_delta
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1310_query_delta_oracle_ranker import DEFAULT_RISK_DATASETS
from train_m1310_query_delta_oracle_ranker import fold_rows
from train_m1310_query_delta_oracle_ranker import parse_floats
from train_m1311_two_stage_query_delta_oracle import chosen_variant
from train_m1311_two_stage_query_delta_oracle import group_by_query
from train_m1311_two_stage_query_delta_oracle import query_features

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1313_context_oracle_separability_v1')
DEFAULT_SMOKE_DATASETS = 'cqadupstack,scidocs,webis-touche2020'
EPSILON = 1.0e-12
LABELS = ('oracle_move', 'safe_gain', 'rank_harm')
FEATURE_GROUPS = ('movement', 'action', 'support', 'all_context')
SUPPORT_KEYS = (
    'top100_doc_share',
    'top100_impact_sum',
    'boundary95_100_doc_share',
    'boundary95_100_impact_sum',
    'tail100_256_doc_share',
    'tail100_256_impact_sum',
    'top256_doc_share',
    'top256_impact_sum',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1313 context separability.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_SMOKE_DATASETS)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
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
    parser.add_argument('--modes', default='signed_sum,mean_teacher')
    parser.add_argument('--scales', default='0.5,0.75,1.0')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def key_for(example: dict[str, Any]) -> str:
    return f'{example["dataset"]}:{example["query_id"]}'


def values_stats(prefix: str, values: list[float]) -> dict[str, float]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {
            f'{prefix}_max': 0.0,
            f'{prefix}_mean': 0.0,
            f'{prefix}_min': 0.0,
            f'{prefix}_std': 0.0,
            f'{prefix}_sum': 0.0,
        }
    return {
        f'{prefix}_max': max(clean),
        f'{prefix}_mean': sum(clean) / len(clean),
        f'{prefix}_min': min(clean),
        f'{prefix}_std': float(np.std(np.array(clean, dtype=np.float64))),
        f'{prefix}_sum': sum(clean),
    }


def action_feature_rows(
    example: dict[str, Any],
    allowed: set[int],
) -> dict[str, Any]:
    action_atoms: dict[str, set[int]] = {}
    features: dict[str, float] = {}
    for action in ACTION_NAMES:
        rows = [
            row for row in example['query_delta_rows'].get(action, [])
            if int(row['atom_id']) in allowed
            and row.get('kind') == 'added'
        ]
        rows = sorted(
            rows,
            key=lambda row: (-abs(float(row.get('delta', 0.0))), int(row['atom_id'])),
        )[:8]
        atoms = {int(row['atom_id']) for row in rows}
        deltas = [float(row.get('delta', 0.0)) for row in rows]
        abs_deltas = [abs(value) for value in deltas]
        action_atoms[action] = atoms
        features[f'action_{action}_count'] = float(len(rows))
        features[f'action_{action}_positive_delta_count'] = float(
            sum(1 for value in deltas if value > 0.0)
        )
        features[f'action_{action}_negative_delta_count'] = float(
            sum(1 for value in deltas if value < 0.0)
        )
        features.update(values_stats(f'action_{action}_delta', deltas))
        features.update(values_stats(f'action_{action}_abs_delta', abs_deltas))
    union = set().union(*action_atoms.values()) if action_atoms else set()
    features['action_union_count'] = float(len(union))
    for left in ACTION_NAMES:
        for right in ACTION_NAMES:
            if left >= right:
                continue
            intersection = action_atoms[left] & action_atoms[right]
            denominator = len(action_atoms[left] | action_atoms[right]) or 1
            features[f'action_{left}_{right}_jaccard'] = (
                len(intersection) / denominator
            )
            features[f'action_{left}_{right}_overlap'] = float(len(intersection))
    return {
        'atoms': union,
        'features': features,
    }


def support_context_features(
    query_key: str,
    atoms: set[int],
    support_maps: dict[str, dict[int, dict[str, float]]],
) -> dict[str, float]:
    support = support_maps.get(query_key, {})
    features: dict[str, float] = {
        'support_atom_count': float(len(atoms)),
    }
    for key in SUPPORT_KEYS:
        values = [
            float(support.get(atom_id, {}).get(key, 0.0))
            for atom_id in atoms
        ]
        features.update(values_stats(f'support_{key}', values))
    return features


def contrast_features(
    atoms: set[int],
    contrast: dict[int, dict[str, float]],
) -> dict[str, float]:
    features: dict[str, float] = {}
    for key in (
        'positive_count',
        'negative_count',
        'contrast_abs',
        'contrast_ratio',
    ):
        values = [float(contrast.get(atom_id, {}).get(key, 0.0)) for atom_id in atoms]
        features.update(values_stats(f'contrast_{key}', values))
    return features


def all_safe(delta: dict[str, float]) -> bool:
    return all(float(delta[key]) >= -EPSILON for key in METRIC_KEYS)


def utility(delta: dict[str, float]) -> float:
    return sum(float(delta[key]) for key in METRIC_KEYS)


def row_for_variant(rows: list[dict[str, Any]], variant: str) -> dict[str, Any] | None:
    for row in rows:
        if row['variant'] == variant:
            return row
    return None


def build_feature_rows(
    *,
    candidate_rows: list[dict[str, Any]],
    contrast_by_heldout: dict[str, dict[int, dict[str, float]]],
    example_by_query: dict[str, dict[str, Any]],
    support_maps: dict[str, dict[int, dict[str, float]]],
) -> list[dict[str, Any]]:
    out = []
    for query_id, rows in group_by_query(candidate_rows).items():
        example = example_by_query[query_id]
        heldout = str(rows[0]['heldout_dataset'])
        contrast = contrast_by_heldout[heldout]
        allowed = allowed_atoms(contrast)
        action = action_feature_rows(example, allowed)
        movement = query_features(rows)
        support = support_context_features(query_id, action['atoms'], support_maps)
        contrast_row = contrast_features(action['atoms'], contrast)
        signed = row_for_variant(rows, 'signed_sum_s1')
        signed_delta = signed['delta'] if signed else {key: 0.0 for key in METRIC_KEYS}
        chosen = chosen_variant(rows)
        labels = {
            'oracle_move': chosen != 'baseline',
            'rank_harm': not all_safe(signed_delta),
            'safe_gain': all_safe(signed_delta) and utility(signed_delta) > EPSILON,
        }
        out.append({
            'dataset': example['dataset'],
            'features': {
                'all_context': movement | action['features'] | support | contrast_row,
                'action': action['features'],
                'movement': movement,
                'support': support | contrast_row,
            },
            'labels': labels,
            'query_id': query_id,
        })
    return out


def feature_names(rows: list[dict[str, Any]], group: str) -> list[str]:
    return sorted({
        name
        for row in rows
        for name in row['features'][group]
    })


def matrix(rows: list[dict[str, Any]], group: str, names: list[str]) -> np.ndarray:
    return np.array([
        [finite(row['features'][group].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def fit_predict(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    group: str,
    label: str,
) -> list[float]:
    y = np.array([int(row['labels'][label]) for row in train_rows])
    if len(set(y.tolist())) < 2:
        return [float(y[0]) if len(y) else 0.0 for _row in test_rows]
    names = feature_names(train_rows, group)
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=2000,
            random_state=1313,
        ),
    )
    model.fit(matrix(train_rows, group, names), y)
    probabilities = model.predict_proba(matrix(test_rows, group, names))
    classes = list(model[-1].classes_)
    if 1 not in classes:
        return [0.0 for _row in test_rows]
    return [float(row[classes.index(1)]) for row in probabilities]


def auc_or_none(labels: list[bool], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score([int(label) for label in labels], scores))


def summarize_predictions(
    rows: list[dict[str, Any]],
    scores: list[float],
    *,
    label: str,
) -> dict[str, Any]:
    labels = [bool(row['labels'][label]) for row in rows]
    auc = auc_or_none(labels, scores)
    predicted = [score >= 0.5 for score in scores]
    return {
        'auc': auc,
        'balanced_accuracy_0p5': float(
            balanced_accuracy_score([int(x) for x in labels], [int(x) for x in predicted])
        ) if len(set(labels)) > 1 else None,
        'positive_share': sum(labels) / len(labels) if labels else 0.0,
        'query_count': len(labels),
    }


def format_score(value: float | None) -> str:
    return 'NA' if value is None else f'{value:.4f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1313 Context Oracle Separability',
        '',
        'M1313 tests whether action/support context can make M1309',
        'oracle movement and signed-sum harm observable before replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## LODO Separability',
        '',
        '| Label | FeatureGroup | AUC | BalancedAcc@0.5 | PositiveShare |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    for label in LABELS:
        for group in FEATURE_GROUPS:
            row = payload['summary'][label][group]
            lines.append(
                f"| `{label}` | `{group}` | {format_score(row['auc'])} | "
                f"{format_score(row['balanced_accuracy_0p5'])} | "
                f"{row['positive_share']:.4f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    move_auc = payload['summary']['oracle_move']['all_context']['auc']
    harm_auc = payload['summary']['rank_harm']['all_context']['auc']
    safe_auc = payload['summary']['safe_gain']['all_context']['auc']
    if move_auc and harm_auc and move_auc >= 0.65 and harm_auc >= 0.65:
        return (
            'Context features expose enough move/harm signal for a bounded '
            'source-construction replay.'
        )
    if safe_auc and safe_auc >= 0.65:
        return (
            'Safe-gain is partially observable, but move/harm separation is '
            'not clean enough.  Build a source only if it uses safe-gain as a '
            'positive objective and keeps hard abstain pressure.'
        )
    return (
        'Action/support context does not expose a strong deployable split.  '
        'Do not replay this feature family without changing the source or '
        'teacher construction.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    modes = parse_csv(args.modes)
    scales = parse_floats(args.scales)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
        candidate_rows = []
        contrast_by_heldout = {}
        for heldout in datasets:
            rows = fold_rows(
                conn,
                args=args,
                dataset_rows=dataset_rows,
                heldout=heldout,
                modes=modes,
                scales=scales,
            )
            for row in rows:
                row['heldout_dataset'] = heldout
            candidate_rows.extend(rows)
            train_sets = [
                row for row in dataset_rows
                if row['dataset'] != heldout
            ]
            train_atoms = [
                row for dataset_row in train_sets for row in dataset_row['atom_rows']
            ]
            contrast_by_heldout[heldout] = atom_contrast(train_atoms)
    example_by_query = {
        key_for(example): example
        for dataset_row in dataset_rows
        for example in dataset_row['examples']
    }
    rows = build_feature_rows(
        candidate_rows=candidate_rows,
        contrast_by_heldout=contrast_by_heldout,
        example_by_query=example_by_query,
        support_maps=support_maps,
    )
    predictions = {
        label: {group: [] for group in FEATURE_GROUPS}
        for label in LABELS
    }
    row_order = {label: {group: [] for group in FEATURE_GROUPS} for label in LABELS}
    folds = []
    for heldout in datasets:
        train_rows = [row for row in rows if row['dataset'] != heldout]
        test_rows = [row for row in rows if row['dataset'] == heldout]
        fold = {'heldout_dataset': heldout, 'query_count': len(test_rows)}
        for label in LABELS:
            for group in FEATURE_GROUPS:
                scores = fit_predict(
                    train_rows,
                    test_rows,
                    group=group,
                    label=label,
                )
                predictions[label][group].extend(scores)
                row_order[label][group].extend(test_rows)
                fold[f'{label}_{group}'] = summarize_predictions(
                    test_rows,
                    scores,
                    label=label,
                )
        folds.append(fold)
    summary = {
        label: {
            group: summarize_predictions(
                row_order[label][group],
                predictions[label][group],
                label=label,
            )
            for group in FEATURE_GROUPS
        }
        for label in LABELS
    }
    output_json = args.output_json or args.output_root / 'm1313_separability.json'
    output_md = args.output_md or args.output_root / 'm1313_separability.md'
    payload = {
        'config': {
            'datasets': datasets,
            'limit_queries': args.limit_queries,
            'modes': modes,
            'scales': list(scales),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_count': len(rows),
        'schema': 'm1313_context_oracle_separability_v1',
        'summary': summary,
    }
    payload['interpretation'] = interpret(payload)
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
