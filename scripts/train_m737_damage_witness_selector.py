#!/usr/bin/env python3
"""Train M737 damage-witness bundle selector.

M736 found oracle productive bundles, but the deployable model bundle selector
still admitted O@100/O@256 damage.  M737 adds a bounded audit layer: train
productive and damage classifiers from native replay labels, using only
pre-replay bundle/model features, then filter model-selected bundles on
holdout.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import train_m733a_source_aware_fixed_delta_canary as m733a


DEFAULT_INPUT_ROWS = Path(
    'runs/m736c_expanded_bundle_replay_v1/m736a_rows.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m737_damage_witness_selector_v1')
DEFAULT_ROOT_JSON = Path('ii42-m737-damage-witness-selector.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m737-damage-witness-selector-report.md')
DEFAULT_ROOT_ROWS = Path('ii42-m737-selected-bundle-rows.jsonl')

FEATURE_PREFIXES = (
    'bundle_',
    'm734_',
    'proposal_',
    'score_',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M737 damage-witness bundle selector.',
    )
    parser.add_argument('--input-rows', type=Path, default=DEFAULT_INPUT_ROWS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--output-rows', type=Path)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    parser.add_argument('--root-rows', type=Path, default=DEFAULT_ROOT_ROWS)
    parser.add_argument('--min-train-selected', type=int, default=3)
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def label_damage(row: dict[str, Any]) -> bool:
    labels = row['bundle_labels']
    return (
        not bool(labels.get('dense_safe', False))
        or not bool(labels.get('cub_safe', False))
    )


def label_productive(row: dict[str, Any]) -> bool:
    return bool(row['bundle_labels'].get('productive_bundle', False))


def logistic(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def proposal_score_features(row: dict[str, Any]) -> dict[str, float]:
    scores = row.get('bundle_proposal', {}).get('model_scores') or []
    result: dict[str, float] = {
        'proposal_candidate_rows': float(
            row.get('bundle_proposal', {}).get('candidate_rows', 0),
        ),
        'proposal_teacher_label_used': float(
            bool(row.get('bundle_proposal', {}).get('teacher_label_used')),
        ),
        'score_count': float(len(scores)),
    }
    for name in ('safe_score', 'productive_score', 'danger_score', 'utility'):
        values = [float(score.get(name, 0.0)) for score in scores]
        result[f'score_{name}_max'] = max(values, default=0.0)
        result[f'score_{name}_mean'] = mean(values)
        result[f'score_{name}_min'] = min(values, default=0.0)
    if scores:
        utilities = [float(score.get('utility', 0.0)) for score in scores]
        result['score_utility_gap'] = max(utilities) - min(utilities)
    else:
        result['score_utility_gap'] = 0.0
    return result


def row_features(row: dict[str, Any]) -> dict[str, float]:
    features = {}
    for name, value in row.get('features', {}).items():
        if isinstance(value, int | float):
            features[name] = float(value)
    features.update(proposal_score_features(row))
    features.update({
        'bundle_atom_count': float(len(row.get('selected_atom_ids', []))),
        'bundle_atom_id_max': float(max(row.get('selected_atom_ids', [0]))),
        'bundle_atom_id_mean': mean([
            float(atom_id) for atom_id in row.get('selected_atom_ids', [])
        ]),
        'bundle_atom_id_min': float(min(row.get('selected_atom_ids', [0]))),
        'bundle_policy_model': float(row.get('policy') == 'model_productive_bundle'),
        'bundle_policy_oracle': float(row.get('policy', '').startswith('oracle_')),
    })
    return {
        name: float(value)
        for name, value in features.items()
        if name.startswith(FEATURE_PREFIXES)
    }


def feature_names(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    names = sorted({
        name
        for row in rows
        for name in row_features(row)
    })
    return tuple(names)


def matrix(rows: list[dict[str, Any]], names: tuple[str, ...]) -> np.ndarray:
    values = np.asarray([
        [row_features(row).get(name, 0.0) for name in names]
        for row in rows
    ], dtype=np.float64)
    return np.nan_to_num(values, neginf=-1.0e6, posinf=1.0e6)


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if int((labels == 1).sum()) == 0 or int((labels == 0).sum()) == 0:
        return 0.5
    return float(roc_auc_score(labels, scores))


def train_binary_model(
    rows: list[dict[str, Any]],
    *,
    label_name: str,
    names: tuple[str, ...],
) -> dict[str, Any]:
    labels = np.asarray([
        int(label_productive(row) if label_name == 'productive' else label_damage(row))
        for row in rows
    ], dtype=np.int64)
    if len(set(labels.tolist())) < 2:
        return {'trained': False, 'reason': 'single_class'}
    scaler = StandardScaler()
    x_train = scaler.fit_transform(matrix(rows, names))
    classifier = LogisticRegression(
        C=0.5,
        class_weight='balanced',
        max_iter=1000,
        random_state=737,
    )
    classifier.fit(x_train, labels)
    scores = classifier.predict_proba(x_train)[:, 1]
    return {
        'auc': safe_auc(labels, scores),
        'feature_names': names,
        'intercept': float(classifier.intercept_[0]),
        'positive_rows': int((labels == 1).sum()),
        'row_count': int(labels.shape[0]),
        'scaler_mean': [float(value) for value in scaler.mean_],
        'scaler_scale': [float(value) for value in scaler.scale_],
        'trained': True,
        'weights': [float(value) for value in classifier.coef_[0]],
    }


def model_score(
    model: dict[str, Any],
    row: dict[str, Any],
) -> float:
    total = float(model['intercept'])
    features = row_features(row)
    for idx, name in enumerate(model['feature_names']):
        scale = float(model['scaler_scale'][idx])
        if scale == 0.0:
            scale = 1.0
        value = (
            float(features.get(name, 0.0))
            - float(model['scaler_mean'][idx])
        ) / scale
        total += value * float(model['weights'][idx])
    return logistic(total)


def score_rows(
    rows: list[dict[str, Any]],
    *,
    damage_model: dict[str, Any],
    productive_model: dict[str, Any],
) -> list[dict[str, Any]]:
    scored = []
    for row in rows:
        enriched = dict(row)
        productive = model_score(productive_model, row)
        damage = model_score(damage_model, row)
        enriched['m737_scores'] = {
            'damage_score': damage,
            'productive_score': productive,
            'utility': productive - damage,
        }
        scored.append(enriched)
    return scored


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'rows': 0}
    summary: dict[str, Any] = {
        'damage_rows': sum(int(label_damage(row)) for row in rows),
        'productive_rows': sum(int(label_productive(row)) for row in rows),
        'rows': len(rows),
    }
    for key in m733a.METRIC_KEYS:
        summary[f'd_{key}'] = mean([
            float(row['metric_delta'][key]) for row in rows
        ])
    for key in ('dense_overlap_at_100', 'dense_overlap_at_256'):
        summary[f'd_{key}'] = mean([
            float(row['dense_delta'][key]) for row in rows
        ])
    summary['damage_rate'] = summary['damage_rows'] / len(rows)
    summary['productive_rate'] = summary['productive_rows'] / len(rows)
    return summary


def gate_pass(summary: dict[str, Any]) -> bool:
    return (
        summary.get('rows', 0) > 0
        and summary.get('d_recall_at_100', 0.0) >= -1.0e-12
        and summary.get('d_map_at_100', 0.0) >= -1.0e-12
        and summary.get('d_ndcg_at_10', 0.0) >= -1.0e-6
        and summary.get('d_mrr_at_20', 0.0) >= -1.0e-6
        and summary.get('d_candidate_upper_bound', 0.0) >= -1.0e-12
        and summary.get('d_dense_overlap_at_100', 0.0) >= -1.0e-12
        and summary.get('d_dense_overlap_at_256', 0.0) >= -1.0e-6
    )


def select_with_thresholds(
    rows: list[dict[str, Any]],
    *,
    damage_threshold: float,
    productive_threshold: float,
) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if row['m737_scores']['productive_score'] >= productive_threshold
        and row['m737_scores']['damage_score'] <= damage_threshold
    ]


def choose_thresholds(
    rows: list[dict[str, Any]],
    *,
    min_selected: int,
) -> dict[str, Any]:
    productive_values = sorted({
        round(float(row['m737_scores']['productive_score']), 6)
        for row in rows
    })
    damage_values = sorted({
        round(float(row['m737_scores']['damage_score']), 6)
        for row in rows
    })
    candidates = []
    for prod_threshold in productive_values:
        for damage_threshold in damage_values:
            selected = select_with_thresholds(
                rows,
                damage_threshold=damage_threshold,
                productive_threshold=prod_threshold,
            )
            summary = summarize(selected)
            if len(selected) < min_selected:
                continue
            candidates.append({
                'damage_threshold': damage_threshold,
                'gate_pass': gate_pass(summary),
                'productive_threshold': prod_threshold,
                'selected_rows': len(selected),
                'summary': summary,
            })
    candidates.sort(
        key=lambda item: (
            int(item['gate_pass']),
            item['summary'].get('productive_rows', 0),
            item['summary'].get('d_map_at_100', 0.0),
            item['summary'].get('d_recall_at_100', 0.0),
            -item['summary'].get('damage_rows', 0),
        ),
        reverse=True,
    )
    if not candidates:
        return {
            'damage_threshold': 0.0,
            'gate_pass': False,
            'productive_threshold': 1.0,
            'selected_rows': 0,
            'summary': {'rows': 0},
        }
    return candidates[0]


def model_eval(
    rows: list[dict[str, Any]],
    *,
    damage_model: dict[str, Any],
    productive_model: dict[str, Any],
) -> dict[str, Any]:
    labels_productive = np.asarray([
        int(label_productive(row)) for row in rows
    ], dtype=np.int64)
    labels_damage = np.asarray([
        int(label_damage(row)) for row in rows
    ], dtype=np.int64)
    productive_scores = np.asarray([
        model_score(productive_model, row) for row in rows
    ], dtype=np.float64)
    damage_scores = np.asarray([
        model_score(damage_model, row) for row in rows
    ], dtype=np.float64)
    return {
        'damage_auc': safe_auc(labels_damage, damage_scores),
        'damage_positive_rows': int((labels_damage == 1).sum()),
        'productive_auc': safe_auc(labels_productive, productive_scores),
        'productive_positive_rows': int((labels_productive == 1).sum()),
        'row_count': len(rows),
    }


def interpretation(payload: dict[str, Any]) -> str:
    holdout = payload['holdout_selected_summary']
    if holdout.get('rows', 0) <= 0:
        return (
            'M737 selected no model holdout bundle.  The damage-witness '
            'selector is too conservative; redesign candidate generation.'
        )
    if holdout.get('productive_rows', 0) <= 0:
        return (
            'M737 removed damaging rows but did not keep productive holdout '
            'bundles.  Need stronger productive teacher features.'
        )
    if gate_pass(holdout):
        return (
            'M737 kept productive model holdout bundles and cleared the strict '
            'native gate.  Expand this selector to a larger shared15 slice.'
        )
    return (
        'M737 kept productive model holdout bundles but still failed the '
        'strict native gate.  More damage-witness features are required before '
        'expansion.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M737 Damage-Witness Selector',
        '',
        'M737 trains productive and damage classifiers from M736 bundle replay',
        'labels.  The selector is evaluated only on `model_productive_bundle`',
        'rows and uses pre-replay bundle/model features.',
        '',
        '## Model Audit',
        '',
        '| Split | Rows | Productive + | Damage + | Productive AUC | Damage AUC |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in (
        ('train', payload['train_eval']),
        ('holdout', payload['holdout_eval']),
    ):
        lines.append(
            f"| `{name}` | {row['row_count']} | "
            f"{row['productive_positive_rows']} | "
            f"{row['damage_positive_rows']} | "
            f"{row['productive_auc']:.6f} | "
            f"{row['damage_auc']:.6f} |"
        )
    lines.extend([
        '',
        '## Selected Bundle Summary',
        '',
        '| Split | Rows | Productive | Damage | dRecall | dMAP | dNDCG | '
        'dMRR | dCUB | dO@100 | dO@256 | Gate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ])
    for split, summary in (
        ('train', payload['train_selected_summary']),
        ('holdout', payload['holdout_selected_summary']),
    ):
        lines.append(
            f"| `{split}` | {summary.get('rows', 0)} | "
            f"{summary.get('productive_rows', 0)} | "
            f"{summary.get('damage_rows', 0)} | "
            f"{summary.get('d_recall_at_100', 0.0):+.6f} | "
            f"{summary.get('d_map_at_100', 0.0):+.6f} | "
            f"{summary.get('d_ndcg_at_10', 0.0):+.6f} | "
            f"{summary.get('d_mrr_at_20', 0.0):+.6f} | "
            f"{summary.get('d_candidate_upper_bound', 0.0):+.6f} | "
            f"{summary.get('d_dense_overlap_at_100', 0.0):+.6f} | "
            f"{summary.get('d_dense_overlap_at_256', 0.0):+.6f} | "
            f"{int(gate_pass(summary))} |"
        )
    lines.extend([
        '',
        '## Thresholds',
        '',
        f"- Productive threshold: `{payload['thresholds']['productive_threshold']}`",
        f"- Damage threshold: `{payload['thresholds']['damage_threshold']}`",
        '',
        '## Decision',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows = iter_jsonl(args.input_rows)
    train_rows = [row for row in rows if not bool(row['holdout'])]
    names = feature_names(train_rows)
    productive_model = train_binary_model(
        train_rows,
        label_name='productive',
        names=names,
    )
    damage_model = train_binary_model(
        train_rows,
        label_name='damage',
        names=names,
    )
    if not productive_model.get('trained') or not damage_model.get('trained'):
        raise RuntimeError('M737 requires both productive and damage models')
    model_rows = [
        row for row in rows
        if row.get('policy') == 'model_productive_bundle'
    ]
    scored = score_rows(
        model_rows,
        damage_model=damage_model,
        productive_model=productive_model,
    )
    scored_train = [row for row in scored if not bool(row['holdout'])]
    scored_holdout = [row for row in scored if bool(row['holdout'])]
    thresholds = choose_thresholds(
        scored_train,
        min_selected=args.min_train_selected,
    )
    selected_train = select_with_thresholds(
        scored_train,
        damage_threshold=float(thresholds['damage_threshold']),
        productive_threshold=float(thresholds['productive_threshold']),
    )
    selected_holdout = select_with_thresholds(
        scored_holdout,
        damage_threshold=float(thresholds['damage_threshold']),
        productive_threshold=float(thresholds['productive_threshold']),
    )
    output_json = args.output_json or args.output_root / 'm737_summary.json'
    output_md = args.output_md or args.output_root / 'm737_report.md'
    output_rows = args.output_rows or args.output_root / 'm737_selected_rows.jsonl'
    payload = {
        'config': {
            'input_rows': str(args.input_rows),
            'min_train_selected': args.min_train_selected,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'holdout_eval': model_eval(
            scored_holdout,
            damage_model=damage_model,
            productive_model=productive_model,
        ),
        'holdout_selected_summary': summarize(selected_holdout),
        'models': {
            'damage': damage_model,
            'productive': productive_model,
        },
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
            'root_rows': str(args.root_rows),
            'rows': str(output_rows),
        },
        'schema': 'm737_damage_witness_selector_v1',
        'thresholds': {
            'damage_threshold': float(thresholds['damage_threshold']),
            'productive_threshold': float(thresholds['productive_threshold']),
            'train_gate_pass': bool(thresholds['gate_pass']),
        },
        'train_eval': model_eval(
            scored_train,
            damage_model=damage_model,
            productive_model=productive_model,
        ),
        'train_selected_summary': summarize(selected_train),
    }
    payload['interpretation'] = interpretation(payload)
    write_jsonl(output_rows, selected_holdout)
    write_jsonl(args.root_rows, selected_holdout)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.root_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    render_markdown(args.root_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
