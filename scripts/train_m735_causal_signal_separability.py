#!/usr/bin/env python3
"""Train M735B atom-level causal signal separability models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


DEFAULT_INPUT_ROWS = Path('runs/m735a_causal_atom_replay_v1/m735a_rows.jsonl')
DEFAULT_OUTPUT_ROOT = Path('runs/m735b_causal_signal_separability_v1')
DEFAULT_ROOT_JSON = Path('ii42-m735b-causal-signal-separability.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m735b-causal-signal-separability-report.md')
LABEL_NAMES = ('safe_atom', 'productive_atom', 'danger_atom')


@dataclass(frozen=True)
class ModelRecord:
    feature_names: tuple[str, ...]
    intercept: float
    label: str
    scaler_mean: list[float]
    scaler_scale: list[float]
    surface: str
    threshold: float
    weights: list[float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M735B causal signal separability models.',
    )
    parser.add_argument('--input-rows', type=Path, default=DEFAULT_INPUT_ROWS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    parser.add_argument('--min-holdout-auc', type=float, default=0.75)
    parser.add_argument('--min-holdout-productive-tp', type=int, default=1)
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
                raise ValueError(f'{path}:{line_no}: expected object')
            rows.append(row)
    return rows


def surface_name(row: dict[str, Any]) -> str:
    return f"{row['policy']}_s{float(row['scale']):g}"


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {'combined': rows}
    for row in rows:
        grouped.setdefault(surface_name(row), []).append(row)
    return grouped


def feature_names(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    names = sorted({
        name
        for row in rows
        for name, value in row.get('features', {}).items()
        if isinstance(value, int | float)
    })
    return tuple(names)


def matrix(rows: list[dict[str, Any]], names: tuple[str, ...]) -> np.ndarray:
    values = np.asarray([
        [float(row.get('features', {}).get(name, 0.0)) for name in names]
        for row in rows
    ], dtype=np.float64)
    return np.nan_to_num(values, neginf=-1.0e6, posinf=1.0e6)


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if int((labels == 1).sum()) == 0 or int((labels == 0).sum()) == 0:
        return 0.5
    return float(roc_auc_score(labels, scores))


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    best = {
        'f05': -1.0,
        'precision': 0.0,
        'recall': 0.0,
        'threshold': 1.0,
    }
    for threshold in sorted(set(float(score) for score in scores), reverse=True):
        predicted = scores >= threshold
        tp = int(((labels == 1) & predicted).sum())
        fp = int(((labels == 0) & predicted).sum())
        fn = int(((labels == 1) & ~predicted).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        beta2 = 0.25
        f05 = (
            (1.0 + beta2) * precision * recall
            / (beta2 * precision + recall)
            if precision > 0.0 and recall > 0.0 else 0.0
        )
        if f05 > best['f05']:
            best = {
                'f05': f05,
                'precision': precision,
                'recall': recall,
                'threshold': threshold,
            }
    return best


def eval_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predicted = scores >= threshold
    tp = int(((labels == 1) & predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    predicted_count = int(predicted.sum())
    positive_count = int((labels == 1).sum())
    return {
        'auc': safe_auc(labels, scores),
        'false_negative': fn,
        'false_positive': fp,
        'positive_rows': positive_count,
        'predicted_positive_rows': predicted_count,
        'precision': tp / predicted_count if predicted_count else 0.0,
        'recall': tp / positive_count if positive_count else 0.0,
        'row_count': int(labels.shape[0]),
        'true_positive': tp,
    }


def train_model(
    rows: list[dict[str, Any]],
    *,
    label: str,
    surface: str,
) -> dict[str, Any]:
    train_rows = [row for row in rows if not bool(row['holdout'])]
    holdout_rows = [row for row in rows if bool(row['holdout'])]
    if not train_rows or not holdout_rows:
        return {
            'label': label,
            'reason': 'missing_train_or_holdout',
            'surface': surface,
            'trained': False,
        }
    names = feature_names(rows)
    y_train = np.asarray([
        int(bool(row['labels'].get(label, False))) for row in train_rows
    ], dtype=np.int64)
    y_holdout = np.asarray([
        int(bool(row['labels'].get(label, False))) for row in holdout_rows
    ], dtype=np.int64)
    if len(set(y_train.tolist())) < 2:
        return {
            'label': label,
            'reason': 'single_train_class',
            'surface': surface,
            'train_positive_rows': int((y_train == 1).sum()),
            'trained': False,
        }
    scaler = StandardScaler()
    x_train = scaler.fit_transform(matrix(train_rows, names))
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    x_holdout = (matrix(holdout_rows, names) - scaler.mean_) / scale
    classifier = LogisticRegression(
        C=0.5,
        class_weight='balanced',
        max_iter=1000,
        random_state=7352,
    )
    classifier.fit(x_train, y_train)
    train_scores = np.nan_to_num(classifier.predict_proba(x_train)[:, 1])
    holdout_scores = np.nan_to_num(classifier.predict_proba(x_holdout)[:, 1])
    threshold_stats = choose_threshold(y_train, train_scores)
    threshold = float(threshold_stats['threshold'])
    record = ModelRecord(
        feature_names=names,
        intercept=float(classifier.intercept_[0]),
        label=label,
        scaler_mean=[float(value) for value in scaler.mean_],
        scaler_scale=[float(value) for value in scaler.scale_],
        surface=surface,
        threshold=threshold,
        weights=[float(value) for value in classifier.coef_[0]],
    )
    return {
        'holdout': eval_scores(y_holdout, holdout_scores, threshold),
        'label': label,
        'model': record.__dict__,
        'surface': surface,
        'threshold_stats': threshold_stats,
        'train': eval_scores(y_train, train_scores, threshold),
        'trained': True,
    }


def best_for_label(
    models: list[dict[str, Any]],
    label: str,
    *,
    min_auc: float,
) -> dict[str, Any] | None:
    candidates = [
        model for model in models
        if model.get('trained')
        and model.get('label') == label
        and float(model['holdout']['auc']) >= min_auc
        and int(model['holdout']['true_positive']) > 0
        and float(model['holdout']['precision']) > 0.0
        and float(model['holdout']['recall']) > 0.0
    ]
    candidates.sort(
        key=lambda item: (
            item['holdout']['auc'],
            item['holdout']['precision'],
            item['holdout']['recall'],
        ),
        reverse=True,
    )
    return candidates[0] if candidates else None


def best_auc_for_label(models: list[dict[str, Any]], label: str) -> float:
    return max([
        float(model.get('holdout', {}).get('auc', 0.5))
        for model in models
        if model.get('trained') and model.get('label') == label
    ], default=0.5)


def interpretation(payload: dict[str, Any]) -> str:
    if payload['interface_ready']:
        return (
            'M735B found usable atom-level causal signal for safe, productive, '
            'and danger labels.  Proceed to M735C conservative utility.  '
            'Selected models may be global combined-policy models; this is '
            'allowed because it is not dataset-specific tuning.'
        )
    aucs = payload['best_holdout_auc_by_label']
    return (
        'M735B did not clear the atom-level causal separability gate.  Best '
        f"holdout AUCs: safe={aucs['safe_atom']:.6f}, "
        f"productive={aucs['productive_atom']:.6f}, "
        f"danger={aucs['danger_atom']:.6f}.  Do not train a utility model from "
        'this atom surface unless the teacher/interface is redesigned.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M735B Causal Signal Separability',
        '',
        'M735B trains small global logistic models over atom-level causal',
        'native replay rows.  It tests whether safe/productive/danger atom',
        'labels are learnable before any utility model or bundle smoke.',
        '',
        '## Model Summary',
        '',
        '| Surface | Label | Trained | Train AUC | Holdout AUC | Holdout + | '
        'Pred + | TP | Precision | Recall |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    for model in payload['models']:
        train = model.get('train', {})
        holdout = model.get('holdout', {})
        lines.append(
            f"| `{model['surface']}` | `{model['label']}` | "
            f"{int(bool(model.get('trained')))} | "
            f"{float(train.get('auc', 0.0)):.6f} | "
            f"{float(holdout.get('auc', 0.0)):.6f} | "
            f"{int(holdout.get('positive_rows', 0))} | "
            f"{int(holdout.get('predicted_positive_rows', 0))} | "
            f"{int(holdout.get('true_positive', 0))} | "
            f"{float(holdout.get('precision', 0.0)):.6f} | "
            f"{float(holdout.get('recall', 0.0)):.6f} |"
        )
    lines.extend([
        '',
        '## Selected Models',
        '',
        '```json',
        json.dumps(payload['selected_models'], indent=2),
        '```',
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
    models = []
    for surface, surface_rows in sorted(group_rows(rows).items()):
        for label in LABEL_NAMES:
            models.append(train_model(surface_rows, label=label, surface=surface))
    selected = {
        label: best_for_label(
            models,
            label,
            min_auc=args.min_holdout_auc,
        )
        for label in LABEL_NAMES
    }
    interface_ready = (
        selected['safe_atom'] is not None
        and selected['productive_atom'] is not None
        and selected['danger_atom'] is not None
        and selected['productive_atom']['holdout']['true_positive']
        >= args.min_holdout_productive_tp
    )
    output_json = args.output_json or args.output_root / 'm735b_summary.json'
    output_md = args.output_md or args.output_root / 'm735b_report.md'
    payload = {
        'best_holdout_auc_by_label': {
            label: best_auc_for_label(models, label)
            for label in LABEL_NAMES
        },
        'config': {
            'input_rows': str(args.input_rows),
            'min_holdout_auc': args.min_holdout_auc,
            'min_holdout_productive_tp': args.min_holdout_productive_tp,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'interface_ready': interface_ready,
        'models': models,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
        },
        'schema': 'm735b_causal_signal_separability_v1',
        'selected_models': selected,
    }
    payload['interpretation'] = interpretation(payload)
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
        'interface_ready': payload['interface_ready'],
        'interpretation': payload['interpretation'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
