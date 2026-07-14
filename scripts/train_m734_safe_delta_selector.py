#!/usr/bin/env python3
"""Train the M734B safe-delta separability canary.

M734B consumes M734A native replay rows and asks a narrow question: can a
global, inference-time selector separate hard-safe query-local posting deltas
from unsafe deltas?  It does not mutate the index and does not tune per
dataset.
"""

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


DEFAULT_INPUT_ROWS = Path(
    'runs/m734a_teacher_interface_audit_v1/m734a_rows.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m734b_safe_delta_separability_v1')
DEFAULT_ROOT_REPORT = Path('docs/research-reports/m0700-m0799/ii42-m734b-safe-delta-separability-report.md')
DEFAULT_ROOT_JSON = Path('ii42-m734b-safe-delta-separability.json')
MIN_HOLDOUT_AUC = 0.75
MIN_HOLDOUT_POSITIVES = 3
LABEL_NAMES = ('hard_safe', 'productive_safe')


@dataclass(frozen=True)
class TrainedModel:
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
        description='Train M734B safe-delta separability canary.',
    )
    parser.add_argument('--input-rows', type=Path, default=DEFAULT_INPUT_ROWS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_REPORT)
    parser.add_argument('--min-holdout-auc', type=float, default=MIN_HOLDOUT_AUC)
    parser.add_argument(
        '--min-holdout-positives',
        type=int,
        default=MIN_HOLDOUT_POSITIVES,
    )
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


def surface_name(row: dict[str, Any]) -> str:
    return f"{row['policy']}_s{float(row['scale']):g}"


def feature_names(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    names = sorted({
        name
        for row in rows
        for name, value in row.get('features', {}).items()
        if isinstance(value, int | float)
    })
    return tuple(names)


def row_matrix(
    rows: list[dict[str, Any]],
    names: tuple[str, ...],
) -> np.ndarray:
    matrix = np.asarray([
        [float(row.get('features', {}).get(name, 0.0)) for name in names]
        for row in rows
    ], dtype=np.float64)
    return np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)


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
        true_positive = int(((labels == 1) & predicted).sum())
        false_positive = int(((labels == 0) & predicted).sum())
        false_negative = int(((labels == 1) & ~predicted).sum())
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )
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


def eval_predictions(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predicted = scores >= threshold
    true_positive = int(((labels == 1) & predicted).sum())
    false_positive = int(((labels == 0) & predicted).sum())
    false_negative = int(((labels == 1) & ~predicted).sum())
    predicted_count = int(predicted.sum())
    positive_count = int((labels == 1).sum())
    return {
        'auc': safe_auc(labels, scores),
        'false_negative': false_negative,
        'false_positive': false_positive,
        'positive_rows': positive_count,
        'predicted_positive_rows': predicted_count,
        'precision': (
            true_positive / predicted_count if predicted_count else 0.0
        ),
        'recall': true_positive / positive_count if positive_count else 0.0,
        'row_count': int(labels.shape[0]),
        'true_positive': true_positive,
    }


def train_surface(
    rows: list[dict[str, Any]],
    *,
    label_name: str,
    surface: str,
) -> dict[str, Any]:
    names = feature_names(rows)
    train_rows = [row for row in rows if not bool(row['holdout'])]
    holdout_rows = [row for row in rows if bool(row['holdout'])]
    if not train_rows or not holdout_rows:
        return {
            'label': label_name,
            'reason': 'missing_train_or_holdout',
            'surface': surface,
            'trained': False,
        }
    y_train = np.asarray([
        int(bool(row['labels'].get(label_name, False)))
        for row in train_rows
    ], dtype=np.int64)
    y_holdout = np.asarray([
        int(bool(row['labels'].get(label_name, False)))
        for row in holdout_rows
    ], dtype=np.int64)
    if len(set(y_train.tolist())) < 2:
        return {
            'label': label_name,
            'reason': 'single_train_class',
            'surface': surface,
            'trained': False,
            'train_positive_rows': int((y_train == 1).sum()),
        }
    scaler = StandardScaler()
    x_train = scaler.fit_transform(row_matrix(train_rows, names))
    x_holdout = (row_matrix(holdout_rows, names) - scaler.mean_) / np.where(
        scaler.scale_ == 0.0,
        1.0,
        scaler.scale_,
    )
    model = LogisticRegression(
        C=0.5,
        class_weight='balanced',
        max_iter=1000,
        random_state=7342,
    )
    model.fit(x_train, y_train)
    train_scores = np.nan_to_num(model.predict_proba(x_train)[:, 1])
    holdout_scores = np.nan_to_num(model.predict_proba(x_holdout)[:, 1])
    threshold_stats = choose_threshold(y_train, train_scores)
    threshold = float(threshold_stats['threshold'])
    trained = TrainedModel(
        feature_names=names,
        intercept=float(model.intercept_[0]),
        label=label_name,
        scaler_mean=[float(value) for value in scaler.mean_],
        scaler_scale=[float(value) for value in scaler.scale_],
        surface=surface,
        threshold=threshold,
        weights=[float(value) for value in model.coef_[0]],
    )
    return {
        'holdout': eval_predictions(y_holdout, holdout_scores, threshold),
        'label': label_name,
        'model': trained.__dict__,
        'surface': surface,
        'threshold_stats': threshold_stats,
        'train': eval_predictions(y_train, train_scores, threshold),
        'trained': True,
    }


def selected_surfaces(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {'combined': rows}
    for row in rows:
        grouped.setdefault(surface_name(row), []).append(row)
    return grouped


def best_deployable_model(
    models: list[dict[str, Any]],
    *,
    min_holdout_auc: float,
    min_holdout_positives: int,
) -> dict[str, Any] | None:
    deployable = []
    for model in models:
        if not model.get('trained'):
            continue
        if model['surface'] == 'combined':
            continue
        holdout = model['holdout']
        if holdout['positive_rows'] < min_holdout_positives:
            continue
        if holdout['auc'] < min_holdout_auc:
            continue
        if holdout['true_positive'] <= 0:
            continue
        if holdout['precision'] <= 0.0 or holdout['recall'] <= 0.0:
            continue
        deployable.append(model)
    deployable.sort(
        key=lambda item: (
            item['holdout']['auc'],
            item['holdout']['precision'],
            item['holdout']['recall'],
        ),
        reverse=True,
    )
    return deployable[0] if deployable else None


def best_model_diagnostics(models: list[dict[str, Any]]) -> dict[str, Any]:
    trained = [model for model in models if model.get('trained')]
    if not trained:
        return {}
    best_auc = max(
        trained,
        key=lambda model: float(model.get('holdout', {}).get('auc', 0.5)),
    )
    best_tp = max(
        trained,
        key=lambda model: int(model.get('holdout', {}).get('true_positive', 0)),
    )

    def compact(model: dict[str, Any]) -> dict[str, Any]:
        holdout = model.get('holdout', {})
        return {
            'auc': float(holdout.get('auc', 0.5)),
            'label': model.get('label'),
            'precision': float(holdout.get('precision', 0.0)),
            'predicted_positive_rows': int(
                holdout.get('predicted_positive_rows', 0),
            ),
            'recall': float(holdout.get('recall', 0.0)),
            'surface': model.get('surface'),
            'true_positive': int(holdout.get('true_positive', 0)),
        }

    return {
        'best_auc_model': compact(best_auc),
        'best_tp_model': compact(best_tp),
    }


def interpretation(payload: dict[str, Any]) -> str:
    best = payload.get('best_deployable_model')
    if best:
        return (
            'M734B found a deployable safe-delta selector surface.  Proceed '
            'to M734C constrained delta smoke without changing thresholds.'
        )
    diagnostics = payload.get('diagnostics', {})
    best_auc = diagnostics.get('best_auc_model', {})
    best_tp = diagnostics.get('best_tp_model', {})
    return (
        'M734B did not clear the separability gate.  The best-AUC model was '
        f"`{best_auc.get('surface')}`/`{best_auc.get('label')}` with "
        f"AUC={float(best_auc.get('auc', 0.5)):.6f} but "
        f"TP={int(best_auc.get('true_positive', 0))}; the best-TP model was "
        f"`{best_tp.get('surface')}`/`{best_tp.get('label')}` with "
        f"TP={int(best_tp.get('true_positive', 0))} but "
        f"AUC={float(best_tp.get('auc', 0.5)):.6f}.  No single deployable "
        'surface clears both the AUC and actual holdout selection gates.  Do '
        'not start deep compiler training from this teacher/interface surface.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M734B Safe-Delta Separability Canary',
        '',
        'M734B trains only small global logistic selectors over M734A native',
        'delta rows.  It tests whether hard-safe deltas are predictable before',
        'any deeper compiler or broader replay.',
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
        '## Best Deployable Model',
        '',
        '```json',
        json.dumps(payload.get('best_deployable_model'), indent=2),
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
    for surface, surface_rows in sorted(selected_surfaces(rows).items()):
        for label_name in LABEL_NAMES:
            models.append(train_surface(
                surface_rows,
                label_name=label_name,
                surface=surface,
            ))
    best = best_deployable_model(
        models,
        min_holdout_auc=args.min_holdout_auc,
        min_holdout_positives=args.min_holdout_positives,
    )
    output_json = args.output_json or args.output_root / 'm734b_summary.json'
    output_md = args.output_md or args.output_root / 'm734b_report.md'
    payload = {
        'config': {
            'input_rows': str(args.input_rows),
            'min_holdout_auc': args.min_holdout_auc,
            'min_holdout_positives': args.min_holdout_positives,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'models': models,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
        },
        'schema': 'm734b_safe_delta_separability_v1',
    }
    payload['diagnostics'] = best_model_diagnostics(models)
    payload['best_deployable_model'] = best
    payload['interface_ready'] = best is not None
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
