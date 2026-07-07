#!/usr/bin/env python3
"""Analyze M688 head-risk admission gates from M687 counterfactual rows.

M688 is intentionally artifact-only. It does not retrain the atom compiler and
does not regenerate native candidate lists. Instead, it asks whether the M687
safe/unsafe counterfactual surface contains a better qrels-free admission
boundary once proposed top95 overlap is exposed as an inference feature.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import mean
from audit_m676_generated_posting_delta_feasibility import metric_delta
from train_m684_query_local_safe_selector import delta_row
from train_m684_query_local_safe_selector import metric_row
from train_m684_query_local_safe_selector import summarize_source_rows


DEFAULT_M687_SUMMARY = (
    Path('runs/m687_metric_aware_atom_gate_v1') / 'm687_summary.json'
)
DEFAULT_M687_COUNTERFACTUAL_ROWS = (
    Path('runs/m687_metric_aware_atom_gate_v1')
    / 'm687_counterfactual_rows.jsonl'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m688_head_risk_admission_gate_v1')


@dataclass(frozen=True)
class GateModel:
    classifier: Any
    feature_names: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    threshold: float
    threshold_stats: dict[str, Any]


@dataclass(frozen=True)
class RuleGate:
    score_threshold: float
    top95_floor: float
    threshold_stats: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Analyze M688 head-risk admission from M687 rows.',
    )
    parser.add_argument('--m687-summary', type=Path, default=DEFAULT_M687_SUMMARY)
    parser.add_argument(
        '--m687-counterfactual-rows',
        type=Path,
        default=DEFAULT_M687_COUNTERFACTUAL_ROWS,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top95-floor', type=float, default=0.997)
    parser.add_argument('--ndcg-floor', type=float, default=-5.0e-5)
    parser.add_argument('--mrr-floor', type=float, default=-5.0e-5)
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            rows.append(row)
    return rows


def load_rows(summary_path: Path, counterfactual_path: Path) -> list[dict[str, Any]]:
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    counterfactuals = {
        (str(row['dataset']), str(row['query_id'])): row
        for row in iter_jsonl(counterfactual_path)
    }
    rows = []
    for dataset in summary['dataset_rows']:
        for row in dataset['rows']:
            key = (str(row['dataset']), str(row['query_id']))
            counterfactual = counterfactuals.get(key)
            if counterfactual is None:
                raise ValueError(f'missing counterfactual row for {key}')
            copied = dict(row)
            copied['m687_gate_applied'] = bool(counterfactual['gate_applied'])
            copied['m687_gate_score'] = float(counterfactual['gate_score'])
            rows.append(copied)
    return rows


def log1p_nonnegative(value: float) -> float:
    return math.log1p(max(0.0, value))


def safe_ratio(numerator: float, denominator: float) -> float:
    if abs(denominator) < 1.0e-12:
        return 0.0
    return numerator / denominator


def derived_features(row: dict[str, Any]) -> dict[str, float]:
    base = {key: float(value) for key, value in row['features'].items()}
    atom_top95 = float(row['atom_delta_all'].get('top95_overlap', 1.0))
    gate_score = float(row.get('m687_gate_score', 0.0))
    selector_max = base.get('selector_score_max', 0.0)
    selector_mean = base.get('selector_score_mean', 0.0)
    fused_gap = base.get('fused_gap_95_101', 0.0)
    atom_abs_mean = base.get('atom_abs_mean', 0.0)
    atom_abs_max = base.get('atom_abs_max', 0.0)
    features = dict(base)
    features.update({
        'atom_top95_overlap': atom_top95,
        'atom_top95_loss': max(0.0, 1.0 - atom_top95),
        'atom_top95_pass_997': float(atom_top95 >= 0.997),
        'atom_top95_pass_999': float(atom_top95 >= 0.999),
        'fused_gap_95_101_log': log1p_nonnegative(fused_gap),
        'm687_gate_score': gate_score,
        'm687_gate_score_x_top95': gate_score * atom_top95,
        'selector_confidence_gap': selector_max - selector_mean,
        'selector_mean_to_max': safe_ratio(selector_mean, selector_max),
        'atom_abs_mean_to_max': safe_ratio(atom_abs_mean, atom_abs_max),
    })
    return features


def feature_names(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    names = set()
    for row in rows:
        names.update(derived_features(row))
    return tuple(sorted(names))


def matrix_for(
    rows: list[dict[str, Any]],
    names: tuple[str, ...],
) -> np.ndarray:
    return np.asarray([
        [float(derived_features(row).get(name, 0.0)) for name in names]
        for row in rows
    ], dtype=np.float64)


def labels_for(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(row['label']) for row in rows], dtype=np.int64)


def summarize_predictions(
    rows: list[dict[str, Any]],
    *,
    predictions: list[bool],
    source_name: str,
) -> dict[str, Any]:
    source_rows: dict[str, list[dict[str, Any]]] = {
        'baseline': [],
        'atom_delta_all': [],
        'm674': [],
        'm687_metric_gate': [],
        'metric_oracle': [],
        source_name: [],
    }
    for row, prediction in zip(rows, predictions, strict=True):
        source_rows['baseline'].append(row['baseline'])
        source_rows['atom_delta_all'].append(row['atom_delta_all'])
        source_rows['m674'].append(row['m674'])
        m687 = (
            dict(row['atom_delta_all'])
            if row['m687_gate_applied'] else dict(row['baseline'])
        )
        m687['gate_applied'] = row['m687_gate_applied']
        m687['gate_score'] = row['m687_gate_score']
        source_rows['m687_metric_gate'].append(m687)
        oracle = (
            dict(row['atom_delta_all'])
            if int(row['label']) else dict(row['baseline'])
        )
        oracle['gate_applied'] = bool(row['label'])
        oracle['gate_score'] = float(row['label'])
        source_rows['metric_oracle'].append(oracle)
        gated = dict(row['atom_delta_all']) if prediction else dict(row['baseline'])
        gated['gate_applied'] = bool(prediction)
        source_rows[source_name].append(gated)
    return summarize_source_rows(source_rows)


def split_rows(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    return [row for row in rows if row['split'] == split]


def surface_for(
    rows: list[dict[str, Any]],
    *,
    name: str,
    predictions: list[bool],
) -> dict[str, Any]:
    return summarize_predictions(rows, predictions=predictions, source_name=name)


def prediction_surface(
    rows: list[dict[str, Any]],
    *,
    name: str,
    predict: Any,
) -> dict[str, Any]:
    return surface_for(
        rows,
        name=name,
        predictions=[bool(predict(row)) for row in rows],
    )


def threshold_ok(
    row: dict[str, Any],
    *,
    mrr_floor: float,
    ndcg_floor: float,
    top95_floor: float,
) -> bool:
    summary = row['summary']
    delta = row['delta_vs_baseline']
    return (
        summary['mean_top95_overlap'] >= top95_floor
        and delta['candidate_upper_bound'] >= -1.0e-12
        and delta['recall_at_100'] >= 0.0
        and delta['map_at_100'] >= 0.0
        and delta['ndcg_at_10'] >= ndcg_floor
        and delta['mrr_at_20'] >= mrr_floor
    )


def threshold_objective(row: dict[str, Any]) -> float:
    delta = row['delta_vs_baseline']
    return (
        delta['recall_at_100']
        + delta['map_at_100']
        + delta['ndcg_at_10']
        + delta['mrr_at_20']
        + delta['candidate_upper_bound']
    )


def choose_threshold_from_train(
    rows: list[dict[str, Any]],
    scores: list[float],
    *,
    mrr_floor: float,
    ndcg_floor: float,
    source_name: str,
    top95_floor: float,
) -> tuple[float, dict[str, Any]]:
    candidates = threshold_candidates(scores)
    best = None
    for threshold in candidates:
        surface = surface_for(
            rows,
            name=source_name,
            predictions=[score >= threshold for score in scores],
        )
        result = surface['sources'][source_name]
        ok = threshold_ok(
            result,
            mrr_floor=mrr_floor,
            ndcg_floor=ndcg_floor,
            top95_floor=top95_floor,
        )
        objective = threshold_objective(result)
        key = (
            int(ok),
            objective,
            result['summary']['gate_apply_rate'],
        )
        if best is None or key > best[0]:
            best = (key, threshold, result)
    assert best is not None
    _, threshold, result = best
    return threshold, {
        'selected_ok': threshold_ok(
            result,
            mrr_floor=mrr_floor,
            ndcg_floor=ndcg_floor,
            top95_floor=top95_floor,
        ),
        'selected_train_delta': result['delta_vs_baseline'],
        'selected_train_summary': result['summary'],
        'threshold': threshold,
    }


def threshold_candidates(scores: list[float], *, bins: int = 101) -> list[float]:
    if not scores:
        return [0.0, 0.5, 1.0]
    quantiles = np.linspace(0.0, 1.0, bins)
    values = np.quantile(np.asarray(scores, dtype=np.float64), quantiles)
    return sorted({0.0, 0.5, 1.0, *[float(value) for value in values]})


def train_logistic_gate(
    train_rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    names: tuple[str, ...],
) -> GateModel:
    labels = labels_for(train_rows)
    matrix = matrix_for(train_rows, names)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    classifier = LogisticRegression(
        C=0.5,
        class_weight='balanced',
        max_iter=1000,
        random_state=688,
    )
    classifier.fit(scaled, labels)
    scores = classifier.predict_proba(scaled)[:, 1].tolist()
    threshold, stats = choose_threshold_from_train(
        train_rows,
        scores,
        mrr_floor=args.mrr_floor,
        ndcg_floor=args.ndcg_floor,
        source_name='m688_logistic_head_risk',
        top95_floor=args.top95_floor,
    )
    return GateModel(
        classifier=classifier,
        feature_names=names,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        threshold=threshold,
        threshold_stats=stats,
    )


def train_gbdt_gate(
    train_rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    names: tuple[str, ...],
) -> GateModel:
    labels = labels_for(train_rows)
    matrix = matrix_for(train_rows, names)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    classifier = HistGradientBoostingClassifier(
        l2_regularization=0.1,
        learning_rate=0.05,
        max_iter=80,
        max_leaf_nodes=8,
        random_state=688,
    )
    classifier.fit(scaled, labels)
    scores = classifier.predict_proba(scaled)[:, 1].tolist()
    threshold, stats = choose_threshold_from_train(
        train_rows,
        scores,
        mrr_floor=args.mrr_floor,
        ndcg_floor=args.ndcg_floor,
        source_name='m688_gbdt_head_risk',
        top95_floor=args.top95_floor,
    )
    return GateModel(
        classifier=classifier,
        feature_names=names,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        threshold=threshold,
        threshold_stats=stats,
    )


def gate_score(model: GateModel, row: dict[str, Any]) -> float:
    return gate_scores(model, [row])[0]


def gate_scores(model: GateModel, rows: list[dict[str, Any]]) -> list[float]:
    if not rows:
        return []
    matrix = matrix_for(rows, model.feature_names)
    scale = np.where(model.scaler_scale == 0.0, 1.0, model.scaler_scale)
    scaled = (matrix - model.scaler_mean) / scale
    return model.classifier.predict_proba(scaled)[:, 1].astype(float).tolist()


def gate_eval_stats(model: GateModel, rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = labels_for(rows)
    scores = gate_scores(model, rows)
    preds = [score >= model.threshold for score in scores]
    positive = int(labels.sum())
    predicted = int(sum(preds))
    true_positive = sum(
        1 for label, pred in zip(labels, preds, strict=True)
        if int(label) == 1 and pred
    )
    auc = (
        float(roc_auc_score(labels, scores))
        if len(set(labels.tolist())) > 1 else 0.5
    )
    return {
        'auc': auc,
        'positive_rows': positive,
        'precision': true_positive / predicted if predicted else 0.0,
        'predicted_positive_rows': predicted,
        'recall': true_positive / positive if positive else 0.0,
        'row_count': len(rows),
        'threshold': model.threshold,
        'threshold_stats': model.threshold_stats,
    }


def train_rule_gate(
    train_rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> RuleGate:
    scores = [float(row['m687_gate_score']) for row in train_rows]
    top95_values = [
        float(row['atom_delta_all'].get('top95_overlap', 1.0))
        for row in train_rows
    ]
    candidate_top95 = sorted(set(
        threshold_candidates(top95_values, bins=21)
        + [args.top95_floor, 0.999, 1.0],
    ))
    best = None
    for score_threshold in threshold_candidates(scores):
        for top95_floor in candidate_top95:
            predictions = [
                row['m687_gate_score'] >= score_threshold
                and row['atom_delta_all'].get('top95_overlap', 1.0) >= top95_floor
                for row in train_rows
            ]
            surface = surface_for(
                train_rows,
                name='m688_rule_top95_gate',
                predictions=predictions,
            )
            result = surface['sources']['m688_rule_top95_gate']
            ok = threshold_ok(
                result,
                mrr_floor=args.mrr_floor,
                ndcg_floor=args.ndcg_floor,
                top95_floor=args.top95_floor,
            )
            key = (
                int(ok),
                threshold_objective(result),
                result['summary']['gate_apply_rate'],
            )
            if best is None or key > best[0]:
                best = (key, score_threshold, top95_floor, result)
    assert best is not None
    _, score_threshold, top95_floor, result = best
    return RuleGate(
        score_threshold=score_threshold,
        top95_floor=top95_floor,
        threshold_stats={
            'score_threshold': score_threshold,
            'selected_ok': threshold_ok(
                result,
                mrr_floor=args.mrr_floor,
                ndcg_floor=args.ndcg_floor,
                top95_floor=args.top95_floor,
            ),
            'selected_train_delta': result['delta_vs_baseline'],
            'selected_train_summary': result['summary'],
            'top95_floor': top95_floor,
        },
    )


def rule_predict(model: RuleGate, row: dict[str, Any]) -> bool:
    return (
        row['m687_gate_score'] >= model.score_threshold
        and row['atom_delta_all'].get('top95_overlap', 1.0) >= model.top95_floor
    )


def model_predictions(model: GateModel, rows: list[dict[str, Any]]) -> list[bool]:
    return [score >= model.threshold for score in gate_scores(model, rows)]


def rule_predictions(model: RuleGate, rows: list[dict[str, Any]]) -> list[bool]:
    return [rule_predict(model, row) for row in rows]


def source_result(
    surfaces: dict[str, Any],
    split: str,
    source: str,
) -> dict[str, Any]:
    return surfaces[split]['sources'][source]


def interpretation(payload: dict[str, Any]) -> str:
    holdout = payload['surfaces']['holdout']
    candidates = [
        source for source in holdout['sources']
        if source.startswith('m688_')
    ]
    passing = []
    for source in candidates:
        row = holdout['sources'][source]
        if threshold_ok(
            row,
            mrr_floor=payload['config']['mrr_floor'],
            ndcg_floor=payload['config']['ndcg_floor'],
            top95_floor=payload['config']['top95_floor'],
        ) and (
            row['delta_vs_baseline']['recall_at_100'] > 0.0
            or row['delta_vs_baseline']['map_at_100'] > 0.0
        ):
            passing.append(source)
    if not passing:
        return (
            'Reject M688 as a promotion candidate. Head-risk features can make '
            'MAP/NDCG safe, but the learned/rule gates still do not recover a '
            'meaningful holdout Recall lift. The next bottleneck is proposal '
            'atom visibility or a stronger retrieval teacher, not threshold '
            'selection.'
        )
    best = max(
        passing,
        key=lambda source: threshold_objective(holdout['sources'][source]),
    )
    return (
        f'Keep M688 as a positive head-risk admission signal via `{best}`. '
        'It still must be replayed through native DB generation before '
        'promotion, but the artifact-level gate passes holdout safety checks.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M688 Head-Risk Admission Gate',
        '',
        (
            'M688 reuses M687 counterfactual rows and tests whether exposing '
            'qrels-free proposed top95 overlap can produce a safer admission '
            'boundary for M686 atom deltas.'
        ),
        '',
        '## Gate Stats',
        '',
    ]
    for name, stats in payload['gate_stats'].items():
        lines.extend([
            f'### `{name}`',
            '',
        ])
        for key, value in stats.items():
            if key == 'threshold_stats':
                continue
            lines.append(f'- `{key}`: `{value}`')
        lines.append('')
    for split in ('full', 'holdout', 'train'):
        surface = payload['surfaces'][split]
        lines.extend([
            f'## {split.title()} Surface',
            '',
            '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | '
            'CUB | Top95 | Apply rate |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            metric_row('baseline', surface['baseline']),
        ])
        for source in payload['source_order']:
            row = surface['sources'].get(source)
            if row:
                lines.append(metric_row(source, row['summary']))
        lines.extend([
            '',
            f'## {split.title()} Delta vs Baseline',
            '',
            '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | '
            'Apply rate |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for source in payload['source_order']:
            row = surface['sources'].get(source)
            if row:
                lines.append(delta_row(source, row))
        lines.append('')
    lines.extend([
        '## Decision',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows = load_rows(args.m687_summary, args.m687_counterfactual_rows)
    train_rows = split_rows(rows, 'train')
    holdout_rows = split_rows(rows, 'holdout')
    names = feature_names(train_rows)
    rule_model = train_rule_gate(train_rows, args=args)
    logistic_model = train_logistic_gate(train_rows, args=args, names=names)
    gbdt_model = train_gbdt_gate(train_rows, args=args, names=names)
    source_order = [
        'm674',
        'atom_delta_all',
        'm687_metric_gate',
        'm688_rule_top95_gate',
        'm688_logistic_head_risk',
        'm688_gbdt_head_risk',
        'metric_oracle',
    ]
    surfaces = {}
    split_map = {
        'full': rows,
        'holdout': holdout_rows,
        'train': train_rows,
    }
    for split, selected_rows in split_map.items():
        predictions_by_source = {
            'm688_rule_top95_gate': rule_predictions(rule_model, selected_rows),
            'm688_logistic_head_risk': model_predictions(
                logistic_model,
                selected_rows,
            ),
            'm688_gbdt_head_risk': model_predictions(
                gbdt_model,
                selected_rows,
            ),
        }
        combined = None
        for source, predictions in predictions_by_source.items():
            surface = surface_for(selected_rows, name=source, predictions=predictions)
            if combined is None:
                combined = surface
            else:
                combined['sources'][source] = surface['sources'][source]
        assert combined is not None
        surfaces[split] = combined
    gate_stats = {
        'm688_rule_top95_gate': {
            'score_threshold': rule_model.score_threshold,
            'threshold_stats': rule_model.threshold_stats,
            'top95_floor': rule_model.top95_floor,
        },
        'm688_logistic_head_risk': gate_eval_stats(logistic_model, holdout_rows),
        'm688_gbdt_head_risk': gate_eval_stats(gbdt_model, holdout_rows),
    }
    payload = {
        'config': {
            'm687_counterfactual_rows': str(args.m687_counterfactual_rows),
            'm687_summary': str(args.m687_summary),
            'mrr_floor': args.mrr_floor,
            'ndcg_floor': args.ndcg_floor,
            'top95_floor': args.top95_floor,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_names': list(names),
        'gate_stats': gate_stats,
        'row_counts': {
            'full': len(rows),
            'holdout': len(holdout_rows),
            'train': len(train_rows),
        },
        'schema': 'm688_head_risk_admission_gate_v1',
        'source_order': source_order,
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpretation(payload)
    output_json = args.output_json or args.output_root / 'm688_summary.json'
    output_md = args.output_md or args.output_root / 'm688_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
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
    holdout = payload['surfaces']['holdout']['sources']
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'holdout_deltas': {
            key: holdout[key]['delta_vs_baseline']
            for key in payload['source_order']
            if key in holdout
        },
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
