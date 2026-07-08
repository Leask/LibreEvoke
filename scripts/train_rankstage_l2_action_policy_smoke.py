#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from rankstage_l_common import write_json


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l2-s19-policy-v1')
DEFAULT_CLASSES = ('depth100', 'local20', 'fallback')
DEFAULT_FEATURE_SUFFIXES = (
    '_top20_original_rank_mean',
    '_top20_original_rank_max',
    '_original_top20_retained_count',
    '_promoted_to_top20_count',
    '_promoted_21_50_count',
    '_promoted_51_100_count',
    '_score_mean_top20',
    '_score_entropy_top20',
    '_score_margin_20_21',
)
RUNTIME_FEATURES = (
    'score_top1_original_rank',
    'score_top3_min_original_rank',
    'score_top5_original_rank_mean',
    'promoted_to_top20_count',
    'promoted_21_50_count',
    'promoted_51_100_count',
    'promoted_to_top10_count',
    'max_promoted_original_rank',
    'original_top20_retained_count',
    'b800_rank1_rerank_rank',
    'b800_rank20_rerank_rank',
    'score_margin_1_2',
    'score_margin_1_20',
    'score_margin_20_21',
    'score_mean_top20',
    'score_mean_21_100',
    'score_std_top100',
    'score_range_top100',
    'dense_mean_top20',
    'dense_mean_top100',
    'dense_max_top100',
    'dense_margin_1_2',
    'bm25_mean_top20',
    'bm25_mean_top100',
    'bm25_max_top100',
    'bm25_zero_frac_top100',
    'bm25_margin_1_2',
)
EXCLUDED_FEATURE_TOKENS = (
    '_delta_',
    '_lost_',
    '_ndcg',
    '_hit',
    '_mrr',
    '_positive',
    '_rescued',
    '_first_positive',
    '_available',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a lightweight RankStage-L2 S19 action-policy smoke classifier.'
    )
    parser.add_argument('--train-ledger', type=Path, required=True)
    parser.add_argument('--train-feature-csv', type=Path)
    parser.add_argument('--eval-ledger', type=Path, action='append', required=True)
    parser.add_argument(
        '--eval-feature-csv',
        action='append',
        default=[],
        metavar='NAME=PATH',
        help='Optional runtime feature CSV keyed by eval ledger stem or split name.',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--label', required=True)
    parser.add_argument('--train-label', default='counterfactual_action_label')
    parser.add_argument(
        '--eval-label',
        action='append',
        default=[],
        metavar='NAME=COLUMN',
        help='Evaluation target. Example: counterfactual=counterfactual_action_label.',
    )
    parser.add_argument('--feature', action='append', default=[])
    parser.add_argument('--risk-variant', default='qwen4_depth100')
    parser.add_argument('--class-name', action='append', default=[])
    parser.add_argument('--epochs', type=int, default=2500)
    parser.add_argument('--learning-rate', type=float, default=0.05)
    parser.add_argument('--l2', type=float, default=1.0e-4)
    parser.add_argument('--false-depth100-penalty', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get('surface') or ''), str(row.get('query_id') or '')


def parse_named_paths(specs: Sequence[str]) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for spec in specs:
        if '=' not in spec:
            raise ValueError(f'invalid named path {spec!r}; expected NAME=PATH')
        name, path = spec.split('=', 1)
        name = name.strip()
        if not name:
            raise ValueError(f'invalid named path {spec!r}; empty name')
        output[name] = Path(path)
    return output


def split_hint_from_path(path: Path) -> str:
    stem = path.stem
    for split in ('validation', 'test', 'train'):
        if f'_{split}_' in stem or stem.startswith(f'{split}_') or stem.endswith(f'_{split}'):
            return split
    return ''


def merge_runtime_features(
    rows: Sequence[dict[str, Any]],
    feature_csv: Path | None,
) -> list[dict[str, Any]]:
    if feature_csv is None:
        return [dict(row) for row in rows]
    feature_rows = {row_key(row): row for row in read_csv(feature_csv)}
    output: list[dict[str, Any]] = []
    for row in rows:
        merged = dict(row)
        features = feature_rows.get(row_key(row), {})
        for feature in RUNTIME_FEATURES:
            if feature in features:
                merged[f'runtime_{feature}'] = features.get(feature)
        output.append(merged)
    return output


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        output = float(value)
    except (TypeError, ValueError):
        return default
    return output if math.isfinite(output) else default


def normalize_action(value: Any) -> str:
    text = str(value or '').strip()
    if not text:
        return ''
    if text == 'depth100' or text.startswith('depth100'):
        return 'depth100'
    if text == 'local20' or text.startswith('local20'):
        return 'local20'
    if text in {'fallback', 'b800', 'b800_missing_score', 'b800_gate_fallback', 'b800_gate_missing'}:
        return 'fallback'
    if text.startswith('b800_'):
        return 'fallback'
    return text


def parse_eval_labels(specs: Sequence[str]) -> list[tuple[str, str]]:
    if not specs:
        return [('counterfactual', 'counterfactual_action_label')]
    output: list[tuple[str, str]] = []
    for spec in specs:
        if '=' in spec:
            name, column = spec.split('=', 1)
        else:
            name, column = spec, spec
        name = name.strip()
        column = column.strip()
        if not name or not column:
            raise ValueError(f'invalid --eval-label {spec!r}')
        output.append((name, column))
    return output


def is_numeric_feature(name: str, sample_values: Sequence[Any]) -> bool:
    if name in {
        'surface',
        'query_id',
        'split',
        'dataset',
        'source_family',
        'skill_class',
        'counterfactual_action_label',
        'package_action',
        'package_gate_expression',
        'package_gate_reasons',
        'package_final_top20_original_ranks',
    }:
        return False
    if any(token in name for token in EXCLUDED_FEATURE_TOKENS):
        return False
    if name in {'candidate_depth', 'ledger_candidate_depth'}:
        return True
    if name.startswith('runtime_') and name.removeprefix('runtime_') in RUNTIME_FEATURES:
        for value in sample_values:
            if value not in (None, ''):
                try:
                    float(value)
                    return True
                except (TypeError, ValueError):
                    return False
        return False
    if not name.endswith(DEFAULT_FEATURE_SUFFIXES):
        return False
    for value in sample_values:
        if value not in (None, ''):
            try:
                float(value)
                return True
            except (TypeError, ValueError):
                return False
    return False


def auto_features(rows: Sequence[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    columns = rows[0].keys()
    features: list[str] = []
    for column in columns:
        values = [row.get(column) for row in rows[:100]]
        if is_numeric_feature(column, values):
            features.append(column)
    return features


def matrix(rows: Sequence[dict[str, Any]], features: Sequence[str]) -> np.ndarray:
    return np.array(
        [[safe_float(row.get(feature)) for feature in features] for row in rows],
        dtype=np.float64,
    )


def labels(
    rows: Sequence[dict[str, Any]],
    *,
    column: str,
    classes: Sequence[str],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    class_index = {name: index for index, name in enumerate(classes)}
    y: list[int] = []
    kept: list[dict[str, Any]] = []
    for row in rows:
        action = normalize_action(row.get(column))
        if action not in class_index:
            continue
        y.append(class_index[action])
        kept.append(row)
    return np.array(y, dtype=np.int64), kept


def unsafe_depth100_mask(rows: Sequence[dict[str, Any]], risk_variant: str) -> np.ndarray:
    output: list[bool] = []
    for row in rows:
        unsafe = (
            safe_float(row.get(f'{risk_variant}_lost_hit@20')) > 0
            or safe_float(row.get(f'{risk_variant}_lost_hit@50')) > 0
            or safe_float(row.get(f'{risk_variant}_lost_top20_positive_count')) > 0
            or safe_float(row.get(f'{risk_variant}_lost_top50_positive_count')) > 0
        )
        output.append(bool(unsafe))
    return np.array(output, dtype=bool)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def train_model(
    x: np.ndarray,
    y: np.ndarray,
    *,
    rows: Sequence[dict[str, Any]],
    classes: Sequence[str],
    risk_variant: str,
    epochs: int,
    lr: float,
    l2: float,
    false_depth100_penalty: float,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    rng = np.random.default_rng(seed)
    n, d = x.shape
    c = len(classes)
    weights = rng.normal(0.0, 0.01, size=(d + 1, c))
    xb = np.concatenate([x, np.ones((n, 1), dtype=np.float64)], axis=1)
    counts = np.bincount(y, minlength=c).astype(np.float64)
    class_weights = n / np.maximum(counts, 1.0) / c
    sample_weights = class_weights[y]
    depth_index = classes.index('depth100')
    unsafe = unsafe_depth100_mask(rows, risk_variant)
    non_depth_gold = y != depth_index
    penalty_rows = unsafe & non_depth_gold
    history: list[dict[str, float]] = []

    for epoch in range(1, max(1, epochs) + 1):
        probs = softmax(xb @ weights)
        target = np.zeros_like(probs)
        target[np.arange(n), y] = 1.0
        grad_logits = (probs - target) * sample_weights[:, None]
        loss = -np.log(np.maximum(probs[np.arange(n), y], 1.0e-12)) * sample_weights
        ce_loss = float(loss.mean())

        penalty_loss = 0.0
        if false_depth100_penalty > 0.0 and penalty_rows.any():
            p_depth = probs[penalty_rows, depth_index]
            penalty_loss = float(-np.log(np.maximum(1.0 - p_depth, 1.0e-12)).mean())
            scale = float(false_depth100_penalty)
            row_positions = np.where(penalty_rows)[0]
            for local_pos, row_pos in enumerate(row_positions):
                pd = p_depth[local_pos]
                grad_logits[row_pos, depth_index] += scale * pd
                denom = max(1.0 - pd, 1.0e-12)
                for class_pos in range(c):
                    if class_pos != depth_index:
                        grad_logits[row_pos, class_pos] -= scale * pd * probs[row_pos, class_pos] / denom

        grad = xb.T @ grad_logits / n
        grad[:-1, :] += l2 * weights[:-1, :]
        weights -= lr * grad
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0:
            preds = probs.argmax(axis=1)
            history.append({
                'epoch': float(epoch),
                'ce_loss': ce_loss,
                'false_depth100_penalty_loss': penalty_loss,
                'accuracy': float((preds == y).mean()),
            })
    return weights, history


def prediction_metrics(
    *,
    rows: Sequence[dict[str, Any]],
    gold: np.ndarray,
    pred: np.ndarray,
    classes: Sequence[str],
    risk_variant: str,
) -> dict[str, Any]:
    confusion: dict[str, dict[str, int]] = {
        gold_name: {pred_name: 0 for pred_name in classes}
        for gold_name in classes
    }
    for g, p in zip(gold, pred):
        confusion[classes[int(g)]][classes[int(p)]] += 1

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for index, name in enumerate(classes):
        tp = confusion[name][name]
        fp = sum(confusion[other][name] for other in classes if other != name)
        fn = sum(confusion[name][other] for other in classes if other != name)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[name] = {
            'gold': int(sum(1 for value in gold if int(value) == index)),
            'predicted': int(sum(1 for value in pred if int(value) == index)),
            'precision': precision,
            'recall': recall,
            'f1': f1,
        }

    depth_index = classes.index('depth100')
    unsafe = unsafe_depth100_mask(rows, risk_variant)
    pred_depth = pred == depth_index
    gold_not_depth = gold != depth_index
    return {
        'rows': len(rows),
        'accuracy': float((pred == gold).mean()) if len(rows) else 0.0,
        'macro_f1': float(sum(f1s) / len(f1s)) if f1s else 0.0,
        'gold_counts': dict(sorted(Counter(classes[int(value)] for value in gold).items())),
        'prediction_counts': dict(sorted(Counter(classes[int(value)] for value in pred).items())),
        'confusion': confusion,
        'per_class': per_class,
        'depth100_false_positive': int((pred_depth & gold_not_depth).sum()),
        'depth100_false_positive_unsafe': int((pred_depth & gold_not_depth & unsafe).sum()),
        'unsafe_depth100_selected': int((pred_depth & unsafe).sum()),
    }


def write_predictions(
    path: Path,
    *,
    rows: Sequence[dict[str, Any]],
    probs: np.ndarray,
    pred: np.ndarray,
    classes: Sequence[str],
    eval_label_specs: Sequence[tuple[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'surface',
        'query_id',
        'predicted_action',
        *[f'prob_{name}' for name in classes],
        *[f'gold_{name}' for name, _column in eval_label_specs],
    ]
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, row_probs, row_pred in zip(rows, probs, pred):
            out = {
                'surface': row.get('surface'),
                'query_id': row.get('query_id'),
                'predicted_action': classes[int(row_pred)],
            }
            for index, name in enumerate(classes):
                out[f'prob_{name}'] = float(row_probs[index])
            for name, column in eval_label_specs:
                out[f'gold_{name}'] = normalize_action(row.get(column))
            writer.writerow(out)


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L2 S19 Action Policy Smoke: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- train_rows: `{summary['train']['rows']}`",
        f"- features: `{len(summary['features'])}`",
        '',
        '## Train',
        '',
        f"- accuracy: `{summary['train']['metrics']['accuracy']:.6f}`",
        f"- macro_f1: `{summary['train']['metrics']['macro_f1']:.6f}`",
        '',
        '## Eval',
        '',
        '| eval | rows | accuracy | macro_f1 | depth100 FP | unsafe depth100 FP | unsafe depth100 selected |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, row in summary['evals'].items():
        metrics = row['metrics']
        lines.append(
            f"| {name} | {metrics['rows']} | {metrics['accuracy']:.6f} | "
            f"{metrics['macro_f1']:.6f} | {metrics['depth100_false_positive']} | "
            f"{metrics['depth100_false_positive_unsafe']} | {metrics['unsafe_depth100_selected']} |"
        )
    lines.extend(['', '## Outputs', ''])
    for key, value in summary['outputs'].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    classes = tuple(args.class_name or DEFAULT_CLASSES)
    if 'depth100' not in classes:
        raise ValueError('classes must include depth100')
    eval_label_specs = parse_eval_labels(args.eval_label)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    eval_feature_paths = parse_named_paths(args.eval_feature_csv)

    raw_train_rows = merge_runtime_features(read_csv(args.train_ledger), args.train_feature_csv)
    y_train, train_rows = labels(raw_train_rows, column=args.train_label, classes=classes)
    if len(train_rows) < 2:
        raise ValueError('too few train rows after label filtering')
    features = list(args.feature or auto_features(train_rows))
    if not features:
        raise ValueError('no features selected')
    x_train_raw = matrix(train_rows, features)
    mean = x_train_raw.mean(axis=0)
    std = x_train_raw.std(axis=0)
    std[std < 1.0e-9] = 1.0
    x_train = (x_train_raw - mean) / std

    weights, history = train_model(
        x_train,
        y_train,
        rows=train_rows,
        classes=classes,
        risk_variant=args.risk_variant,
        epochs=args.epochs,
        lr=args.learning_rate,
        l2=args.l2,
        false_depth100_penalty=args.false_depth100_penalty,
        seed=args.seed,
    )

    train_probs = softmax(np.concatenate([x_train, np.ones((len(train_rows), 1))], axis=1) @ weights)
    train_pred = train_probs.argmax(axis=1)
    train_metrics = prediction_metrics(
        rows=train_rows,
        gold=y_train,
        pred=train_pred,
        classes=classes,
        risk_variant=args.risk_variant,
    )

    outputs: dict[str, str] = {}
    eval_summaries: dict[str, Any] = {}
    for ledger_path in args.eval_ledger:
        eval_key = ledger_path.stem
        split_hint = split_hint_from_path(ledger_path)
        feature_path = eval_feature_paths.get(eval_key) or eval_feature_paths.get(split_hint)
        raw_eval_rows = merge_runtime_features(read_csv(ledger_path), feature_path)
        label_metrics: dict[str, Any] = {}
        prediction_rows: list[dict[str, Any]] | None = None
        prediction_probs: np.ndarray | None = None
        prediction_pred: np.ndarray | None = None
        for label_name, column in eval_label_specs:
            gold, eval_rows = labels(raw_eval_rows, column=column, classes=classes)
            if len(eval_rows) == 0:
                continue
            x_eval_raw = matrix(eval_rows, features)
            x_eval = (x_eval_raw - mean) / std
            xb_eval = np.concatenate([x_eval, np.ones((len(eval_rows), 1))], axis=1)
            probs = softmax(xb_eval @ weights)
            pred = probs.argmax(axis=1)
            label_metrics[label_name] = {
                'label_column': column,
                'metrics': prediction_metrics(
                    rows=eval_rows,
                    gold=gold,
                    pred=pred,
                    classes=classes,
                    risk_variant=args.risk_variant,
                ),
            }
            if prediction_rows is None:
                prediction_rows = eval_rows
                prediction_probs = probs
                prediction_pred = pred

        eval_summaries[eval_key] = {
            'ledger': str(ledger_path),
            'labels': label_metrics,
        }
        if prediction_rows is not None and prediction_probs is not None and prediction_pred is not None:
            pred_path = output_root / f'{args.label}_{eval_key}_predictions.csv'
            write_predictions(
                pred_path,
                rows=prediction_rows,
                probs=prediction_probs,
                pred=prediction_pred,
                classes=classes,
                eval_label_specs=eval_label_specs,
            )
            outputs[f'predictions_{eval_key}'] = str(pred_path)

    model_path = output_root / f'{args.label}_model.json'
    summary_path = output_root / f'{args.label}_summary.json'
    report_path = output_root / f'{args.label}_report.zh.md'
    model_payload = {
        'label': args.label,
        'classes': list(classes),
        'features': features,
        'mean': [float(value) for value in mean],
        'std': [float(value) for value in std],
        'weights': weights.tolist(),
    }
    write_json(model_path, model_payload)
    outputs['model'] = str(model_path)
    outputs['summary'] = str(summary_path)
    outputs['report'] = str(report_path)

    # Flatten the first metric for report readability while preserving all label metrics in JSON.
    report_evals = {}
    for eval_key, row in eval_summaries.items():
        labels_dict = row.get('labels', {})
        first = next(iter(labels_dict.values()), None)
        if first is not None:
            report_evals[eval_key] = {'metrics': first['metrics']}

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'train': {
            'ledger': str(args.train_ledger),
            'label_column': args.train_label,
            'rows': len(train_rows),
            'metrics': train_metrics,
            'history': history,
        },
        'evals': eval_summaries,
        'features': features,
        'classes': list(classes),
        'risk_variant': args.risk_variant,
        'false_depth100_penalty': args.false_depth100_penalty,
        'outputs': outputs,
    }
    write_json(summary_path, summary)
    report_summary = {**summary, 'evals': report_evals}
    report_path.write_text(render_report(report_summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
