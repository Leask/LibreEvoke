#!/usr/bin/env python3
"""Apply a saved M605 global reranker to M604 native candidate rows."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m605_global_reranker import FEATURES
from train_m605_global_reranker import evaluate_rows
from train_m605_global_reranker import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate a saved M605 reranker over M604 JSONL rows.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--model-json', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument(
        '--eval-root',
        type=Path,
        help='Optional M603-compatible eval root for per-dataset eval.json rows.',
    )
    parser.add_argument('--surface', default='m605_native_replay')
    parser.add_argument('--source-label', default='P1-a0125+M605')
    parser.add_argument('--baseline-source-label', default='')
    parser.add_argument(
        '--model-blend-alpha',
        type=float,
        default=1.0,
        help=(
            'Global blend between fixed-union baseline rank and model score. '
            '0 keeps baseline order, 1 uses the saved model directly.'
        ),
    )
    parser.add_argument(
        '--preserve-top-k',
        type=int,
        default=0,
        help='Keep the baseline top-k order fixed before reranking the tail.',
    )
    return parser.parse_args()


class JsonLogisticModel:
    """Small sklearn-compatible decision_function wrapper for model JSON."""

    def __init__(
        self,
        *,
        coef: list[float],
        intercept: float,
        scaler_mean: list[float],
        scaler_scale: list[float],
    ) -> None:
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float64)
        self.scaler_scale = np.asarray(scaler_scale, dtype=np.float64)
        if not (
            len(self.coef)
            == len(self.scaler_mean)
            == len(self.scaler_scale)
            == len(FEATURES)
        ):
            raise ValueError('model feature vector length does not match FEATURES')

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        transformed = (matrix - self.scaler_mean) / scale
        return transformed @ self.coef + self.intercept


class JsonTreeEnsembleModel:
    """Small decision_function wrapper for exported shallow GBDT JSON."""

    def __init__(
        self,
        *,
        init_raw_prediction: float,
        learning_rate: float,
        trees: list[dict[str, Any]],
    ) -> None:
        self.init_raw_prediction = float(init_raw_prediction)
        self.learning_rate = float(learning_rate)
        self.trees = trees

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        scores = np.full(
            matrix.shape[0],
            self.init_raw_prediction,
            dtype=np.float64,
        )
        for tree in self.trees:
            scores += self.learning_rate * predict_tree(matrix, tree)
        return scores


def predict_tree(matrix: np.ndarray, tree: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [predict_tree_row(row, tree) for row in matrix],
        dtype=np.float64,
    )


def predict_tree_row(row: np.ndarray, tree: dict[str, Any]) -> float:
    children_left = tree['children_left']
    children_right = tree['children_right']
    features = tree['feature']
    thresholds = tree['threshold']
    values = tree['value']
    node = 0
    while int(children_left[node]) != -1:
        feature = int(features[node])
        threshold = float(thresholds[node])
        if float(row[feature]) <= threshold:
            node = int(children_left[node])
        else:
            node = int(children_right[node])
    return float(values[node])


def load_model_json(path: Path) -> JsonLogisticModel | JsonTreeEnsembleModel:
    payload = json.loads(path.read_text(encoding='utf-8'))
    features = payload.get('features')
    if features != list(FEATURES):
        raise ValueError('model features do not match M605 FEATURES')
    if payload.get('model_type') in {
        'gradient_boosting_classifier',
        'gradient_boosting_regressor',
    }:
        return JsonTreeEnsembleModel(
            init_raw_prediction=float(payload['init_raw_prediction']),
            learning_rate=float(payload['gbdt_learning_rate']),
            trees=list(payload['trees']),
        )
    coef = payload.get('coef')
    intercept = payload.get('intercept')
    if not (
        isinstance(coef, list)
        and len(coef) == 1
        and isinstance(coef[0], list)
        and isinstance(intercept, list)
        and len(intercept) == 1
    ):
        raise ValueError('expected single-output logistic model JSON')
    return JsonLogisticModel(
        coef=[float(value) for value in coef[0]],
        intercept=float(intercept[0]),
        scaler_mean=[float(value) for value in payload['scaler_mean']],
        scaler_scale=[float(value) for value in payload['scaler_scale']],
    )


def load_eval_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for row in read_jsonl(paths):
        row = dict(row)
        row['split'] = 'eval'
        rows.append(row)
    return rows


def dataset_query_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    grouped: dict[str, set[str]] = {}
    for row in rows:
        grouped.setdefault(str(row['dataset']), set()).add(str(row['query_id']))
    return {
        dataset: len(query_ids)
        for dataset, query_ids in grouped.items()
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M605 Saved Reranker Evaluation',
        '',
        f"- Eval queries: `{payload['query_count']}`",
        f"- Candidate rows: `{payload['candidate_rows']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in ('baseline', 'm605_reranker'):
        row = payload[source]['macro']
        lines.append(
            f"| `{source}` | {row['ndcg_at_10']:.6f} | "
            f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
            f"{row['mrr_at_20']:.6f} | "
            f"{row['candidate_upper_bound']:.6f} |"
        )
    lines.extend(['', 'Per-dataset:', ''])
    lines.append('| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    datasets = sorted(payload['baseline']['dataset_macro'])
    for dataset in datasets:
        for source in ('baseline', 'm605_reranker'):
            row = payload[source]['dataset_macro'][dataset]
            lines.append(
                f"| `{dataset}` | `{source}` | {row['ndcg_at_10']:.6f} | "
                f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
                f"{row['mrr_at_20']:.6f} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_eval_style_outputs(
    *,
    eval_root: Path,
    metrics_key: str,
    payload: dict[str, Any],
    source_label: str,
    surface: str,
) -> list[str]:
    written = []
    query_counts = payload.get('dataset_query_counts', {})
    for dataset, summary in payload[metrics_key]['dataset_macro'].items():
        eval_summary = dict(summary)
        eval_summary['query_count'] = int(query_counts.get(dataset, 0))
        output_path = eval_root / surface / dataset / source_label / 'eval.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps({
                'dataset': dataset,
                'input_jsonl': payload['input_jsonl'],
                'model_json': payload['model_json'],
                'model_blend_alpha': payload['model_blend_alpha'],
                'schema': 'm605_eval_style_summary_v1',
                'source': source_label,
                'summary': eval_summary,
                'surface': surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output_path))
    return written


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    eval_root = getattr(args, 'eval_root', None)
    baseline_source_label = getattr(args, 'baseline_source_label', '')
    source_label = getattr(args, 'source_label', 'P1-a0125+M605')
    surface = getattr(args, 'surface', 'm605_native_replay')
    rows = load_eval_rows(args.input_jsonl)
    model = load_model_json(args.model_json)
    baseline = evaluate_rows(rows, model=None, split='eval')
    reranked = evaluate_rows(
        rows,
        model=model,
        model_blend_alpha=float(args.model_blend_alpha),
        preserve_top_k=int(getattr(args, 'preserve_top_k', 0)),
        split='eval',
    )
    payload = {
        'baseline': baseline,
        'candidate_rows': sum(
            1 for row in rows if row.get('candidate_present') is not False
        ),
        'created_at_unix': time.time(),
        'dataset_query_counts': dataset_query_counts(rows),
        'elapsed_seconds': time.monotonic() - started,
        'features': list(FEATURES),
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'm605_reranker': reranked,
        'model_blend_alpha': float(args.model_blend_alpha),
        'model_json': str(args.model_json),
        'preserve_top_k': int(getattr(args, 'preserve_top_k', 0)),
        'query_count': baseline['query_count'],
        'schema': 'm605_saved_reranker_eval_v1',
        'source_label': source_label,
    }
    if eval_root is not None:
        payload['eval_style_outputs'] = write_eval_style_outputs(
            eval_root=eval_root,
            metrics_key='m605_reranker',
            payload=payload,
            source_label=source_label,
            surface=surface,
        )
        if baseline_source_label:
            payload['baseline_eval_style_outputs'] = write_eval_style_outputs(
                eval_root=eval_root,
                metrics_key='baseline',
                payload=payload,
                source_label=baseline_source_label,
                surface=surface,
            )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'baseline': payload['baseline']['macro'],
        'm605_reranker': payload['m605_reranker']['macro'],
        'output_json': str(args.output_json),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
