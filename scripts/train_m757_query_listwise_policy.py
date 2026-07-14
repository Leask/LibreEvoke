#!/usr/bin/env python3
"""Train M757 query-listwise constrained policy.

M754 showed that qrels-free global proposals keep strong oracle opportunity,
but row-level accepted classifiers over-apply.  M757 predicts per-attempt
metric deltas and selects attempts query-wise under predicted constraints.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_OUTPUT_ROOT = Path('runs/m757_query_listwise_policy_v1')
DEFAULT_ROOT_JSON = Path('ii42-m757-query-listwise-policy.json')
DEFAULT_ROOT_MD = Path(
    'docs/research-reports/m0700-m0799/'
    'ii42-m757-query-listwise-policy-report.md'
)

METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)

CONSTRAINT_METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M757 query-listwise constrained policy.',
    )
    parser.add_argument('--scale-rows', type=Path, required=True)
    parser.add_argument('--query-rows', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--min-ctx-overlap-at-100', type=float, default=1.0)
    parser.add_argument('--min-ctx-overlap-at-128', type=float, default=0.0)
    parser.add_argument('--min-ctx-overlap-at-256', type=float, default=0.0)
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


def query_metric_rows(
    rows: Iterable[dict[str, Any]],
) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    return {
        (
            str(row['task']),
            str(row['query_id']),
            str(row['split']),
            str(row['source']),
        ): row
        for row in rows
    }


def metric_row(row: dict[str, Any]) -> dict[str, float]:
    return {key: float(row.get(key, 0.0)) for key in METRICS}


def metric_delta(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {key: candidate[key] - baseline[key] for key in METRICS}


def mean_metric(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRICS} | {'query_count': 0}
    output = {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in METRICS
    }
    output['query_count'] = len(rows)
    return output


def strict_gate(delta: dict[str, float]) -> bool:
    return all(delta[key] >= -1.0e-12 for key in METRICS)


def base_features(row: dict[str, Any]) -> dict[str, float]:
    dim = int(row['dim'])
    features = {
        'accepted_train_count_log': math.log1p(
            float(row.get('accepted_train_count', 0.0)),
        ),
        'best_train_count_log': math.log1p(
            float(row.get('best_train_count', 0.0)),
        ),
        'dim_log': math.log1p(float(dim)),
        'dim_mod_17': float(dim % 17),
        'dim_mod_31': float(dim % 31),
        'direction': float(row['direction']),
        'scale': float(row['scale']),
        'scale_log': math.log1p(float(row['scale'])),
    }
    for name, value in row.items():
        if name.startswith('ctx_'):
            features[name] = float(value)
    return features


def add_group_features(rows: list[dict[str, Any]]) -> list[dict[str, float]]:
    raw = [base_features(row) for row in rows]
    output = [dict(item) for item in raw]
    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[(str(row['split']), str(row['task']), str(row['query_id']))].append(index)
    names = sorted({name for item in raw for name in item})
    for indexes in grouped.values():
        denom = max(1, len(indexes) - 1)
        for name in names:
            values = np.asarray([raw[index].get(name, 0.0) for index in indexes])
            mean = float(values.mean())
            std = float(values.std()) or 1.0
            ranks = np.argsort(np.argsort(values))
            for rank, index in zip(ranks, indexes):
                output[index][f'{name}_z'] = (
                    float(raw[index].get(name, 0.0)) - mean
                ) / std
                output[index][f'{name}_rankpct'] = float(rank) / denom
    return output


def vectorize(
    rows: list[dict[str, Any]],
    names: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    features = add_group_features(rows)
    if names is None:
        names = tuple(sorted({name for item in features for name in item}))
    matrix = np.asarray([
        [float(item.get(name, 0.0)) for name in names]
        for item in features
    ], dtype=np.float64)
    return matrix, names


def target_matrix(
    rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
) -> np.ndarray:
    targets = []
    for row in rows:
        baseline = metric_row(
            query_rows[
                (
                    str(row['task']),
                    str(row['query_id']),
                    str(row['split']),
                    'm549_frozen',
                )
            ],
        )
        delta = metric_delta(baseline, metric_row(row))
        targets.append([delta[key] for key in METRICS])
    return np.asarray(targets, dtype=np.float64)


def train_models(
    x: np.ndarray,
    y: np.ndarray,
    *,
    model_kind: str,
) -> dict[str, Any]:
    models = {}
    for index, metric in enumerate(METRICS):
        if model_kind == 'ridge':
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        elif model_kind == 'hgb':
            model = HistGradientBoostingRegressor(
                l2_regularization=0.1,
                learning_rate=0.04,
                max_iter=200,
                max_leaf_nodes=15,
                random_state=757 + index,
            )
        else:
            raise ValueError(f'unknown model kind: {model_kind}')
        model.fit(x, y[:, index])
        models[metric] = model
    return models


def predict_deltas(
    models: dict[str, Any],
    x: np.ndarray,
) -> list[dict[str, float]]:
    columns = {
        metric: np.asarray(model.predict(x), dtype=np.float64)
        for metric, model in models.items()
    }
    return [
        {metric: float(columns[metric][index]) for metric in METRICS}
        for index in range(x.shape[0])
    ]


def row_allowed(
    row: dict[str, Any],
    *,
    min_ctx_overlap_at_100: float,
    min_ctx_overlap_at_128: float,
    min_ctx_overlap_at_256: float,
) -> bool:
    filters = (
        ('ctx_overlap_at_100', min_ctx_overlap_at_100),
        ('ctx_overlap_at_128', min_ctx_overlap_at_128),
        ('ctx_overlap_at_256', min_ctx_overlap_at_256),
    )
    for name, minimum in filters:
        if minimum > 0.0 and float(row.get(name, 0.0)) < minimum:
            return False
    return True


def predicted_utility(delta: dict[str, float]) -> float:
    return (
        delta['map_at_100']
        + delta['ndcg_at_10']
        + 0.2 * delta['mrr_at_20']
        + 0.5 * delta['candidate_upper_bound']
    )


def constraints_pass(delta: dict[str, float], margin: float) -> bool:
    return all(delta[key] >= margin for key in CONSTRAINT_METRICS)


def split_query_keys(
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    split: str,
) -> list[tuple[str, str]]:
    return sorted(
        (task, query_id)
        for task, query_id, row_split, source in query_rows
        if row_split == split and source == 'm549_frozen'
    )


def evaluate_policy(
    *,
    margin: float,
    predictions: list[dict[str, float]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    rows: list[dict[str, Any]],
    split: str,
    threshold: float,
    min_ctx_overlap_at_100: float,
    min_ctx_overlap_at_128: float,
    min_ctx_overlap_at_256: float,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[tuple[float, dict[str, Any]]]]
    grouped = defaultdict(list)
    for row, prediction in zip(rows, predictions):
        if str(row['split']) != split:
            continue
        if not row_allowed(
            row,
            min_ctx_overlap_at_100=min_ctx_overlap_at_100,
            min_ctx_overlap_at_128=min_ctx_overlap_at_128,
            min_ctx_overlap_at_256=min_ctx_overlap_at_256,
        ):
            continue
        if not constraints_pass(prediction, margin):
            continue
        utility = predicted_utility(prediction)
        grouped[(str(row['task']), str(row['query_id']))].append((utility, row))
    baseline_rows = []
    selected_rows = []
    oracle_rows = []
    applied = 0
    accepted_hits = 0
    best_hits = 0
    for task, query_id in split_query_keys(query_rows, split):
        baseline = metric_row(query_rows[(task, query_id, split, 'm549_frozen')])
        oracle = metric_row(query_rows[(task, query_id, split, 'm654_coord_safe')])
        baseline_rows.append(baseline)
        oracle_rows.append(oracle)
        candidates = grouped.get((task, query_id), [])
        if not candidates:
            selected_rows.append(baseline)
            continue
        utility, row = max(
            candidates,
            key=lambda item: (
                item[0],
                float(item[1]['accepted_train_count'])
                if 'accepted_train_count' in item[1] else 0.0,
                float(item[1]['scale']),
            ),
        )
        if utility >= threshold:
            applied += 1
            accepted_hits += int(bool(row.get('accepted', False)))
            best_hits += int(bool(row.get('selected_accepted_scale', False)))
            selected_rows.append(metric_row(row))
        else:
            selected_rows.append(baseline)
    baseline_summary = mean_metric(baseline_rows)
    selected_summary = mean_metric(selected_rows)
    oracle_summary = mean_metric(oracle_rows)
    return {
        'accepted_hits': accepted_hits,
        'applied_queries': applied,
        'best_hits': best_hits,
        'baseline': baseline_summary,
        'gate': strict_gate(metric_delta(baseline_summary, selected_summary)),
        'oracle': oracle_summary,
        'oracle_delta': metric_delta(baseline_summary, oracle_summary),
        'query_count': len(baseline_rows),
        'selected': selected_summary,
        'selected_delta': metric_delta(baseline_summary, selected_summary),
        'threshold': float(threshold),
    }


def choose_dev_policy(
    *,
    margin: float,
    predictions: list[dict[str, float]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    rows: list[dict[str, Any]],
    split: str,
    min_ctx_overlap_at_100: float,
    min_ctx_overlap_at_128: float,
    min_ctx_overlap_at_256: float,
) -> dict[str, Any]:
    query_best = []
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row, prediction in zip(rows, predictions):
        if str(row['split']) != split:
            continue
        if not row_allowed(
            row,
            min_ctx_overlap_at_100=min_ctx_overlap_at_100,
            min_ctx_overlap_at_128=min_ctx_overlap_at_128,
            min_ctx_overlap_at_256=min_ctx_overlap_at_256,
        ):
            continue
        if not constraints_pass(prediction, margin):
            continue
        grouped[(str(row['task']), str(row['query_id']))].append(
            predicted_utility(prediction),
        )
    for values in grouped.values():
        query_best.append(max(values))
    thresholds = sorted(set(query_best + [float('inf')]), reverse=True)
    results = [
        evaluate_policy(
            margin=margin,
            predictions=predictions,
            query_rows=query_rows,
            rows=rows,
            split=split,
            threshold=threshold,
            min_ctx_overlap_at_100=min_ctx_overlap_at_100,
            min_ctx_overlap_at_128=min_ctx_overlap_at_128,
            min_ctx_overlap_at_256=min_ctx_overlap_at_256,
        )
        for threshold in thresholds
    ]
    viable = [
        result for result in results
        if result['gate'] and result['applied_queries'] > 0
    ]
    pool = viable or results
    return max(
        pool,
        key=lambda result: (
            int(result['gate']),
            result['selected_delta']['map_at_100'],
            result['selected_delta']['ndcg_at_10'],
            result['selected_delta']['mrr_at_20'],
            result['selected_delta']['candidate_upper_bound'],
            result['accepted_hits'],
            result['applied_queries'],
        ),
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M757 Query-Listwise Constrained Policy',
        '',
        'M757 predicts per-attempt metric deltas and selects query-wise under',
        'predicted non-regression constraints.',
        '',
        '## Test Results',
        '',
        '| Model | Margin | Queries | Applied | Accepted | Best | dRecall | '
        'dMAP | dNDCG | dMRR | dCUB | dO@100 | Gate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for name, result in payload['test'].items():
        delta = result['selected_delta']
        lines.append(
            f"| `{name}` | {payload['policies'][name]['margin']:.6g} | "
            f"{result['query_count']} | {result['applied_queries']} | "
            f"{result['accepted_hits']} | {result['best_hits']} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['candidate_upper_bound']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} | "
            f"{int(result['gate'])} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def make_decision(payload: dict[str, Any]) -> str:
    gate_results = [
        (name, result) for name, result in payload['test'].items()
        if result['gate'] and result['applied_queries'] > 0
    ]
    if not gate_results:
        return (
            'M757 did not recover a strict-gate learned selector from the '
            'qrels-free global proposal pool.'
        )
    best_name, best = max(
        gate_results,
        key=lambda item: (
            item[1]['selected_delta']['map_at_100'],
            item[1]['selected_delta']['ndcg_at_10'],
            item[1]['selected_delta']['mrr_at_20'],
            item[1]['accepted_hits'],
        ),
    )
    delta = best['selected_delta']
    return (
        f'M757 found a strict-gate policy `{best_name}` with '
        f"dMAP={delta['map_at_100']:+.6f}, "
        f"dNDCG={delta['ndcg_at_10']:+.6f}, "
        f"dCUB={delta['candidate_upper_bound']:+.6f}."
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = iter_jsonl(args.scale_rows)
    query_rows = query_metric_rows(iter_jsonl(args.query_rows))
    train_rows = [row for row in rows if str(row['split']) == args.train_split]
    train_x, names = vectorize(train_rows)
    train_y = target_matrix(train_rows, query_rows)
    all_x, _ = vectorize(rows, names)
    policies = {}
    dev = {}
    test = {}
    for model_kind in ('ridge', 'hgb'):
        models = train_models(train_x, train_y, model_kind=model_kind)
        predictions = predict_deltas(models, all_x)
        for margin in (0.0, 1.0e-6, 1.0e-5, 5.0e-5):
            name = f'{model_kind}_margin_{margin:g}'
            dev_result = choose_dev_policy(
                margin=margin,
                predictions=predictions,
                query_rows=query_rows,
                rows=rows,
                split=args.train_split,
                min_ctx_overlap_at_100=args.min_ctx_overlap_at_100,
                min_ctx_overlap_at_128=args.min_ctx_overlap_at_128,
                min_ctx_overlap_at_256=args.min_ctx_overlap_at_256,
            )
            test_result = evaluate_policy(
                margin=margin,
                predictions=predictions,
                query_rows=query_rows,
                rows=rows,
                split=args.eval_split,
                threshold=dev_result['threshold'],
                min_ctx_overlap_at_100=args.min_ctx_overlap_at_100,
                min_ctx_overlap_at_128=args.min_ctx_overlap_at_128,
                min_ctx_overlap_at_256=args.min_ctx_overlap_at_256,
            )
            policies[name] = {
                'margin': margin,
                'model_kind': model_kind,
            }
            dev[name] = dev_result
            test[name] = test_result
    output_json = args.output_root / 'm757_summary.json'
    output_md = args.output_root / 'm757_report.md'
    payload = {
        'config': {
            'eval_split': args.eval_split,
            'feature_names': names,
            'min_ctx_overlap_at_100': args.min_ctx_overlap_at_100,
            'min_ctx_overlap_at_128': args.min_ctx_overlap_at_128,
            'min_ctx_overlap_at_256': args.min_ctx_overlap_at_256,
            'query_rows': str(args.query_rows),
            'scale_rows': str(args.scale_rows),
            'train_split': args.train_split,
        },
        'dev': dev,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
        },
        'policies': policies,
        'schema': 'm757_query_listwise_policy_v1',
        'test': test,
    }
    payload['decision'] = make_decision(payload)
    args.output_root.mkdir(parents=True, exist_ok=True)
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
    parser = argparse.ArgumentParser(
        description='Train M757 query-listwise constrained policy.',
    )
    parser.add_argument('--scale-rows', type=Path, required=True)
    parser.add_argument('--query-rows', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--min-ctx-overlap-at-100', type=float, default=1.0)
    parser.add_argument('--min-ctx-overlap-at-128', type=float, default=0.0)
    parser.add_argument('--min-ctx-overlap-at-256', type=float, default=0.0)
    payload = run(parser.parse_args())
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
