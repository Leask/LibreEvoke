#!/usr/bin/env python3
"""Train M742 scale-aware coordinate selector.

M741 showed coordinate-only selection cannot reproduce M654 accepted updates.
M742 moves one level lower: each training row is a concrete
coordinate x scale native replay attempt.  A threshold is selected on dev
boundary rows, then replayed on held-out boundary rows using stored attempt
metrics.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


DEFAULT_SCALE_ROWS = Path('runs/m742a_local_m654_scale_export_shared4_v1/scale_rows.jsonl')
DEFAULT_QUERY_ROWS = Path(
    'runs/m742a_local_m654_scale_export_shared4_v1/'
    'm742a_local_m654_scale_export_shared4/'
    'm742a_local_m654_scale_export_shared4_query_rows.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m742_scale_coordinate_selector_v1')
DEFAULT_ROOT_JSON = Path('ii42-m742-scale-coordinate-selector.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m742-scale-coordinate-selector-report.md')

METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M742 scale-aware coordinate selector.',
    )
    parser.add_argument('--scale-rows', type=Path, default=DEFAULT_SCALE_ROWS)
    parser.add_argument('--query-rows', type=Path, default=DEFAULT_QUERY_ROWS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    parser.add_argument('--train-split', default='dev_boundary')
    parser.add_argument('--eval-split', default='test_boundary')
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


def metric_row(row: dict[str, Any]) -> dict[str, float]:
    return {key: float(row.get(key, 0.0)) for key in METRICS}


def metric_delta(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in METRICS
    }


def mean_metric(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRICS} | {'query_count': 0}
    values = {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in METRICS
    }
    values['query_count'] = len(rows)
    return values


def query_metric_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    return {
        (str(row['task']), str(row['query_id']), str(row['split']), str(row['source'])): row
        for row in rows
    }


def group_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['task']), str(row['query_id'])


def base_features(row: dict[str, Any]) -> dict[str, dict[str, float]]:
    dim = int(row['dim'])
    conservative = {
        'coord_rank_log_proxy': math.log1p(max(0.0, abs(float(row['dim'])))),
        'dim_log': math.log1p(float(dim)),
        'dim_mod_17': float(dim % 17),
        'dim_mod_31': float(dim % 31),
        'direction': float(row['direction']),
        'intruder_risk_log': math.log1p(max(0.0, float(row['intruder_risk']))),
        'protected_drop_log': math.log1p(max(0.0, float(row['protected_drop']))),
        'scale': float(row['scale']),
        'scale_log': math.log1p(float(row['scale'])),
    }
    oracle = dict(conservative)
    oracle.update({
        'boundary_positive_count_log': math.log1p(
            float(row['boundary_positive_count']),
        ),
        'feasibility_score': float(row['feasibility_score']),
        'positive_gain_coord_count_log': math.log1p(
            float(row['positive_gain_coord_count']),
        ),
        'safe_coord': float(bool(row['safe_coord'])),
        'safe_coord_count_log': math.log1p(float(row['safe_coord_count'])),
        'unit_gain': float(row['unit_gain']),
    })
    return {'conservative': conservative, 'oracle_feature': oracle}


def train_model(
    rows: list[dict[str, Any]],
    *,
    feature_set: str,
) -> dict[str, Any]:
    items = [base_features(row)[feature_set] for row in rows]
    names = tuple(sorted({name for item in items for name in item}))
    x = np.asarray([
        [float(item.get(name, 0.0)) for name in names]
        for item in items
    ], dtype=np.float64)
    y = np.asarray([
        int(bool(row['selected_accepted_scale'])) for row in rows
    ], dtype=np.int64)
    if int(y.sum()) == 0 or int((y == 0).sum()) == 0:
        return {
            'feature_names': names,
            'positive_rows': int(y.sum()),
            'rows': int(y.shape[0]),
            'status': 'not_trainable',
        }
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = LogisticRegression(
        C=0.5,
        class_weight='balanced',
        max_iter=1000,
        random_state=742,
    )
    model.fit(x_scaled, y)
    scores = model.predict_proba(x_scaled)[:, 1]
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    return {
        'auc': safe_auc(y, scores),
        'feature_names': names,
        'intercept': float(model.intercept_[0]),
        'item_weights': [float(value) for value in model.coef_[0] / scale],
        'positive_rows': int(y.sum()),
        'rows': int(y.shape[0]),
        'scaler_mean': [float(value) for value in scaler.mean_],
        'scaler_scale': [float(value) for value in scaler.scale_],
        'status': 'trained',
        'weights': [float(value) for value in model.coef_[0]],
    }


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if int(labels.sum()) == 0 or int((labels == 0).sum()) == 0:
        return 0.5
    return float(roc_auc_score(labels, scores))


def score_row(
    row: dict[str, Any],
    *,
    feature_set: str,
    model: dict[str, Any],
) -> float:
    if model['status'] != 'trained':
        return 0.0
    names = tuple(model['feature_names'])
    features = base_features(row)[feature_set]
    values = np.asarray([
        float(features.get(name, 0.0)) for name in names
    ], dtype=np.float64)
    weights = np.asarray(model['item_weights'], dtype=np.float64)
    return float(np.dot(values, weights) + float(model['intercept']))


def select_by_threshold(
    scale_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    *,
    feature_set: str,
    model: dict[str, Any],
    split: str,
    threshold: float,
) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in scale_rows:
        if str(row['split']) == split:
            grouped[group_key(row)].append(row)
    baseline_rows = []
    oracle_rows = []
    selected_rows = []
    accepted_hits = 0
    applied = 0
    selected_meta = []
    for key, rows in sorted(grouped.items()):
        task, query_id = key
        baseline = metric_row(query_rows[(task, query_id, split, 'm549_frozen')])
        oracle = metric_row(query_rows[(task, query_id, split, 'm654_coord_safe')])
        scored = [
            (score_row(row, feature_set=feature_set, model=model), row)
            for row in rows
        ]
        scored.sort(
            key=lambda item: (
                -item[0],
                -float(item[1]['scale']),
                int(item[1]['dim']),
            ),
        )
        score, chosen = scored[0]
        use_update = score >= threshold
        hit = bool(chosen['selected_accepted_scale'])
        if use_update:
            applied += 1
            accepted_hits += int(hit)
        baseline_rows.append(baseline)
        oracle_rows.append(oracle)
        selected_rows.append(metric_row(chosen) if use_update else baseline)
        selected_meta.append({
            'applied': bool(use_update),
            'chosen_dim': int(chosen['dim']),
            'chosen_scale': float(chosen['scale']),
            'hit_accepted': bool(hit),
            'query_id': query_id,
            'score': float(score),
            'task': task,
        })
    baseline_summary = mean_metric(baseline_rows)
    oracle_summary = mean_metric(oracle_rows)
    selected_summary = mean_metric(selected_rows)
    return {
        'accepted_hits': accepted_hits,
        'applied_queries': applied,
        'baseline': baseline_summary,
        'hit_rate': accepted_hits / applied if applied else 0.0,
        'oracle': oracle_summary,
        'oracle_delta': metric_delta(baseline_summary, oracle_summary),
        'query_count': len(selected_meta),
        'selected': selected_summary,
        'selected_delta': metric_delta(baseline_summary, selected_summary),
        'selected_rows': selected_meta,
        'threshold': float(threshold),
    }


def strict_gate(delta: dict[str, float]) -> bool:
    return (
        delta['candidate_upper_bound'] >= -1.0e-12
        and delta['dense_overlap_at_100'] >= -1.0e-12
        and delta['map_at_100'] >= -1.0e-12
        and delta['mrr_at_20'] >= -1.0e-12
        and delta['ndcg_at_10'] >= -1.0e-12
        and delta['recall_at_100'] >= -1.0e-12
    )


def choose_threshold(
    scale_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    *,
    feature_set: str,
    model: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    scores = [
        score_row(row, feature_set=feature_set, model=model)
        for row in scale_rows
        if str(row['split']) == split
    ]
    if not scores:
        return select_by_threshold(
            scale_rows,
            query_rows,
            feature_set=feature_set,
            model=model,
            split=split,
            threshold=float('inf'),
        )
    candidates = sorted(set(scores + [float('inf')]), reverse=True)
    results = [
        select_by_threshold(
            scale_rows,
            query_rows,
            feature_set=feature_set,
            model=model,
            split=split,
            threshold=threshold,
        )
        for threshold in candidates
    ]
    viable = [
        result for result in results
        if strict_gate(result['selected_delta']) and result['applied_queries'] > 0
    ]
    pool = viable or results
    return max(
        pool,
        key=lambda result: (
            int(strict_gate(result['selected_delta'])),
            result['selected_delta']['recall_at_100'],
            result['selected_delta']['map_at_100'],
            result['selected_delta']['ndcg_at_10'],
            result['hit_rate'],
            result['applied_queries'],
        ),
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M742 Scale-Aware Coordinate Selector',
        '',
        'M742 trains on concrete coordinate x scale native replay attempts and',
        'chooses a dev threshold before evaluating held-out boundary queries.',
        '',
        '## Training',
        '',
        '| Feature set | Status | Rows | Positive rows | AUC | Threshold |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for name, model in payload['models'].items():
        threshold = payload['dev'][name]['threshold']
        lines.append(
            f"| `{name}` | `{model['status']}` | {model.get('rows', 0)} | "
            f"{model.get('positive_rows', 0)} | {model.get('auc', 0.0):.6f} | "
            f"{threshold:.6f} |"
        )
    lines.extend([
        '',
        '## Test',
        '',
        '| Feature set | Queries | Applied | Hit rate | dRecall | dMAP | '
        'dNDCG | dMRR | dCUB | dO@100 | Gate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ])
    for name, result in payload['test'].items():
        delta = result['selected_delta']
        lines.append(
            f"| `{name}` | {result['query_count']} | "
            f"{result['applied_queries']} | {result['hit_rate']:.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['candidate_upper_bound']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} | "
            f"{int(strict_gate(delta))} |"
        )
    oracle = next(iter(payload['test'].values()))['oracle_delta']
    lines.extend([
        '',
        '## M654 Oracle Delta',
        '',
        '| dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
        f"| {oracle['recall_at_100']:+.6f} | "
        f"{oracle['map_at_100']:+.6f} | "
        f"{oracle['ndcg_at_10']:+.6f} | "
        f"{oracle['mrr_at_20']:+.6f} | "
        f"{oracle['candidate_upper_bound']:+.6f} | "
        f"{oracle['dense_overlap_at_100']:+.6f} |",
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def decision(payload: dict[str, Any]) -> str:
    conservative = payload['test']['conservative']
    oracle_feature = payload['test']['oracle_feature']
    if (
        strict_gate(conservative['selected_delta'])
        and conservative['applied_queries'] > 0
    ):
        return (
            'M742 found a conservative scale-aware selector that passes the '
            'held-out boundary gate. Expand to shared8 with native replay.'
        )
    if (
        strict_gate(oracle_feature['selected_delta'])
        and oracle_feature['applied_queries'] > 0
    ):
        return (
            'M742 only passes with oracle/teacher features. The mechanism is '
            'real, but deployable boundary-scorer features are still missing.'
        )
    return (
        'M742 did not produce a gate-passing held-out selector. The M654 '
        'oracle depends on native replay interactions not captured by current '
        'coordinate/scale features.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    scale_rows = iter_jsonl(args.scale_rows)
    query_rows = query_metric_rows(iter_jsonl(args.query_rows))
    train_rows = [
        row for row in scale_rows if str(row['split']) == 'dev_boundary'
    ]
    models = {
        name: train_model(train_rows, feature_set=name)
        for name in ('conservative', 'oracle_feature')
    }
    dev = {
        name: choose_threshold(
            scale_rows,
            query_rows,
            feature_set=name,
            model=model,
            split='dev_boundary',
        )
        for name, model in models.items()
    }
    test = {
        name: select_by_threshold(
            scale_rows,
            query_rows,
            feature_set=name,
            model=model,
            split='test_boundary',
            threshold=dev[name]['threshold'],
        )
        for name, model in models.items()
    }
    output_json = args.output_root / 'm742_summary.json'
    output_md = args.output_root / 'm742_report.md'
    payload = {
        'config': {
            'query_rows': str(args.query_rows),
            'scale_rows': str(args.scale_rows),
        },
        'dev': dev,
        'models': models,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
        },
        'schema': 'm742_scale_coordinate_selector_v1',
        'test': test,
    }
    payload['decision'] = decision(payload)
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
    payload = run(parse_args())
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
