#!/usr/bin/env python3
"""Train M741 boundary-supervised coordinate selector.

M741 is a bridge from M654's coordinate oracle to a deployable compiler.  This
script does not rerun native scoring.  It asks a narrower question:

Can a query-internal coordinate selector reproduce M654's accepted coordinate
updates on held-out boundary queries?

Two feature sets are reported:

* conservative: low-risk coordinate features only.  This is closer to a
  deployable selector, but intentionally weak.
* oracle_feature: includes M654 teacher features such as unit_gain and
  feasibility_score.  This is an upper-bound diagnostic, not deployable.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


DEFAULT_COORDINATE_ROWS = Path(
    'runs/m741b_local_m654_coord_export_shared4_v1/coordinate_rows.jsonl',
)
DEFAULT_QUERY_ROWS = Path(
    'runs/m741b_local_m654_coord_export_shared4_v1/'
    'm741b_local_m654_coord_export_shared4/'
    'm741b_local_m654_coord_export_shared4_query_rows.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m741_boundary_coordinate_selector_v1')
DEFAULT_ROOT_JSON = Path('ii42-m741-boundary-coordinate-selector.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m741-boundary-coordinate-selector-report.md')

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
        description='Train M741 boundary coordinate selector.',
    )
    parser.add_argument(
        '--coordinate-rows',
        type=Path,
        default=DEFAULT_COORDINATE_ROWS,
    )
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


def group_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['task']), str(row['query_id'])


def query_metric_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    return {
        (str(row['task']), str(row['query_id']), str(row['split']), str(row['source'])): row
        for row in rows
    }


def metric_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in METRICS
    }


def mean_metric(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRICS} | {'query_count': 0}
    result = {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in METRICS
    }
    result['query_count'] = len(rows)
    return result


def feature_sets(row: dict[str, Any]) -> dict[str, dict[str, float]]:
    dim = int(row['dim'])
    conservative = {
        'coord_rank_log': math.log1p(float(row['coord_rank'])),
        'dim_log': math.log1p(float(dim)),
        'dim_mod_17': float(dim % 17),
        'dim_mod_31': float(dim % 31),
        'direction': float(row['direction']),
        'intruder_risk_log': math.log1p(max(0.0, float(row['intruder_risk']))),
        'protected_drop_log': math.log1p(max(0.0, float(row['protected_drop']))),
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
    return {
        'conservative': conservative,
        'oracle_feature': oracle,
    }


def train_model(
    rows: list[dict[str, Any]],
    *,
    feature_set: str,
) -> dict[str, Any]:
    features_by_row = [feature_sets(row)[feature_set] for row in rows]
    names = tuple(sorted({name for item in features_by_row for name in item}))
    x = np.asarray([
        [float(item.get(name, 0.0)) for name in names]
        for item in features_by_row
    ], dtype=np.float64)
    y = np.asarray([
        int(bool(row['selected_accepted'])) for row in rows
    ], dtype=np.int64)
    if int(y.sum()) == 0 or int((y == 0).sum()) == 0:
        return {
            'feature_names': names,
            'status': 'not_trainable',
            'positive_rows': int(y.sum()),
            'rows': int(y.shape[0]),
        }
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = LogisticRegression(
        C=0.5,
        class_weight='balanced',
        max_iter=1000,
        random_state=741,
    )
    model.fit(x_scaled, y)
    scores = model.predict_proba(x_scaled)[:, 1]
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    item_weights = model.coef_[0] / scale
    return {
        'auc': safe_auc(y, scores),
        'feature_names': names,
        'intercept': float(model.intercept_[0]),
        'item_weights': [float(value) for value in item_weights],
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
    values = feature_sets(row)[feature_set]
    vector = np.asarray([
        float(values.get(name, 0.0)) for name in names
    ], dtype=np.float64)
    weights = np.asarray(model['item_weights'], dtype=np.float64)
    return float(np.dot(vector, weights) + float(model['intercept']))


def summarize_selection(
    coord_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    *,
    eval_split: str,
    feature_set: str,
    model: dict[str, Any],
) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in coord_rows:
        if str(row['split']) == eval_split:
            grouped[group_key(row)].append(row)
    baseline_metrics = []
    oracle_metrics = []
    selected_metrics = []
    selected_rows = []
    hit_best = 0
    hit_accepted = 0
    accepted_queries = 0
    for key, rows in sorted(grouped.items()):
        task, query_id = key
        baseline = query_rows[(task, query_id, eval_split, 'm549_frozen')]
        oracle = query_rows[(task, query_id, eval_split, 'm654_coord_safe')]
        accepted = str(oracle.get('update_status')) == 'accepted'
        accepted_queries += int(accepted)
        scored = [
            (score_row(row, feature_set=feature_set, model=model), row)
            for row in rows
        ]
        scored.sort(
            key=lambda item: (
                -item[0],
                int(item[1]['coord_rank']),
                int(item[1]['dim']),
            ),
        )
        chosen = scored[0][1]
        selected_is_accepted = bool(chosen['selected_accepted'])
        selected_is_best = bool(chosen['is_best_dim'])
        hit_best += int(selected_is_best)
        hit_accepted += int(selected_is_accepted)
        baseline_metrics.append({key: float(baseline[key]) for key in METRICS})
        oracle_metrics.append({key: float(oracle[key]) for key in METRICS})
        if selected_is_accepted:
            selected_metrics.append({key: float(oracle[key]) for key in METRICS})
        else:
            selected_metrics.append({key: float(baseline[key]) for key in METRICS})
        selected_rows.append({
            'accepted_query': accepted,
            'chosen_dim': int(chosen['dim']),
            'chosen_is_best_dim': selected_is_best,
            'chosen_selected_accepted': selected_is_accepted,
            'query_id': query_id,
            'score': float(scored[0][0]),
            'task': task,
        })
    baseline_summary = mean_metric(baseline_metrics)
    oracle_summary = mean_metric(oracle_metrics)
    selected_summary = mean_metric(selected_metrics)
    return {
        'accepted_queries': accepted_queries,
        'baseline': baseline_summary,
        'hit_accepted_query_rate': (
            hit_accepted / len(selected_rows) if selected_rows else 0.0
        ),
        'hit_best_dim_rate': hit_best / len(selected_rows) if selected_rows else 0.0,
        'oracle': oracle_summary,
        'oracle_delta': metric_delta(baseline_summary, oracle_summary),
        'query_count': len(selected_rows),
        'selected': selected_summary,
        'selected_delta': metric_delta(baseline_summary, selected_summary),
        'selected_rows': selected_rows,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M741 Boundary-Supervised Coordinate Selector',
        '',
        'M741 tests whether M654 accepted coordinate updates are learnable',
        'from coordinate-candidate rows before running a full native compiler.',
        '',
        '## Training Summary',
        '',
        '| Feature set | Status | Rows | Positive rows | Train AUC |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    for name, model in payload['models'].items():
        lines.append(
            f"| `{name}` | `{model['status']}` | {model.get('rows', 0)} | "
            f"{model.get('positive_rows', 0)} | {model.get('auc', 0.0):.6f} |"
        )
    lines.extend([
        '',
        '## Eval Summary',
        '',
        '| Feature set | Queries | Accepted queries | Hit accepted | Hit best | '
        'dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for name, result in payload['eval'].items():
        delta = result['selected_delta']
        lines.append(
            f"| `{name}` | {result['query_count']} | "
            f"{result['accepted_queries']} | "
            f"{result['hit_accepted_query_rate']:.6f} | "
            f"{result['hit_best_dim_rate']:.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['candidate_upper_bound']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} |"
        )
    oracle = next(iter(payload['eval'].values()))['oracle_delta']
    lines.extend([
        '',
        '## Oracle Delta',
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
    conservative = payload['eval']['conservative']
    oracle_feature = payload['eval']['oracle_feature']
    if conservative['hit_accepted_query_rate'] > 0.0:
        return (
            'M741 found a non-oracle feature path that reproduces some M654 '
            'accepted coordinate updates. Next step: native replay this fixed '
            'selector on a broader shared8/shared15 surface.'
        )
    if oracle_feature['hit_accepted_query_rate'] > 0.0:
        return (
            'M741 only works with M654 teacher/oracle features. This confirms '
            'coordinate movement is learnable in principle, but the next step '
            'must export deployable boundary-scorer features for each '
            'coordinate candidate.'
        )
    return (
        'M741 cannot reproduce accepted M654 coordinates even with oracle '
        'features. Stop this coordinate-selector route and redesign the '
        'coordinate candidate generation itself.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    coord_rows = iter_jsonl(args.coordinate_rows)
    query_rows = query_metric_rows(iter_jsonl(args.query_rows))
    train_rows = [
        row for row in coord_rows if str(row['split']) == args.train_split
    ]
    models = {
        name: train_model(train_rows, feature_set=name)
        for name in ('conservative', 'oracle_feature')
    }
    eval_results = {
        name: summarize_selection(
            coord_rows,
            query_rows,
            eval_split=args.eval_split,
            feature_set=name,
            model=model,
        )
        for name, model in models.items()
    }
    output_json = args.output_root / 'm741_summary.json'
    output_md = args.output_root / 'm741_report.md'
    payload = {
        'config': {
            'coordinate_rows': str(args.coordinate_rows),
            'eval_split': args.eval_split,
            'query_rows': str(args.query_rows),
            'train_split': args.train_split,
        },
        'eval': eval_results,
        'models': models,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
        },
        'schema': 'm741_boundary_coordinate_selector_v1',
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
