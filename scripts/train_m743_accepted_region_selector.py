#!/usr/bin/env python3
"""Train M743 accepted-region selector.

M742 showed that the exact M654 best coordinate x scale row is not learnable
with current features.  M743 relaxes the target: learn any accepted native
replay attempt, then use a dev threshold and strict metric guard on held-out
boundary queries.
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


DEFAULT_SCALE_ROWS = Path(
    'runs/m742a_local_m654_scale_export_shared4_v1/scale_rows.jsonl',
)
DEFAULT_QUERY_ROWS = Path(
    'runs/m742a_local_m654_scale_export_shared4_v1/'
    'm742a_local_m654_scale_export_shared4/'
    'm742a_local_m654_scale_export_shared4_query_rows.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m743_accepted_region_selector_v1')
DEFAULT_ROOT_JSON = Path('ii42-m743-accepted-region-selector.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m743-accepted-region-selector-report.md')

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
        description='Train M743 accepted-region selector.',
    )
    parser.add_argument('--scale-rows', type=Path, default=DEFAULT_SCALE_ROWS)
    parser.add_argument('--query-rows', type=Path, default=DEFAULT_QUERY_ROWS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    parser.add_argument('--train-split', default='dev_boundary')
    parser.add_argument('--eval-split', default='test_boundary')
    parser.add_argument(
        '--feature-sets',
        default='native,native_group,teacher,teacher_group',
    )
    parser.add_argument(
        '--schema',
        default='m743_accepted_region_selector_v1',
    )
    parser.add_argument(
        '--title',
        default='M743 Accepted-Region Selector',
    )
    parser.add_argument('--min-ctx-overlap-at-100', type=float, default=0.0)
    parser.add_argument('--min-ctx-overlap-at-128', type=float, default=0.0)
    parser.add_argument('--min-ctx-overlap-at-256', type=float, default=0.0)
    parser.add_argument(
        '--include-all-query-rows',
        action='store_true',
        help='Evaluate query rows without replay attempts as baseline no-op.',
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
                raise ValueError(f'{path}:{line_no}: expected object')
            rows.append(row)
    return rows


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
    values = {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in METRICS
    }
    values['query_count'] = len(rows)
    return values


def query_metric_rows(
    rows: list[dict[str, Any]],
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


def group_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row['split']), str(row['task']), str(row['query_id'])


def raw_features(
    row: dict[str, Any],
    *,
    context: bool,
    teacher: bool,
) -> dict[str, float]:
    dim = int(row['dim'])
    features = {
        'dim_log': math.log1p(float(dim)),
        'dim_mod_17': float(dim % 17),
        'dim_mod_31': float(dim % 31),
        'direction': float(row['direction']),
        'intruder_risk_log': math.log1p(
            max(0.0, float(row.get('intruder_risk', 0.0))),
        ),
        'protected_drop_log': math.log1p(
            max(0.0, float(row.get('protected_drop', 0.0))),
        ),
        'scale': float(row['scale']),
        'scale_log': math.log1p(float(row['scale'])),
    }
    if teacher:
        features.update({
            'boundary_positive_count_log': math.log1p(
                float(row.get('boundary_positive_count', 0.0)),
            ),
            'feasibility_score': float(row.get('feasibility_score', 0.0)),
            'positive_gain_coord_count_log': math.log1p(
                float(row.get('positive_gain_coord_count', 0.0)),
            ),
            'safe_coord': float(bool(row.get('safe_coord', False))),
            'safe_coord_count_log': math.log1p(
                float(row.get('safe_coord_count', 0.0)),
            ),
            'unit_gain': float(row.get('unit_gain', 0.0)),
        })
    if context:
        for name, value in row.items():
            if name.startswith('ctx_'):
                features[name] = float(value)
    return features


def feature_rows(
    rows: list[dict[str, Any]],
    *,
    context: bool,
    teacher: bool,
    group_normalized: bool,
) -> list[dict[str, float]]:
    raw = [
        raw_features(row, context=context, teacher=teacher)
        for row in rows
    ]
    if not group_normalized:
        return raw
    output = [dict(item) for item in raw]
    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[group_key(row)].append(index)
    feature_names = sorted({name for item in raw for name in item})
    for indexes in grouped.values():
        denom = max(1, len(indexes) - 1)
        for name in feature_names:
            values = np.asarray([raw[index][name] for index in indexes])
            mean = float(values.mean())
            std = float(values.std()) or 1.0
            ranks = np.argsort(np.argsort(values))
            for rank, index in zip(ranks, indexes):
                output[index][f'{name}_z'] = (
                    float(raw[index][name]) - mean
                ) / std
                output[index][f'{name}_rankpct'] = float(rank) / denom
    return output


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if int(labels.sum()) == 0 or int((labels == 0).sum()) == 0:
        return 0.5
    return float(roc_auc_score(labels, scores))


def train_model(
    rows: list[dict[str, Any]],
    *,
    feature_set: str,
) -> dict[str, Any]:
    context = feature_set.startswith('context')
    teacher = 'teacher' in feature_set
    group_normalized = feature_set.endswith('_group')
    items = feature_rows(
        rows,
        context=context,
        teacher=teacher,
        group_normalized=group_normalized,
    )
    names = tuple(sorted({name for item in items for name in item}))
    x = np.asarray([
        [float(item.get(name, 0.0)) for name in names]
        for item in items
    ], dtype=np.float64)
    y = np.asarray([int(bool(row['accepted'])) for row in rows])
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
        random_state=743,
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
        'status': 'trained',
    }


def score_rows(
    rows: list[dict[str, Any]],
    *,
    feature_set: str,
    model: dict[str, Any],
) -> list[float]:
    if model['status'] != 'trained':
        return [0.0 for _ in rows]
    context = feature_set.startswith('context')
    teacher = 'teacher' in feature_set
    group_normalized = feature_set.endswith('_group')
    items = feature_rows(
        rows,
        context=context,
        teacher=teacher,
        group_normalized=group_normalized,
    )
    names = tuple(model['feature_names'])
    weights = np.asarray(model['item_weights'], dtype=np.float64)
    scores = []
    for item in items:
        values = np.asarray([
            float(item.get(name, 0.0)) for name in names
        ], dtype=np.float64)
        scores.append(float(np.dot(values, weights) + model['intercept']))
    return scores


def strict_gate(delta: dict[str, float]) -> bool:
    return all(delta[key] >= -1.0e-12 for key in METRICS)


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


def select_by_threshold(
    scale_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    *,
    feature_set: str,
    include_all_query_rows: bool,
    min_ctx_overlap_at_100: float,
    min_ctx_overlap_at_128: float,
    min_ctx_overlap_at_256: float,
    model: dict[str, Any],
    split: str,
    threshold: float,
) -> dict[str, Any]:
    split_rows = [row for row in scale_rows if str(row['split']) == split]
    scores = score_rows(split_rows, feature_set=feature_set, model=model)
    grouped: dict[tuple[str, str], list[tuple[float, dict[str, Any]]]]
    grouped = defaultdict(list)
    for score, row in zip(scores, split_rows):
        if not row_allowed(
            row,
            min_ctx_overlap_at_100=min_ctx_overlap_at_100,
            min_ctx_overlap_at_128=min_ctx_overlap_at_128,
            min_ctx_overlap_at_256=min_ctx_overlap_at_256,
        ):
            continue
        grouped[(str(row['task']), str(row['query_id']))].append((score, row))
    baseline_rows = []
    oracle_rows = []
    selected_rows = []
    accepted_hits = 0
    selected_accepted_hits = 0
    applied = 0
    if include_all_query_rows:
        query_keys = sorted(
            (task, query_id)
            for task, query_id, row_split, source in query_rows
            if row_split == split and source == 'm549_frozen'
        )
    else:
        query_keys = sorted(grouped)
    for task, query_id in query_keys:
        rows = grouped.get((task, query_id), [])
        baseline = metric_row(
            query_rows[(task, query_id, split, 'm549_frozen')],
        )
        oracle = metric_row(
            query_rows[(task, query_id, split, 'm654_coord_safe')],
        )
        baseline_rows.append(baseline)
        oracle_rows.append(oracle)
        if not rows:
            selected_rows.append(baseline)
            continue
        score, chosen = max(
            rows,
            key=lambda item: (
                item[0],
                float(item[1]['scale']),
                -int(item[1]['dim']),
            ),
        )
        if score >= threshold:
            applied += 1
            accepted_hits += int(bool(chosen['accepted']))
            selected_accepted_hits += int(
                bool(chosen['selected_accepted_scale']),
            )
            selected_rows.append(metric_row(chosen))
        else:
            selected_rows.append(baseline)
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
        'query_count': len(baseline_rows),
        'selected': selected_summary,
        'selected_accepted_hits': selected_accepted_hits,
        'selected_delta': metric_delta(baseline_summary, selected_summary),
        'threshold': float(threshold),
    }


def choose_threshold(
    scale_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    *,
    feature_set: str,
    include_all_query_rows: bool,
    min_ctx_overlap_at_100: float,
    min_ctx_overlap_at_128: float,
    min_ctx_overlap_at_256: float,
    model: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    split_rows = [row for row in scale_rows if str(row['split']) == split]
    scores = score_rows(split_rows, feature_set=feature_set, model=model)
    top_scores = []
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for score, row in zip(scores, split_rows):
        if not row_allowed(
            row,
            min_ctx_overlap_at_100=min_ctx_overlap_at_100,
            min_ctx_overlap_at_128=min_ctx_overlap_at_128,
            min_ctx_overlap_at_256=min_ctx_overlap_at_256,
        ):
            continue
        grouped[(str(row['task']), str(row['query_id']))].append(score)
    for values in grouped.values():
        top_scores.append(max(values))
    candidates = sorted(set(top_scores + [float('inf')]), reverse=True)
    results = [
        select_by_threshold(
            scale_rows,
            query_rows,
            feature_set=feature_set,
            include_all_query_rows=include_all_query_rows,
            min_ctx_overlap_at_100=min_ctx_overlap_at_100,
            min_ctx_overlap_at_128=min_ctx_overlap_at_128,
            min_ctx_overlap_at_256=min_ctx_overlap_at_256,
            model=model,
            split=split,
            threshold=threshold,
        )
        for threshold in candidates
    ]
    viable = [
        result for result in results
        if strict_gate(result['selected_delta']) and result['applied_queries']
    ]
    pool = viable or results
    return max(
        pool,
        key=lambda result: (
            int(strict_gate(result['selected_delta'])),
            result['selected_delta']['recall_at_100'],
            result['selected_delta']['map_at_100'],
            result['selected_delta']['ndcg_at_10'],
            result['accepted_hits'],
            result['applied_queries'],
        ),
    )


def decide(payload: dict[str, Any]) -> str:
    best = max(
        payload['test'].values(),
        key=lambda result: (
            int(strict_gate(result['selected_delta'])),
            result['selected_delta']['recall_at_100'],
            result['selected_delta']['map_at_100'],
            result['selected_delta']['ndcg_at_10'],
            result['accepted_hits'],
        ),
    )
    delta = best['selected_delta']
    if (
        strict_gate(delta)
        and best['applied_queries'] > 0
        and (delta['recall_at_100'] > 0.0 or delta['ndcg_at_10'] > 0.0)
    ):
        return (
            'Accepted-region selector found held-out top100 or NDCG movement. '
            'Expand to the next broader native replay surface.'
        )
    if strict_gate(delta) and best['applied_queries'] > 0:
        return (
            'Accepted-region selector found only a tiny safe signal. It is '
            'useful as evidence that accepted attempts are partially '
            'learnable, but it is not a retrieval-boundary breakthrough.'
        )
    return (
        'Accepted-region selector did not find a strict-gate selector. The '
        'M654 coordinate oracle remains non-deployable with current features.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        f"# {payload['config']['title']}",
        '',
        'This selector relaxes exact M654 best-row imitation to selecting any',
        'native replay attempt accepted by the strict metric gate.',
        '',
        '## Training',
        '',
        '| Feature set | Status | Rows | Positive rows | AUC | Threshold |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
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
        '| Feature set | Queries | Applied | Accepted hits | Best-row hits | '
        'dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 | Gate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ])
    for name, result in payload['test'].items():
        delta = result['selected_delta']
        lines.append(
            f"| `{name}` | {result['query_count']} | "
            f"{result['applied_queries']} | {result['accepted_hits']} | "
            f"{result['selected_accepted_hits']} | "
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


def run(args: argparse.Namespace) -> dict[str, Any]:
    scale_rows = iter_jsonl(args.scale_rows)
    query_rows = query_metric_rows(iter_jsonl(args.query_rows))
    train_rows = [
        row for row in scale_rows if str(row['split']) == args.train_split
    ]
    feature_sets = tuple(
        item.strip() for item in args.feature_sets.split(',') if item.strip()
    )
    models = {
        name: train_model(train_rows, feature_set=name)
        for name in feature_sets
    }
    dev = {
        name: choose_threshold(
            scale_rows,
            query_rows,
            feature_set=name,
            include_all_query_rows=args.include_all_query_rows,
            min_ctx_overlap_at_100=args.min_ctx_overlap_at_100,
            min_ctx_overlap_at_128=args.min_ctx_overlap_at_128,
            min_ctx_overlap_at_256=args.min_ctx_overlap_at_256,
            model=model,
            split=args.train_split,
        )
        for name, model in models.items()
    }
    test = {
        name: select_by_threshold(
            scale_rows,
            query_rows,
            feature_set=name,
            include_all_query_rows=args.include_all_query_rows,
            min_ctx_overlap_at_100=args.min_ctx_overlap_at_100,
            min_ctx_overlap_at_128=args.min_ctx_overlap_at_128,
            min_ctx_overlap_at_256=args.min_ctx_overlap_at_256,
            model=model,
            split=args.eval_split,
            threshold=dev[name]['threshold'],
        )
        for name, model in models.items()
    }
    output_json = args.output_root / 'm743_summary.json'
    output_md = args.output_root / 'm743_report.md'
    payload = {
        'config': {
            'eval_split': args.eval_split,
            'feature_sets': feature_sets,
            'include_all_query_rows': args.include_all_query_rows,
            'min_ctx_overlap_at_100': args.min_ctx_overlap_at_100,
            'min_ctx_overlap_at_128': args.min_ctx_overlap_at_128,
            'min_ctx_overlap_at_256': args.min_ctx_overlap_at_256,
            'query_rows': str(args.query_rows),
            'scale_rows': str(args.scale_rows),
            'title': args.title,
            'train_split': args.train_split,
        },
        'dev': dev,
        'models': models,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
        },
        'schema': args.schema,
        'test': test,
    }
    payload['decision'] = decide(payload)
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
