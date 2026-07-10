#!/usr/bin/env python3
"""M1153 LODO policy audit for M1152 admission-proxy replay."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_M1152_ROOT = Path('runs/m1152_admission_proxy_native_replay_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1153_admission_policy_proxy_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)
FIXED_ACTIONS = (
    'base',
    'top1_s0.05',
    'top4_s0.01',
    'top4_s0.02',
    'top4_s0.05',
)
HIGH_ACTION = 'top4_s0.05'
SAFE_FALLBACK = 'top4_s0.01'
HIGH_THRESHOLDS = (0.30, 0.50, 0.70, 0.90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit deployable proxy-score admission policies.',
    )
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1152-root', type=Path, default=DEFAULT_M1152_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def proxy_groups(root: Path) -> dict[tuple[str, str], list[float]]:
    payload = load_json(root / 'admission_proxy.json')
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in payload['predictions']:
        key = (str(row['dataset']), str(row['query_id']))
        grouped[key].append(float(row['score']))
    return {
        key: sorted(scores, reverse=True)
        for key, scores in grouped.items()
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    return math.sqrt(mean([(value - avg) ** 2 for value in values]))


def entropy(values: list[float]) -> float:
    total = sum(max(value, 0.0) for value in values)
    if total <= 0:
        return 0.0
    out = 0.0
    for value in values:
        prob = max(value, 0.0) / total
        if prob > 0:
            out -= prob * math.log(prob)
    return out


def query_features(scores: list[float]) -> list[float]:
    padded = scores + [0.0] * max(0, 32 - len(scores))
    top = padded[:32]
    features = [
        float(len(scores)),
        top[0],
        top[1],
        top[2],
        top[3],
        top[7],
        top[15],
        top[31],
        top[0] - top[1],
        top[3] - top[4],
        top[7] - top[8],
        mean(top[:4]),
        mean(top[:8]),
        mean(top[:16]),
        mean(top[:32]),
        std(top[:8]),
        std(top[:32]),
        entropy(top[:8]),
        entropy(top[:32]),
    ]
    for threshold in (0.50, 0.70, 0.90, 0.99, 0.999999):
        features.append(float(sum(score >= threshold for score in scores)))
    return features


def is_safe(delta: dict[str, float]) -> bool:
    return all(float(delta[metric]) >= -1.0e-12 for metric in METRICS)


def utility(delta: dict[str, float]) -> float:
    return (
        float(delta['recall_at_100'])
        + float(delta['map_at_100'])
        + float(delta['ndcg_at_10'])
        + float(delta['mrr_at_20'])
    )


def oracle_action(row: dict[str, Any]) -> str:
    best_action = 'base'
    best_utility = 0.0
    for action in FIXED_ACTIONS:
        if action == 'base':
            continue
        delta = row['variants'][f'delta_{action}']
        if not is_safe(delta):
            continue
        score = utility(delta)
        if score > best_utility:
            best_action = action
            best_utility = score
    return best_action


def build_rows(
    m1151: dict[tuple[str, str], list[float]],
    m1152: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for row in m1152['query_rows']:
        key = (str(row['dataset']), str(row['query_id']))
        if key not in m1151:
            continue
        high_delta = row['variants'][f'delta_{HIGH_ACTION}']
        rows.append({
            'action': oracle_action(row),
            'dataset': str(row['dataset']),
            'features': query_features(m1151[key]),
            'high_safe_gain': bool(is_safe(high_delta) and utility(high_delta) > 0),
            'query_id': str(row['query_id']),
            'variants': row['variants'],
        })
    return rows


def choose_metrics(row: dict[str, Any], action: str) -> dict[str, float]:
    return {
        metric: float(row['variants'][action][metric])
        for metric in METRICS
    }


def macro_for_actions(
    rows: list[dict[str, Any]],
    action_by_key: dict[tuple[str, str], str],
) -> dict[str, float]:
    totals = {metric: 0.0 for metric in METRICS}
    for row in rows:
        key = (row['dataset'], row['query_id'])
        action = action_by_key[key]
        metrics = choose_metrics(row, action)
        for metric in METRICS:
            totals[metric] += metrics[metric]
    return {metric: value / len(rows) for metric, value in totals.items()}


def dataset_deltas(
    rows: list[dict[str, Any]],
    action_by_key: dict[tuple[str, str], str],
) -> dict[str, dict[str, float]]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[row['dataset']].append(row)
    out = {}
    for dataset, dataset_rows in sorted(by_dataset.items()):
        base_actions = {
            (row['dataset'], row['query_id']): 'base'
            for row in dataset_rows
        }
        base_macro = macro_for_actions(dataset_rows, base_actions)
        current_macro = macro_for_actions(dataset_rows, action_by_key)
        out[dataset] = deltas(base_macro, current_macro)
    return out


def action_rows(
    rows: list[dict[str, Any]],
    action_by_key: dict[tuple[str, str], str],
) -> list[dict[str, str]]:
    return [
        {
            'action': action_by_key[(row['dataset'], row['query_id'])],
            'dataset': row['dataset'],
            'query_id': row['query_id'],
        }
        for row in rows
    ]


def deltas(base: dict[str, float], current: dict[str, float]) -> dict[str, float]:
    return {
        metric: current[metric] - base[metric]
        for metric in METRICS
    }


def lodo_multiclass(rows: list[dict[str, Any]]) -> dict[tuple[str, str], str]:
    actions: dict[tuple[str, str], str] = {}
    datasets = sorted({row['dataset'] for row in rows})
    for heldout in datasets:
        train = [row for row in rows if row['dataset'] != heldout]
        test = [row for row in rows if row['dataset'] == heldout]
        y_train = [row['action'] for row in train]
        if len(set(y_train)) < 2:
            for row in test:
                actions[(row['dataset'], row['query_id'])] = SAFE_FALLBACK
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1153,
            ),
        )
        model.fit(
            np.asarray([row['features'] for row in train], dtype=np.float32),
            np.asarray(y_train),
        )
        predicted = model.predict(
            np.asarray([row['features'] for row in test], dtype=np.float32),
        )
        for row, action in zip(test, predicted):
            actions[(row['dataset'], row['query_id'])] = str(action)
    return actions


def lodo_high_gate(
    rows: list[dict[str, Any]],
    *,
    threshold: float,
) -> dict[tuple[str, str], str]:
    actions: dict[tuple[str, str], str] = {}
    datasets = sorted({row['dataset'] for row in rows})
    for heldout in datasets:
        train = [row for row in rows if row['dataset'] != heldout]
        test = [row for row in rows if row['dataset'] == heldout]
        y_train = [int(row['high_safe_gain']) for row in train]
        if len(set(y_train)) < 2:
            for row in test:
                actions[(row['dataset'], row['query_id'])] = SAFE_FALLBACK
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1153,
            ),
        )
        model.fit(
            np.asarray([row['features'] for row in train], dtype=np.float32),
            np.asarray(y_train),
        )
        probs = model.predict_proba(
            np.asarray([row['features'] for row in test], dtype=np.float32),
        )[:, 1]
        for row, prob in zip(test, probs):
            action = HIGH_ACTION if prob >= threshold else SAFE_FALLBACK
            actions[(row['dataset'], row['query_id'])] = action
    return actions


def run(args: argparse.Namespace) -> dict[str, Any]:
    m1151 = proxy_groups(args.m1151_root)
    m1152 = load_json(args.m1152_root / 'native_replay.json')
    rows = build_rows(m1151, m1152)
    base_actions = {
        (row['dataset'], row['query_id']): 'base'
        for row in rows
    }
    base_macro = macro_for_actions(rows, base_actions)
    policies: dict[str, dict[str, Any]] = {}

    for action in FIXED_ACTIONS:
        action_map = {
            (row['dataset'], row['query_id']): action
            for row in rows
        }
        macro = macro_for_actions(rows, action_map)
        policies[f'fixed_{action}'] = {
            'action_counts': dict(Counter(action_map.values())),
            'action_rows': action_rows(rows, action_map),
            'dataset_delta': dataset_deltas(rows, action_map),
            'delta': deltas(base_macro, macro),
            'macro': macro,
        }

    oracle_map = {
        (row['dataset'], row['query_id']): row['action']
        for row in rows
    }
    oracle_macro = macro_for_actions(rows, oracle_map)
    policies['oracle_safe'] = {
        'action_counts': dict(Counter(oracle_map.values())),
        'action_rows': action_rows(rows, oracle_map),
        'dataset_delta': dataset_deltas(rows, oracle_map),
        'delta': deltas(base_macro, oracle_macro),
        'macro': oracle_macro,
    }

    multiclass_map = lodo_multiclass(rows)
    multiclass_macro = macro_for_actions(rows, multiclass_map)
    policies['lodo_multiclass'] = {
        'action_counts': dict(Counter(multiclass_map.values())),
        'action_rows': action_rows(rows, multiclass_map),
        'dataset_delta': dataset_deltas(rows, multiclass_map),
        'delta': deltas(base_macro, multiclass_macro),
        'macro': multiclass_macro,
    }

    for threshold in HIGH_THRESHOLDS:
        action_map = lodo_high_gate(rows, threshold=threshold)
        macro = macro_for_actions(rows, action_map)
        policies[f'lodo_high_gate_t{threshold:.2f}'] = {
            'action_counts': dict(Counter(action_map.values())),
            'action_rows': action_rows(rows, action_map),
            'dataset_delta': dataset_deltas(rows, action_map),
            'delta': deltas(base_macro, macro),
            'macro': macro,
        }

    return {
        'feature_schema': 'proxy_score_shape_v1',
        'policies': policies,
        'query_count': len(rows),
        'schema': 'm1153_admission_policy_proxy_v1',
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1153 Admission Policy Proxy',
        '',
        'LODO audit of proxy-score-shape policies over M1152 native replay.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        '',
        '| Policy | Actions | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['policies'].items():
        delta = row['delta']
        actions = ', '.join(
            f'{key}:{value}'
            for key, value in sorted(row['action_counts'].items())
        )
        lines.append(
            f'| `{name}` | {actions} | '
            f'{delta["candidate_upper_bound"]:+.6f} | '
            f'{delta["recall_at_100"]:+.6f} | '
            f'{delta["map_at_100"]:+.6f} | '
            f'{delta["ndcg_at_10"]:+.6f} | '
            f'{delta["mrr_at_20"]:+.6f} |'
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'policy_proxy.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload['policies'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
