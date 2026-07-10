#!/usr/bin/env python3
"""M1156 LODO policy for marginal atom admission."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1153_admission_policy_proxy import METRICS
from audit_m1153_admission_policy_proxy import entropy
from audit_m1153_admission_policy_proxy import is_safe
from audit_m1153_admission_policy_proxy import query_features
from audit_m1153_admission_policy_proxy import utility


DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_M1154_ROOT = Path('runs/m1154_native_boundary_risk_policy_v1')
DEFAULT_M1155_ROOT = Path('runs/m1155_marginal_atom_admission_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1156_marginal_atom_policy_v1')
THRESHOLDS = (0.30, 0.50, 0.70, 0.90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train LODO atom-level admission policies.',
    )
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1154-root', type=Path, default=DEFAULT_M1154_ROOT)
    parser.add_argument('--m1155-root', type=Path, default=DEFAULT_M1155_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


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


def native_features(root: Path) -> dict[tuple[str, str], list[float]]:
    payload = load_json(root / 'native_boundary_features.json')
    return {
        (str(row['dataset']), str(row['query_id'])): [
            float(value) for value in row['features']
        ]
        for row in payload['rows']
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def atom_feature_row(
    atom_row: dict[str, Any],
    *,
    native: list[float],
    proxy_scores: list[float],
) -> dict[str, list[float]]:
    score = float(atom_row['score'])
    scale = float(atom_row['scale'])
    rank = float(atom_row['atom_rank'])
    atom = [
        rank,
        1.0 / rank,
        scale,
        score,
        math.log(max(score, 1e-300)),
        score * scale,
        float(rank <= 1),
        float(rank <= 4),
        float(scale >= 0.05),
    ]
    proxy = query_features(proxy_scores)
    return {
        'atom_native': atom + native,
        'atom_proxy': atom + proxy,
        'atom_proxy_native': atom + proxy + native,
    }


def build_rows(
    *,
    native_map: dict[tuple[str, str], list[float]],
    proxy_map: dict[tuple[str, str], list[float]],
    replay: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    atom_rows = []
    query_rows = {}
    for query_row in replay['query_rows']:
        key = (str(query_row['dataset']), str(query_row['query_id']))
        query_rows[key] = query_row
    for row in replay['atom_rows']:
        key = (str(row['dataset']), str(row['query_id']))
        if key not in native_map or key not in proxy_map:
            continue
        delta = row['delta']
        atom_rows.append({
            'atom_id': int(row['atom_id']),
            'dataset': key[0],
            'features': atom_feature_row(
                row,
                native=native_map[key],
                proxy_scores=proxy_map[key],
            ),
            'is_gain': utility(delta) > 0,
            'is_safe': bool(row['is_safe']),
            'is_safe_gain': bool(row['is_safe_gain']),
            'metrics': row['metrics'],
            'name': str(row['name']),
            'query_id': key[1],
        })
    return atom_rows, query_rows


def train_lodo_scores(
    rows: list[dict[str, Any]],
    *,
    feature_set: str,
    label_name: str,
) -> dict[tuple[str, str, str], float]:
    scores: dict[tuple[str, str, str], float] = {}
    datasets = sorted({row['dataset'] for row in rows})
    for heldout in datasets:
        train = [row for row in rows if row['dataset'] != heldout]
        test = [row for row in rows if row['dataset'] == heldout]
        y_train = np.asarray([int(row[label_name]) for row in train])
        if len(set(y_train.tolist())) < 2:
            for row in test:
                scores[(row['dataset'], row['query_id'], row['name'])] = 0.0
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1156,
            ),
        )
        model.fit(
            np.asarray(
                [row['features'][feature_set] for row in train],
                dtype=np.float32,
            ),
            y_train,
        )
        probs = model.predict_proba(
            np.asarray(
                [row['features'][feature_set] for row in test],
                dtype=np.float32,
            ),
        )[:, 1]
        for row, prob in zip(test, probs):
            scores[(row['dataset'], row['query_id'], row['name'])] = float(prob)
    return scores


def choose_metrics(
    query_rows: dict[tuple[str, str], dict[str, Any]],
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    *,
    action: str,
    dataset: str,
    query_id: str,
) -> dict[str, float]:
    if action == 'base':
        source = query_rows[(dataset, query_id)]['base']
    else:
        source = atom_by_key[(dataset, query_id, action)]['metrics']
    return {
        metric: float(source[metric])
        for metric in METRICS
    }


def macro_for_actions(
    query_rows: dict[tuple[str, str], dict[str, Any]],
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    action_by_key: dict[tuple[str, str], str],
) -> dict[str, float]:
    totals = {metric: 0.0 for metric in METRICS}
    for dataset, query_id in sorted(query_rows):
        metrics = choose_metrics(
            query_rows,
            atom_by_key,
            action=action_by_key[(dataset, query_id)],
            dataset=dataset,
            query_id=query_id,
        )
        for metric in METRICS:
            totals[metric] += metrics[metric]
    return {
        metric: value / len(query_rows)
        for metric, value in totals.items()
    }


def deltas(base: dict[str, float], current: dict[str, float]) -> dict[str, float]:
    return {
        metric: current[metric] - base[metric]
        for metric in METRICS
    }


def dataset_deltas(
    query_rows: dict[tuple[str, str], dict[str, Any]],
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    action_by_key: dict[tuple[str, str], str],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for key, row in query_rows.items():
        grouped[key[0]][key] = row
    out = {}
    for dataset, rows in sorted(grouped.items()):
        base_actions = {key: 'base' for key in rows}
        current_actions = {
            key: action_by_key[key]
            for key in rows
        }
        base_macro = macro_for_actions(rows, atom_by_key, base_actions)
        current_macro = macro_for_actions(rows, atom_by_key, current_actions)
        out[dataset] = deltas(base_macro, current_macro)
    return out


def summarize_policy(
    query_rows: dict[tuple[str, str], dict[str, Any]],
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    action_by_key: dict[tuple[str, str], str],
    base_macro: dict[str, float],
) -> dict[str, Any]:
    macro = macro_for_actions(query_rows, atom_by_key, action_by_key)
    ds_delta = dataset_deltas(query_rows, atom_by_key, action_by_key)
    return {
        'action_counts': dict(Counter(action_by_key.values())),
        'dataset_delta': ds_delta,
        'delta': deltas(base_macro, macro),
        'macro': macro,
        'min_dataset_delta': {
            metric: min(row[metric] for row in ds_delta.values())
            for metric in METRICS
        },
    }


def oracle_single_actions(
    query_rows: dict[tuple[str, str], dict[str, Any]],
) -> dict[tuple[str, str], str]:
    return {
        key: str(row['oracle_single_action'])
        for key, row in query_rows.items()
    }


def policy_actions(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    gain_scores: dict[tuple[str, str, str], float],
    *,
    threshold: float,
) -> dict[tuple[str, str], str]:
    by_query: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in atom_rows:
        by_query[(row['dataset'], row['query_id'])].append(row)
    actions = {}
    for key in query_rows:
        best_name = 'base'
        best_score = threshold
        for row in by_query.get(key, []):
            score = gain_scores.get((key[0], key[1], row['name']), 0.0)
            if score > best_score:
                best_name = row['name']
                best_score = score
        actions[key] = best_name
    return actions


def combo_policy_actions(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    gain_scores: dict[tuple[str, str, str], float],
    safe_scores: dict[tuple[str, str, str], float],
    *,
    gain_threshold: float,
    safe_threshold: float,
) -> dict[tuple[str, str], str]:
    by_query: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in atom_rows:
        by_query[(row['dataset'], row['query_id'])].append(row)
    actions = {}
    for key in query_rows:
        best_name = 'base'
        best_score = gain_threshold
        for row in by_query.get(key, []):
            atom_key = (key[0], key[1], row['name'])
            gain_score = gain_scores.get(atom_key, 0.0)
            safe_score = safe_scores.get(atom_key, 0.0)
            if safe_score < safe_threshold:
                continue
            if gain_score > best_score:
                best_name = row['name']
                best_score = gain_score
        actions[key] = best_name
    return actions


def run(args: argparse.Namespace) -> dict[str, Any]:
    proxy_map = proxy_groups(args.m1151_root)
    native_map = native_features(args.m1154_root)
    replay = load_json(args.m1155_root / 'marginal_atom_replay.json')
    atom_rows, query_rows = build_rows(
        native_map=native_map,
        proxy_map=proxy_map,
        replay=replay,
    )
    atom_by_key = {
        (row['dataset'], row['query_id'], row['name']): row
        for row in atom_rows
    }
    base_actions = {key: 'base' for key in query_rows}
    base_macro = macro_for_actions(query_rows, atom_by_key, base_actions)
    policies = {
        'fixed_base': summarize_policy(
            query_rows,
            atom_by_key,
            base_actions,
            base_macro,
        ),
        'oracle_single': summarize_policy(
            query_rows,
            atom_by_key,
            oracle_single_actions(query_rows),
            base_macro,
        ),
    }
    for feature_set in ('atom_proxy', 'atom_native', 'atom_proxy_native'):
        scores = train_lodo_scores(
            atom_rows,
            feature_set=feature_set,
            label_name='is_safe_gain',
        )
        for threshold in THRESHOLDS:
            actions = policy_actions(
                atom_rows,
                query_rows,
                scores,
                threshold=threshold,
            )
            name = f'{feature_set}_safe_gain_t{threshold:.2f}'
            policies[name] = summarize_policy(
                query_rows,
                atom_by_key,
                actions,
                base_macro,
            )
        safe_scores = train_lodo_scores(
            atom_rows,
            feature_set=feature_set,
            label_name='is_safe',
        )
        for gain_threshold in (0.30, 0.50, 0.70):
            for safe_threshold in (0.50, 0.70, 0.90):
                actions = combo_policy_actions(
                    atom_rows,
                    query_rows,
                    scores,
                    safe_scores,
                    gain_threshold=gain_threshold,
                    safe_threshold=safe_threshold,
                )
                name = (
                    f'{feature_set}_combo_'
                    f'g{gain_threshold:.2f}_s{safe_threshold:.2f}'
                )
                policies[name] = summarize_policy(
                    query_rows,
                    atom_by_key,
                    actions,
                    base_macro,
                )
    return {
        'atom_count': len(atom_rows),
        'policies': policies,
        'query_count': len(query_rows),
        'schema': 'm1156_marginal_atom_policy_v1',
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1156 Marginal Atom Policy',
        '',
        'LODO atom-level policy over M1155 marginal native replay.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- atom_count: `{payload["atom_count"]}`',
        '',
        '| Policy | Actions | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 | min_ds_MAP | min_ds_NDCG |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['policies'].items():
        delta = row['delta']
        min_ds = row['min_dataset_delta']
        actions = ', '.join(
            f'{key}:{value}'
            for key, value in sorted(row['action_counts'].items())
        )
        if len(actions) > 80:
            actions = actions[:77] + '...'
        lines.append(
            f'| `{name}` | {actions} | '
            f'{delta["candidate_upper_bound"]:+.6f} | '
            f'{delta["recall_at_100"]:+.6f} | '
            f'{delta["map_at_100"]:+.6f} | '
            f'{delta["ndcg_at_10"]:+.6f} | '
            f'{delta["mrr_at_20"]:+.6f} | '
            f'{min_ds["map_at_100"]:+.6f} | '
            f'{min_ds["ndcg_at_10"]:+.6f} |'
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'marginal_atom_policy.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload['policies'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
