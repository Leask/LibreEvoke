#!/usr/bin/env python3
"""M1160 compact multi-task atom selector.

M1159 found a small clean gain by adding a protected-boundary auxiliary label
to the M1157 proposal/proxy atom gate.  M1160 keeps the compact feature surface
and tests whether soft multi-task composition recovers more clean utility than
hard threshold gates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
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

from audit_m1156_marginal_atom_policy import macro_for_actions
from audit_m1156_marginal_atom_policy import summarize_policy
from audit_m1157_atom_feature_safety_policy import row_floor_clean
from audit_m1159_protected_boundary_witness_policy import build_rows
from audit_m1159_protected_boundary_witness_policy import native_features
from audit_m1159_protected_boundary_witness_policy import oracle_single_actions
from audit_m1159_protected_boundary_witness_policy import proposal_feature_map
from audit_m1159_protected_boundary_witness_policy import proxy_groups
from audit_m1159_protected_boundary_witness_policy import score_policy


DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_M1154_ROOT = Path('runs/m1154_native_boundary_risk_policy_v1')
DEFAULT_M1155_ROOT = Path('runs/m1155_marginal_atom_admission_v1')
DEFAULT_M1157_ROOT = Path('runs/m1157_atom_feature_safety_policy_v1')
DEFAULT_M1159_ROOT = Path('runs/m1159_protected_boundary_witness_policy_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1160_compact_multitask_atom_selector_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit compact multi-task atom selector policies.',
    )
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1154-root', type=Path, default=DEFAULT_M1154_ROOT)
    parser.add_argument('--m1155-root', type=Path, default=DEFAULT_M1155_ROOT)
    parser.add_argument('--m1157-root', type=Path, default=DEFAULT_M1157_ROOT)
    parser.add_argument('--m1159-root', type=Path, default=DEFAULT_M1159_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def load_witness_map(
    root: Path,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    payload = load_json(root / 'protected_boundary_witness_rows.json')
    return {
        (str(row['dataset']), str(row['query_id']), str(row['name'])): row
        for row in payload['rows']
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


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
                random_state=1160,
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


def group_by_query(
    atom_rows: list[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in atom_rows:
        grouped[(row['dataset'], row['query_id'])].append(row)
    return grouped


def product_score(
    atom_key: tuple[str, str, str],
    scores: dict[str, dict[tuple[str, str, str], float]],
    *,
    entrant_weight: float,
    exit_power: float,
    rank_power: float,
    safe_power: float,
) -> float:
    gain = scores['is_safe_gain'].get(atom_key, 0.0)
    safe = scores['is_safe'].get(atom_key, 0.0)
    rank = scores['is_rank_safe'].get(atom_key, 0.0)
    no_exit = scores['no_relevant_exit'].get(atom_key, 0.0)
    entrant = scores['has_relevant_entrant'].get(atom_key, 0.0)
    return (
        gain
        * max(safe, 1.0e-6) ** safe_power
        * max(rank, 1.0e-6) ** rank_power
        * max(no_exit, 1.0e-6) ** exit_power
        * (1.0 + entrant_weight * entrant)
    )


def penalty_score(
    atom_key: tuple[str, str, str],
    scores: dict[str, dict[tuple[str, str, str], float]],
    *,
    entrant_weight: float,
    exit_penalty: float,
    rank_penalty: float,
    safe_penalty: float,
) -> float:
    gain = scores['is_safe_gain'].get(atom_key, 0.0)
    safe = scores['is_safe'].get(atom_key, 0.0)
    rank = scores['is_rank_safe'].get(atom_key, 0.0)
    no_exit = scores['no_relevant_exit'].get(atom_key, 0.0)
    entrant = scores['has_relevant_entrant'].get(atom_key, 0.0)
    return (
        gain
        + entrant_weight * entrant
        - safe_penalty * (1.0 - safe)
        - rank_penalty * (1.0 - rank)
        - exit_penalty * (1.0 - no_exit)
    )


def select_actions(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    scores: dict[str, dict[tuple[str, str, str], float]],
    *,
    mode: str,
    params: dict[str, float],
    threshold: float,
) -> dict[tuple[str, str], str]:
    grouped = group_by_query(atom_rows)
    actions = {}
    for key in query_rows:
        best_name = 'base'
        best_score = threshold
        for row in grouped.get(key, []):
            atom_key = (key[0], key[1], row['name'])
            if mode == 'product':
                score = product_score(atom_key, scores, **params)
            elif mode == 'penalty':
                score = penalty_score(atom_key, scores, **params)
            else:
                raise ValueError(f'unknown mode: {mode}')
            if score > best_score:
                best_name = row['name']
                best_score = score
        actions[key] = best_name
    return actions


def hard_guard_actions(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    scores: dict[str, dict[tuple[str, str, str], float]],
    *,
    exit_threshold: float,
    gain_threshold: float,
    rank_threshold: float,
    safe_threshold: float,
) -> dict[tuple[str, str], str]:
    grouped = group_by_query(atom_rows)
    actions = {}
    for key in query_rows:
        best_name = 'base'
        best_score = gain_threshold
        for row in grouped.get(key, []):
            atom_key = (key[0], key[1], row['name'])
            if scores['is_safe'].get(atom_key, 0.0) < safe_threshold:
                continue
            if scores['is_rank_safe'].get(atom_key, 0.0) < rank_threshold:
                continue
            if scores['no_relevant_exit'].get(atom_key, 0.0) < exit_threshold:
                continue
            gain = scores['is_safe_gain'].get(atom_key, 0.0)
            if gain > best_score:
                best_name = row['name']
                best_score = gain
        actions[key] = best_name
    return actions


def best_policies(policies: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, row in policies.items():
        rows.append({
            'action_counts': row['action_counts'],
            'delta': row['delta'],
            'min_dataset_delta': row['min_dataset_delta'],
            'name': name,
            'row_floor_clean': row_floor_clean(row),
            'score': score_policy(row),
        })
    rows.sort(key=lambda row: row['score'], reverse=True)
    return rows[:30]


def label_summary(atom_rows: list[dict[str, Any]]) -> dict[str, float]:
    names = (
        'has_relevant_entrant',
        'is_rank_safe',
        'is_safe',
        'is_safe_gain',
        'no_relevant_exit',
        'relevant_balance_positive',
    )
    return {
        f'{name}_rate': mean([float(row[name]) for row in atom_rows])
        for name in names
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    replay = load_json(args.m1155_root / 'marginal_atom_replay.json')
    proxy_map = proxy_groups(args.m1151_root)
    native_map = native_features(args.m1154_root)
    proposal_map = proposal_feature_map(args.m1157_root)
    witness_map = load_witness_map(args.m1159_root)
    atom_rows, query_rows = build_rows(
        native_map=native_map,
        proposal_map=proposal_map,
        proxy_map=proxy_map,
        replay=replay,
        witness_map=witness_map,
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
    feature_set = 'proposal_proxy'
    scores = {
        label: train_lodo_scores(
            atom_rows,
            feature_set=feature_set,
            label_name=label,
        )
        for label in (
            'has_relevant_entrant',
            'is_rank_safe',
            'is_safe',
            'is_safe_gain',
            'no_relevant_exit',
        )
    }
    for gain_threshold in (0.30, 0.50, 0.70):
        for safe_threshold in (0.50, 0.70, 0.90):
            for rank_threshold in (0.50, 0.70, 0.90):
                for exit_threshold in (0.00, 0.50, 0.70, 0.90):
                    actions = hard_guard_actions(
                        atom_rows,
                        query_rows,
                        scores,
                        exit_threshold=exit_threshold,
                        gain_threshold=gain_threshold,
                        rank_threshold=rank_threshold,
                        safe_threshold=safe_threshold,
                    )
                    name = (
                        f'hard_g{gain_threshold:.2f}_'
                        f's{safe_threshold:.2f}_'
                        f'r{rank_threshold:.2f}_'
                        f'e{exit_threshold:.2f}'
                    )
                    policies[name] = summarize_policy(
                        query_rows,
                        atom_by_key,
                        actions,
                        base_macro,
                    )
    product_params = []
    for safe_power in (0.5, 1.0, 2.0):
        for rank_power in (0.5, 1.0, 2.0):
            for exit_power in (0.0, 0.5, 1.0, 2.0):
                for entrant_weight in (0.0, 0.5, 1.0):
                    product_params.append({
                        'entrant_weight': entrant_weight,
                        'exit_power': exit_power,
                        'rank_power': rank_power,
                        'safe_power': safe_power,
                    })
    for idx, params in enumerate(product_params):
        for threshold in (0.05, 0.08, 0.10, 0.15, 0.20, 0.30):
            actions = select_actions(
                atom_rows,
                query_rows,
                scores,
                mode='product',
                params=params,
                threshold=threshold,
            )
            name = f'product_{idx:03d}_t{threshold:.2f}'
            policies[name] = summarize_policy(
                query_rows,
                atom_by_key,
                actions,
                base_macro,
            )
    penalty_params = []
    for safe_penalty in (0.10, 0.25, 0.50):
        for rank_penalty in (0.10, 0.25, 0.50):
            for exit_penalty in (0.00, 0.10, 0.25, 0.50):
                for entrant_weight in (0.0, 0.25, 0.50):
                    penalty_params.append({
                        'entrant_weight': entrant_weight,
                        'exit_penalty': exit_penalty,
                        'rank_penalty': rank_penalty,
                        'safe_penalty': safe_penalty,
                    })
    for idx, params in enumerate(penalty_params):
        for threshold in (-0.10, 0.00, 0.05, 0.10, 0.20, 0.30):
            actions = select_actions(
                atom_rows,
                query_rows,
                scores,
                mode='penalty',
                params=params,
                threshold=threshold,
            )
            name = f'penalty_{idx:03d}_t{threshold:.2f}'
            policies[name] = summarize_policy(
                query_rows,
                atom_by_key,
                actions,
                base_macro,
            )
    return {
        'atom_count': len(atom_rows),
        'best_policies': best_policies(policies),
        'feature_set': feature_set,
        'label_summary': label_summary(atom_rows),
        'policies': policies,
        'query_count': len(query_rows),
        'schema': 'm1160_compact_multitask_atom_selector_v1',
    }


def format_actions(actions: dict[str, int]) -> str:
    text = ', '.join(
        f'{key}:{value}'
        for key, value in sorted(actions.items())
    )
    if len(text) > 90:
        return text[:87] + '...'
    return text


def policy_line(name: str, row: dict[str, Any]) -> str:
    delta = row['delta']
    min_ds = row['min_dataset_delta']
    return (
        f'| `{name}` | {format_actions(row["action_counts"])} | '
        f'{str(row_floor_clean(row))} | '
        f'{delta["candidate_upper_bound"]:+.6f} | '
        f'{delta["recall_at_100"]:+.6f} | '
        f'{delta["map_at_100"]:+.6f} | '
        f'{delta["ndcg_at_10"]:+.6f} | '
        f'{delta["mrr_at_20"]:+.6f} | '
        f'{min_ds["map_at_100"]:+.6f} | '
        f'{min_ds["ndcg_at_10"]:+.6f} | '
        f'{min_ds["mrr_at_20"]:+.6f} |'
    )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    labels = payload['label_summary']
    lines = [
        '# M1160 Compact Multi-Task Atom Selector',
        '',
        'LODO policy audit using compact proposal/proxy features with',
        'multi-task heads for safe-gain, safe, rank-safe, no-relevant-exit,',
        'and relevant entrant.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- atom_count: `{payload["atom_count"]}`',
        f'- feature_set: `{payload["feature_set"]}`',
    ]
    for key, value in sorted(labels.items()):
        lines.append(f'- {key}: `{value:.6f}`')
    lines.extend([
        '',
        '## Top Policies By Macro Utility Delta',
        '',
        '| Policy | Actions | row_floor_clean | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 | min_ds_MAP | min_ds_NDCG | min_ds_MRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for item in payload['best_policies']:
        lines.append(policy_line(item['name'], payload['policies'][item['name']]))
    lines.extend([
        '',
        '## Row-Floor Clean Non-Base Policies',
        '',
        '| Policy | Actions | row_floor_clean | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 | min_ds_MAP | min_ds_NDCG | min_ds_MRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    clean_rows = [
        (name, row)
        for name, row in payload['policies'].items()
        if name != 'fixed_base'
        and row_floor_clean(row)
        and row['action_counts'].get('base', 0) < payload['query_count']
    ]
    clean_rows.sort(key=lambda item: score_policy(item[1]), reverse=True)
    if clean_rows:
        for name, row in clean_rows[:30]:
            lines.append(policy_line(name, row))
    else:
        lines.append('| none |  |  |  |  |  |  |  |  |  |  |')
    lines.extend([
        '',
        '## Baselines',
        '',
        '| Policy | Actions | row_floor_clean | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 | min_ds_MAP | min_ds_NDCG | min_ds_MRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name in ('fixed_base', 'oracle_single'):
        lines.append(policy_line(name, payload['policies'][name]))
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'compact_multitask_atom_selector.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps({
        'atom_count': payload['atom_count'],
        'best_policies': payload['best_policies'][:8],
        'label_summary': payload['label_summary'],
        'query_count': payload['query_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
