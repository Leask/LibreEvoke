#!/usr/bin/env python3
"""M1157 atom-feature safety policy for marginal atom admission.

M1155 showed that a single admitted atom can recover sizeable native gains.
M1156 showed that atom rank/proxy/native-query features are not enough to
identify those atoms safely.  This audit reconnects each M1155 marginal atom
label to the M1148/M1151 atom proposal feature vector and tests whether those
inference-time features improve leave-one-dataset-out admission policies.
"""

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

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1153_admission_policy_proxy import METRICS
from audit_m1153_admission_policy_proxy import query_features
from audit_m1153_admission_policy_proxy import utility
from audit_m1156_marginal_atom_policy import macro_for_actions
from audit_m1156_marginal_atom_policy import summarize_policy
from train_m1148_boundary_atom_target_recovery import FEATURE_NAMES
from train_m1151_admission_proxy_recovery import DEFAULT_M1150_ROOT
from train_m1151_admission_proxy_recovery import build_rows as build_m1151_rows


DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_M1154_ROOT = Path('runs/m1154_native_boundary_risk_policy_v1')
DEFAULT_M1155_ROOT = Path('runs/m1155_marginal_atom_admission_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1157_atom_feature_safety_policy_v1')
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
THRESHOLDS = (0.30, 0.50, 0.70, 0.90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1157 atom-feature safety policies.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default=DEFAULT_ATOM_SCHEMA)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1150-root', type=Path, default=DEFAULT_M1150_ROOT)
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1154-root', type=Path, default=DEFAULT_M1154_ROOT)
    parser.add_argument('--m1155-root', type=Path, default=DEFAULT_M1155_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--proposal-docs', type=int, default=500)
    parser.add_argument('--force-rebuild-features', action='store_true')
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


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


def proposal_feature_map(
    args: argparse.Namespace,
) -> dict[tuple[str, str, int], list[float]]:
    cache_path = args.output_root / 'proposal_feature_rows.json'
    if cache_path.exists() and not args.force_rebuild_features:
        payload = load_json(cache_path)
        return {
            (str(row['dataset']), str(row['query_id']), int(row['atom_id'])): [
                float(value) for value in row['features']
            ]
            for row in payload['rows']
        }
    rows = build_m1151_rows(args)
    payload = {
        'feature_names': list(FEATURE_NAMES),
        'row_count': len(rows),
        'rows': [
            {
                'atom_id': int(row['atom_id']),
                'dataset': str(row['dataset']),
                'features': [float(value) for value in row['features']],
                'query_id': str(row['query_id']),
            }
            for row in rows
        ],
        'schema': 'm1157_proposal_feature_rows_v1',
    }
    cache_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return {
        (str(row['dataset']), str(row['query_id']), int(row['atom_id'])): [
            float(value) for value in row['features']
        ]
        for row in rows
    }


def atom_context_features(atom_row: dict[str, Any]) -> list[float]:
    score = float(atom_row['score'])
    scale = float(atom_row['scale'])
    rank = float(atom_row['atom_rank'])
    return [
        rank,
        1.0 / max(rank, 1.0),
        scale,
        score,
        math.log(max(score, 1e-300)),
        score * scale,
        float(rank <= 1),
        float(rank <= 2),
        float(rank <= 4),
        float(rank <= 8),
        float(scale >= 0.05),
    ]


def build_feature_sets(
    atom_row: dict[str, Any],
    *,
    native: list[float],
    proposal: list[float],
    proxy_scores: list[float],
) -> dict[str, list[float]]:
    atom = atom_context_features(atom_row) + proposal
    proxy = query_features(proxy_scores)
    return {
        'proposal_atom': atom,
        'proposal_proxy': atom + proxy,
        'proposal_native': atom + native,
        'proposal_proxy_native': atom + proxy + native,
    }


def build_rows(
    *,
    native_map: dict[tuple[str, str], list[float]],
    proposal_map: dict[tuple[str, str, int], list[float]],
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
        proposal_key = (key[0], key[1], int(row['atom_id']))
        if key not in native_map or key not in proxy_map:
            continue
        if proposal_key not in proposal_map:
            continue
        delta = row['delta']
        atom_rows.append({
            'atom_id': int(row['atom_id']),
            'dataset': key[0],
            'features': build_feature_sets(
                row,
                native=native_map[key],
                proposal=proposal_map[proposal_key],
                proxy_scores=proxy_map[key],
            ),
            'is_gain': utility(delta) > 0,
            'is_mrr_safe': float(delta['mrr_at_20']) >= -1.0e-12,
            'is_rank_safe': (
                float(delta['ndcg_at_10']) >= -1.0e-12
                and float(delta['mrr_at_20']) >= -1.0e-12
            ),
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
                random_state=1157,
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


def policy_actions(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    gain_scores: dict[tuple[str, str, str], float],
    *,
    threshold: float,
) -> dict[tuple[str, str], str]:
    return guarded_policy_actions(
        atom_rows,
        query_rows,
        gain_scores,
        guard_scores={},
        rank_scores={},
        gain_threshold=threshold,
        guard_threshold=0.0,
        rank_threshold=0.0,
    )


def guarded_policy_actions(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    gain_scores: dict[tuple[str, str, str], float],
    guard_scores: dict[tuple[str, str, str], float],
    rank_scores: dict[tuple[str, str, str], float],
    *,
    gain_threshold: float,
    guard_threshold: float,
    rank_threshold: float,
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
            guard_score = guard_scores.get(atom_key, 1.0)
            rank_score = rank_scores.get(atom_key, 1.0)
            if guard_score < guard_threshold:
                continue
            if rank_score < rank_threshold:
                continue
            if gain_score > best_score:
                best_name = row['name']
                best_score = gain_score
        actions[key] = best_name
    return actions


def oracle_single_actions(
    query_rows: dict[tuple[str, str], dict[str, Any]],
) -> dict[tuple[str, str], str]:
    return {
        key: str(row['oracle_single_action'])
        for key, row in query_rows.items()
    }


def label_summary(atom_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'gain_rate': mean([float(row['is_gain']) for row in atom_rows]),
        'mrr_safe_rate': mean([float(row['is_mrr_safe']) for row in atom_rows]),
        'rank_safe_rate': mean([float(row['is_rank_safe']) for row in atom_rows]),
        'safe_gain_rate': mean([float(row['is_safe_gain']) for row in atom_rows]),
        'safe_rate': mean([float(row['is_safe']) for row in atom_rows]),
    }


def row_floor_clean(policy: dict[str, Any]) -> bool:
    return all(
        float(policy['min_dataset_delta'][metric]) >= -1.0e-12
        for metric in METRICS
    )


def best_policies(policies: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, row in policies.items():
        delta = row['delta']
        rows.append({
            'name': name,
            'row_floor_clean': row_floor_clean(row),
            'score': (
                float(delta['recall_at_100'])
                + float(delta['map_at_100'])
                + float(delta['ndcg_at_10'])
                + float(delta['mrr_at_20'])
            ),
            'delta': delta,
            'min_dataset_delta': row['min_dataset_delta'],
            'action_counts': row['action_counts'],
        })
    rows.sort(key=lambda row: row['score'], reverse=True)
    return rows[:20]


def run(args: argparse.Namespace) -> dict[str, Any]:
    proxy_map = proxy_groups(args.m1151_root)
    native_map = native_features(args.m1154_root)
    proposal_map = proposal_feature_map(args)
    replay = load_json(args.m1155_root / 'marginal_atom_replay.json')
    atom_rows, query_rows = build_rows(
        native_map=native_map,
        proposal_map=proposal_map,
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
    for feature_set in (
        'proposal_atom',
        'proposal_proxy',
        'proposal_native',
        'proposal_proxy_native',
    ):
        gain_scores = train_lodo_scores(
            atom_rows,
            feature_set=feature_set,
            label_name='is_safe_gain',
        )
        safe_scores = train_lodo_scores(
            atom_rows,
            feature_set=feature_set,
            label_name='is_safe',
        )
        rank_scores = train_lodo_scores(
            atom_rows,
            feature_set=feature_set,
            label_name='is_rank_safe',
        )
        for threshold in THRESHOLDS:
            actions = policy_actions(
                atom_rows,
                query_rows,
                gain_scores,
                threshold=threshold,
            )
            name = f'{feature_set}_gain_t{threshold:.2f}'
            policies[name] = summarize_policy(
                query_rows,
                atom_by_key,
                actions,
                base_macro,
            )
        for gain_threshold in (0.30, 0.50, 0.70):
            for safe_threshold in (0.50, 0.70, 0.90):
                for rank_threshold in (0.50, 0.70, 0.90):
                    actions = guarded_policy_actions(
                        atom_rows,
                        query_rows,
                        gain_scores,
                        safe_scores,
                        rank_scores,
                        gain_threshold=gain_threshold,
                        guard_threshold=safe_threshold,
                        rank_threshold=rank_threshold,
                    )
                    name = (
                        f'{feature_set}_guarded_'
                        f'g{gain_threshold:.2f}_'
                        f's{safe_threshold:.2f}_'
                        f'r{rank_threshold:.2f}'
                    )
                    policies[name] = summarize_policy(
                        query_rows,
                        atom_by_key,
                        actions,
                        base_macro,
                    )
    return {
        'atom_count': len(atom_rows),
        'best_policies': best_policies(policies),
        'feature_sets': [
            'proposal_atom',
            'proposal_proxy',
            'proposal_native',
            'proposal_proxy_native',
        ],
        'label_summary': label_summary(atom_rows),
        'policies': policies,
        'query_count': len(query_rows),
        'schema': 'm1157_atom_feature_safety_policy_v1',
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
        '# M1157 Atom Feature Safety Policy',
        '',
        'LODO atom-level policy over M1155 marginal native replay, now',
        'joined with M1148/M1151 proposal atom support and impact features.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- atom_count: `{payload["atom_count"]}`',
        f'- safe_rate: `{labels["safe_rate"]:.6f}`',
        f'- safe_gain_rate: `{labels["safe_gain_rate"]:.6f}`',
        f'- rank_safe_rate: `{labels["rank_safe_rate"]:.6f}`',
        '',
        '## Top Policies By Macro Utility Delta',
        '',
        '| Policy | Actions | row_floor_clean | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 | min_ds_MAP | min_ds_NDCG | min_ds_MRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['best_policies']:
        policy = payload['policies'][row['name']]
        lines.append(policy_line(row['name'], policy))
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
    clean_rows.sort(
        key=lambda item: (
            item[1]['delta']['recall_at_100']
            + item[1]['delta']['map_at_100']
            + item[1]['delta']['ndcg_at_10']
            + item[1]['delta']['mrr_at_20']
        ),
        reverse=True,
    )
    if clean_rows:
        for name, row in clean_rows[:20]:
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
    (args.output_root / 'atom_feature_safety_policy.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps({
        'atom_count': payload['atom_count'],
        'best_policies': payload['best_policies'][:5],
        'label_summary': payload['label_summary'],
        'query_count': payload['query_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
