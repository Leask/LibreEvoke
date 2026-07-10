#!/usr/bin/env python3
"""M1154 native-boundary risk policy audit for learned admission."""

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
import psycopg
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import make_stream_namespace
from audit_m1144_native_tail_gate_features import mean_numeric
from audit_m1153_admission_policy_proxy import HIGH_ACTION
from audit_m1153_admission_policy_proxy import HIGH_THRESHOLDS
from audit_m1153_admission_policy_proxy import METRICS
from audit_m1153_admission_policy_proxy import SAFE_FALLBACK
from audit_m1153_admission_policy_proxy import dataset_deltas
from audit_m1153_admission_policy_proxy import deltas
from audit_m1153_admission_policy_proxy import entropy
from audit_m1153_admission_policy_proxy import is_safe
from audit_m1153_admission_policy_proxy import macro_for_actions
from audit_m1153_admission_policy_proxy import query_features
from audit_m1153_admission_policy_proxy import utility
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_M1152_ROOT = Path('runs/m1152_admission_proxy_native_replay_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1154_native_boundary_risk_policy_v1')
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
THRESHOLDS = (0.30, 0.50, 0.70, 0.90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit native-boundary risk policies for M1152 replay.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default=DEFAULT_ATOM_SCHEMA)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1152-root', type=Path, default=DEFAULT_M1152_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    return math.sqrt(mean([(value - avg) ** 2 for value in values]))


def numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    out = []
    for row in rows:
        value = row.get(key)
        if value is not None:
            out.append(float(value))
    return out


def count_present(rows: list[dict[str, Any]], key: str) -> float:
    return float(sum(row.get(key) is not None for row in rows))


def count_both_sources(rows: list[dict[str, Any]]) -> float:
    return float(sum(int(row.get('source_count') or 0) >= 2 for row in rows))


def value_at(rows: list[dict[str, Any]], key: str, rank: int) -> float:
    if len(rows) < rank:
        return 0.0
    value = rows[rank - 1].get(key)
    return float(value) if value is not None else 0.0


def score_stats(rows: list[dict[str, Any]], key: str) -> list[float]:
    values = numeric_values(rows, key)
    return [
        mean(values),
        std(values),
        max(values) if values else 0.0,
        min(values) if values else 0.0,
    ]


def native_features(
    *,
    query_atom_count: int,
    query_impacts: list[float],
    rows: list[dict[str, Any]],
) -> list[float]:
    top20 = rows[:20]
    top100 = rows[:100]
    top500 = rows[:500]
    top1000 = rows[:1000]
    abs_impacts = [abs(value) for value in query_impacts]
    source_top100 = numeric_values(top100, 'source_count')
    features = [
        float(len(rows)),
        float(query_atom_count),
        mean(abs_impacts),
        std(abs_impacts),
        max(abs_impacts) if abs_impacts else 0.0,
        mean_numeric(top20, 'fused_score'),
        mean_numeric(top100, 'fused_score'),
        mean_numeric(top500, 'fused_score'),
        value_at(rows, 'fused_score', 1) - value_at(rows, 'fused_score', 10),
        value_at(rows, 'fused_score', 10) - value_at(rows, 'fused_score', 100),
        value_at(rows, 'fused_score', 100) - value_at(rows, 'fused_score', 500),
        value_at(rows, 'p1_score', 1),
        value_at(rows, 'p1_score', 10),
        value_at(rows, 'p1_score', 100),
        value_at(rows, 'bm25_score', 1),
        value_at(rows, 'bm25_score', 10),
        value_at(rows, 'bm25_score', 100),
        count_present(top100, 'p1_rank') / 100.0,
        count_present(top100, 'bm25_rank') / 100.0,
        count_both_sources(top100) / 100.0,
        count_present(top500, 'p1_rank') / 500.0,
        count_present(top500, 'bm25_rank') / 500.0,
        count_both_sources(top500) / 500.0,
        count_present(top1000, 'p1_rank') / 1000.0,
        count_present(top1000, 'bm25_rank') / 1000.0,
        count_both_sources(top1000) / 1000.0,
        mean(source_top100),
        std(source_top100),
        entropy(source_top100),
    ]
    for key in (
        'p1_score',
        'bm25_score',
        'p1_weighted_score',
        'bm25_weighted_score',
    ):
        features.extend(score_stats(top20, key))
        features.extend(score_stats(top100, key))
    return features


def build_native_feature_map(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str], list[float]]:
    needed: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        needed[str(row['dataset'])].add(str(row['query_id']))
    doc_tables = fetch_doc_tables(args)
    out = {}
    with psycopg.connect(args.dsn) as conn:
        for dataset, query_ids in sorted(needed.items()):
            if dataset not in doc_tables:
                continue
            base_args = make_stream_namespace(
                args,
                dataset=dataset,
                doc_table=doc_tables[dataset],
                run_name='m1129',
            )
            id_args = argparse.Namespace(
                limit_queries=0,
                query_id_field='id',
                query_ids_file=None,
            )
            queries = load_query_map(id_args, base_args.query_atoms_jsonl)
            for query_id in sorted(query_ids):
                query = queries.get(query_id)
                if query is None:
                    continue
                ordered = order_rows(
                    stream_feature_rows(
                        conn,
                        args=base_args,
                        backend='table',
                        doc_ord_map_table='',
                        query=query,
                    ),
                    alpha=0.60,
                    gamma=1.00,
                    mode='m1132',
                )
                out[(dataset, query_id)] = native_features(
                    query_atom_count=len(query.atom_ids),
                    query_impacts=[float(value) for value in query.atom_impacts],
                    rows=ordered,
                )
    return out


def choose_metrics(row: dict[str, Any], action: str) -> dict[str, float]:
    return {
        metric: float(row['variants'][action][metric])
        for metric in METRICS
    }


def build_rows(
    *,
    native_map: dict[tuple[str, str], list[float]],
    proxy_map: dict[tuple[str, str], list[float]],
    replay: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for row in replay['query_rows']:
        key = (str(row['dataset']), str(row['query_id']))
        if key not in native_map or key not in proxy_map:
            continue
        high_delta = row['variants'][f'delta_{HIGH_ACTION}']
        rows.append({
            'dataset': key[0],
            'features': {
                'native': native_map[key],
                'proxy': query_features(proxy_map[key]),
                'proxy_native': query_features(proxy_map[key]) + native_map[key],
            },
            'high_gain': bool(utility(high_delta) > 0),
            'high_safe': bool(is_safe(high_delta)),
            'high_safe_gain': bool(is_safe(high_delta) and utility(high_delta) > 0),
            'query_id': key[1],
            'variants': row['variants'],
        })
    return rows


def lodo_binary_policy(
    rows: list[dict[str, Any]],
    *,
    feature_set: str,
    fallback_action: str,
    label_name: str,
    threshold: float,
) -> dict[tuple[str, str], str]:
    actions: dict[tuple[str, str], str] = {}
    datasets = sorted({row['dataset'] for row in rows})
    for heldout in datasets:
        train = [row for row in rows if row['dataset'] != heldout]
        test = [row for row in rows if row['dataset'] == heldout]
        y_train = [int(row[label_name]) for row in train]
        if len(set(y_train)) < 2:
            for row in test:
                actions[(row['dataset'], row['query_id'])] = fallback_action
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1154,
            ),
        )
        model.fit(
            np.asarray(
                [row['features'][feature_set] for row in train],
                dtype=np.float32,
            ),
            np.asarray(y_train),
        )
        probs = model.predict_proba(
            np.asarray(
                [row['features'][feature_set] for row in test],
                dtype=np.float32,
            ),
        )[:, 1]
        for row, prob in zip(test, probs):
            if prob >= threshold:
                action = HIGH_ACTION
            else:
                action = fallback_action
            actions[(row['dataset'], row['query_id'])] = action
    return actions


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


def summarize_policy(
    rows: list[dict[str, Any]],
    action_by_key: dict[tuple[str, str], str],
    base_macro: dict[str, float],
) -> dict[str, Any]:
    macro = macro_for_actions(rows, action_by_key)
    ds_delta = dataset_deltas(rows, action_by_key)
    min_dataset_delta = {
        metric: min(delta[metric] for delta in ds_delta.values())
        for metric in METRICS
    }
    return {
        'action_counts': dict(Counter(action_by_key.values())),
        'action_rows': action_rows(rows, action_by_key),
        'dataset_delta': ds_delta,
        'delta': deltas(base_macro, macro),
        'macro': macro,
        'min_dataset_delta': min_dataset_delta,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    replay = load_json(args.m1152_root / 'native_replay.json')
    proxy_map = proxy_groups(args.m1151_root)
    native_cache = args.output_root / 'native_boundary_features.json'
    if native_cache.exists():
        cached = load_json(native_cache)
        native_map = {
            (str(row['dataset']), str(row['query_id'])): [
                float(value) for value in row['features']
            ]
            for row in cached['rows']
        }
    else:
        native_map = build_native_feature_map(args, replay['query_rows'])
        native_cache.write_text(
            json.dumps({
                'rows': [
                    {
                        'dataset': dataset,
                        'features': features,
                        'query_id': query_id,
                    }
                    for (dataset, query_id), features in sorted(native_map.items())
                ],
                'schema': 'm1154_native_boundary_features_v1',
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    rows = build_rows(
        native_map=native_map,
        proxy_map=proxy_map,
        replay=replay,
    )
    base_actions = {
        (row['dataset'], row['query_id']): 'base'
        for row in rows
    }
    base_macro = macro_for_actions(rows, base_actions)
    policies = {
        'fixed_base': summarize_policy(rows, base_actions, base_macro),
    }
    for action in (SAFE_FALLBACK, HIGH_ACTION):
        action_map = {
            (row['dataset'], row['query_id']): action
            for row in rows
        }
        policies[f'fixed_{action}'] = summarize_policy(
            rows,
            action_map,
            base_macro,
        )
    for feature_set in ('proxy', 'native', 'proxy_native'):
        for label_name in ('high_safe', 'high_safe_gain'):
            for threshold in THRESHOLDS:
                for fallback_action in ('base', SAFE_FALLBACK):
                    action_map = lodo_binary_policy(
                        rows,
                        fallback_action=fallback_action,
                        feature_set=feature_set,
                        label_name=label_name,
                        threshold=threshold,
                    )
                    name = (
                        f'{feature_set}_{label_name}_'
                        f'fb{fallback_action}_t{threshold:.2f}'
                    )
                    policies[name] = summarize_policy(
                        rows,
                        action_map,
                        base_macro,
                    )
    return {
        'feature_sets': ['proxy', 'native', 'proxy_native'],
        'policies': policies,
        'query_count': len(rows),
        'schema': 'm1154_native_boundary_risk_policy_v1',
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1154 Native Boundary Risk Policy',
        '',
        'LODO audit of proxy/native/query-boundary risk policies over M1152.',
        '',
        f'- query_count: `{payload["query_count"]}`',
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
    (args.output_root / 'risk_policy.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload['policies'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
