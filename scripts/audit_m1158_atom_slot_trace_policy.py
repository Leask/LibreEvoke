#!/usr/bin/env python3
"""M1158 atom slot-trace policy for marginal atom admission.

M1157 found a small row-floor-clean deployed policy, but larger gains still
caused per-dataset regressions.  This audit adds inference-time candidate-slot
trace features: for each candidate atom delta, replay base and moved native
rankings, summarize top100 entrants/exits and boundary margins, then train a
LODO policy over those qrels-free traces.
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
from audit_m1144_native_tail_gate_features import parse_csv
from audit_m1153_admission_policy_proxy import METRICS
from audit_m1153_admission_policy_proxy import query_features
from audit_m1153_admission_policy_proxy import utility
from audit_m1156_marginal_atom_policy import macro_for_actions
from audit_m1156_marginal_atom_policy import summarize_policy
from audit_m1157_atom_feature_safety_policy import build_feature_sets
from audit_m1157_atom_feature_safety_policy import row_floor_clean
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from replay_m1155_marginal_atom_admission import moved_single_atom
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_M1154_ROOT = Path('runs/m1154_native_boundary_risk_policy_v1')
DEFAULT_M1155_ROOT = Path('runs/m1155_marginal_atom_admission_v1')
DEFAULT_M1157_ROOT = Path('runs/m1157_atom_feature_safety_policy_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1158_atom_slot_trace_policy_v1')
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
RANK_POINTS = (1, 10, 50, 95, 100, 101, 120, 200, 500)
SET_KS = (10, 50, 100, 200)
SCORE_KEYS = (
    'fused_score',
    'p1_score',
    'bm25_score',
    'p1_weighted_score',
    'bm25_weighted_score',
    'source_count',
)
THRESHOLDS = (0.30, 0.50, 0.70, 0.90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1158 atom slot-trace policies.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default=DEFAULT_ATOM_SCHEMA)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1154-root', type=Path, default=DEFAULT_M1154_ROOT)
    parser.add_argument('--m1155-root', type=Path, default=DEFAULT_M1155_ROOT)
    parser.add_argument('--m1157-root', type=Path, default=DEFAULT_M1157_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--force-rebuild-traces', action='store_true')
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    return math.sqrt(mean([(value - avg) ** 2 for value in values]))


def stats(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0, 0.0, 0.0]
    return [mean(values), std(values), min(values), max(values)]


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


def proposal_feature_map(root: Path) -> dict[tuple[str, str, int], list[float]]:
    payload = load_json(root / 'proposal_feature_rows.json')
    return {
        (str(row['dataset']), str(row['query_id']), int(row['atom_id'])): [
            float(value) for value in row['features']
        ]
        for row in payload['rows']
    }


def float_value(row: dict[str, Any] | None, key: str) -> float:
    if row is None:
        return 0.0
    value = row.get(key)
    if value is None:
        return 0.0
    return float(value)


def value_at(rows: list[dict[str, Any]], key: str, rank: int) -> float:
    if len(rows) < rank:
        return 0.0
    return float_value(rows[rank - 1], key)


def rows_by_doc(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in rows}


def ranks_by_doc(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {str(row['doc_id']): rank for rank, row in enumerate(rows, start=1)}


def top_set(rows: list[dict[str, Any]], k: int) -> set[str]:
    return {str(row['doc_id']) for row in rows[:k]}


def score_delta(
    base_row: dict[str, Any] | None,
    moved_row: dict[str, Any] | None,
    key: str,
) -> float:
    return float_value(moved_row, key) - float_value(base_row, key)


def doc_rank_stats(
    docs: set[str],
    *,
    base_rank: dict[str, int],
    base_rows: dict[str, dict[str, Any]],
    moved_rank: dict[str, int],
    moved_rows: dict[str, dict[str, Any]],
    missing_rank: int,
) -> list[float]:
    values = []
    values.extend(stats([float(base_rank.get(doc_id, missing_rank)) for doc_id in docs]))
    values.extend(stats([float(moved_rank.get(doc_id, missing_rank)) for doc_id in docs]))
    for key in SCORE_KEYS:
        values.extend(stats([
            float_value(base_rows.get(doc_id), key)
            for doc_id in docs
        ]))
        values.extend(stats([
            float_value(moved_rows.get(doc_id), key)
            for doc_id in docs
        ]))
        values.extend(stats([
            score_delta(base_rows.get(doc_id), moved_rows.get(doc_id), key)
            for doc_id in docs
        ]))
    return values


def trace_features(
    base_ordered: list[dict[str, Any]],
    moved_ordered: list[dict[str, Any]],
) -> list[float]:
    base_rows = rows_by_doc(base_ordered)
    moved_rows = rows_by_doc(moved_ordered)
    base_rank = ranks_by_doc(base_ordered)
    moved_rank = ranks_by_doc(moved_ordered)
    missing_rank = max(len(base_ordered), len(moved_ordered), 1) + 1
    out: list[float] = []
    for key in SCORE_KEYS:
        for rank in RANK_POINTS:
            base_value = value_at(base_ordered, key, rank)
            moved_value = value_at(moved_ordered, key, rank)
            out.extend([base_value, moved_value, moved_value - base_value])
    for k in SET_KS:
        base = top_set(base_ordered, k)
        moved = top_set(moved_ordered, k)
        intersection = base & moved
        entrants = moved - base
        exits = base - moved
        out.extend([
            float(len(intersection)) / max(k, 1),
            float(len(entrants)),
            float(len(exits)),
        ])
    base100 = top_set(base_ordered, 100)
    moved100 = top_set(moved_ordered, 100)
    entrants100 = moved100 - base100
    exits100 = base100 - moved100
    out.extend(doc_rank_stats(
        entrants100,
        base_rank=base_rank,
        base_rows=base_rows,
        moved_rank=moved_rank,
        moved_rows=moved_rows,
        missing_rank=missing_rank,
    ))
    out.extend(doc_rank_stats(
        exits100,
        base_rank=base_rank,
        base_rows=base_rows,
        moved_rank=moved_rank,
        moved_rows=moved_rows,
        missing_rank=missing_rank,
    ))
    changed = entrants100 | exits100
    out.extend(doc_rank_stats(
        changed,
        base_rank=base_rank,
        base_rows=base_rows,
        moved_rank=moved_rank,
        moved_rows=moved_rows,
        missing_rank=missing_rank,
    ))
    for key in SCORE_KEYS:
        out.extend([
            value_at(base_ordered, key, 100) - value_at(base_ordered, key, 101),
            value_at(moved_ordered, key, 100) - value_at(moved_ordered, key, 101),
            value_at(base_ordered, key, 95) - value_at(base_ordered, key, 100),
            value_at(moved_ordered, key, 95) - value_at(moved_ordered, key, 100),
        ])
    return out


def trace_feature_rows(args: argparse.Namespace) -> dict[tuple[str, str, str], list[float]]:
    cache_path = args.output_root / 'slot_trace_rows.json'
    if cache_path.exists() and not args.force_rebuild_traces:
        payload = load_json(cache_path)
        return {
            (str(row['dataset']), str(row['query_id']), str(row['name'])): [
                float(value) for value in row['features']
            ]
            for row in payload['rows']
        }
    replay = load_json(args.m1155_root / 'marginal_atom_replay.json')
    requested = set(parse_csv(args.datasets))
    atom_rows = [
        row for row in replay['atom_rows']
        if not requested or str(row['dataset']) in requested
    ]
    by_dataset_query: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in atom_rows:
        by_dataset_query[(str(row['dataset']), str(row['query_id']))].append(row)
    doc_tables = fetch_doc_tables(args)
    if requested:
        doc_tables = {
            dataset: table
            for dataset, table in doc_tables.items()
            if dataset in requested
        }
    out_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, doc_table in sorted(doc_tables.items()):
            query_ids = {
                query_id
                for row_dataset, query_id in by_dataset_query
                if row_dataset == dataset
            }
            if not query_ids:
                continue
            base_args = make_stream_namespace(
                args,
                dataset=dataset,
                doc_table=doc_table,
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
                base_ordered = order_rows(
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
                for atom_row in by_dataset_query[(dataset, query_id)]:
                    moved = moved_single_atom(
                        query,
                        atom_id=int(atom_row['atom_id']),
                        scale=float(atom_row['scale']),
                        score=float(atom_row['score']),
                    )
                    try:
                        moved_ordered = order_rows(
                            stream_feature_rows(
                                conn,
                                args=base_args,
                                backend='table',
                                doc_ord_map_table='',
                                query=moved,
                            ),
                            alpha=0.60,
                            gamma=1.00,
                            mode='m1132',
                        )
                    except psycopg.errors.NumericValueOutOfRange:
                        moved_ordered = base_ordered
                    out_rows.append({
                        'atom_id': int(atom_row['atom_id']),
                        'dataset': dataset,
                        'features': trace_features(base_ordered, moved_ordered),
                        'name': str(atom_row['name']),
                        'query_id': query_id,
                    })
    payload = {
        'row_count': len(out_rows),
        'rows': out_rows,
        'schema': 'm1158_slot_trace_rows_v1',
    }
    cache_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return {
        (str(row['dataset']), str(row['query_id']), str(row['name'])): [
            float(value) for value in row['features']
        ]
        for row in out_rows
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
        float(rank <= 4),
        float(scale >= 0.05),
    ]


def build_rows(
    *,
    native_map: dict[tuple[str, str], list[float]],
    proposal_map: dict[tuple[str, str, int], list[float]],
    proxy_map: dict[tuple[str, str], list[float]],
    replay: dict[str, Any],
    trace_map: dict[tuple[str, str, str], list[float]],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    atom_rows = []
    query_rows = {}
    for query_row in replay['query_rows']:
        key = (str(query_row['dataset']), str(query_row['query_id']))
        query_rows[key] = query_row
    for row in replay['atom_rows']:
        key = (str(row['dataset']), str(row['query_id']))
        proposal_key = (key[0], key[1], int(row['atom_id']))
        trace_key = (key[0], key[1], str(row['name']))
        if key not in native_map or key not in proxy_map:
            continue
        if proposal_key not in proposal_map or trace_key not in trace_map:
            continue
        proposal_sets = build_feature_sets(
            row,
            native=native_map[key],
            proposal=proposal_map[proposal_key],
            proxy_scores=proxy_map[key],
        )
        trace = trace_map[trace_key]
        atom = atom_context_features(row)
        proxy = query_features(proxy_map[key])
        delta = row['delta']
        atom_rows.append({
            'atom_id': int(row['atom_id']),
            'dataset': key[0],
            'features': {
                'slot_trace': atom + trace,
                'proposal_proxy': proposal_sets['proposal_proxy'],
                'proposal_proxy_trace': proposal_sets['proposal_proxy'] + trace,
                'proposal_proxy_native_trace': (
                    proposal_sets['proposal_proxy_native'] + trace
                ),
                'proxy_trace': atom + proxy + trace,
            },
            'is_gain': utility(delta) > 0,
            'is_map_safe': float(delta['map_at_100']) >= -1.0e-12,
            'is_rank_safe': (
                float(delta['ndcg_at_10']) >= -1.0e-12
                and float(delta['mrr_at_20']) >= -1.0e-12
            ),
            'is_recall_safe': float(delta['recall_at_100']) >= -1.0e-12,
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
                random_state=1158,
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


def guarded_policy_actions(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    gain_scores: dict[tuple[str, str, str], float],
    safe_scores: dict[tuple[str, str, str], float],
    rank_scores: dict[tuple[str, str, str], float],
    *,
    gain_threshold: float,
    rank_threshold: float,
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
            safe_score = safe_scores.get(atom_key, 1.0)
            rank_score = rank_scores.get(atom_key, 1.0)
            if safe_score < safe_threshold or rank_score < rank_threshold:
                continue
            gain_score = gain_scores.get(atom_key, 0.0)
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


def score_policy(row: dict[str, Any]) -> float:
    delta = row['delta']
    return (
        float(delta['recall_at_100'])
        + float(delta['map_at_100'])
        + float(delta['ndcg_at_10'])
        + float(delta['mrr_at_20'])
    )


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
    return rows[:24]


def run(args: argparse.Namespace) -> dict[str, Any]:
    replay = load_json(args.m1155_root / 'marginal_atom_replay.json')
    proxy_map = proxy_groups(args.m1151_root)
    native_map = native_features(args.m1154_root)
    proposal_map = proposal_feature_map(args.m1157_root)
    trace_map = trace_feature_rows(args)
    atom_rows, query_rows = build_rows(
        native_map=native_map,
        proposal_map=proposal_map,
        proxy_map=proxy_map,
        replay=replay,
        trace_map=trace_map,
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
        'slot_trace',
        'proxy_trace',
        'proposal_proxy',
        'proposal_proxy_trace',
        'proposal_proxy_native_trace',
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
                        rank_threshold=rank_threshold,
                        safe_threshold=safe_threshold,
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
            'slot_trace',
            'proxy_trace',
            'proposal_proxy',
            'proposal_proxy_trace',
            'proposal_proxy_native_trace',
        ],
        'policies': policies,
        'query_count': len(query_rows),
        'schema': 'm1158_atom_slot_trace_policy_v1',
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
    lines = [
        '# M1158 Atom Slot Trace Policy',
        '',
        'LODO atom-level policies using qrels-free base/moved native rank trace',
        'features: top100 entrants/exits, boundary margins, and score shifts.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- atom_count: `{payload["atom_count"]}`',
        '',
        '## Top Policies By Macro Utility Delta',
        '',
        '| Policy | Actions | row_floor_clean | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 | min_ds_MAP | min_ds_NDCG | min_ds_MRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for item in payload['best_policies']:
        row = payload['policies'][item['name']]
        lines.append(policy_line(item['name'], row))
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
        for name, row in clean_rows[:24]:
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
    (args.output_root / 'atom_slot_trace_policy.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps({
        'atom_count': payload['atom_count'],
        'best_policies': payload['best_policies'][:6],
        'query_count': payload['query_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
