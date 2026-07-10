#!/usr/bin/env python3
"""M1165 proposal-gap audit for detector-selected events.

M1164 showed that the M1163 direct detector beats the current M1161 generated
atom action on most non-MRR metrics.  M1165 separates selector error from
proposal/teacher error by comparing three options on detector-selected queries:

1. M1163 direct protected-tail action.
2. M1161 selected generated atom action.
3. M1155 oracle-safe best single generated atom in the existing proposal pool.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1153_admission_policy_proxy import METRICS
from audit_m1153_admission_policy_proxy import is_safe
from audit_m1153_admission_policy_proxy import utility
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1151_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1154_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1155_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1157_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1159_ROOT
from audit_m1162_stacked_selector_projection import DEFAULT_M1143_ROOT
from audit_m1162_stacked_selector_projection import DEFAULT_M1161_ROOT
from audit_m1162_stacked_selector_projection import action_delta as atom_delta
from audit_m1162_stacked_selector_projection import build_event_actions
from audit_m1162_stacked_selector_projection import load_best_stacked_spec
from audit_m1163_consensus_event_detector import DEFAULT_M1144_ROOT
from audit_m1163_consensus_event_detector import DEFAULT_M1145_ROOT
from audit_m1163_consensus_event_detector import DEFAULT_OUTPUT_ROOT as DEFAULT_M1163_ROOT
from audit_m1163_consensus_event_detector import action_delta as detector_delta
from audit_m1163_consensus_event_detector import consensus_action
from audit_m1163_consensus_event_detector import row_map
from audit_m1164_event_atom_join_audit import best_detector_policy
from audit_m1164_event_atom_join_audit import category_for
from audit_m1164_event_atom_join_audit import full_query_keys
from audit_m1164_event_atom_join_audit import m1143_choice_map


DEFAULT_OUTPUT_ROOT = Path('runs/m1165_detector_atom_proposal_gap_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit detector-selected atom proposal gap.',
    )
    parser.add_argument('--m1143-root', type=Path, default=DEFAULT_M1143_ROOT)
    parser.add_argument('--m1144-root', type=Path, default=DEFAULT_M1144_ROOT)
    parser.add_argument('--m1145-root', type=Path, default=DEFAULT_M1145_ROOT)
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1154-root', type=Path, default=DEFAULT_M1154_ROOT)
    parser.add_argument('--m1155-root', type=Path, default=DEFAULT_M1155_ROOT)
    parser.add_argument('--m1157-root', type=Path, default=DEFAULT_M1157_ROOT)
    parser.add_argument('--m1159-root', type=Path, default=DEFAULT_M1159_ROOT)
    parser.add_argument('--m1161-root', type=Path, default=DEFAULT_M1161_ROOT)
    parser.add_argument('--m1163-root', type=Path, default=DEFAULT_M1163_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def zero_metrics() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def metric_delta(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(right[metric]) - float(left[metric])
        for metric in METRICS
    }


def delta_from_metrics(
    base: dict[str, float],
    metrics: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(metrics[metric]) - float(base[metric])
        for metric in METRICS
    }


def dominates(
    left: dict[str, float],
    right: dict[str, float],
    *,
    metrics: tuple[str, ...] = METRICS,
) -> bool:
    return all(float(left[metric]) + 1.0e-12 >= float(right[metric])
               for metric in metrics)


def best_any_atom_delta(
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    key: tuple[str, str],
) -> tuple[str, dict[str, float]]:
    if key not in query_rows:
        return 'base', zero_metrics()
    base = query_rows[key]['base']
    best_name = 'base'
    best_delta = zero_metrics()
    best_score = 0.0
    for atom_key, row in atom_by_key.items():
        if atom_key[:2] != key:
            continue
        delta = delta_from_metrics(base, row['metrics'])
        score = utility(delta)
        if score > best_score:
            best_name = str(row['name'])
            best_delta = delta
            best_score = score
    return best_name, best_delta


def oracle_safe_atom_delta(
    query_rows: dict[tuple[str, str], dict[str, Any]],
    key: tuple[str, str],
) -> tuple[str, dict[str, float]]:
    if key not in query_rows:
        return 'base', zero_metrics()
    row = query_rows[key]
    action = str(row['oracle_single_action'])
    if action == 'base':
        return action, zero_metrics()
    delta = {
        metric: float(row['oracle_single_delta'][metric])
        for metric in METRICS
    }
    return action, delta


def selected_atom_delta(
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    actions: dict[tuple[str, str], str],
    key: tuple[str, str],
) -> tuple[str, dict[str, float]]:
    action = actions.get(key, 'base')
    if key not in actions or action == 'base':
        return action, zero_metrics()
    return action, atom_delta(
        atom_by_key,
        query_rows,
        action=action,
        dataset=key[0],
        query_id=key[1],
    )


def summarize(rows: list[dict[str, Any]], total_queries: int) -> dict[str, Any]:
    totals = {
        'best_any': zero_metrics(),
        'detector': zero_metrics(),
        'oracle_safe': zero_metrics(),
        'selected_atom': zero_metrics(),
    }
    counts = defaultdict(int)
    for row in rows:
        for key in totals:
            add_metrics(totals[key], row[f'{key}_delta'])
        if row['selected_atom_action'] != 'base':
            counts['selected_atom_moved'] += 1
        if row['oracle_safe_action'] != 'base':
            counts['oracle_safe_moved'] += 1
        if row['best_any_action'] != 'base':
            counts['best_any_moved'] += 1
        if row['selected_atom_action'] == row['oracle_safe_action']:
            counts['selected_equals_oracle_safe'] += 1
        if dominates(row['oracle_safe_delta'], row['selected_atom_delta']):
            counts['oracle_safe_dominates_selected'] += 1
        if dominates(row['oracle_safe_delta'], row['detector_delta']):
            counts['oracle_safe_dominates_detector'] += 1
        if dominates(row['best_any_delta'], row['detector_delta']):
            counts['best_any_dominates_detector'] += 1
        for metric in METRICS:
            if row['oracle_safe_delta'][metric] >= row['detector_delta'][metric]:
                counts[f'oracle_safe_ge_detector_{metric}'] += 1
    count = len(rows)
    return {
        'best_any_contribution_per_all_queries': mean_metrics(
            totals['best_any'],
            total_queries,
        ),
        'best_any_mean': mean_metrics(totals['best_any'], count),
        'counts': dict(counts),
        'count': count,
        'detector_contribution_per_all_queries': mean_metrics(
            totals['detector'],
            total_queries,
        ),
        'detector_mean': mean_metrics(totals['detector'], count),
        'oracle_safe_contribution_per_all_queries': mean_metrics(
            totals['oracle_safe'],
            total_queries,
        ),
        'oracle_safe_mean': mean_metrics(totals['oracle_safe'], count),
        'selected_atom_contribution_per_all_queries': mean_metrics(
            totals['selected_atom'],
            total_queries,
        ),
        'selected_atom_mean': mean_metrics(totals['selected_atom'], count),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    detector_policy = best_detector_policy(args.m1163_root)
    rows44 = row_map(args.m1144_root)
    rows45 = row_map(args.m1145_root)
    choices = m1143_choice_map(args.m1143_root)
    keys = full_query_keys(args.m1143_root)
    atom_spec = load_best_stacked_spec(args.m1161_root)
    (
        event_actions,
        atom_by_key,
        event_query_rows,
        _event_surface_queries,
    ) = build_event_actions(
        args,
        hard_policy=atom_spec['hard_policy'],
        product_policy=atom_spec['product_policy'],
    )
    atom_surface = set(event_actions)
    rows = []
    for key in keys:
        row44 = rows44[key]
        row45 = rows45[key]
        detector_action = consensus_action(
            row44,
            row45,
            mode=str(detector_policy['mode']),
            threshold44=float(detector_policy['threshold44']),
            threshold45=float(detector_policy['threshold45']),
        )
        if detector_action == 'abstain':
            continue
        direct_delta = detector_delta(row44, detector_action)
        selected_action, generated_delta = selected_atom_delta(
            atom_by_key,
            event_query_rows,
            event_actions,
            key,
        )
        oracle_action, oracle_delta = oracle_safe_atom_delta(
            event_query_rows,
            key,
        )
        best_action, best_delta = best_any_atom_delta(
            atom_by_key,
            event_query_rows,
            key,
        )
        rows.append({
            'best_any_action': best_action,
            'best_any_delta': best_delta,
            'category': category_for(
                key,
                atom_surface=atom_surface,
                choices=choices,
            ),
            'dataset': key[0],
            'detector_action': detector_action,
            'detector_delta': direct_delta,
            'oracle_safe_action': oracle_action,
            'oracle_safe_delta': oracle_delta,
            'query_id': key[1],
            'selected_atom_action': selected_action,
            'selected_atom_delta': generated_delta,
        })
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[row['category']].append(row)
    category_summary = {
        category: summarize(category_rows, len(keys))
        for category, category_rows in sorted(by_category.items())
    }
    overall = summarize(rows, len(keys))
    selected_vs_oracle = metric_delta(
        overall['selected_atom_contribution_per_all_queries'],
        overall['oracle_safe_contribution_per_all_queries'],
    )
    oracle_vs_detector = metric_delta(
        overall['detector_contribution_per_all_queries'],
        overall['oracle_safe_contribution_per_all_queries'],
    )
    return {
        'atom_policy': atom_spec,
        'category_summary': category_summary,
        'detector_policy': {
            'mode': detector_policy['mode'],
            'threshold44': detector_policy['threshold44'],
            'threshold45': detector_policy['threshold45'],
        },
        'oracle_safe_minus_detector': oracle_vs_detector,
        'overall': overall,
        'query_count': len(keys),
        'rows': rows,
        'schema': 'm1165_detector_atom_proposal_gap_v1',
        'selected_query_count': len(rows),
        'oracle_safe_minus_selected_atom': selected_vs_oracle,
    }


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f'{metrics["candidate_upper_bound"]:+.6f} | '
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f}'
    )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    overall = payload['overall']
    lines = [
        '# M1165 Detector Atom Proposal Gap',
        '',
        'M1165 compares M1163 detector direct actions against the current',
        'M1161 selected atom action and the M1155 oracle-safe best atom.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- detector_selected_query_count: `{payload["selected_query_count"]}`',
        f'- detector_policy: `{payload["detector_policy"]}`',
        f'- atom_policy: `{payload["atom_policy"]["best_policy"]}`',
        '',
        '## Selected-Query Contributions',
        '',
        '| View | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            '| detector_direct | '
            f'{metric_row(overall["detector_contribution_per_all_queries"])} |'
        ),
        (
            '| m1161_selected_atom | '
            f'{metric_row(overall["selected_atom_contribution_per_all_queries"])} |'
        ),
        (
            '| m1155_oracle_safe_atom | '
            f'{metric_row(overall["oracle_safe_contribution_per_all_queries"])} |'
        ),
        (
            '| best_any_atom | '
            f'{metric_row(overall["best_any_contribution_per_all_queries"])} |'
        ),
        (
            '| oracle_safe_minus_selected_atom | '
            f'{metric_row(payload["oracle_safe_minus_selected_atom"])} |'
        ),
        (
            '| oracle_safe_minus_detector | '
            f'{metric_row(payload["oracle_safe_minus_detector"])} |'
        ),
        '',
        '## Counts',
        '',
        '```json',
        json.dumps(overall['counts'], indent=2, sort_keys=True),
        '```',
        '',
        '## Category Summary',
        '',
        '| Category | Count | Detector dCUB | Detector dRecall | Detector dMAP | '
        'Detector dNDCG | Detector dMRR | Oracle dCUB | Oracle dRecall | '
        'Oracle dMAP | Oracle dNDCG | Oracle dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for category, row in payload['category_summary'].items():
        lines.append(
            f'| `{category}` | {row["count"]} | '
            f'{metric_row(row["detector_contribution_per_all_queries"])} | '
            f'{metric_row(row["oracle_safe_contribution_per_all_queries"])} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If oracle-safe atoms approach detector direct gains, the selector is',
        '  the bottleneck.',
        '- If oracle-safe atoms remain far below detector direct gains, the',
        '  current generated-atom proposal/teacher is the bottleneck.',
        '- If best-any atoms beat oracle-safe atoms but violate safety, the next',
        '  objective needs explicit dense-equivalence constraints rather than',
        '  pure utility maximization.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'detector_atom_proposal_gap.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'oracle_safe_minus_detector': payload['oracle_safe_minus_detector'],
        'oracle_safe_minus_selected_atom': (
            payload['oracle_safe_minus_selected_atom']
        ),
        'overall': payload['overall'],
        'query_count': payload['query_count'],
        'selected_query_count': payload['selected_query_count'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
