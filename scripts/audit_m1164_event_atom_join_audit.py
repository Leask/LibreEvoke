#!/usr/bin/env python3
"""M1164 join audit for event detector and atom recovery.

M1163 found a clean deployable event detector.  M1161 found a clean atom
recovery policy on M1147/M1155 recall-gain event queries.  M1164 joins those
surfaces to determine whether the next useful work is broader atom replay,
oracle-safe teacher expansion, or stopping this branch.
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


DEFAULT_OUTPUT_ROOT = Path('runs/m1164_event_atom_join_audit_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit join between M1163 detector and M1161 atoms.',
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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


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


def metric_score(metrics: dict[str, float]) -> float:
    return sum(float(metrics[metric]) for metric in METRICS)


def has_guard_harm(metrics: dict[str, float]) -> bool:
    return any(
        float(metrics[metric]) < -1.0e-12
        for metric in (
            'candidate_upper_bound',
            'map_at_100',
            'ndcg_at_10',
            'mrr_at_20',
        )
    )


def m1143_choice_map(root: Path) -> dict[tuple[str, str], dict[str, str]]:
    payload = load_json(root / 'summary.json')
    out = {}
    for dataset_payload in payload['datasets']:
        dataset = str(dataset_payload['dataset'])
        for row in dataset_payload['query_rows']:
            key = (dataset, str(row['query_id']))
            out[key] = {
                'oracle_recall_gain': str(row['oracle_recall_gain_choice']),
                'oracle_safe': str(row['oracle_safe_choice']),
            }
    return out


def full_query_keys(root: Path) -> list[tuple[str, str]]:
    payload = load_json(root / 'summary.json')
    keys = []
    for dataset_payload in payload['datasets']:
        dataset = str(dataset_payload['dataset'])
        for row in dataset_payload['query_rows']:
            keys.append((dataset, str(row['query_id'])))
    return sorted(keys)


def best_detector_policy(root: Path) -> dict[str, Any]:
    payload = load_json(root / 'consensus_event_detector.json')
    if not payload['best_clean']:
        raise ValueError('M1163 has no clean detector policy')
    return payload['best_clean'][0]


def category_for(
    key: tuple[str, str],
    *,
    atom_surface: set[tuple[str, str]],
    choices: dict[tuple[str, str], dict[str, str]],
) -> str:
    if key in atom_surface:
        return 'recall_gain_atom_surface'
    if choices[key]['oracle_safe'] != 'abstain':
        return 'safe_only_no_atom_surface'
    return 'no_oracle_event'


def summarize_group(rows: list[dict[str, Any]], total_queries: int) -> dict[str, Any]:
    detector_total = zero_metrics()
    atom_total = zero_metrics()
    hybrid_total = zero_metrics()
    selected = 0
    moved_atom = 0
    guard_harm = 0
    positive_detector_score = 0
    for row in rows:
        if row['detector_action'] != 'abstain':
            selected += 1
        if row['atom_action'] != 'base':
            moved_atom += 1
        if has_guard_harm(row['detector_delta']):
            guard_harm += 1
        if metric_score(row['detector_delta']) > 0.0:
            positive_detector_score += 1
        add_metrics(detector_total, row['detector_delta'])
        add_metrics(atom_total, row['atom_delta'])
        add_metrics(hybrid_total, row['hybrid_delta'])
    count = len(rows)
    return {
        'atom_contribution_per_all_queries': mean_metrics(atom_total, total_queries),
        'atom_mean': mean_metrics(atom_total, count),
        'count': count,
        'detector_contribution_per_all_queries': mean_metrics(
            detector_total,
            total_queries,
        ),
        'detector_guard_harm_count': guard_harm,
        'detector_mean': mean_metrics(detector_total, count),
        'hybrid_contribution_per_all_queries': mean_metrics(
            hybrid_total,
            total_queries,
        ),
        'hybrid_mean': mean_metrics(hybrid_total, count),
        'positive_detector_score_count': positive_detector_score,
        'selected_count': selected,
        'selected_rate': selected / count if count else 0.0,
        'atom_moved_count': moved_atom,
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
        direct_delta = detector_delta(row44, detector_action)
        atom_action = event_actions.get(key, 'base')
        generated_delta = (
            atom_delta(
                atom_by_key,
                event_query_rows,
                action=atom_action,
                dataset=key[0],
                query_id=key[1],
            )
            if key in event_actions
            else zero_metrics()
        )
        hybrid_delta = generated_delta if key in atom_surface else direct_delta
        rows.append({
            'atom_action': atom_action,
            'atom_delta': generated_delta,
            'category': category_for(
                key,
                atom_surface=atom_surface,
                choices=choices,
            ),
            'dataset': key[0],
            'detector_action': detector_action,
            'detector_delta': direct_delta,
            'hybrid_delta': hybrid_delta,
            'oracle_recall_gain': choices[key]['oracle_recall_gain'],
            'oracle_safe': choices[key]['oracle_safe'],
            'query_id': key[1],
        })

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[row['category']].append(row)
    category_summary = {
        category: summarize_group(category_rows, len(rows))
        for category, category_rows in sorted(by_category.items())
    }
    overall = summarize_group(rows, len(rows))
    direct_minus_atom = metric_delta(
        overall['atom_contribution_per_all_queries'],
        overall['detector_contribution_per_all_queries'],
    )
    hybrid_minus_detector = metric_delta(
        overall['detector_contribution_per_all_queries'],
        overall['hybrid_contribution_per_all_queries'],
    )
    return {
        'atom_policy': atom_spec,
        'category_summary': category_summary,
        'detector_policy': {
            'mode': detector_policy['mode'],
            'threshold44': detector_policy['threshold44'],
            'threshold45': detector_policy['threshold45'],
        },
        'direct_minus_atom': direct_minus_atom,
        'hybrid_minus_detector': hybrid_minus_detector,
        'overall': overall,
        'query_count': len(rows),
        'rows': rows,
        'schema': 'm1164_event_atom_join_audit_v1',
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
    lines = [
        '# M1164 Event Detector x Atom Recovery Join Audit',
        '',
        'M1164 joins the best M1163 event detector with the best M1161 atom',
        'recovery policy.  It answers whether the deployable detector already',
        'selects queries that the atom-recovery branch can cover, and where the',
        'remaining coverage gap is.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- detector_policy: `{payload["detector_policy"]}`',
        f'- atom_policy: `{payload["atom_policy"]["best_policy"]}`',
        '',
        '## Overall',
        '',
        '| View | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            '| detector_direct | '
            f'{metric_row(payload["overall"]["detector_contribution_per_all_queries"])} |'
        ),
        (
            '| atom_on_existing_surface | '
            f'{metric_row(payload["overall"]["atom_contribution_per_all_queries"])} |'
        ),
        (
            '| hybrid_atom_when_available_else_detector | '
            f'{metric_row(payload["overall"]["hybrid_contribution_per_all_queries"])} |'
        ),
        (
            '| detector_minus_atom | '
            f'{metric_row(payload["direct_minus_atom"])} |'
        ),
        (
            '| hybrid_minus_detector | '
            f'{metric_row(payload["hybrid_minus_detector"])} |'
        ),
        '',
        '## Category Summary',
        '',
        '| Category | Count | Detector selected | Atom moved | Detector guard harm | '
        'Detector dCUB | Detector dRecall | Detector dMAP | Detector dNDCG | '
        'Detector dMRR | Atom dCUB | Atom dRecall | Atom dMAP | Atom dNDCG | '
        'Atom dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for category, row in payload['category_summary'].items():
        lines.append(
            f'| `{category}` | {row["count"]} | {row["selected_count"]} | '
            f'{row["atom_moved_count"]} | {row["detector_guard_harm_count"]} | '
            f'{metric_row(row["detector_contribution_per_all_queries"])} | '
            f'{metric_row(row["atom_contribution_per_all_queries"])} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If most detector contribution is outside the current atom surface,',
        '  the next step is not more selector tuning.  It is teacher/proposal',
        '  expansion.',
        '- If the `safe_only_no_atom_surface` category carries clean positive',
        '  detector contribution, M1147/M1155 should be expanded from',
        '  `oracle_recall_gain` events to `oracle_safe` events.',
        '- If `no_oracle_event` contributes most of the gain, the detector is',
        '  exploiting a different metric surface and needs a separate teacher',
        '  definition before joining with generated atoms.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'event_atom_join_audit.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'category_summary': payload['category_summary'],
        'direct_minus_atom': payload['direct_minus_atom'],
        'detector_policy': payload['detector_policy'],
        'hybrid_minus_detector': payload['hybrid_minus_detector'],
        'overall': payload['overall'],
        'query_count': payload['query_count'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
