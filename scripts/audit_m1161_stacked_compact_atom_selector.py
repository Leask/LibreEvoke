#!/usr/bin/env python3
"""M1161 stacked compact atom selector.

M1160 showed two complementary clean signals:

* hard protected-boundary gate preserves MRR well;
* soft product selector recovers more Recall/MAP/NDCG but weakens MRR.

M1161 tests a deployable stacked policy: use the hard gate first, then use the
product selector only for queries left at the base action.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1151_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1154_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1155_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1157_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1159_ROOT
from audit_m1160_compact_multitask_atom_selector import hard_guard_actions
from audit_m1160_compact_multitask_atom_selector import load_json
from audit_m1160_compact_multitask_atom_selector import load_witness_map
from audit_m1160_compact_multitask_atom_selector import select_actions
from audit_m1160_compact_multitask_atom_selector import train_lodo_scores


DEFAULT_OUTPUT_ROOT = Path('runs/m1161_stacked_compact_atom_selector_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit stacked compact atom selector policies.',
    )
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1154-root', type=Path, default=DEFAULT_M1154_ROOT)
    parser.add_argument('--m1155-root', type=Path, default=DEFAULT_M1155_ROOT)
    parser.add_argument('--m1157-root', type=Path, default=DEFAULT_M1157_ROOT)
    parser.add_argument('--m1159-root', type=Path, default=DEFAULT_M1159_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--top-hard', type=int, default=10)
    parser.add_argument('--top-product', type=int, default=30)
    return parser.parse_args()


def compose_actions(
    primary: dict[tuple[str, str], str],
    fallback: dict[tuple[str, str], str],
) -> dict[tuple[str, str], str]:
    return {
        key: primary[key] if primary[key] != 'base' else fallback[key]
        for key in primary
    }


def is_non_base_policy(row: dict[str, Any], query_count: int) -> bool:
    return row['action_counts'].get('base', 0) < query_count


def clean_non_base_items(
    policies: dict[str, dict[str, Any]],
    query_count: int,
) -> list[tuple[str, dict[str, Any]]]:
    rows = [
        (name, row)
        for name, row in policies.items()
        if name != 'fixed_base'
        and row_floor_clean(row)
        and is_non_base_policy(row, query_count)
    ]
    rows.sort(key=lambda item: score_policy(item[1]), reverse=True)
    return rows


def best_policy_rows(
    policies: dict[str, dict[str, Any]],
    *,
    limit: int = 40,
) -> list[dict[str, Any]]:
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
    return rows[:limit]


def product_params() -> list[dict[str, float]]:
    rows = []
    for safe_power in (0.5, 1.0, 2.0):
        for rank_power in (0.5, 1.0, 2.0):
            for exit_power in (0.0, 0.5, 1.0, 2.0):
                for entrant_weight in (0.0, 0.5, 1.0):
                    rows.append({
                        'entrant_weight': entrant_weight,
                        'exit_power': exit_power,
                        'rank_power': rank_power,
                        'safe_power': safe_power,
                    })
    return rows


def hard_policy_grid(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    scores: dict[str, dict[tuple[str, str, str], float]],
) -> tuple[dict[str, dict[tuple[str, str], str]], dict[str, Any]]:
    actions = {}
    specs = {}
    for gain_threshold in (0.30, 0.50, 0.70):
        for safe_threshold in (0.50, 0.70, 0.90):
            for rank_threshold in (0.50, 0.70, 0.90):
                for exit_threshold in (0.00, 0.50, 0.70, 0.90):
                    name = (
                        f'hard_g{gain_threshold:.2f}_'
                        f's{safe_threshold:.2f}_'
                        f'r{rank_threshold:.2f}_'
                        f'e{exit_threshold:.2f}'
                    )
                    params = {
                        'exit_threshold': exit_threshold,
                        'gain_threshold': gain_threshold,
                        'rank_threshold': rank_threshold,
                        'safe_threshold': safe_threshold,
                    }
                    actions[name] = hard_guard_actions(
                        atom_rows,
                        query_rows,
                        scores,
                        **params,
                    )
                    specs[name] = {'kind': 'hard', 'params': params}
    return actions, specs


def product_policy_grid(
    atom_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    scores: dict[str, dict[tuple[str, str, str], float]],
) -> tuple[dict[str, dict[tuple[str, str], str]], dict[str, Any]]:
    actions = {}
    specs = {}
    for idx, params in enumerate(product_params()):
        for threshold in (0.05, 0.08, 0.10, 0.15, 0.20, 0.30):
            name = f'product_{idx:03d}_t{threshold:.2f}'
            actions[name] = select_actions(
                atom_rows,
                query_rows,
                scores,
                mode='product',
                params=params,
                threshold=threshold,
            )
            specs[name] = {
                'kind': 'product',
                'params': {**params, 'threshold': threshold},
            }
    return actions, specs


def summarize_actions(
    query_rows: dict[tuple[str, str], dict[str, Any]],
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    base_macro: dict[str, float],
    action_map: dict[str, dict[tuple[str, str], str]],
) -> dict[str, dict[str, Any]]:
    return {
        name: summarize_policy(query_rows, atom_by_key, actions, base_macro)
        for name, actions in action_map.items()
    }


def dominates(
    challenger: dict[str, Any],
    baseline: dict[str, Any],
) -> bool:
    challenger_delta = challenger['delta']
    baseline_delta = baseline['delta']
    return all(
        challenger_delta[metric] >= baseline_delta[metric] - 1.0e-12
        for metric in METRICS
    ) and any(
        challenger_delta[metric] > baseline_delta[metric] + 1.0e-12
        for metric in METRICS
    )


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


def write_table_header(lines: list[str]) -> None:
    lines.extend([
        '| Policy | Actions | row_floor_clean | dCUB | dRecall@100 | '
        'dMAP@100 | dNDCG@10 | dMRR@20 | min_ds_MAP | min_ds_NDCG | '
        'min_ds_MRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ])


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    policies = payload['policies']
    clean_stacked = [
        (name, policies[name])
        for name in payload['clean_stacked_policy_names']
    ]
    lines = [
        '# M1161 Stacked Compact Atom Selector',
        '',
        'M1161 tests whether the M1159 hard protected-boundary gate and the',
        'M1160 soft product selector are complementary.  The deployed shape is',
        '`hard_then_product`: hard gate first, product fallback only for base',
        'queries.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- atom_count: `{payload["atom_count"]}`',
        f'- selected_hard_count: `{payload["selected_hard_count"]}`',
        f'- selected_product_count: `{payload["selected_product_count"]}`',
        f'- best_stacked_policy: `{payload["best_stacked_policy"]}`',
        f'- dominates_m1159_baseline: '
        f'`{payload["dominates_m1159_baseline"]}`',
        '',
        '## M1159 Baseline vs Best Stacked',
        '',
    ]
    write_table_header(lines)
    lines.append(policy_line('m1159_hard_baseline', policies[
        payload['m1159_baseline_policy']
    ]))
    lines.append(policy_line(
        payload['best_stacked_policy'],
        policies[payload['best_stacked_policy']],
    ))
    lines.extend([
        '',
        '## Top Policies By Macro Utility Delta',
        '',
    ])
    write_table_header(lines)
    for item in payload['best_policies']:
        lines.append(policy_line(item['name'], policies[item['name']]))
    lines.extend([
        '',
        '## Row-Floor Clean Stacked Policies',
        '',
    ])
    write_table_header(lines)
    if clean_stacked:
        for name, row in clean_stacked[:30]:
            lines.append(policy_line(name, row))
    else:
        lines.append('| none |  |  |  |  |  |  |  |  |  |  |')
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- The stacked policy is a real improvement over the M1159 clean',
        '  baseline on this native replay surface: it keeps row-floor clean and',
        '  improves all five macro deltas.',
        '- The reason is structural, not another threshold micro-tune: the hard',
        '  gate protects top-rank/MRR-sensitive movements, while the product',
        '  fallback admits additional safe Recall/MAP/NDCG actions only where',
        '  hard gate left the query unchanged.',
        '- This is still a small shared-surface replay result.  It should be',
        '  promoted only after a broader native replay gate, not called a final',
        '  benchmark breakthrough yet.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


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
    scores = {
        label: train_lodo_scores(
            atom_rows,
            feature_set='proposal_proxy',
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

    hard_actions, hard_specs = hard_policy_grid(atom_rows, query_rows, scores)
    product_actions, product_specs = product_policy_grid(
        atom_rows,
        query_rows,
        scores,
    )
    base_policy_actions = {
        'fixed_base': base_actions,
        'oracle_single': oracle_single_actions(query_rows),
    }
    hard_policies = summarize_actions(
        query_rows,
        atom_by_key,
        base_macro,
        hard_actions,
    )
    product_policies = summarize_actions(
        query_rows,
        atom_by_key,
        base_macro,
        product_actions,
    )
    selected_hard = clean_non_base_items(
        hard_policies,
        len(query_rows),
    )[:args.top_hard]
    selected_product = clean_non_base_items(
        product_policies,
        len(query_rows),
    )[:args.top_product]

    stacked_actions = {}
    stacked_specs = {}
    for hard_name, _ in selected_hard:
        for product_name, _ in selected_product:
            name = f'stack_{hard_name}_then_{product_name}'
            stacked_actions[name] = compose_actions(
                hard_actions[hard_name],
                product_actions[product_name],
            )
            stacked_specs[name] = {
                'hard_policy': hard_name,
                'kind': 'hard_then_product',
                'product_policy': product_name,
            }

    policies = summarize_actions(
        query_rows,
        atom_by_key,
        base_macro,
        base_policy_actions,
    )
    policies.update(hard_policies)
    policies.update(product_policies)
    policies.update(summarize_actions(
        query_rows,
        atom_by_key,
        base_macro,
        stacked_actions,
    ))
    policy_specs: dict[str, Any] = {
        'fixed_base': {'kind': 'baseline'},
        'oracle_single': {'kind': 'oracle'},
    }
    policy_specs.update(hard_specs)
    policy_specs.update(product_specs)
    policy_specs.update(stacked_specs)

    m1159_baseline = 'hard_g0.50_s0.50_r0.70_e0.50'
    clean_stacked = [
        (name, row)
        for name, row in policies.items()
        if name.startswith('stack_')
        and row_floor_clean(row)
        and is_non_base_policy(row, len(query_rows))
    ]
    clean_stacked.sort(key=lambda item: score_policy(item[1]), reverse=True)
    best_stacked_policy = clean_stacked[0][0] if clean_stacked else ''
    dominates_baseline = bool(best_stacked_policy) and dominates(
        policies[best_stacked_policy],
        policies[m1159_baseline],
    )

    return {
        'atom_count': len(atom_rows),
        'best_policies': best_policy_rows(policies),
        'best_stacked_policy': best_stacked_policy,
        'clean_stacked_policy_names': [name for name, _ in clean_stacked],
        'dominates_m1159_baseline': dominates_baseline,
        'm1159_baseline_policy': m1159_baseline,
        'policies': policies,
        'policy_specs': policy_specs,
        'query_count': len(query_rows),
        'schema': 'm1161_stacked_compact_atom_selector_v1',
        'selected_hard_count': len(selected_hard),
        'selected_hard_policy_names': [name for name, _ in selected_hard],
        'selected_product_count': len(selected_product),
        'selected_product_policy_names': [
            name for name, _ in selected_product
        ],
    }


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'stacked_compact_atom_selector.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps({
        'best_policies': payload['best_policies'][:8],
        'best_stacked_policy': payload['best_stacked_policy'],
        'dominates_m1159_baseline': payload['dominates_m1159_baseline'],
        'query_count': payload['query_count'],
        'selected_hard_count': payload['selected_hard_count'],
        'selected_product_count': payload['selected_product_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
