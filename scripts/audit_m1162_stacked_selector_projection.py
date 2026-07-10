#!/usr/bin/env python3
"""M1162 projection gate for the M1161 stacked selector.

M1161 is positive on the 149 M1147 event queries.  Before paying for a broader
native replay, M1162 projects the selected per-query deltas back onto the full
M1143 shared15 query universe and treats every non-event query as abstain.

This is a conservative all-query estimate, not a replacement for native replay.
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

from audit_m1153_admission_policy_proxy import METRICS
from audit_m1159_protected_boundary_witness_policy import build_rows
from audit_m1159_protected_boundary_witness_policy import native_features
from audit_m1159_protected_boundary_witness_policy import proposal_feature_map
from audit_m1159_protected_boundary_witness_policy import proxy_groups
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1151_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1154_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1155_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1157_ROOT
from audit_m1160_compact_multitask_atom_selector import DEFAULT_M1159_ROOT
from audit_m1160_compact_multitask_atom_selector import load_json
from audit_m1160_compact_multitask_atom_selector import load_witness_map
from audit_m1160_compact_multitask_atom_selector import train_lodo_scores
from audit_m1161_stacked_compact_atom_selector import compose_actions
from audit_m1161_stacked_compact_atom_selector import hard_policy_grid
from audit_m1161_stacked_compact_atom_selector import product_policy_grid


DEFAULT_M1143_ROOT = Path('runs/m1143_protected_tail_query_gate_audit_v1')
DEFAULT_M1161_ROOT = Path('runs/m1161_stacked_compact_atom_selector_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1162_stacked_selector_projection_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Project M1161 event-query deltas onto M1143 shared15.',
    )
    parser.add_argument('--m1143-root', type=Path, default=DEFAULT_M1143_ROOT)
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1154-root', type=Path, default=DEFAULT_M1154_ROOT)
    parser.add_argument('--m1155-root', type=Path, default=DEFAULT_M1155_ROOT)
    parser.add_argument('--m1157-root', type=Path, default=DEFAULT_M1157_ROOT)
    parser.add_argument('--m1159-root', type=Path, default=DEFAULT_M1159_ROOT)
    parser.add_argument('--m1161-root', type=Path, default=DEFAULT_M1161_ROOT)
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


def action_delta(
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    query_rows: dict[tuple[str, str], dict[str, Any]],
    *,
    action: str,
    dataset: str,
    query_id: str,
) -> dict[str, float]:
    if action == 'base':
        return zero_metrics()
    row = atom_by_key[(dataset, query_id, action)]
    base = query_rows[(dataset, query_id)]['base']
    return {
        metric: float(row['metrics'][metric]) - float(base[metric])
        for metric in METRICS
    }


def load_best_stacked_spec(root: Path) -> dict[str, str]:
    payload = load_json(root / 'stacked_compact_atom_selector.json')
    best = str(payload['best_stacked_policy'])
    spec = payload['policy_specs'][best]
    return {
        'best_policy': best,
        'hard_policy': str(spec['hard_policy']),
        'product_policy': str(spec['product_policy']),
    }


def build_event_actions(
    args: argparse.Namespace,
    *,
    hard_policy: str,
    product_policy: str,
) -> tuple[
    dict[tuple[str, str], str],
    dict[tuple[str, str, str], dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    int,
]:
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
    hard_actions, _hard_specs = hard_policy_grid(atom_rows, query_rows, scores)
    product_actions, _product_specs = product_policy_grid(
        atom_rows,
        query_rows,
        scores,
    )
    actions = compose_actions(
        hard_actions[hard_policy],
        product_actions[product_policy],
    )
    return actions, atom_by_key, query_rows, len(query_rows)


def aggregate_projection(
    m1143: dict[str, Any],
    actions: dict[tuple[str, str], str],
    atom_by_key: dict[tuple[str, str, str], dict[str, Any]],
    event_query_rows: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    dataset_rows = []
    total = zero_metrics()
    total_queries = 0
    total_event_queries = 0
    total_moved_queries = 0
    for dataset_payload in m1143['datasets']:
        dataset = str(dataset_payload['dataset'])
        rows = dataset_payload['query_rows']
        dataset_total = zero_metrics()
        event_queries = 0
        moved_queries = 0
        for row in rows:
            query_id = str(row['query_id'])
            key = (dataset, query_id)
            action = actions.get(key, 'base')
            delta = action_delta(
                atom_by_key,
                event_query_rows,
                action=action,
                dataset=dataset,
                query_id=query_id,
            ) if key in actions else zero_metrics()
            add_metrics(dataset_total, delta)
            add_metrics(total, delta)
            if key in actions:
                event_queries += 1
            if action != 'base':
                moved_queries += 1
        query_count = len(rows)
        total_queries += query_count
        total_event_queries += event_queries
        total_moved_queries += moved_queries
        dataset_rows.append({
            'dataset': dataset,
            'event_query_count': event_queries,
            'event_rate': event_queries / query_count if query_count else 0.0,
            'moved_query_count': moved_queries,
            'moved_rate': moved_queries / query_count if query_count else 0.0,
            'projection_delta': mean_metrics(dataset_total, query_count),
            'query_count': query_count,
        })
    dataset_macro = {
        metric: sum(
            row['projection_delta'][metric] for row in dataset_rows
        ) / len(dataset_rows)
        for metric in METRICS
    }
    min_dataset_delta = {
        metric: min(row['projection_delta'][metric] for row in dataset_rows)
        for metric in METRICS
    }
    return {
        'dataset_macro_delta': dataset_macro,
        'datasets': dataset_rows,
        'event_query_count': total_event_queries,
        'event_rate': total_event_queries / total_queries if total_queries else 0.0,
        'min_dataset_delta': min_dataset_delta,
        'moved_query_count': total_moved_queries,
        'moved_rate': total_moved_queries / total_queries if total_queries else 0.0,
        'query_count': total_queries,
        'query_weighted_delta': mean_metrics(total, total_queries),
        'row_floor_clean': all(value >= -1.0e-12 for value in min_dataset_delta.values()),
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
    projection = payload['projection']
    lines = [
        '# M1162 Stacked Selector Projection Gate',
        '',
        'M1162 projects the M1161 event-query stacked selector onto the full',
        'M1143 shared15 query universe.  Non-event queries are forced to',
        '`base`, so this is a conservative abstain-heavy estimate.',
        '',
        f'- query_count: `{projection["query_count"]}`',
        f'- event_query_count: `{projection["event_query_count"]}`',
        f'- event_rate: `{projection["event_rate"]:.6f}`',
        f'- moved_query_count: `{projection["moved_query_count"]}`',
        f'- moved_rate: `{projection["moved_rate"]:.6f}`',
        f'- row_floor_clean: `{projection["row_floor_clean"]}`',
        f'- best_m1161_policy: `{payload["best_m1161_policy"]}`',
        '',
        '## Projected Macro Delta',
        '',
        '| Aggregate | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            '| query_weighted | '
            f'{metric_row(projection["query_weighted_delta"])} |'
        ),
        (
            '| dataset_macro | '
            f'{metric_row(projection["dataset_macro_delta"])} |'
        ),
        (
            '| min_dataset | '
            f'{metric_row(projection["min_dataset_delta"])} |'
        ),
        '',
        '## Per Dataset',
        '',
        '| Dataset | Queries | Events | Moved | dCUB | dRecall@100 | '
        'dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in projection['datasets']:
        lines.append(
            f'| `{row["dataset"]}` | {row["query_count"]} | '
            f'{row["event_query_count"]} | {row["moved_query_count"]} | '
            f'{metric_row(row["projection_delta"])} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If this projection is clean but very small, M1161 is a valid',
        '  event-query recovery policy but not yet a full shared15 solution.',
        '- The next scaling bottleneck is then event detection/proposal coverage,',
        '  not another M1161 threshold search.',
        '- If row-floor cleanliness fails in projection, the event branch should',
        '  stop before expensive native replay.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    spec = load_best_stacked_spec(args.m1161_root)
    (
        actions,
        atom_by_key,
        event_query_rows,
        event_surface_queries,
    ) = build_event_actions(
        args,
        hard_policy=spec['hard_policy'],
        product_policy=spec['product_policy'],
    )
    m1143 = load_json(args.m1143_root / 'summary.json')
    projection = aggregate_projection(
        m1143,
        actions,
        atom_by_key,
        event_query_rows,
    )
    return {
        'best_m1161_policy': spec['best_policy'],
        'event_surface_query_count': event_surface_queries,
        'hard_policy': spec['hard_policy'],
        'product_policy': spec['product_policy'],
        'projection': projection,
        'schema': 'm1162_stacked_selector_projection_v1',
    }


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'stacked_selector_projection.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps({
        'best_m1161_policy': payload['best_m1161_policy'],
        'event_surface_query_count': payload['event_surface_query_count'],
        'projection': payload['projection'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
