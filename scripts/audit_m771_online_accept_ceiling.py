#!/usr/bin/env python3
"""M771 oracle ceiling for native online accept/fallback policies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
    build_trace_rows,
    evaluate_selected,
)
from audit_m770_proposal_quality import (  # noqa: E402
    guard_pass,
    metric_deltas,
    row_label,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


POLICIES = (
    'm758_all',
    'm764_guard',
    'm768_guard',
    'strict_safe_oracle',
    'strict_positive_oracle',
    'utility_positive_oracle',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy-json', required=True, type=Path)
    parser.add_argument(
        '--surface',
        action='append',
        required=True,
        help='name,scale_rows,query_rows',
    )
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=7711)
    parser.add_argument(
        '--m764-guard-feature',
        default='trace_position_keep_at_128',
    )
    parser.add_argument('--m764-guard-mode', default='le')
    parser.add_argument('--m764-guard-threshold', type=float, default=0.4765625)
    parser.add_argument(
        '--m768-guard-feature',
        default='trace_spearman_at_256',
    )
    parser.add_argument('--m768-guard-mode', default='ge')
    parser.add_argument(
        '--m768-guard-threshold',
        type=float,
        default=0.9999327649347676,
    )
    parser.add_argument('--title', default='M771 Online Accept Ceiling')
    return parser.parse_args()


def parse_surface(raw: str) -> dict[str, Any]:
    parts = raw.split(',', 2)
    if len(parts) != 3:
        raise ValueError(f'bad --surface, expected name,scale,query: {raw}')
    name, scale_rows, query_rows = parts
    return {
        'name': name,
        'query_rows': Path(query_rows),
        'scale_rows': Path(scale_rows),
    }


def build_subsets(
    *,
    args: argparse.Namespace,
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    selected: dict[tuple[str, str], dict[str, Any]],
    split: str,
    trace_rows: dict[tuple[str, str], dict[str, float]],
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    subsets: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        policy: {}
        for policy in POLICIES
    }
    for key, row in selected.items():
        task, query_id = key
        baseline = query_rows[(task, query_id, split, 'm549_frozen')]
        delta = metric_deltas(row, baseline)
        labels = row_label(delta)
        trace = trace_rows[key]
        subsets['m758_all'][key] = row
        if guard_pass(
            trace,
            args.m764_guard_feature,
            args.m764_guard_mode,
            args.m764_guard_threshold,
        ):
            subsets['m764_guard'][key] = row
        if guard_pass(
            trace,
            args.m768_guard_feature,
            args.m768_guard_mode,
            args.m768_guard_threshold,
        ):
            subsets['m768_guard'][key] = row
        if labels['query_strict_safe']:
            subsets['strict_safe_oracle'][key] = row
        if labels['query_strict_positive']:
            subsets['strict_positive_oracle'][key] = row
        if labels['query_utility_positive']:
            subsets['utility_positive_oracle'][key] = row
    return subsets


def load_surface(
    *,
    args: argparse.Namespace,
    policy_payload: dict[str, Any],
    surface: dict[str, Any],
) -> dict[str, Any]:
    scale_rows = iter_jsonl(surface['scale_rows'])
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    split_results = {}
    for split in (args.train_split, args.eval_split):
        selected, trace_rows = build_trace_rows(
            args=args,
            policy_payload=policy_payload,
            scale_rows=scale_rows,
            split=split,
        )
        subsets = build_subsets(
            args=args,
            query_rows=query_rows,
            selected=selected,
            split=split,
            trace_rows=trace_rows,
        )
        split_results[split] = {
            policy: evaluate_selected(
                query_rows=query_rows,
                selected=subset,
                split=split,
            )
            for policy, subset in subsets.items()
        }
    return {
        **surface,
        'results': split_results,
    }


def mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def aggregate(surfaces: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate_results: dict[str, Any] = {}
    for split in ('dev', 'test'):
        aggregate_results[split] = {}
        for policy in POLICIES:
            rows = [
                surface['results'][split][policy]
                for surface in surfaces
            ]
            aggregate_results[split][policy] = {
                'all_gate': all(bool(row['gate']) for row in rows),
                'all_no_negative_tasks': all(
                    not row['negative_tasks']
                    for row in rows
                ),
                'mean_applied': mean([
                    float(row['applied_queries'])
                    for row in rows
                ]),
                'mean_delta': {
                    metric: mean([
                        float(row['delta'][metric])
                        for row in rows
                    ])
                    for metric in rows[0]['delta']
                },
                'mean_utility': mean([
                    float(row['utility'])
                    for row in rows
                ]),
                'surface_results': {
                    surface['name']: surface['results'][split][policy]
                    for surface in surfaces
                },
            }
    return aggregate_results


def make_decision(payload: dict[str, Any]) -> str:
    strict = payload['aggregate']['test']['strict_positive_oracle']
    m768 = payload['aggregate']['test']['m768_guard']
    strict_map = strict['mean_delta']['map_at_100']
    m768_map = m768['mean_delta']['map_at_100']
    if strict_map <= 1.0e-5:
        return (
            'M771 ceiling is too small; rebuild proposal generation before '
            'online accept/fallback.'
        )
    if strict_map > max(5.0e-5, 5.0 * max(m768_map, 1.0e-9)):
        return (
            'M771 shows a real oracle accept ceiling; train or engineer a '
            'richer accept/fallback selector before changing proposals.'
        )
    return (
        'M771 ceiling is only marginally above M768; proposal generation is '
        'still the likely bottleneck.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M771 estimates the ceiling for a native online accept/fallback',
        'policy by comparing current guards with qrels-derived oracle',
        'selection inside the same M758 proposal pool.',
        '',
        '## Test Aggregate',
        '',
        '| Policy | Gate | Clean | Applied | dMAP | dNDCG | dMRR | '
        'dCUB | dO@100 | Utility |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for policy in POLICIES:
        row = payload['aggregate']['test'][policy]
        delta = row['mean_delta']
        lines.append(
            '| {policy} | {gate} | {clean} | {applied:.1f} | {dmap} | '
            '{dndcg} | {dmrr} | {dcub} | {doverlap} | {utility:+.6f} |'.format(
                policy=policy,
                gate=int(bool(row['all_gate'])),
                clean=int(bool(row['all_no_negative_tasks'])),
                applied=float(row['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(row['mean_utility']),
            )
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines))


def run(args: argparse.Namespace) -> dict[str, Any]:
    policy_payload = json.loads(args.policy_json.read_text())
    surfaces = [
        load_surface(
            args=args,
            policy_payload=policy_payload,
            surface=parse_surface(raw),
        )
        for raw in args.surface
    ]
    payload = {
        'aggregate': aggregate(surfaces),
        'config': {
            'policy_json': str(args.policy_json),
            'surfaces': [
                {
                    'name': parse_surface(raw)['name'],
                    'raw': raw,
                }
                for raw in args.surface
            ],
        },
        'schema': 'm771_online_accept_ceiling_v1',
    }
    payload['decision'] = make_decision(payload)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
