#!/usr/bin/env python3
"""M782 cross-zero interaction-witness policy smoke.

M781 found that M779 strict-positive bundles are strongly visible through a
qrels-free witness: no top100 crossing.  M782 tests whether a finite,
deterministic policy using that witness can recover meaningful safe gain.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
    evaluate_selected,
)
from audit_m779_stable_bundle_oracle import (  # noqa: E402
    build_bundles,
    build_singles,
    load_surface,
    parse_surface,
)
from audit_m781_bundle_oracle_observability import (  # noqa: E402
    row_features,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    parser.add_argument('--seed', type=int, default=7821)
    parser.add_argument('--top-singles', type=int, default=10)
    parser.add_argument('--max-bundles', type=int, default=32)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument(
        '--min-meaningful-utility',
        type=float,
        default=5.0e-5,
    )
    parser.add_argument('--title', default='M782 Cross-Zero Witness Policy')
    return parser.parse_args()


def policy_grid() -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for max_cross in (0.0, 0.005, 0.01):
        for max_scale in (0.03, 0.04, 0.05, 0.07, 0.08):
            for min_tail in (0.0, 0.30, 0.40, 0.50, 0.60):
                for max_entropy in (1.0, 0.0, -1.0e-6, -3.0e-6):
                    for score in ('tail_scale', 'scale_entropy'):
                        rows.append({
                            'max_cross_rate': max_cross,
                            'max_entropy_delta': max_entropy,
                            'max_total_scale': max_scale,
                            'min_tail_share': min_tail,
                            'score': score,
                        })
    return rows


def score_row(row: dict[str, Any], policy: dict[str, Any]) -> float:
    features = row_features(row)
    if policy['score'] == 'scale_entropy':
        return (
            -10.0 * features['total_scale']
            - features['entropy_delta_at_100']
            + 0.1 * features['tail_abs_share_at_100']
        )
    return (
        features['tail_abs_share_at_100']
        - 5.0 * features['total_scale']
        - 0.01 * features['cross_rate_at_100']
    )


def policy_keep(row: dict[str, Any], policy: dict[str, Any]) -> bool:
    features = row_features(row)
    return (
        features['cross_rate_at_100'] <= float(policy['max_cross_rate'])
        and features['total_scale'] <= float(policy['max_total_scale'])
        and features['tail_abs_share_at_100'] >= float(policy['min_tail_share'])
        and features['entropy_delta_at_100'] <= float(policy['max_entropy_delta'])
    )


def selected_by_policy(
    rows: list[dict[str, Any]],
    policy: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    scores: dict[tuple[str, str], float] = {}
    for row in rows:
        if not policy_keep(row, policy):
            continue
        key = (str(row['task']), str(row['query_id']))
        score = score_row(row, policy)
        if key not in scores or score > scores[key]:
            scores[key] = score
            selected[key] = row
    return selected


def evaluate_policy(
    *,
    policy: dict[str, Any],
    split: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        selected = selected_by_policy(surface['rows'][split], policy)
        results[surface['name']] = evaluate_selected(
            query_rows=surface['query_rows'],
            selected=selected,
            split=split,
        )
    utilities = [float(row['utility']) for row in results.values()]
    return {
        'all_gate': all(bool(row['gate']) for row in results.values()),
        'all_no_negative_tasks': all(
            not row['negative_tasks']
            for row in results.values()
        ),
        'mean_applied': float(np.mean([
            row['applied_queries']
            for row in results.values()
        ])),
        'mean_delta': {
            metric: float(np.mean([
                row['delta'][metric]
                for row in results.values()
            ]))
            for metric in next(iter(results.values()))['delta']
        },
        'mean_utility': float(np.mean(utilities)),
        'min_utility': float(np.min(utilities)),
        'policy': policy,
        'surface_results': results,
    }


def make_decision(
    *,
    best_test: dict[str, Any],
    min_meaningful_utility: float,
) -> str:
    if not best_test['all_gate'] or not best_test['all_no_negative_tasks']:
        return (
            'M782 found no clean cross-zero witness policy. Stop deterministic '
            'bundle-policy tuning.'
        )
    if float(best_test['mean_utility']) <= min_meaningful_utility:
        return (
            'M782 is clean but diagnostic-scale. Keep cross-zero as a safety '
            'witness, not an improvement policy.'
        )
    return (
        'M782 found a clean cross-zero witness policy worth one native shared15 '
        'replay.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    test = payload['test']
    delta = test['mean_delta']
    policy = test['policy']
    lines = [
        f'# {title}',
        '',
        'M782 tests a finite deterministic policy grid over M781 witnesses:',
        'top100 crossing, total scale, tail displacement share, and entropy',
        'shift.  The policy is selected on dev and replayed once on test.',
        '',
        '## Selected Policy',
        '',
        '| max_cross | max_scale | min_tail | max_entropy | score |',
        '| ---: | ---: | ---: | ---: | --- |',
        '| {max_cross_rate:.4g} | {max_total_scale:.4g} | '
        '{min_tail_share:.4g} | {max_entropy_delta:.4g} | {score} |'.format(
            **policy
        ),
        '',
        '## Test Result',
        '',
        '| Gate | Clean | Applied | dMAP | dNDCG | dMRR | dCUB | dO@100 | '
        'Utility |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        '| {gate} | {clean} | {applied:.1f} | {dmap} | {dndcg} | {dmrr} | '
        '{dcub} | {doverlap} | {utility:+.6f} |'.format(
            gate=int(bool(test['all_gate'])),
            clean=int(bool(test['all_no_negative_tasks'])),
            applied=float(test['mean_applied']),
            dmap=fmt(float(delta['map_at_100'])),
            dndcg=fmt(float(delta['ndcg_at_10'])),
            dmrr=fmt(float(delta['mrr_at_20'])),
            dcub=fmt(float(delta['candidate_upper_bound'])),
            doverlap=fmt(float(delta['dense_overlap_at_100'])),
            utility=float(test['mean_utility']),
        ),
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ]
    path.write_text('\n'.join(lines))


def run(args: argparse.Namespace) -> dict[str, Any]:
    first_surface = parse_surface(args.surface[0])
    singles = build_singles(iter_jsonl(first_surface['scale_rows']), args.top_singles)
    bundles = build_bundles(
        singles,
        max_bundles=args.max_bundles,
        max_total_scale=args.max_total_scale,
    )
    surfaces = [
        load_surface(args=args, bundles=bundles, surface=parse_surface(raw))
        for raw in args.surface
    ]
    dev_results = [
        evaluate_policy(policy=policy, split=args.train_split, surfaces=surfaces)
        for policy in policy_grid()
    ]
    clean_dev = [
        row for row in dev_results
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    ranked = clean_dev or dev_results
    ranked.sort(
        key=lambda row: (
            row['all_gate'],
            row['all_no_negative_tasks'],
            row['min_utility'],
            row['mean_utility'],
            row['mean_applied'],
        ),
        reverse=True,
    )
    best_dev = ranked[0]
    best_test = evaluate_policy(
        policy=best_dev['policy'],
        split=args.eval_split,
        surfaces=surfaces,
    )
    payload = {
        'config': {
            'max_bundles': args.max_bundles,
            'max_total_scale': args.max_total_scale,
            'min_meaningful_utility': args.min_meaningful_utility,
            'top_singles': args.top_singles,
        },
        'dev': best_dev,
        'schema': 'm782_cross_zero_witness_policy_v1',
        'test': best_test,
    }
    payload['decision'] = make_decision(
        best_test=best_test,
        min_meaningful_utility=args.min_meaningful_utility,
    )
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
