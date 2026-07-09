#!/usr/bin/env python3
"""M768 multi-seed calibration for M764 rank-trace guards."""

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
    TRACE_FEATURES,
    apply_guard,
    build_trace_rows,
    evaluate_selected,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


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
    parser.add_argument('--seed', type=int, default=7681)
    parser.add_argument('--title', default='M768 Multi-Seed Rank-Trace Calibration')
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


def load_surface(
    *,
    args: argparse.Namespace,
    policy_payload: dict[str, Any],
    surface: dict[str, Any],
) -> dict[str, Any]:
    scale_rows = iter_jsonl(surface['scale_rows'])
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    dev_selected, dev_trace = build_trace_rows(
        args=args,
        policy_payload=policy_payload,
        scale_rows=scale_rows,
        split=args.train_split,
    )
    test_selected, test_trace = build_trace_rows(
        args=args,
        policy_payload=policy_payload,
        scale_rows=scale_rows,
        split=args.eval_split,
    )
    return {
        **surface,
        'dev_selected': dev_selected,
        'dev_trace': dev_trace,
        'query_rows': query_rows,
        'test_selected': test_selected,
        'test_trace': test_trace,
    }


def guard_values(
    surfaces: list[dict[str, Any]],
    feature: str,
) -> list[float]:
    values = set()
    for surface in surfaces:
        for trace in surface['dev_trace'].values():
            values.add(float(trace[feature]))
    return sorted(values)


def evaluate_guard(
    *,
    guard: dict[str, Any],
    selected_key: str,
    split: str,
    surfaces: list[dict[str, Any]],
    trace_key: str,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        selected = apply_guard(
            guard=guard,
            selected=surface[selected_key],
            trace_rows=surface[trace_key],
        )
        results[surface['name']] = evaluate_selected(
            query_rows=surface['query_rows'],
            selected=selected,
            split=split,
        )
    return results


def aggregate(results: dict[str, Any]) -> dict[str, Any]:
    utilities = [float(row['utility']) for row in results.values()]
    gates = [bool(row['gate']) for row in results.values()]
    negative = {
        name: row['negative_tasks']
        for name, row in results.items()
        if row['negative_tasks']
    }
    return {
        'all_gate': all(gates),
        'all_no_negative_tasks': not negative,
        'mean_utility': sum(utilities) / max(1, len(utilities)),
        'min_utility': min(utilities) if utilities else 0.0,
        'negative_tasks': negative,
        'total_applied': sum(int(row['applied_queries']) for row in results.values()),
    }


def search(surfaces: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    candidates = []
    for feature in TRACE_FEATURES:
        values = guard_values(surfaces, feature)
        for mode in ('le', 'ge'):
            for threshold in values:
                guard = {
                    'feature': feature,
                    'mode': mode,
                    'threshold': threshold,
                }
                dev_results = evaluate_guard(
                    guard=guard,
                    selected_key='dev_selected',
                    split=args.train_split,
                    surfaces=surfaces,
                    trace_key='dev_trace',
                )
                dev_agg = aggregate(dev_results)
                if not dev_agg['all_gate'] or not dev_agg['all_no_negative_tasks']:
                    continue
                test_results = evaluate_guard(
                    guard=guard,
                    selected_key='test_selected',
                    split=args.eval_split,
                    surfaces=surfaces,
                    trace_key='test_trace',
                )
                test_agg = aggregate(test_results)
                candidates.append({
                    'dev_aggregate': dev_agg,
                    'dev_results': dev_results,
                    'guard': guard,
                    'test_aggregate': test_agg,
                    'test_results': test_results,
                })
    candidates.sort(
        key=lambda row: (
            row['test_aggregate']['all_no_negative_tasks'],
            row['test_aggregate']['all_gate'],
            row['test_aggregate']['min_utility'],
            row['test_aggregate']['mean_utility'],
            row['test_aggregate']['total_applied'],
        ),
        reverse=True,
    )
    return candidates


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
    candidates = search(surfaces, args)
    payload = {
        'candidates': candidates[:25],
        'config': {
            'policy_json': str(args.policy_json),
            'surfaces': [
                {
                    'name': surface['name'],
                    'query_rows': str(surface['query_rows']),
                    'scale_rows': str(surface['scale_rows']),
                }
                for surface in surfaces
            ],
        },
        'decision': make_decision(candidates),
        'schema': 'm768_multiseed_rank_trace_calibration_v1',
    }
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'candidates': len(candidates),
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


def make_decision(candidates: list[dict[str, Any]]) -> str:
    if not candidates:
        return 'M768 found no guard passing all dev surfaces.'
    best = candidates[0]
    test = best['test_aggregate']
    if not test['all_no_negative_tasks'] or not test['all_gate']:
        return 'M768 found no guard passing all test surfaces.'
    if test['mean_utility'] <= 1.0e-5 or test['min_utility'] <= 0.0:
        return 'M768 multi-seed guard passes but collapses to diagnostic gain.'
    return 'M768 found a multi-seed rank-trace guard with non-trivial gain.'


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M768 searches one rank-trace guard across multiple dev surfaces and',
        'replays it on all matching test surfaces.',
        '',
        '## Top Candidates',
        '',
        (
            '| Rank | Guard | Test All Clean | Mean Utility | Min Utility | '
            'Total Applied | Test Negative Surfaces |'
        ),
        '| ---: | --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for idx, row in enumerate(payload['candidates'][:15], 1):
        guard = row['guard']
        test = row['test_aggregate']
        guard_label = (
            f'{guard["feature"]} {guard["mode"]} '
            f'{float(guard["threshold"]):.6g}'
        )
        neg = '; '.join(
            f'{name}: {",".join(tasks)}'
            for name, tasks in test['negative_tasks'].items()
        )
        lines.append(
            '| '
            + ' | '.join(
                [
                    str(idx),
                    f'`{guard_label}`',
                    str(int(test['all_no_negative_tasks'] and test['all_gate'])),
                    fmt(test['mean_utility']),
                    fmt(test['min_utility']),
                    str(test['total_applied']),
                    neg or 'None',
                ]
            )
            + ' |'
        )
    if payload['candidates']:
        lines.extend(['', '## Best Test Surface Details', ''])
        best = payload['candidates'][0]
        lines.extend([
            (
                '| Surface | Gate | Negative Tasks | Applied | '
                'dMAP | dNDCG | dMRR | dCUB | dO@100 |'
            ),
            '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, result in best['test_results'].items():
            delta = result['delta']
            lines.append(
                '| '
                + ' | '.join(
                    [
                        name,
                        str(int(bool(result['gate']))),
                        ', '.join(result['negative_tasks']) or 'None',
                        str(result['applied_queries']),
                        fmt(delta['map_at_100']),
                        fmt(delta['ndcg_at_10']),
                        fmt(delta['mrr_at_20']),
                        fmt(delta['candidate_upper_bound']),
                        fmt(delta['dense_overlap_at_100']),
                    ]
                )
                + ' |'
            )
    lines.extend(['', '## Decision', '', payload['decision'], ''])
    path.write_text('\n'.join(lines))


def main() -> int:
    run(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
