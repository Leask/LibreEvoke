#!/usr/bin/env python3
"""Replay a fixed M764 rank-trace guard on a held-out surface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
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
    parser.add_argument('--scale-rows', required=True, type=Path)
    parser.add_argument('--query-rows', required=True, type=Path)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--guard-feature', required=True)
    parser.add_argument('--guard-mode', choices=('le', 'ge'), required=True)
    parser.add_argument('--guard-threshold', required=True, type=float)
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
    parser.add_argument('--seed', type=int, default=7642)
    parser.add_argument('--title', default='M766 Fixed Rank-Trace Replay')
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict:
    policy_payload = json.loads(args.policy_json.read_text())
    scale_rows = iter_jsonl(args.scale_rows)
    query_rows = query_metric_rows(iter_jsonl(args.query_rows))
    guard = {
        'feature': args.guard_feature,
        'mode': args.guard_mode,
        'threshold': args.guard_threshold,
    }
    results = {}
    for split in (args.train_split, args.eval_split):
        selected, trace_rows = build_trace_rows(
            args=args,
            policy_payload=policy_payload,
            scale_rows=scale_rows,
            split=split,
        )
        guarded = apply_guard(
            guard=guard,
            selected=selected,
            trace_rows=trace_rows,
        )
        results[split] = evaluate_selected(
            query_rows=query_rows,
            selected=guarded,
            split=split,
        )
    payload = {
        'config': {
            'guard': guard,
            'policy_json': str(args.policy_json),
            'query_rows': str(args.query_rows),
            'scale_rows': str(args.scale_rows),
            'seed': args.seed,
        },
        'decision': make_decision(results[args.eval_split]),
        'results': results,
        'schema': 'm766_fixed_rank_trace_replay_v1',
    }
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload, args.eval_split)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


def make_decision(test_result: dict) -> str:
    if test_result['negative_tasks']:
        return 'M766 fixed guard failed held-out negative-task replay.'
    if not test_result['gate']:
        return 'M766 fixed guard failed held-out global gate.'
    if test_result['utility'] <= 0.0:
        return 'M766 fixed guard passed only as near no-op.'
    return 'M766 fixed guard passed held-out replay with non-zero gain.'


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(
    path: Path,
    title: str,
    payload: dict,
    eval_split: str,
) -> None:
    lines = [
        f'# {title}',
        '',
        'This report replays a fixed M764 rank-trace guard. It does not search',
        'or retune the threshold on this surface.',
        '',
        '## Guard',
        '',
        '```json',
        json.dumps(payload['config']['guard'], indent=2, sort_keys=True),
        '```',
        '',
        '## Results',
        '',
        (
            '| Split | Gate | Negative Tasks | Applied | '
            'dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 |'
        ),
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for split, result in payload['results'].items():
        delta = result['delta']
        lines.append(
            '| '
            + ' | '.join(
                [
                    split,
                    str(int(bool(result['gate']))),
                    ', '.join(result['negative_tasks']) or 'None',
                    str(result['applied_queries']),
                    fmt(delta['recall_at_100']),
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
