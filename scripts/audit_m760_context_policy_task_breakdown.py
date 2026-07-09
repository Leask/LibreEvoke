#!/usr/bin/env python3
"""Per-task robustness audit for M758 deterministic context policies."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_m757_query_listwise_policy import (  # noqa: E402
    mean_metric,
    metric_delta,
    metric_row,
    query_metric_rows,
    strict_gate,
)
from scripts.train_m758_deterministic_context_policy import (  # noqa: E402
    best_rows_by_query,
    filter_rows,
    iter_jsonl,
    selected_by_threshold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy-json', required=True, type=Path)
    parser.add_argument('--scale-rows', required=True, type=Path)
    parser.add_argument('--query-rows', required=True, type=Path)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--title', default='M760 Context Policy Task Breakdown')
    return parser.parse_args()


def query_keys_by_task(
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    split: str,
) -> dict[str, list[str]]:
    output: dict[str, list[str]] = defaultdict(list)
    for task, query_id, row_split, source in query_rows:
        if row_split == split and source == 'm549_frozen':
            output[task].append(query_id)
    return {task: sorted(query_ids) for task, query_ids in output.items()}


def task_metrics(
    *,
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    selected: dict[tuple[str, str], dict[str, Any]],
    split: str,
    task: str,
    query_ids: list[str],
) -> dict[str, Any]:
    baseline_rows: list[dict[str, float]] = []
    selected_rows: list[dict[str, float]] = []
    applied = 0
    accepted = 0
    best = 0
    for query_id in query_ids:
        baseline_rows.append(
            metric_row(query_rows[(task, query_id, split, 'm549_frozen')])
        )
        row = selected.get((task, query_id))
        if row is None:
            selected_rows.append(
                metric_row(query_rows[(task, query_id, split, 'm549_frozen')])
            )
            continue
        applied += 1
        accepted += int(bool(row.get('accepted')))
        best += int(bool(row.get('selected_accepted_scale')))
        selected_rows.append(metric_row(row))
    baseline = mean_metric(baseline_rows)
    selected_metrics = mean_metric(selected_rows)
    delta = metric_delta(baseline, selected_metrics)
    return {
        'accepted_hits': accepted,
        'applied_queries': applied,
        'baseline': baseline,
        'best_hits': best,
        'delta': delta,
        'gate': strict_gate(delta),
        'query_count': len(query_ids),
        'selected': selected_metrics,
        'task': task,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    payload = json.loads(args.policy_json.read_text())
    if payload.get('best') is None:
        raise ValueError(f'policy JSON has no best policy: {args.policy_json}')
    policy = payload['best']['policy']
    query_rows = query_metric_rows(iter_jsonl(args.query_rows))
    scale_rows = iter_jsonl(args.scale_rows)
    filtered = filter_rows(
        scale_rows,
        overlap_128=policy['overlap_128'],
        overlap_256=policy['overlap_256'],
        margin_delta_100=policy['margin_delta_100'],
    )
    best_rows = best_rows_by_query(
        filtered.get(args.eval_split, []),
        policy['score_name'],
    )
    selected = selected_by_threshold(best_rows, float(policy['threshold']))
    tasks = query_keys_by_task(query_rows, args.eval_split)
    task_rows = [
        task_metrics(
            query_rows=query_rows,
            selected=selected,
            split=args.eval_split,
            task=task,
            query_ids=query_ids,
        )
        for task, query_ids in sorted(tasks.items())
    ]
    negative_tasks = [
        row['task']
        for row in task_rows
        if (
            row['delta']['map_at_100'] < 0
            or row['delta']['ndcg_at_10'] < 0
            or row['delta']['candidate_upper_bound'] < 0
            or row['delta']['dense_overlap_at_100'] < 0
        )
    ]
    output = {
        'config': {
            'eval_split': args.eval_split,
            'policy_json': str(args.policy_json),
            'query_rows': str(args.query_rows),
            'scale_rows': str(args.scale_rows),
        },
        'negative_tasks': negative_tasks,
        'policy': policy,
        'schema': 'm760_context_policy_task_breakdown_v1',
        'task_rows': task_rows,
    }
    args.output_json.write_text(json.dumps(output, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, output)
    print(
        json.dumps(
            {
                'negative_tasks': negative_tasks,
                'schema': output['schema'],
                'task_count': len(task_rows),
            },
            sort_keys=True,
        )
    )
    return output


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'This audit replays the selected M758 policy and reports per-dataset',
        'deltas on the eval split.',
        '',
        '## Policy',
        '',
        '```json',
        json.dumps(payload['policy'], indent=2, sort_keys=True),
        '```',
        '',
        '## Per-Dataset Results',
        '',
        (
            '| Dataset | Queries | Applied | Accepted | Best | Gate | '
            'dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
        ' ---: | ---: | ---: |',
    ]
    for row in payload['task_rows']:
        delta = row['delta']
        lines.append(
            '| '
            + ' | '.join(
                [
                    row['task'],
                    str(row['query_count']),
                    str(row['applied_queries']),
                    str(row['accepted_hits']),
                    str(row['best_hits']),
                    str(int(bool(row['gate']))),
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
    lines.extend(
        [
            '',
            '## Negative Tasks',
            '',
            ', '.join(payload['negative_tasks']) or 'None',
            '',
        ]
    )
    path.write_text('\n'.join(lines))


def main() -> int:
    run(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
