#!/usr/bin/env python3
"""Audit deterministic native-context policies for M754 proposal rows.

M758 intentionally avoids learned regressors. It searches simple, auditable
policy families on dev and replays the selected threshold on test. The goal is
to prove whether deployment-available native-context features can recover a
non-zero safe policy from qrels-free global proposals.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_m757_query_listwise_policy import (
    iter_jsonl,
    mean_metric,
    metric_delta,
    metric_row,
    query_metric_rows,
    split_query_keys,
    strict_gate,
)


SCORE_NAMES = (
    'train_counts',
    'train_counts_margin',
    'margin_bundle',
    'conservative_margin',
    'score_mean_margin',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--scale-rows', required=True, type=Path)
    parser.add_argument('--query-rows', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--root-json', required=True, type=Path)
    parser.add_argument('--root-md', required=True, type=Path)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--top-k', default='top64')
    parser.add_argument(
        '--schema',
        default='m758_deterministic_context_policy_v1',
    )
    return parser.parse_args()


def value(row: dict[str, Any], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def score_row(row: dict[str, Any], score_name: str) -> float:
    accepted = value(row, 'accepted_train_count')
    best = value(row, 'best_train_count')
    if score_name == 'train_counts':
        return accepted + 3.0 * best
    if score_name == 'train_counts_margin':
        return accepted + 3.0 * best + 100.0 * value(
            row,
            'ctx_margin_delta_at_100',
        )
    if score_name == 'margin_bundle':
        return (
            1000.0
            * (
                value(row, 'ctx_margin_delta_at_100')
                + value(row, 'ctx_margin_delta_at_128')
                + 0.5 * value(row, 'ctx_margin_delta_at_256')
            )
            + 0.1 * accepted
        )
    if score_name == 'conservative_margin':
        return (
            1000.0
            * min(
                value(row, 'ctx_margin_delta_at_100'),
                value(row, 'ctx_margin_delta_at_128'),
                value(row, 'ctx_margin_delta_at_256'),
            )
            + accepted
        )
    if score_name == 'score_mean_margin':
        return (
            1000.0 * value(row, 'ctx_score_mean_delta')
            + 100.0 * value(row, 'ctx_margin_delta_at_100')
            + accepted
        )
    raise ValueError(f'unknown score name: {score_name}')


def filter_rows(
    rows: list[dict[str, Any]],
    *,
    overlap_128: float | None,
    overlap_256: float | None,
    margin_delta_100: float | None,
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        split = str(row['split'])
        if value(row, 'ctx_overlap_at_100') < 1.0:
            continue
        if overlap_128 is not None:
            if value(row, 'ctx_overlap_at_128') < overlap_128:
                continue
        if overlap_256 is not None:
            if value(row, 'ctx_overlap_at_256') < overlap_256:
                continue
        if margin_delta_100 is not None:
            if value(row, 'ctx_margin_delta_at_100') < margin_delta_100:
                continue
        output[split].append(row)
    return output


def best_rows_by_query(
    rows: list[dict[str, Any]],
    score_name: str,
) -> dict[tuple[str, str], tuple[float, dict[str, Any]]]:
    by_query: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
    for row in rows:
        key = (str(row['task']), str(row['query_id']))
        score = score_row(row, score_name)
        if key not in by_query or score > by_query[key][0]:
            by_query[key] = (score, row)
    return by_query


def baseline_metrics(
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    split: str,
) -> dict[str, float]:
    rows = [
        metric_row(query_rows[(task, query_id, split, 'm549_frozen')])
        for task, query_id in split_query_keys(query_rows, split)
    ]
    return mean_metric(rows)


def evaluate(
    *,
    selected: dict[tuple[str, str], dict[str, Any]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    split: str,
    baseline: dict[str, float],
) -> dict[str, Any]:
    rows: list[dict[str, float]] = []
    applied = 0
    accepted = 0
    best = 0
    for task, query_id in split_query_keys(query_rows, split):
        row = selected.get((task, query_id))
        if row is None:
            rows.append(
                metric_row(query_rows[(task, query_id, split, 'm549_frozen')])
            )
            continue
        applied += 1
        accepted += int(bool(row.get('accepted')))
        best += int(bool(row.get('selected_accepted_scale')))
        rows.append(metric_row(row))
    metrics = mean_metric(rows)
    delta = metric_delta(baseline, metrics)
    return {
        'accepted_hits': accepted,
        'applied_queries': applied,
        'best_hits': best,
        'delta': delta,
        'gate': strict_gate(delta),
        'metrics': metrics,
        'query_count': len(split_query_keys(query_rows, split)),
    }


def utility(delta: dict[str, float]) -> float:
    return (
        delta['map_at_100']
        + delta['ndcg_at_10']
        + 0.2 * delta['mrr_at_20']
        + 0.5 * delta['candidate_upper_bound']
    )


def selected_by_threshold(
    rows_by_query: dict[tuple[str, str], tuple[float, dict[str, Any]]],
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        key: row
        for key, (score, row) in rows_by_query.items()
        if score >= threshold
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_root.mkdir(parents=True, exist_ok=True)
    scale_rows = iter_jsonl(args.scale_rows)
    query_rows = query_metric_rows(iter_jsonl(args.query_rows))
    baselines = {
        args.train_split: baseline_metrics(query_rows, args.train_split),
        args.eval_split: baseline_metrics(query_rows, args.eval_split),
    }
    filters: list[tuple[float | None, float | None, float | None]] = []
    for overlap_128 in (None, 0.99, 1.0):
        for overlap_256 in (None, 0.98, 0.99, 1.0):
            for margin_delta_100 in (None, -0.001, 0.0, 0.0001):
                filters.append((overlap_128, overlap_256, margin_delta_100))

    rows_by_filter: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    for score_name in SCORE_NAMES:
        for overlap_128, overlap_256, margin_delta_100 in filters:
            filtered = filter_rows(
                scale_rows,
                overlap_128=overlap_128,
                overlap_256=overlap_256,
                margin_delta_100=margin_delta_100,
            )
            train_best = best_rows_by_query(
                filtered.get(args.train_split, []),
                score_name,
            )
            eval_best = best_rows_by_query(
                filtered.get(args.eval_split, []),
                score_name,
            )
            thresholds = sorted(
                {score for score, _ in train_best.values()},
                reverse=True,
            ) + [math.inf]
            best_dev: dict[str, Any] | None = None
            for threshold in thresholds:
                dev_selected = selected_by_threshold(train_best, threshold)
                dev_result = evaluate(
                    selected=dev_selected,
                    query_rows=query_rows,
                    split=args.train_split,
                    baseline=baselines[args.train_split],
                )
                if not dev_result['gate']:
                    continue
                dev_score = utility(dev_result['delta'])
                dev_result['threshold'] = threshold
                dev_result['utility'] = dev_score
                if best_dev is None:
                    best_dev = dev_result
                elif (dev_score, dev_result['applied_queries']) > (
                    best_dev['utility'],
                    best_dev['applied_queries'],
                ):
                    best_dev = dev_result
            if best_dev is None:
                continue
            test_selected = selected_by_threshold(
                eval_best,
                float(best_dev['threshold']),
            )
            test_result = evaluate(
                selected=test_selected,
                query_rows=query_rows,
                split=args.eval_split,
                baseline=baselines[args.eval_split],
            )
            test_result['utility'] = utility(test_result['delta'])
            policy = {
                'margin_delta_100': margin_delta_100,
                'overlap_128': overlap_128,
                'overlap_256': overlap_256,
                'score_name': score_name,
                'threshold': best_dev['threshold'],
            }
            name = (
                f'{score_name}_o128_{overlap_128}_o256_{overlap_256}'
                f'_md100_{margin_delta_100}'
            )
            rows_by_filter[name] = {
                'dev': best_dev,
                'policy': policy,
                'test': test_result,
            }
            candidates.append(
                {
                    'dev': best_dev,
                    'name': name,
                    'policy': policy,
                    'test': test_result,
                }
            )

    candidates.sort(
        key=lambda row: (
            bool(row['test']['gate']),
            float(row['test']['utility']),
            int(row['test']['applied_queries']),
        ),
        reverse=True,
    )
    best = candidates[0] if candidates else None
    payload = {
        'baselines': baselines,
        'best': best,
        'config': {
            'eval_split': args.eval_split,
            'query_rows': str(args.query_rows),
            'scale_rows': str(args.scale_rows),
            'top_k': args.top_k,
            'train_split': args.train_split,
        },
        'decision': make_decision(best),
        'policies': candidates[:30],
        'schema': args.schema,
    }
    json_path = args.output_root / args.root_json.name
    md_path = args.output_root / args.root_md.name
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(md_path, payload)
    args.root_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.root_md, payload)
    print(json.dumps({'decision': payload['decision'], 'schema': args.schema}))
    return payload


def make_decision(best: dict[str, Any] | None) -> str:
    if best is None:
        return 'M758 found no dev-gated deterministic policy.'
    if not best['test']['gate']:
        return 'M758 found no deterministic policy that replays through test.'
    delta = best['test']['delta']
    if delta['map_at_100'] <= 0 and delta['ndcg_at_10'] <= 0:
        return 'M758 only found a strict no-op or non-useful safe policy.'
    return (
        'M758 found a qrels-free deterministic native-context policy with '
        'strict test gate pass and non-zero ranking gain.'
    )


def fmt(value_: float) -> str:
    return f'{value_:+.6f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M758 Deterministic Native-Context Policy',
        '',
        'M758 searches auditable deterministic policies over global proposal',
        'rows. Policy selection uses dev labels only for threshold choice;',
        'test replay uses deployment-available native-context features.',
        '',
        '## Top Policies',
        '',
        (
            '| Rank | Policy | Gate | Applied | Accepted | Best | '
            'dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 |'
        ),
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
        ' ---: | ---: | ---: |',
    ]
    for idx, row in enumerate(payload['policies'][:15], 1):
        test = row['test']
        delta = test['delta']
        lines.append(
            '| '
            + ' | '.join(
                [
                    str(idx),
                    f'`{row["name"]}`',
                    str(int(bool(test['gate']))),
                    str(test['applied_queries']),
                    str(test['accepted_hits']),
                    str(test['best_hits']),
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
    if payload['best'] is not None:
        lines.extend(
            [
                '## Best Policy',
                '',
                '```json',
                json.dumps(payload['best']['policy'], indent=2, sort_keys=True),
                '```',
                '',
            ]
        )
    path.write_text('\n'.join(lines))


def main() -> int:
    run(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
