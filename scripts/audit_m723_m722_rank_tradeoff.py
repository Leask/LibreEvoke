#!/usr/bin/env python3
"""Audit M722 per-query dense-equivalence and rank-metric tradeoffs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT_ROOT = Path(
    'runs/m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m723_m722_rank_tradeoff_audit_v1')
METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M722 query-level metric tradeoffs.',
    )
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--worst-limit', type=int, default=30)
    return parser.parse_args()


def metric_delta(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(candidate[metric]) - float(baseline[metric])
        for metric in METRICS
    }


def classify(delta: dict[str, float]) -> dict[str, bool]:
    rank_hurt = (
        delta['ndcg_at_10'] < 0.0
        or delta['map_at_100'] < 0.0
        or delta['mrr_at_20'] < 0.0
    )
    rank_improve = (
        delta['ndcg_at_10'] > 0.0
        or delta['map_at_100'] > 0.0
        or delta['mrr_at_20'] > 0.0
    )
    useful_gain = (
        delta['dense_overlap_at_100'] > 0.0
        or delta['recall_at_100'] > 0.0
        or delta['candidate_upper_bound'] > 0.0
    )
    return {
        'cub_gain': delta['candidate_upper_bound'] > 0.0,
        'o100_gain': delta['dense_overlap_at_100'] > 0.0,
        'rank_hurt': rank_hurt,
        'rank_improve': rank_improve,
        'recall_gain': delta['recall_at_100'] > 0.0,
        'safe_gain': useful_gain and not rank_hurt,
        'tradeoff': useful_gain and rank_hurt,
    }


def empty_counts() -> dict[str, int]:
    return {
        'cub_gain': 0,
        'o100_gain': 0,
        'queries': 0,
        'rank_hurt': 0,
        'rank_improve': 0,
        'recall_gain': 0,
        'safe_gain': 0,
        'tradeoff': 0,
    }


def add_counts(counts: dict[str, int], flags: dict[str, bool]) -> None:
    counts['queries'] += 1
    for key, value in flags.items():
        counts[key] += int(value)


def audit_dataset(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    baseline_rows = {
        row['query_id']: row['metrics']
        for row in payload['query_rows']['P1.3']
    }
    candidate_rows = {
        row['query_id']: row['metrics']
        for row in payload['query_rows']['M721b']
    }
    counts = empty_counts()
    deltas = []
    delta_sums = {metric: 0.0 for metric in METRICS}
    for query_id in sorted(set(baseline_rows) & set(candidate_rows)):
        delta = metric_delta(candidate_rows[query_id], baseline_rows[query_id])
        flags = classify(delta)
        add_counts(counts, flags)
        for metric, value in delta.items():
            delta_sums[metric] += value
        deltas.append({
            'class': flags,
            'dataset': payload['dataset'],
            'delta': delta,
            'query_id': query_id,
            'rank_delta_sum': (
                delta['ndcg_at_10']
                + delta['map_at_100']
                + delta['mrr_at_20']
            ),
        })
    query_count = max(1, counts['queries'])
    return {
        'counts': counts,
        'dataset': payload['dataset'],
        'mean_delta': {
            metric: value / float(query_count)
            for metric, value in delta_sums.items()
        },
        'queries': deltas,
    }


def aggregate(dataset_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    counts = empty_counts()
    delta_sums = {metric: 0.0 for metric in METRICS}
    worst_queries = []
    for payload in dataset_payloads:
        for key, value in payload['counts'].items():
            counts[key] += value
        for metric, value in payload['mean_delta'].items():
            delta_sums[metric] += value * payload['counts']['queries']
        worst_queries.extend(payload['queries'])
    query_count = max(1, counts['queries'])
    worst_queries.sort(key=lambda row: row['rank_delta_sum'])
    return {
        'counts': counts,
        'mean_delta': {
            metric: value / float(query_count)
            for metric, value in delta_sums.items()
        },
        'worst_queries': worst_queries,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    counts = payload['macro']['counts']
    mean_delta = payload['macro']['mean_delta']
    lines = [
        '# M723 M722 Rank-Tradeoff Audit',
        '',
        'M723 audits the per-query deltas from M722 to separate safe '
        'dense-equivalence gains from top-rank disturbances.',
        '',
        '## Macro Counts',
        '',
        '| Queries | O@100 gain | Recall gain | CUB gain | Rank hurt | '
        'Rank improve | Safe gain | Tradeoff |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| {counts['queries']} | {counts['o100_gain']} | "
            f"{counts['recall_gain']} | {counts['cub_gain']} | "
            f"{counts['rank_hurt']} | {counts['rank_improve']} | "
            f"{counts['safe_gain']} | {counts['tradeoff']} |"
        ),
        '',
        '## Mean Delta',
        '',
        '| Metric | Mean delta |',
        '| --- | ---: |',
    ]
    for metric in METRICS:
        lines.append(f"| `{metric}` | {mean_delta[metric]:+.6f} |")
    lines.extend([
        '',
        '## Dataset Counts',
        '',
        '| Dataset | Queries | O@100 gain | Recall gain | CUB gain | '
        'Rank hurt | Rank improve | Safe gain | Tradeoff |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in sorted(payload['datasets'].items()):
        counts = row['counts']
        lines.append(
            f"| `{dataset}` | {counts['queries']} | "
            f"{counts['o100_gain']} | {counts['recall_gain']} | "
            f"{counts['cub_gain']} | {counts['rank_hurt']} | "
            f"{counts['rank_improve']} | {counts['safe_gain']} | "
            f"{counts['tradeoff']} |"
        )
    lines.extend([
        '',
        '## Worst Rank Disturbances',
        '',
        '| Dataset | Query | dNDCG@10 | dMAP@100 | dMRR@20 | dR@100 | '
        'dO@100 | dCUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['macro']['worst_queries'][:payload['config']['worst_limit']]:
        delta = row['delta']
        lines.append(
            f"| `{row['dataset']}` | `{row['query_id']}` | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} | "
            f"{delta['candidate_upper_bound']:+.6f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    counts = payload['macro']['counts']
    if counts['safe_gain'] > counts['tradeoff']:
        return (
            'M723 shows the M721b movement is mostly safe at query level, but '
            'the promotion blocker is concentrated rank disturbance: '
            f"{counts['tradeoff']} useful-gain queries also hurt an early-rank "
            'metric.  The next step should gate or reweight movements by '
            'dense-rank margin/top-rank preservation rather than increase '
            'training duration blindly.'
        )
    return (
        'M723 shows tradeoff queries dominate safe gains.  Do not scale this '
        'variant before redesigning the movement gate.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    dataset_payloads = [
        audit_dataset(path)
        for path in sorted((args.input_root / 'datasets').glob('*.json'))
    ]
    macro = aggregate(dataset_payloads)
    payload = {
        'config': {
            'input_root': str(args.input_root),
            'worst_limit': args.worst_limit,
        },
        'datasets': {
            row['dataset']: {
                'counts': row['counts'],
                'mean_delta': row['mean_delta'],
            }
            for row in dataset_payloads
        },
        'macro': {
            'counts': macro['counts'],
            'mean_delta': macro['mean_delta'],
            'worst_queries': macro['worst_queries'][:args.worst_limit],
        },
        'schema': 'm723_m722_rank_tradeoff_audit_v1',
    }
    payload['interpretation'] = interpret(payload)
    return payload


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = args.output_root / 'm723_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm723_report.md'
    payload = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'interpretation': payload['interpretation'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
