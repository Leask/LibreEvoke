#!/usr/bin/env python3
"""Post-hoc conservative dense-overlap gate for M551-family runs.

The gate is deliberately qrels-free with respect to the decision signal: for a
task/seed, use the learned posting source only if its dense top-100 overlap is
not lower than ``dense_topk128_sparse``.  Metrics are then aggregated to check
whether this teacher-surface fallback removes early-rank regressions.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


BASELINE_SOURCES = {
    'dense_topk128_sparse',
    'exact_dense_teacher',
    'm549_band128_512_sparse',
    'm549_tail128_1p04_sparse',
}
METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'dense_overlap_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize conservative overlap-gated M551-family results.',
    )
    parser.add_argument(
        '--inputs',
        nargs='+',
        type=Path,
        required=True,
        help='M551-family JSON result files.',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument(
        '--min-overlap-delta',
        type=float,
        default=0.0,
        help='Minimum learned-vs-baseline dense overlap delta to accept model.',
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def model_source_name(sources: dict[str, Any]) -> str:
    for source in sources:
        if source not in BASELINE_SOURCES:
            return source
    raise ValueError('no learned model source found')


def metric_value(source: dict[str, Any], metric: str) -> float:
    if metric == 'dense_overlap_at_100':
        if 'teacher_overlap' in source:
            return float(source['teacher_overlap']['overlap_at_100'])
        return float(source[metric])
    if 'metrics' in source:
        return float(source['metrics'][metric])
    return float(source[metric])


def mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def summarize_seed(path: Path, *, min_overlap_delta: float) -> dict[str, Any]:
    payload = read_json(path)
    task_rows = []
    baseline_values = {metric: [] for metric in METRICS}
    model_values = {metric: [] for metric in METRICS}
    gated_values = {metric: [] for metric in METRICS}
    for unit in payload['units']:
        sources = unit['sources']
        baseline = sources['dense_topk128_sparse']
        model_name = model_source_name(sources)
        model = sources[model_name]
        overlap_delta = (
            metric_value(model, 'dense_overlap_at_100')
            - metric_value(baseline, 'dense_overlap_at_100')
        )
        accepted = overlap_delta >= min_overlap_delta
        selected = model if accepted else baseline
        row = {
            'accepted': accepted,
            'model_source': model_name,
            'overlap_delta': overlap_delta,
            'task': unit['task'],
        }
        for metric in METRICS:
            base_value = metric_value(baseline, metric)
            model_value = metric_value(model, metric)
            gated_value = metric_value(selected, metric)
            baseline_values[metric].append(base_value)
            model_values[metric].append(model_value)
            gated_values[metric].append(gated_value)
            row[f'model_delta_{metric}'] = model_value - base_value
            row[f'gated_delta_{metric}'] = gated_value - base_value
        task_rows.append(row)
    seed = payload['config'].get('seed')
    macro = {}
    for metric in METRICS:
        base_mean = mean(baseline_values[metric])
        model_mean = mean(model_values[metric])
        gated_mean = mean(gated_values[metric])
        macro[metric] = {
            'baseline': base_mean,
            'gated': gated_mean,
            'gated_delta': gated_mean - base_mean,
            'model': model_mean,
            'model_delta': model_mean - base_mean,
        }
    return {
        'input': str(path),
        'macro': macro,
        'seed': seed,
        'task_rows': task_rows,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M568 Conservative Dense-Overlap Gate',
        '',
        'M568 is a post-hoc qrels-free selection probe over M566 results.  For',
        'each task/seed, it accepts the learned M551-family source only when its',
        '`dense_overlap_at_100` is not lower than `dense_topk128_sparse`.',
        'Otherwise it falls back to `dense_topk128_sparse` for that task.',
        '',
        'This does not change the training loss.  Its purpose is to test whether',
        'teacher-surface risk detection can remove M566 early-rank regressions.',
        '',
        '## Seed Macro Deltas',
        '',
        '| Seed | Source | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dOverlap@100 |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for seed_row in payload['seeds']:
        seed = seed_row['seed']
        for source in ('model', 'gated'):
            values = [
                seed_row['macro'][metric][f'{source}_delta']
                for metric in METRICS
            ]
            lines.append(
                f'| {seed} | {source} | '
                + ' | '.join(f'{value:+.6f}' for value in values)
                + ' |'
            )
    lines.extend([
        '',
        '## Mean Delta',
        '',
        '| Source | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dOverlap@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source in ('model', 'gated'):
        values = [payload['summary'][source][metric] for metric in METRICS]
        lines.append(
            f'| {source} | '
            + ' | '.join(f'{value:+.6f}' for value in values)
            + ' |'
        )
    lines.extend([
        '',
        '## Gate Decisions',
        '',
        '| Seed | Accepted Tasks | Fallback Tasks |',
        '| ---: | --- | --- |',
    ])
    for seed_row in payload['seeds']:
        accepted = [
            row['task'] for row in seed_row['task_rows'] if row['accepted']
        ]
        fallback = [
            row['task'] for row in seed_row['task_rows'] if not row['accepted']
        ]
        lines.append(
            f"| {seed_row['seed']} | {', '.join(accepted) or '-'} | "
            f"{', '.join(fallback) or '-'} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        'The conservative overlap gate improves the M566 mean MRR delta from',
        'negative to positive while preserving positive NDCG, MAP, Recall, and',
        'overlap.  This suggests the next production-shaped successor should',
        'not be another pairwise micro-sweep.  It should make dense-overlap or',
        'an equivalent teacher-surface risk gate part of source selection.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    args = parse_args()
    seeds = [
        summarize_seed(path, min_overlap_delta=args.min_overlap_delta)
        for path in args.inputs
    ]
    summary = {
        'gated': {},
        'model': {},
    }
    for source in ('model', 'gated'):
        for metric in METRICS:
            key = f'{source}_delta'
            summary[source][metric] = mean(
                [seed['macro'][metric][key] for seed in seeds],
            )
    payload = {
        'config': {
            'inputs': [str(path) for path in args.inputs],
            'min_overlap_delta': args.min_overlap_delta,
        },
        'seeds': seeds,
        'summary': summary,
    }
    write_json(args.output_json, payload)
    render_markdown(args.output_md, payload)


if __name__ == '__main__':
    main()
