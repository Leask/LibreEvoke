#!/usr/bin/env python3
"""Sweep qrels-free selector gates over M574 result files."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


BASELINE_SOURCE = 'dense_topk128_sparse'
PRIMARY_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'dense_overlap_at_100',
)


@dataclass(frozen=True)
class GateRule:
    overlap_k: int
    coverage_k: int
    utility_k: int | None
    min_overlap_delta: float
    min_coverage_delta: float
    min_utility_delta: float | None
    min_selector_queries: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep M574 selector gates without using qrels decisions.',
    )
    parser.add_argument('--inputs', nargs='+', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-n', type=int, default=25)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def infer_model_source(sources: dict[str, Any]) -> str:
    for name in sources:
        if name.endswith('_dream_lite'):
            return name
    raise ValueError('cannot infer learned dream-lite source')


def source_metric(source: dict[str, Any], metric: str) -> float:
    if metric == 'dense_overlap_at_100':
        return float(source['teacher_overlap']['overlap_at_100'])
    return float(source['metrics'][metric])


def metric_delta(
    *,
    source: dict[str, Any],
    baseline: dict[str, Any],
    metric: str,
) -> float:
    return source_metric(source, metric) - source_metric(baseline, metric)


def selector_delta(
    unit: dict[str, Any],
    *,
    model_source: str,
    key: str,
) -> float:
    baseline = unit['selector_overlaps'][BASELINE_SOURCE]
    model = unit['selector_overlaps'][model_source]
    return float(model[key]) - float(baseline[key])


def accepts(unit: dict[str, Any], *, model_source: str, rule: GateRule) -> bool:
    if int(unit.get('selector_query_count', 0)) < rule.min_selector_queries:
        return False
    overlap_key = f'overlap_at_{rule.overlap_k}'
    coverage_key = f'candidate_coverage_at_{rule.coverage_k}'
    if selector_delta(unit, model_source=model_source, key=overlap_key) < (
        rule.min_overlap_delta
    ):
        return False
    if selector_delta(unit, model_source=model_source, key=coverage_key) < (
        rule.min_coverage_delta
    ):
        return False
    if rule.utility_k is None:
        return True
    utility_key = f'rank_teacher_mass_at_{rule.utility_k}'
    return selector_delta(unit, model_source=model_source, key=utility_key) >= (
        rule.min_utility_delta or 0.0
    )


def apply_rule(payload: dict[str, Any], rule: GateRule) -> dict[str, Any]:
    seed = int(payload['config']['seed'])
    model_source = infer_model_source(payload['units'][0]['sources'])
    accepted_tasks: list[str] = []
    per_task = []
    totals = {metric: 0.0 for metric in PRIMARY_METRICS}
    for unit in payload['units']:
        baseline = unit['sources'][BASELINE_SOURCE]
        model = unit['sources'][model_source]
        accepted = accepts(unit, model_source=model_source, rule=rule)
        selected = model if accepted else baseline
        if accepted:
            accepted_tasks.append(str(unit['task']))
        row = {
            'accepted': accepted,
            'task': unit['task'],
        }
        for metric in PRIMARY_METRICS:
            delta = metric_delta(
                source=selected,
                baseline=baseline,
                metric=metric,
            )
            row[f'delta_{metric}'] = delta
            totals[metric] += delta
        per_task.append(row)
    task_count = max(1, len(payload['units']))
    macro = {
        metric: totals[metric] / float(task_count)
        for metric in PRIMARY_METRICS
    }
    return {
        'accepted_tasks': accepted_tasks,
        'macro': macro,
        'per_task': per_task,
        'seed': seed,
    }


def rule_grid() -> list[GateRule]:
    rules = []
    for overlap_k, coverage_k, utility_k in itertools.product(
        (20, 100, 200),
        (20, 100, 200),
        (None, 20, 100, 200),
    ):
        utility_thresholds: tuple[float | None, ...]
        if utility_k is None:
            utility_thresholds = (None,)
        else:
            utility_thresholds = (0.0, 0.001, 0.003)
        for min_overlap, min_coverage, min_utility, min_queries in itertools.product(
            (0.0, 0.001, 0.002, 0.004),
            (0.0, 0.001, 0.002, 0.005),
            utility_thresholds,
            (0, 20, 50, 100),
        ):
            rules.append(
                GateRule(
                    overlap_k=overlap_k,
                    coverage_k=coverage_k,
                    utility_k=utility_k,
                    min_overlap_delta=min_overlap,
                    min_coverage_delta=min_coverage,
                    min_utility_delta=min_utility,
                    min_selector_queries=min_queries,
                ),
            )
    return rules


def aggregate_rule(
    *,
    payloads: list[dict[str, Any]],
    rule: GateRule,
) -> dict[str, Any]:
    runs = [apply_rule(payload, rule) for payload in payloads]
    mean_macro = {
        metric: sum(run['macro'][metric] for run in runs) / float(len(runs))
        for metric in PRIMARY_METRICS
    }
    worst_macro = {
        metric: min(run['macro'][metric] for run in runs)
        for metric in PRIMARY_METRICS
    }
    all_nonnegative = all(
        worst_macro[metric] >= -1.0e-12
        for metric in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20')
    )
    accepted_count = sum(len(run['accepted_tasks']) for run in runs)
    score = (
        int(all_nonnegative),
        mean_macro['ndcg_at_10'] + mean_macro['map_at_100'] + mean_macro['mrr_at_20'],
        mean_macro['recall_at_100'],
        accepted_count,
    )
    return {
        'accepted_count': accepted_count,
        'all_nonnegative': all_nonnegative,
        'mean_macro': mean_macro,
        'rule': asdict(rule),
        'runs': runs,
        'score': score,
        'worst_macro': worst_macro,
    }


def format_metric_row(values: dict[str, float]) -> str:
    return ' / '.join(f'{metric}={values[metric]:+.6f}' for metric in PRIMARY_METRICS)


def render_markdown(path: Path, payload: dict[str, Any], top_n: int) -> None:
    lines = [
        '# M575 Selector Gate Sweep',
        '',
        'This sweep tests qrels-free selector gates over completed M574 runs.',
        'Qrels metrics are used only after gate decisions to rank candidate',
        'rules; the gate inputs are selector overlap, selector candidate',
        'coverage, optional selector teacher mass, and selector query count.',
        '',
        '## Top Rules',
        '',
        (
            '| Rank | Rule | Accepts | All Nonnegative | Mean Macro | '
            'Worst Macro |'
        ),
        '| ---: | --- | ---: | --- | --- | --- |',
    ]
    for index, row in enumerate(payload['ranked_rules'][:top_n], start=1):
        rule = row['rule']
        utility = (
            'none'
            if rule['utility_k'] is None
            else f"{rule['utility_k']} >= {rule['min_utility_delta']}"
        )
        rule_text = (
            f"overlap@{rule['overlap_k']} >= {rule['min_overlap_delta']}, "
            f"coverage@{rule['coverage_k']} >= {rule['min_coverage_delta']}, "
            f"utility {utility}, minq {rule['min_selector_queries']}"
        )
        lines.append(
            f"| {index} | `{rule_text}` | {row['accepted_count']} | "
            f"{row['all_nonnegative']} | "
            f"{format_metric_row(row['mean_macro'])} | "
            f"{format_metric_row(row['worst_macro'])} |",
        )
    best = payload['ranked_rules'][0]
    lines.extend([
        '',
        '## Best Rule Accepted Tasks',
        '',
    ])
    for run in best['runs']:
        lines.append(
            f"- seed `{run['seed']}`: "
            f"`{', '.join(run['accepted_tasks']) or 'none'}`",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    payloads = [read_json(path) for path in args.inputs]
    rows = [aggregate_rule(payloads=payloads, rule=rule) for rule in rule_grid()]
    rows.sort(key=lambda row: row['score'], reverse=True)
    output = {
        'inputs': [str(path) for path in args.inputs],
        'ranked_rules': rows,
    }
    write_json(args.output_json, output)
    render_markdown(args.output_md, output, top_n=args.top_n)


if __name__ == '__main__':
    main()
