#!/usr/bin/env python3
"""M1175 oracle ceiling for tail_rank_teacher rows.

M1174 showed that tail_full is not a clean Recall boundary teacher, but it has
strong ranking movements.  M1175 measures the upper bound of a perfect
selector that applies tail_full only on M1174 `tail_rank_teacher` rows and
keeps protected direct action elsewhere.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_M1174_ROOT = Path('runs/m1174_tail_doc_teacher_movement_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1175_oracle_tail_rank_teacher_ceiling_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit oracle tail_rank_teacher ceiling.',
    )
    parser.add_argument('--m1174-root', type=Path, default=DEFAULT_M1174_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tail-classes', default='tail_rank_teacher')
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def parse_classes(value: str) -> set[str]:
    return {
        item.strip()
        for item in value.split(',')
        if item.strip()
    }


def zero_metrics() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def selected_delta(row: dict[str, Any], tail_classes: set[str]) -> dict[str, float]:
    if str(row['teacher_class']) in tail_classes:
        return {
            metric: float(row['tail_minus_direct_delta'][metric])
            for metric in METRICS
        }
    return zero_metrics()


def summarize_group(
    rows: list[dict[str, Any]],
    *,
    tail_classes: set[str],
) -> dict[str, Any]:
    direct_total = zero_metrics()
    oracle_total = zero_metrics()
    oracle_gap_total = zero_metrics()
    selected = 0
    rank_gains = 0
    rank_losses = 0
    rel_entries = 0
    rel_exits = 0
    for row in rows:
        gap = selected_delta(row, tail_classes)
        direct = {
            metric: float(row['direct_delta'][metric])
            for metric in METRICS
        }
        oracle = {
            metric: direct[metric] + gap[metric]
            for metric in METRICS
        }
        add_metrics(direct_total, direct)
        add_metrics(oracle_total, oracle)
        add_metrics(oracle_gap_total, gap)
        if str(row['teacher_class']) in tail_classes:
            selected += 1
            rank_gains += int(row['direct_to_tail_rank_gain_relevant_count'])
            rank_losses += int(row['direct_to_tail_rank_loss_relevant_count'])
            rel_entries += int(row['direct_to_tail_entrant_relevant_count'])
            rel_exits += int(row['direct_to_tail_exit_relevant_count'])
    gap_mean = mean_metrics(oracle_gap_total, len(rows))
    return {
        'action_counts': dict(Counter(row['action'] for row in rows)),
        'count': len(rows),
        'direct_delta_mean': mean_metrics(direct_total, len(rows)),
        'oracle_delta_mean': mean_metrics(oracle_total, len(rows)),
        'oracle_minus_direct_mean': gap_mean,
        'row_floor_clean': all(value >= -1.0e-12 for value in gap_mean.values()),
        'selected_count': selected,
        'selected_relevant_entrant_count': rel_entries,
        'selected_relevant_exit_count': rel_exits,
        'selected_relevant_rank_gain_count': rank_gains,
        'selected_relevant_rank_loss_count': rank_losses,
        'teacher_class_counts': dict(
            Counter(row['teacher_class'] for row in rows),
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    payload = load_json(args.m1174_root / 'tail_doc_teacher_movement.json')
    rows = payload['rows']
    tail_classes = parse_classes(args.tail_classes)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_m1166_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row['dataset'])].append(row)
        by_m1166_class[str(row['m1166_class'])].append(row)
    by_dataset_summary = {
        label: summarize_group(group, tail_classes=tail_classes)
        for label, group in sorted(by_dataset.items())
    }
    by_m1166_summary = {
        label: summarize_group(group, tail_classes=tail_classes)
        for label, group in sorted(by_m1166_class.items())
    }
    return {
        'by_dataset': by_dataset_summary,
        'by_m1166_class': by_m1166_summary,
        'overall': summarize_group(rows, tail_classes=tail_classes),
        'query_count': len(rows),
        'schema': 'm1175_oracle_tail_rank_teacher_ceiling_v1',
        'tail_classes': sorted(tail_classes),
    }


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f'{metrics["candidate_upper_bound"]:+.6f} | '
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f}'
    )


def write_group_table(
    lines: list[str],
    *,
    title: str,
    groups: dict[str, dict[str, Any]],
) -> None:
    lines.extend([
        '',
        f'## {title}',
        '',
        '| Group | Count | Selected | Row-floor clean | Rank gains | '
        'Rank losses | Oracle-Direct dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for label, row in groups.items():
        lines.append(
            f'| `{label}` | {row["count"]} | {row["selected_count"]} | '
            f'`{row["row_floor_clean"]}` | '
            f'{row["selected_relevant_rank_gain_count"]} | '
            f'{row["selected_relevant_rank_loss_count"]} | '
            f'{metric_row(row["oracle_minus_direct_mean"])} |'
        )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    overall = payload['overall']
    lines = [
        '# M1175 Oracle Tail Rank-Teacher Ceiling',
        '',
        'M1175 measures the ceiling of applying `tail_full` only on M1174',
        '`tail_rank_teacher` rows, while keeping protected direct action on',
        'all other rows.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- tail_classes: `{payload["tail_classes"]}`',
        f'- selected_count: `{overall["selected_count"]}`',
        f'- row_floor_clean: `{overall["row_floor_clean"]}`',
        f'- selected_relevant_rank_gain_count: '
        f'`{overall["selected_relevant_rank_gain_count"]}`',
        f'- selected_relevant_rank_loss_count: '
        f'`{overall["selected_relevant_rank_loss_count"]}`',
        '',
        '## Overall',
        '',
        '| View | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        f'| direct_protect | {metric_row(overall["direct_delta_mean"])} |',
        f'| oracle_rank_teacher | {metric_row(overall["oracle_delta_mean"])} |',
        (
            '| oracle_minus_direct | '
            f'{metric_row(overall["oracle_minus_direct_mean"])} |'
        ),
    ]
    write_group_table(lines, title='By Dataset', groups=payload['by_dataset'])
    write_group_table(
        lines,
        title='By M1166 Witness Class',
        groups=payload['by_m1166_class'],
    )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- A row-floor-clean ceiling means rank-distillation is worth exploring.',
        '- The ceiling is oracle-only because labels use qrels/metric movement;',
        '  the next step must test whether a deployable signal can approximate',
        '  these selected rows or directly learn the rank movements safely.',
        '- If the ceiling is weak, stop this branch and avoid another gate loop.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'oracle_tail_rank_teacher_ceiling.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'overall': payload['overall'],
        'query_count': payload['query_count'],
        'tail_classes': payload['tail_classes'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
