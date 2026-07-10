#!/usr/bin/env python3
"""M1173 harm localization for oracle tail routing.

M1172 found no row-floor-clean oracle class router.  M1173 localizes the harm
for the best oracle policy so the tail surface can still be used as a teacher
without becoming a raw runtime route.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_M1170_ROOT = Path('runs/m1170_selected_tail_surface_router_v1')
DEFAULT_M1172_ROOT = Path('runs/m1172_oracle_class_tail_router_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1173_tail_router_harm_localization_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Localize harm in the best oracle tail router.',
    )
    parser.add_argument('--m1170-root', type=Path, default=DEFAULT_M1170_ROOT)
    parser.add_argument('--m1172-root', type=Path, default=DEFAULT_M1172_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def zero_metrics() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def metric_delta(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(right[metric]) - float(left[metric])
        for metric in METRICS
    }


def policy_classes(root: Path) -> set[str]:
    payload = load_json(root / 'oracle_class_tail_router.json')
    if not payload['best_any']:
        raise ValueError('M1172 has no oracle policies')
    return set(payload['best_any'][0]['tail_classes'])


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = zero_metrics()
    harmed = 0
    for row in rows:
        add_metrics(total, row['tail_minus_direct'])
        if (
            row['tail_minus_direct']['map_at_100'] < -1.0e-12
            or row['tail_minus_direct']['ndcg_at_10'] < -1.0e-12
            or row['tail_minus_direct']['recall_at_100'] < -1.0e-12
        ):
            harmed += 1
    return {
        'action_counts': dict(Counter(row['action'] for row in rows)),
        'class_counts': dict(Counter(row['class'] for row in rows)),
        'count': len(rows),
        'harmed_count': harmed,
        'mean_tail_minus_direct': mean_metrics(total, len(rows)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_json(args.m1170_root / 'selected_tail_surface_router.json')['rows']
    tail_classes = policy_classes(args.m1172_root)
    accepted = [
        row for row in rows
        if str(row['class']) in tail_classes
    ]
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset_class: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in accepted:
        by_dataset[str(row['dataset'])].append(row)
        by_dataset_class[(str(row['dataset']), str(row['class']))].append(row)
    dataset_rows = {
        dataset: summarize_group(dataset_rows)
        for dataset, dataset_rows in sorted(by_dataset.items())
    }
    dataset_class_rows = {
        f'{dataset}::{label}': summarize_group(group_rows)
        for (dataset, label), group_rows in sorted(by_dataset_class.items())
    }
    harmful_rows = sorted(
        accepted,
        key=lambda row: (
            row['tail_minus_direct']['ndcg_at_10'],
            row['tail_minus_direct']['map_at_100'],
            row['tail_minus_direct']['recall_at_100'],
        ),
    )[:25]
    return {
        'accepted_count': len(accepted),
        'dataset_class_rows': dataset_class_rows,
        'dataset_rows': dataset_rows,
        'harmful_rows': harmful_rows,
        'schema': 'm1173_tail_router_harm_localization_v1',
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


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1173 Tail Router Harm Localization',
        '',
        'M1173 localizes harm for the best M1172 oracle tail-router policy.',
        '',
        f'- accepted_count: `{payload["accepted_count"]}`',
        f'- tail_classes: `{payload["tail_classes"]}`',
        '',
        '## Dataset Summary',
        '',
        '| Dataset | Count | Harmed | Classes | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['dataset_rows'].items():
        lines.append(
            f'| `{dataset}` | {row["count"]} | {row["harmed_count"]} | '
            f'`{row["class_counts"]}` | '
            f'{metric_row(row["mean_tail_minus_direct"])} |'
        )
    lines.extend([
        '',
        '## Dataset-Class Summary',
        '',
        '| Dataset::Class | Count | Harmed | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for key, row in payload['dataset_class_rows'].items():
        lines.append(
            f'| `{key}` | {row["count"]} | {row["harmed_count"]} | '
            f'{metric_row(row["mean_tail_minus_direct"])} |'
        )
    lines.extend([
        '',
        '## Most Harmful Rows',
        '',
        '| Dataset | Query | Class | Action | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['harmful_rows'][:12]:
        delta = row['tail_minus_direct']
        lines.append(
            f'| `{row["dataset"]}` | `{row["query_id"]}` | `{row["class"]}` | '
            f'`{row["action"]}` | {delta["recall_at_100"]:+.6f} | '
            f'{delta["map_at_100"]:+.6f} | {delta["ndcg_at_10"]:+.6f} | '
            f'{delta["mrr_at_20"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Concentrated harm means a stronger local guard may rescue tail as a',
        '  teacher or selective route.',
        '- Diffuse harm means tail_full should remain reference-only and the next',
        '  model must internalize the useful surface without routing raw tail.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'tail_router_harm_localization.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'accepted_count': payload['accepted_count'],
        'dataset_rows': payload['dataset_rows'],
        'tail_classes': payload['tail_classes'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
