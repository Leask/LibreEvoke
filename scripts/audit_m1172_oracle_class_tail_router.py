#!/usr/bin/env python3
"""M1172 oracle class-conditioned tail router.

M1171 showed current query-time features cannot safely gate tail_full.  M1172
checks the upper bound of a typed surface router: if the M1166 witness class
were known, which classes should switch from direct_protect to tail_full?
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_M1170_ROOT = Path('runs/m1170_selected_tail_surface_router_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1172_oracle_class_tail_router_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)
CLASSES = (
    'clean_relevant_entry',
    'rank_gain_no_top100_recall',
    'relevant_swap',
    'no_relevant_boundary_change',
    'relevant_exit_only',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit oracle class-conditioned tail surface routing.',
    )
    parser.add_argument('--m1170-root', type=Path, default=DEFAULT_M1170_ROOT)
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


def utility(metrics: dict[str, float]) -> float:
    return (
        float(metrics['recall_at_100'])
        + float(metrics['map_at_100'])
        + float(metrics['ndcg_at_10'])
        + float(metrics['mrr_at_20'])
        + float(metrics['candidate_upper_bound'])
    )


def load_rows(root: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    payload = load_json(root / 'selected_tail_surface_router.json')
    rows = payload['rows']
    dataset_counts = Counter(str(row['dataset']) for row in rows)
    # Use full selected denominator for per-selected class diagnostics and
    # M1143/M1171's fixed full-query denominator for deployable projection.
    full_counts = load_json(
        Path('runs/m1171_tail_surface_gate_v1/tail_surface_gate.json'),
    ).get('dataset_counts')
    if isinstance(full_counts, dict):
        dataset_counts = Counter({str(k): int(v) for k, v in full_counts.items()})
    return rows, dict(dataset_counts)


def summarize(
    rows: list[dict[str, Any]],
    dataset_counts: dict[str, int],
    tail_classes: set[str],
) -> dict[str, Any]:
    direct_total = zero_metrics()
    gate_total = zero_metrics()
    gap_total = zero_metrics()
    by_dataset_gap: dict[str, dict[str, float]] = defaultdict(zero_metrics)
    accepted = 0
    class_counts = Counter()
    for row in rows:
        add_metrics(direct_total, row['direct_delta'])
        if str(row['class']) in tail_classes:
            chosen = row['tail_delta']
            accepted += 1
            class_counts[str(row['class'])] += 1
        else:
            chosen = row['direct_delta']
        add_metrics(gate_total, chosen)
        gap = metric_delta(row['direct_delta'], chosen)
        add_metrics(gap_total, gap)
        add_metrics(by_dataset_gap[str(row['dataset'])], gap)
    total_query_count = sum(dataset_counts.values())
    min_dataset_gap = {
        metric: min(
            by_dataset_gap[dataset][metric] / count
            for dataset, count in dataset_counts.items()
        )
        for metric in METRICS
    }
    gap_per_all = mean_metrics(gap_total, total_query_count)
    return {
        'accepted_count': accepted,
        'accepted_class_counts': dict(class_counts),
        'direct_delta_per_all_queries': mean_metrics(
            direct_total,
            total_query_count,
        ),
        'gate_delta_per_all_queries': mean_metrics(
            gate_total,
            total_query_count,
        ),
        'gate_minus_direct_per_all_queries': gap_per_all,
        'min_dataset_gate_minus_direct': min_dataset_gap,
        'row_floor_clean': all(value >= -1.0e-12
                               for value in min_dataset_gap.values()),
        'score': utility(gap_per_all),
        'tail_classes': sorted(tail_classes),
    }


def class_subsets() -> list[set[str]]:
    out = []
    for size in range(1, len(CLASSES) + 1):
        for combo in itertools.combinations(CLASSES, size):
            out.append(set(combo))
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows, dataset_counts = load_rows(args.m1170_root)
    policies = {}
    for tail_classes in class_subsets():
        name = '+'.join(sorted(tail_classes))
        policies[name] = summarize(rows, dataset_counts, tail_classes)
    clean = {
        name: row
        for name, row in policies.items()
        if row['row_floor_clean']
    }
    best_clean = sorted(
        clean.items(),
        key=lambda item: (
            item[1]['gate_minus_direct_per_all_queries']['mrr_at_20'],
            item[1]['gate_minus_direct_per_all_queries']['ndcg_at_10'],
            item[1]['gate_minus_direct_per_all_queries']['map_at_100'],
            item[1]['gate_minus_direct_per_all_queries']['recall_at_100'],
        ),
        reverse=True,
    )
    best_any = sorted(
        policies.items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    )
    return {
        'best_any': [{'name': name, **row} for name, row in best_any[:10]],
        'best_clean': [{'name': name, **row} for name, row in best_clean[:10]],
        'class_counts': dict(Counter(str(row['class']) for row in rows)),
        'policies': policies,
        'query_count': len(rows),
        'schema': 'm1172_oracle_class_tail_router_v1',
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
        '# M1172 Oracle Class Tail Router',
        '',
        'M1172 tests the upper bound of a typed surface router by using the',
        'M1166 witness class as an oracle tail/direct decision feature.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- class_counts: `{payload["class_counts"]}`',
        '',
        '## Best Row-Floor-Clean Policies',
        '',
        '| Policy | Accepted | Classes | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['best_clean']:
        lines.append(
            f'| `{row["name"]}` | {row["accepted_count"]} | '
            f'`{row["accepted_class_counts"]}` | '
            f'{metric_row(row["gate_minus_direct_per_all_queries"])} |'
        )
    if not payload['best_clean']:
        lines.append('| none | 0 | `{}` | +0.000000 | +0.000000 | '
                     '+0.000000 | +0.000000 | +0.000000 |')
    lines.extend([
        '',
        '## Best Any Policies',
        '',
        '| Policy | Clean | Accepted | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['best_any'][:5]:
        lines.append(
            f'| `{row["name"]}` | `{row["row_floor_clean"]}` | '
            f'{row["accepted_count"]} | '
            f'{metric_row(row["gate_minus_direct_per_all_queries"])} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- A strong clean oracle policy means the surface-router branch has',
        '  enough headroom if class detection can be improved.',
        '- If oracle class policies are not clean, the tail surface should be',
        '  used only as a teacher/reference, not a routed runtime surface.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'oracle_class_tail_router.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'best_any': payload['best_any'][:3],
        'best_clean': payload['best_clean'][:3],
        'class_counts': payload['class_counts'],
        'query_count': payload['query_count'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
