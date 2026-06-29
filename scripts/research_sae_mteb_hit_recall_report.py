#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


PRIMARY_METRICS = (
    'hit_rate_at_10',
    'hit_rate_at_20',
    'hit_rate_at_100',
    'hit_rate_at_1000',
    'recall_at_10',
    'recall_at_20',
    'recall_at_100',
    'recall_at_1000',
)

RANKING_CONTEXT_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'mrr_at_10',
    'mrr_at_20',
)

DEFAULT_SOURCE_ORDER = (
    'bm25_sae_score_fusion',
    'sae',
    'bm25_dense_score_fusion',
    'dense',
    'bm25',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render a hit/recall-first report from MTEB retrieval scores.',
    )
    parser.add_argument('--input-json', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--baseline-json', type=Path, default=None)
    parser.add_argument('--title', default='MTEB Hit/Recall Summary')
    parser.add_argument('--primary-source', default='bm25_sae_score_fusion')
    parser.add_argument('--sources', nargs='*', default=list(DEFAULT_SOURCE_ORDER))
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def average(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def fmt(value: Any) -> str:
    if value is None:
        return 'pending'
    return f'{float(value):.5f}'


def fmt_delta(value: Any) -> str:
    if value is None:
        return 'pending'
    return f'{float(value):+.5f}'


def metric_value(metrics: dict[str, Any], name: str) -> float:
    value = metrics.get(name)
    if value is None:
        return 0.0
    return float(value)


def source_order(sources: Sequence[str], available: set[str]) -> list[str]:
    ordered: list[str] = []
    for source in sources:
        if source in available and source not in ordered:
            ordered.append(source)
    for source in sorted(available):
        if source not in ordered:
            ordered.append(source)
    return ordered


def aggregate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    task_source_units: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for row in payload.get('summary', {}).get('unit_rows', []):
        task = str(row.get('task') or '')
        source = str(row.get('source') or '')
        metrics = row.get('metrics') or {}
        if not task or not source or not metrics:
            continue
        task_source_units[task][source].append(
            {
                name: metric_value(metrics, name)
                for name in (*PRIMARY_METRICS, *RANKING_CONTEXT_METRICS)
            },
        )

    task_rows: list[dict[str, Any]] = []
    source_task_metrics: dict[str, list[dict[str, float]]] = defaultdict(list)
    for task, sources in sorted(task_source_units.items()):
        for source, unit_metrics in sorted(sources.items()):
            merged = {
                name: average([row[name] for row in unit_metrics])
                for name in (*PRIMARY_METRICS, *RANKING_CONTEXT_METRICS)
            }
            source_task_metrics[source].append(merged)
            task_rows.append(
                {
                    'metrics': merged,
                    'source': source,
                    'task': task,
                    'units': len(unit_metrics),
                },
            )

    source_macro: dict[str, dict[str, Any]] = {}
    for source, task_metrics in sorted(source_task_metrics.items()):
        source_macro[source] = {
            'metrics': {
                name: average([row[name] for row in task_metrics])
                for name in (*PRIMARY_METRICS, *RANKING_CONTEXT_METRICS)
            },
            'tasks': len(task_metrics),
        }

    return {
        'source_macro': source_macro,
        'task_rows': task_rows,
    }


def deltas(
    current: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> dict[str, dict[str, float]]:
    if baseline is None:
        return {}
    output: dict[str, dict[str, float]] = {}
    current_macro = current.get('source_macro', {})
    baseline_macro = baseline.get('source_macro', {})
    for source, row in current_macro.items():
        base = baseline_macro.get(source)
        if not base:
            continue
        output[source] = {
            name: round(
                float(row['metrics'].get(name, 0.0))
                - float(base['metrics'].get(name, 0.0)),
                6,
            )
            for name in (*PRIMARY_METRICS, *RANKING_CONTEXT_METRICS)
        }
    return output


def render_markdown(
    *,
    payload: dict[str, Any],
    output_path: Path,
    source_order_: Sequence[str],
    primary_source: str,
    title: str,
) -> None:
    macro = payload['current']['source_macro']
    delta = payload.get('delta_vs_baseline') or {}
    available = set(macro)
    ordered_sources = source_order(source_order_, available)
    has_baseline = bool(payload.get('baseline'))

    lines = [
        f'# {title}',
        '',
        f"Generated at: `{payload['created_at']}`",
        '',
        'This report is hit/recall-first. Ranking metrics are computed for context, '
        'but they are not promotion gates in this run.',
        '',
        '## Run Config',
        '',
        f"- Input: `{payload['input_json']}`",
        f"- Checkpoint: `{payload['config'].get('checkpoint')}`",
        f"- Tasks: `{', '.join(payload['config'].get('tasks') or [])}`",
        f"- Top K: `{payload['config'].get('top_k')}`",
        f"- Primary source for task detail: `{primary_source}`",
    ]
    if has_baseline:
        lines.append(f"- Baseline: `{payload['baseline_json']}`")

    lines.extend([
        '',
        '## Macro Hit / Recall',
        '',
        '| Source | Tasks | H@10 | H@20 | H@100 | H@1000 | R@10 | R@20 | R@100 | R@1000 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source in ordered_sources:
        row = macro[source]
        metrics = row['metrics']
        lines.append(
            f"| `{source}` | {row['tasks']} | "
            f"{fmt(metrics.get('hit_rate_at_10'))} | "
            f"{fmt(metrics.get('hit_rate_at_20'))} | "
            f"{fmt(metrics.get('hit_rate_at_100'))} | "
            f"{fmt(metrics.get('hit_rate_at_1000'))} | "
            f"{fmt(metrics.get('recall_at_10'))} | "
            f"{fmt(metrics.get('recall_at_20'))} | "
            f"{fmt(metrics.get('recall_at_100'))} | "
            f"{fmt(metrics.get('recall_at_1000'))} |"
        )

    if has_baseline:
        lines.extend([
            '',
            '## Macro Delta Vs Baseline',
            '',
            '| Source | dH@20 | dH@100 | dH@1000 | dR@20 | dR@100 | dR@1000 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for source in ordered_sources:
            row = delta.get(source)
            if not row:
                continue
            lines.append(
                f"| `{source}` | "
                f"{fmt_delta(row.get('hit_rate_at_20'))} | "
                f"{fmt_delta(row.get('hit_rate_at_100'))} | "
                f"{fmt_delta(row.get('hit_rate_at_1000'))} | "
                f"{fmt_delta(row.get('recall_at_20'))} | "
                f"{fmt_delta(row.get('recall_at_100'))} | "
                f"{fmt_delta(row.get('recall_at_1000'))} |"
            )

    lines.extend([
        '',
        '## Ranking Context',
        '',
        '| Source | NDCG@10 | MAP@100 | MRR@10 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for source in ordered_sources:
        metrics = macro[source]['metrics']
        lines.append(
            f"| `{source}` | "
            f"{fmt(metrics.get('ndcg_at_10'))} | "
            f"{fmt(metrics.get('map_at_100'))} | "
            f"{fmt(metrics.get('mrr_at_10'))} | "
            f"{fmt(metrics.get('mrr_at_20'))} |"
        )

    lines.extend([
        '',
        f'## Task Detail: {primary_source}',
        '',
        '| Task | Units | H@20 | H@100 | H@1000 | R@20 | R@100 | R@1000 | NDCG@10 | MRR@10 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    primary_rows = [
        row
        for row in payload['current']['task_rows']
        if row['source'] == primary_source
    ]
    for row in sorted(primary_rows, key=lambda item: item['task']):
        metrics = row['metrics']
        lines.append(
            f"| `{row['task']}` | {row['units']} | "
            f"{fmt(metrics.get('hit_rate_at_20'))} | "
            f"{fmt(metrics.get('hit_rate_at_100'))} | "
            f"{fmt(metrics.get('hit_rate_at_1000'))} | "
            f"{fmt(metrics.get('recall_at_20'))} | "
            f"{fmt(metrics.get('recall_at_100'))} | "
            f"{fmt(metrics.get('recall_at_1000'))} | "
            f"{fmt(metrics.get('ndcg_at_10'))} | "
            f"{fmt(metrics.get('mrr_at_10'))} |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    current_payload = read_json(args.input_json)
    current = aggregate_payload(current_payload)
    baseline = None
    if args.baseline_json is not None and args.baseline_json.exists():
        baseline = aggregate_payload(read_json(args.baseline_json))

    report = {
        'baseline': baseline,
        'baseline_json': str(args.baseline_json) if args.baseline_json else None,
        'config': current_payload.get('config') or {},
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'current': current,
        'delta_vs_baseline': deltas(current, baseline),
        'input_json': str(args.input_json),
        'metric_policy': {
            'primary': list(PRIMARY_METRICS),
            'ranking_context_only': list(RANKING_CONTEXT_METRICS),
        },
    }
    write_json(args.output_json, report)
    render_markdown(
        payload=report,
        output_path=args.output_md,
        source_order_=args.sources,
        primary_source=args.primary_source,
        title=args.title,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
