#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

DELTA_METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Merge sharded M310 latent BM25 eval JSON files.',
    )
    parser.add_argument('--input-json', type=Path, action='append', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--dataset', default='')
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def shard_rows(payload: dict[str, Any], *, path: Path) -> int:
    rows = int((payload.get('diagnostics') or {}).get('rows') or 0)
    if rows <= 0:
        raise ValueError(f'shard has no evaluable rows: {path}')
    return rows


def weighted_average(
    values: Iterable[tuple[dict[str, float], int]],
) -> dict[str, float]:
    totals: dict[str, float] = {}
    weights: dict[str, int] = {}
    for metrics, row_count in values:
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * row_count
            weights[key] = weights.get(key, 0) + row_count
    return {
        key: totals[key] / max(1, weights[key])
        for key in sorted(totals)
    }


def merge_metrics(
    payloads: list[dict[str, Any]],
    row_counts: list[int],
) -> dict[str, dict[str, float]]:
    names = sorted({
        name
        for payload in payloads
        for name in (payload.get('metrics') or {})
    })
    merged: dict[str, dict[str, float]] = {}
    for name in names:
        rows = []
        for payload, row_count in zip(payloads, row_counts):
            metrics = (payload.get('metrics') or {}).get(name)
            if metrics is not None:
                rows.append((metrics, row_count))
        if rows:
            merged[name] = weighted_average(rows)
    return merged


def merge_diagnostics(
    payloads: list[dict[str, Any]],
) -> dict[str, float]:
    totals: dict[str, float] = {}
    for payload in payloads:
        for key, value in (payload.get('diagnostics') or {}).items():
            if isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0.0) + float(value)
    return {
        key: int(value) if value.is_integer() else value
        for key, value in sorted(totals.items())
    }


def metric_deltas(
    metrics: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        f'delta_{metric}': metrics.get(metric, 0.0) - baseline.get(metric, 0.0)
        for metric in DELTA_METRICS
    }


def build_deltas(
    metrics: dict[str, dict[str, float]],
    *,
    baseline_name: str,
) -> dict[str, dict[str, float]]:
    baseline = metrics.get(baseline_name, {})
    return {
        name: metric_deltas(row, baseline)
        for name, row in metrics.items()
    }


def main() -> int:
    args = parse_args()
    payloads = [load_json(path) for path in args.input_json]
    row_counts = [
        shard_rows(payload, path=path)
        for payload, path in zip(payloads, args.input_json)
    ]
    metrics = merge_metrics(payloads, row_counts)
    if args.strict and 'sae' not in metrics:
        raise ValueError('missing SAE metrics in shard merge')
    result = {
        'config': {
            'dataset': args.dataset,
            'input_json': [str(path) for path in args.input_json],
            'merge_mode': 'query_weighted_average',
            'shard_count': len(args.input_json),
            'strict': bool(args.strict),
        },
        'diagnostics': merge_diagnostics(payloads),
        'metrics': metrics,
        'deltas_vs_sae': build_deltas(metrics, baseline_name='sae'),
        'deltas_vs_posting_score': build_deltas(
            metrics,
            baseline_name='posting_score',
        ),
        'per_dataset': {
            args.dataset: metrics,
        } if args.dataset else {},
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
