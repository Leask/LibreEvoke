#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from research_sae_common import write_json


METRIC_KEYS = (
    'recall_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'map_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Create an M326 baseline manifest from M323/M324/M325 and exact '
            'dense JSON outputs. Missing local paths are recorded instead of '
            'silently ignored.'
        ),
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument(
        '--baseline',
        action='append',
        default=[],
        metavar='NAME=PATH',
        help='Baseline JSON path. May be repeated.',
    )
    parser.add_argument('--checkpoint-path', type=str, default='')
    parser.add_argument('--surface-cache-dir', type=str, default='')
    parser.add_argument('--split-seed', type=int, default=1050)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--note', action='append', default=[])
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def metric_row(row: Mapping[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for key in METRIC_KEYS:
        if key in row:
            values[key] = float(row[key])
    return values


def walk_metric_rows(
    value: Any,
    *,
    prefix: str,
    rows: dict[str, dict[str, float]],
) -> None:
    if not isinstance(value, Mapping):
        return
    metrics = metric_row(value)
    if metrics:
        rows[prefix] = metrics
    for key, child in value.items():
        if not isinstance(key, str):
            continue
        if key in METRIC_KEYS:
            continue
        child_prefix = f'{prefix}.{key}' if prefix else key
        walk_metric_rows(child, prefix=child_prefix, rows=rows)


def collect_metric_rows(payload: Any) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    if not isinstance(payload, Mapping):
        return rows

    aggregate = payload.get('aggregate_rows')
    if isinstance(aggregate, Mapping):
        walk_metric_rows(aggregate, prefix='', rows=rows)

    # Dense reference JSONs in this project are sometimes a flat metric row.
    direct = metric_row(payload)
    if direct:
        rows.setdefault('direct', direct)

    metrics = payload.get('metrics')
    if isinstance(metrics, Mapping):
        direct_metrics = metric_row(metrics)
        if direct_metrics:
            rows.setdefault('metrics', direct_metrics)

    variants = payload.get('variants')
    if isinstance(variants, Mapping):
        for variant_name, variant_value in variants.items():
            if not isinstance(variant_name, str):
                continue
            if not isinstance(variant_value, Mapping):
                continue
            train_summary = variant_value.get('train_summary')
            if not isinstance(train_summary, Mapping):
                continue
            best_metrics = train_summary.get('best_metrics')
            if not isinstance(best_metrics, Mapping):
                continue
            metrics_row = metric_row(best_metrics)
            if metrics_row:
                rows.setdefault(f'{variant_name}.best_metrics', metrics_row)

    for key, value in payload.items():
        if key in {'aggregate_rows', 'config', 'datasets', 'variants'}:
            continue
        if not isinstance(key, str):
            continue
        walk_metric_rows(value, prefix=key, rows=rows)

    return rows


def best_row(rows: Mapping[str, Mapping[str, float]]) -> dict[str, Any] | None:
    if not rows:
        return None
    aggregate_rows = [
        name
        for name in rows
        if name.startswith('aggregate_') and not name.startswith('aggregate_rows.')
    ]
    if aggregate_rows:
        best_name = aggregate_rows[0]
        return {
            'row': best_name,
            'metrics': dict(rows[best_name]),
        }
    learned_rows = [
        name
        for name in rows
        if (
            name.endswith('.best_metrics')
            or 'best_epoch' in name
            or (
                name.endswith('.heldout')
                and (
                    '_m322_scorer.' in name
                    or '_m323_scorer.' in name
                    or '_m324_scorer.' in name
                    or '_m325_scorer.' in name
                )
            )
        )
    ]
    heldout_rows = [
        name
        for name in rows
        if name.endswith('.heldout') or name == 'heldout'
    ]
    candidates = learned_rows or heldout_rows or list(rows)
    best_name = max(
        candidates,
        key=lambda name: (
            rows[name].get('ndcg_at_10', 0.0)
            + rows[name].get('map_at_100', 0.0)
        ),
    )
    return {
        'row': best_name,
        'metrics': dict(rows[best_name]),
    }


def parse_baseline(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise SystemExit(f'baseline must be NAME=PATH, got {value!r}')
    name, raw_path = value.split('=', 1)
    name = name.strip()
    if not name:
        raise SystemExit(f'baseline name is empty in {value!r}')
    return name, Path(raw_path).expanduser()


def describe_baseline(name: str, path: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {
        'name': name,
        'path': str(path),
        'exists': path.exists(),
    }
    if not path.exists():
        return entry

    payload = load_json(path)
    rows = collect_metric_rows(payload)
    entry.update(
        {
            'size_bytes': path.stat().st_size,
            'sha256': sha256_file(path),
            'metric_rows': rows,
            'best_row': best_row(rows),
        },
    )
    if isinstance(payload, Mapping):
        for key in ('config', 'datasets'):
            if key in payload:
                entry[key] = payload[key]
    return entry


def main() -> int:
    args = parse_args()
    baselines = [
        describe_baseline(name, path)
        for name, path in map(parse_baseline, args.baseline)
    ]
    payload = {
        'schema': 'ii42_m326_baseline_manifest_v1',
        'split_seed': args.split_seed,
        'candidate_k': args.candidate_k,
        'checkpoint_path': args.checkpoint_path,
        'surface_cache_dir': args.surface_cache_dir,
        'notes': list(args.note),
        'baselines': baselines,
        'missing_baselines': [
            item['name']
            for item in baselines
            if not item.get('exists', False)
        ],
    }
    write_json(args.output_json, payload)
    print(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
