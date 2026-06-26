#!/usr/bin/env python3
"""Aggregate M394/M395 multi-seed MTEB robustness runs."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


DEFAULT_RUN_ROOT = Path('/home/huoju/leask/runs/mteb-m394-m395-robustness-v1')
DEFAULT_OUTPUT_JSON = Path('m394_m395_mteb_aggregate.json')
DEFAULT_OUTPUT_MD = Path('m394_m395_mteb_aggregate.md')
DEFAULT_SIMPLE_BASELINE = Path(
    '/home/huoju/leask/runs/'
    'mteb-eng-v2-retrieval-history-p0-v1/simple_c6/_report/'
    'mteb_retrieval_scores.json',
)
DEFAULT_M310_BASELINE = Path(
    '/home/huoju/leask/runs/'
    'mteb-eng-v2-retrieval-m190-q80d64-m310surface-v1/_report/'
    'mteb_m310_surface_scores.json',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Aggregate M394/M395 MTEB robustness outputs.',
    )
    parser.add_argument('--run-root', type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument('--output-json', type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument('--output-md', type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument('--simple-baseline', type=Path, default=DEFAULT_SIMPLE_BASELINE)
    parser.add_argument('--m310-baseline', type=Path, default=DEFAULT_M310_BASELINE)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    value_mean = mean(values)
    variance = sum((value - value_mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def round5(value: float) -> float:
    return round(float(value), 5)


def source_summary(values: Sequence[float]) -> dict[str, float | int]:
    return {
        'max': round5(max(values)) if values else 0.0,
        'mean': round5(mean(values)),
        'min': round5(min(values)) if values else 0.0,
        'seeds': len(values),
        'std': round5(stdev(values)),
    }


def load_seed_runs(run_root: Path) -> list[dict[str, Any]]:
    runs = []
    for path in sorted(run_root.glob('seed*/m393_mteb_tail_bm25.json')):
        payload = read_json(path)
        seed_name = path.parent.name
        seed = int(seed_name.removeprefix('seed'))
        runs.append({
            'path': str(path),
            'payload': payload,
            'seed': seed,
        })
    if not runs:
        raise FileNotFoundError(f'no seed JSONs under {run_root}')
    return runs


def aggregate_sources(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    values: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        macro = run['payload']['summary']['source_macro']
        for source, row in macro.items():
            values[source].append(float(row['main_score']))
    return {
        source: source_summary(source_values)
        for source, source_values in sorted(values.items())
    }


def aggregate_tasks(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for run in runs:
        for row in run['payload']['summary']['unit_rows']:
            key = (str(row['task']), str(row['source']))
            values[key].append(float(row['main_score']))
    rows = []
    for (task, source), source_values in sorted(values.items()):
        row = source_summary(source_values)
        row['source'] = source
        row['task'] = task
        rows.append(row)
    return rows


def baseline_rows(simple_path: Path, m310_path: Path) -> dict[str, float]:
    output: dict[str, float] = {}
    if simple_path.exists():
        simple = read_json(simple_path)
        for source, row in simple.get('summary', {}).get('source_macro', {}).items():
            output[f'simple_c6/{source}'] = float(row['main_score'])
    if m310_path.exists():
        m310 = read_json(m310_path)
        for source, row in m310.get('summary', {}).get('source_macro', {}).items():
            output[f'm310_surface/{source}'] = float(row['main_score'])
    return dict(sorted(output.items()))


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    source_rows = payload['source_summary']
    winner = payload['winner']
    lines = [
        '# M394/M395 MTEB Robustness Aggregate',
        '',
        f"Generated at: `{payload['created_at']}`",
        f"Run root: `{payload['run_root']}`",
        f"Seeds: `{', '.join(str(seed) for seed in payload['seeds'])}`",
        '',
        '## Verdict',
        '',
        f"- Best source: `{winner['source']}`",
        f"- Mean NDCG@10: `{winner['mean']:.5f}`",
        f"- Std across seeds: `{winner['std']:.5f}`",
        '',
        '## Source Robustness',
        '',
        '| Source | Mean | Std | Min | Max | Seeds |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(
        source_rows.items(),
        key=lambda item: (-float(item[1]['mean']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {row['mean']:.5f} | {row['std']:.5f} | "
            f"{row['min']:.5f} | {row['max']:.5f} | {row['seeds']} |",
        )
    lines.extend([
        '',
        '## Baselines',
        '',
        '| Baseline | NDCG@10 | Delta vs Winner |',
        '| --- | ---: | ---: |',
    ])
    for source, value in payload['baselines'].items():
        lines.append(
            f"| `{source}` | {value:.5f} | "
            f"{winner['mean'] - value:+.5f} |",
        )
    lines.extend([
        '',
        '## Per-Task Winner Mean',
        '',
        '| Task | Mean | Std | Min | Max |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    winner_source = winner['source']
    for row in payload['task_summary']:
        if row['source'] != winner_source:
            continue
        lines.append(
            f"| `{row['task']}` | {row['mean']:.5f} | "
            f"{row['std']:.5f} | {row['min']:.5f} | {row['max']:.5f} |",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    runs = load_seed_runs(args.run_root)
    source_rows = aggregate_sources(runs)
    task_rows = aggregate_tasks(runs)
    baselines = baseline_rows(args.simple_baseline, args.m310_baseline)
    winner_source, winner_row = max(
        source_rows.items(),
        key=lambda item: (float(item[1]['mean']), item[0]),
    )
    payload = {
        'baselines': baselines,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'run_root': str(args.run_root),
        'seeds': [run['seed'] for run in runs],
        'source_summary': source_rows,
        'task_summary': task_rows,
        'winner': {
            'source': winner_source,
            **winner_row,
        },
    }
    write_json(args.output_json, payload)
    render_markdown(args.output_md, payload)
    print(json.dumps(payload['winner'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
