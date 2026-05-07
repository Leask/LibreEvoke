#!/usr/bin/env python3
"""Summarize repeated BM25v sweep summary JSON files."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Aggregate repeated BM25v source-union sweep JSON files. The '
            'script reads each file summary and emits mean/median/min/max '
            'statistics for numeric metrics plus all/any summaries for '
            'boolean metrics.'
        ),
    )
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('inputs', nargs='+', type=Path)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'expected object JSON: {path}')
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def numeric_summary(values: list[float]) -> dict[str, float]:
    result = {
        'mean': float(statistics.fmean(values)),
        'median': float(statistics.median(values)),
        'min': float(min(values)),
        'max': float(max(values)),
    }
    if len(values) > 1:
        result['stdev'] = float(statistics.stdev(values))
    else:
        result['stdev'] = 0.0
    return result


def aggregate_summaries(
    inputs: list[Path],
    summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    numeric_values: dict[str, list[float]] = {}
    boolean_values: dict[str, list[bool]] = {}

    for summary in summaries:
        for key, value in summary.items():
            if isinstance(value, bool):
                boolean_values.setdefault(key, []).append(value)
            elif isinstance(value, int | float):
                numeric_values.setdefault(key, []).append(float(value))

    return {
        'input_count': len(inputs),
        'inputs': [str(path) for path in inputs],
        'numeric': {
            key: numeric_summary(values)
            for key, values in sorted(numeric_values.items())
        },
        'booleans': {
            key: {
                'all': all(values),
                'any': any(values),
                'true_count': sum(1 for value in values if value),
                'count': len(values),
            }
            for key, values in sorted(boolean_values.items())
        },
    }


def main() -> None:
    args = parse_args()
    summaries: list[dict[str, Any]] = []

    for path in args.inputs:
        payload = read_json(path)
        summary = payload.get('summary')
        if not isinstance(summary, dict):
            raise ValueError(f'missing object summary: {path}')
        summaries.append(summary)

    write_json(args.output, aggregate_summaries(args.inputs, summaries))


if __name__ == '__main__':
    main()
