#!/usr/bin/env python3
"""Validate M603 P1 atom JSONL readiness before native publish/eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_PATTERN = '{dataset}/{split}.p1_atoms.jsonl'
DEFAULT_SPLITS = 'documents,queries'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Check P1 atom JSONL row-count and schema readiness.',
    )
    parser.add_argument('--atom-root', type=Path, required=True)
    parser.add_argument('--datasets', required=True)
    parser.add_argument('--pattern', default=DEFAULT_PATTERN)
    parser.add_argument('--row-counts-json', type=Path)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--splits', default=DEFAULT_SPLITS)
    parser.add_argument('--schema-sample-size', type=int, default=3)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--fail-if-not-ready', action='store_true')
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def load_row_counts(path: Path | None) -> dict[str, dict[str, int]]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise TypeError('--row-counts-json must contain a JSON object')
    parsed: dict[str, dict[str, int]] = {}
    for dataset, splits in data.items():
        if not isinstance(splits, dict):
            raise TypeError(f'row counts for {dataset} must be an object')
        parsed[str(dataset)] = {}
        for split, value in splits.items():
            if not isinstance(value, int) or value < 0:
                raise TypeError(
                    f'row count for {dataset}/{split} must be a nonnegative int',
                )
            parsed[str(dataset)][str(split)] = value
    return parsed


def atom_path(root: Path, pattern: str, dataset: str, split: str) -> Path:
    rendered = pattern.format(dataset=dataset, split=split)
    path = Path(rendered)
    if path.is_absolute():
        return path
    return root / path


def count_lines(path: Path) -> int:
    with path.open('rb') as handle:
        return sum(1 for _ in handle)


def expected_count(
    *,
    dataset: str,
    row_counts: dict[str, dict[str, int]],
    source_root: Path | None,
    split: str,
) -> int | None:
    by_dataset = row_counts.get(dataset)
    if by_dataset and split in by_dataset:
        return by_dataset[split]
    if source_root is None:
        return None
    source = source_root / dataset / f'{split}.jsonl'
    if not source.exists():
        return None
    return count_lines(source)


def validate_record(record: Any, *, path: Path, line_number: int) -> str | None:
    if not isinstance(record, dict):
        return f'{path}:{line_number}: record is not an object'
    if 'id' not in record:
        return f'{path}:{line_number}: missing id'
    atom_ids = record.get('atom_ids')
    atom_impacts = record.get('atom_impacts')
    atom_sources = record.get('atom_sources')
    if not isinstance(atom_ids, list) or not atom_ids:
        return f'{path}:{line_number}: atom_ids must be a non-empty list'
    if not isinstance(atom_impacts, list):
        return f'{path}:{line_number}: atom_impacts must be a list'
    if len(atom_ids) != len(atom_impacts):
        return f'{path}:{line_number}: atom_ids/atom_impacts length mismatch'
    if atom_sources is not None:
        if not isinstance(atom_sources, list):
            return f'{path}:{line_number}: atom_sources must be a list'
        if len(atom_sources) != len(atom_ids):
            return f'{path}:{line_number}: atom_sources length mismatch'
    if not all(isinstance(value, int) for value in atom_ids):
        return f'{path}:{line_number}: atom_ids must all be integers'
    if not all(isinstance(value, int | float) for value in atom_impacts):
        return f'{path}:{line_number}: atom_impacts must all be numeric'
    return None


def validate_schema(path: Path, sample_size: int) -> list[str]:
    if sample_size <= 0:
        return []
    errors: list[str] = []
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if line_number > sample_size:
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f'{path}:{line_number}: invalid json: {exc}')
                continue
            error = validate_record(record, path=path, line_number=line_number)
            if error is not None:
                errors.append(error)
    return errors


def check_surface(args: argparse.Namespace) -> dict[str, Any]:
    row_counts = load_row_counts(args.row_counts_json)
    datasets = parse_csv(args.datasets)
    splits = parse_csv(args.splits)
    rows: list[dict[str, Any]] = []
    ready = True

    for dataset in datasets:
        for split in splits:
            path = atom_path(args.atom_root, args.pattern, dataset, split)
            expected = expected_count(
                dataset=dataset,
                row_counts=row_counts,
                source_root=args.source_root,
                split=split,
            )
            exists = path.exists()
            actual = count_lines(path) if exists else None
            schema_errors = (
                validate_schema(path, args.schema_sample_size) if exists else []
            )
            split_ready = (
                exists
                and expected is not None
                and actual == expected
                and not schema_errors
            )
            ready = ready and split_ready
            rows.append({
                'actual_rows': actual,
                'dataset': dataset,
                'expected_rows': expected,
                'exists': exists,
                'path': str(path),
                'ready': split_ready,
                'schema_errors': schema_errors,
                'split': split,
            })

    return {
        'atom_root': str(args.atom_root),
        'datasets': datasets,
        'ready': ready,
        'rows': rows,
        'schema': 'm603_p1_atom_surface_check_v1',
        'splits': splits,
    }


def main() -> int:
    args = parse_args()
    payload = check_surface(args)
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding='utf-8')
    print(text, end='')
    if args.fail_if_not_ready and not payload['ready']:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
