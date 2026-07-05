#!/usr/bin/env python3
"""Validate and merge P1 atom JSONL shards.

The M603 native path publishes one atom table per dataset/split.  Large
official1024/shared15 roots can be encoded in line-range shards first; this
helper validates those shards before creating the final JSONL consumed by
load_p1_atom_jsonl_to_pg.py.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ShardSpec:
    start: int
    end: int
    path: Path

    @property
    def label(self) -> str:
        end_label = 'end' if self.end == 0 else str(self.end)
        return f'{self.start}:{end_label}:{self.path}'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Validate and merge line-range P1 atom JSONL shards.',
    )
    parser.add_argument('--source-jsonl', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--shard',
        action='append',
        default=[],
        metavar='START:END:PATH',
        help='Shard range and file. END=0 means source EOF.',
    )
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument(
        '--allow-non-contiguous',
        action='store_true',
        help='Allow gaps instead of requiring coverage from line 1 to EOF.',
    )
    return parser.parse_args()


def count_lines(path: Path) -> int:
    count = 0
    with path.open('rb') as handle:
        for _line in handle:
            count += 1
    return count


def parse_shard(value: str) -> ShardSpec:
    try:
        start_text, end_text, path_text = value.split(':', 2)
    except ValueError as exc:
        raise ValueError(
            f'--shard must have START:END:PATH form: {value!r}',
        ) from exc
    start = int(start_text)
    end = int(end_text)
    if start < 1:
        raise ValueError(f'shard start must be >= 1: {value!r}')
    if end and end < start:
        raise ValueError(f'shard end must be 0 or >= start: {value!r}')
    return ShardSpec(start=start, end=end, path=Path(path_text))


def expected_rows(spec: ShardSpec, source_lines: int) -> int:
    upper = source_lines if spec.end == 0 else min(spec.end, source_lines)
    if spec.start > upper:
        return 0
    return upper - spec.start + 1


def validate_atom_payload(payload: dict[str, Any], path: Path, line_no: int) -> None:
    if 'id' not in payload:
        raise ValueError(f'{path}:{line_no}: missing id')
    ids = payload.get('atom_ids')
    impacts = payload.get('atom_impacts')
    sources = payload.get('atom_sources')
    if not isinstance(ids, list) or not isinstance(impacts, list):
        raise ValueError(f'{path}:{line_no}: missing atom_ids/atom_impacts')
    if len(ids) != len(impacts):
        raise ValueError(f'{path}:{line_no}: atom id/impact length mismatch')
    if sources is not None:
        if not isinstance(sources, list):
            raise ValueError(f'{path}:{line_no}: atom_sources must be a list')
        if len(sources) != len(ids):
            raise ValueError(f'{path}:{line_no}: atom_sources length mismatch')


def validate_shard_payloads(path: Path) -> int:
    rows = 0
    with path.open('r', encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                raise ValueError(f'{path}:{line_no}: blank JSONL row')
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f'{path}:{line_no}: row is not an object')
            validate_atom_payload(payload, path, line_no)
            rows += 1
    return rows


def validate_specs(
    specs: Iterable[ShardSpec],
    source_lines: int,
    *,
    require_contiguous: bool,
) -> list[ShardSpec]:
    ordered = sorted(specs, key=lambda item: (item.start, item.end, str(item.path)))
    if not ordered:
        raise ValueError('at least one --shard is required')
    cursor = 1
    previous_end = 0
    for spec in ordered:
        if not spec.path.exists():
            raise FileNotFoundError(spec.path)
        if spec.start <= previous_end:
            raise ValueError(f'overlapping shard range: {spec.label}')
        actual = validate_shard_payloads(spec.path)
        expected = expected_rows(spec, source_lines)
        if actual != expected:
            raise ValueError(
                f'shard row count mismatch for {spec.label}: '
                f'actual={actual} expected={expected}',
            )
        if require_contiguous and spec.start != cursor:
            raise ValueError(
                f'non-contiguous shard range: expected start {cursor}, '
                f'got {spec.label}',
            )
        previous_end = source_lines if spec.end == 0 else min(spec.end, source_lines)
        cursor = previous_end + 1
    if require_contiguous and previous_end != source_lines:
        raise ValueError(
            f'incomplete shard coverage: ended at {previous_end}, '
            f'source has {source_lines} rows',
        )
    return ordered


def merge_shards(specs: Iterable[ShardSpec], output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output.with_suffix(output.suffix + '.tmp')
    rows = 0
    with temp_path.open('w', encoding='utf-8') as out:
        for spec in specs:
            with spec.path.open('r', encoding='utf-8') as handle:
                for line in handle:
                    out.write(line)
                    rows += 1
    os.replace(temp_path, output)
    return rows


def main() -> None:
    args = parse_args()
    if not args.source_jsonl.exists():
        raise FileNotFoundError(args.source_jsonl)
    if args.output.exists() and not args.overwrite and not args.dry_run:
        raise FileExistsError(f'output exists; pass --overwrite: {args.output}')
    source_lines = count_lines(args.source_jsonl)
    specs = validate_specs(
        [parse_shard(value) for value in args.shard],
        source_lines,
        require_contiguous=not args.allow_non_contiguous,
    )
    expected = sum(expected_rows(spec, source_lines) for spec in specs)
    if args.dry_run:
        print(json.dumps({
            'dry_run': True,
            'output': str(args.output),
            'rows': expected,
            'shards': [spec.label for spec in specs],
            'source_jsonl': str(args.source_jsonl),
            'source_rows': source_lines,
        }, sort_keys=True))
        return
    written = merge_shards(specs, args.output)
    print(json.dumps({
        'dry_run': False,
        'output': str(args.output),
        'rows': written,
        'shards': [spec.label for spec in specs],
        'source_jsonl': str(args.source_jsonl),
        'source_rows': source_lines,
    }, sort_keys=True))


if __name__ == '__main__':
    main()
