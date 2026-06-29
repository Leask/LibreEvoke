#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MemorySource:
    label: str
    target_rows: int
    input_root: Path
    row_weight: float | None = None


def parse_memory_source(value: str) -> MemorySource:
    parts = value.split(',', 3)
    if len(parts) not in (3, 4):
        raise argparse.ArgumentTypeError(
            '--memory-source must be label,target_rows,input_root[,row_weight]',
        )
    label, target_rows_raw, input_root_raw = parts[:3]
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError('memory source label must be non-empty')
    try:
        target_rows = int(target_rows_raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'invalid memory source target_rows: {target_rows_raw!r}',
        ) from exc
    if target_rows < 0:
        raise argparse.ArgumentTypeError('memory source target_rows must be >= 0')
    input_root = Path(input_root_raw.strip())
    if not str(input_root):
        raise argparse.ArgumentTypeError('memory source input_root must be non-empty')
    row_weight = None
    if len(parts) == 4:
        row_weight_raw = parts[3].strip()
        try:
            row_weight = float(row_weight_raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f'invalid memory source row_weight: {row_weight_raw!r}',
            ) from exc
    return MemorySource(
        label=label,
        target_rows=target_rows,
        input_root=input_root,
        row_weight=row_weight,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a QA anchor-preserving union recall-memory root.',
    )
    parser.add_argument('--base-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--memory-source',
        type=parse_memory_source,
        action='append',
        default=[],
        help='Repeatable source spec: label,target_rows,input_root[,row_weight].',
    )
    parser.add_argument('--memory-row-weight', type=float, default=6.0)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument('--note', default='')
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def copy_sidecar_files(base_root: Path, output_root: Path) -> None:
    for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
        src = base_root / name
        if src.exists():
            shutil.copy2(src, output_root / name)


def safe_label(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', value).strip('_') or 'source'


def memory_rows_from_source(source: MemorySource) -> list[dict[str, Any]]:
    rows = read_jsonl(source.input_root / 'candidate_rows.jsonl')
    return [row for row in rows if 'recall_memory_duplicate_of' in row]


def clone_memory_row(
    row: dict[str, Any],
    *,
    source: MemorySource,
    global_copy_index: int,
    local_copy_index: int,
    memory_row_weight: float,
) -> dict[str, Any]:
    cloned = dict(row)
    original_id = str(
        row.get('id')
        or row.get('recall_memory_duplicate_of')
        or f'{source.label}:{local_copy_index}',
    )
    label = safe_label(source.label)
    cloned['id'] = (
        f'union_recall_memory:{label}:{global_copy_index}:{local_copy_index}:'
        f'{original_id}'
    )
    cloned['union_recall_memory_source_label'] = str(source.label)
    cloned['union_recall_memory_duplicate_of'] = original_id
    cloned['union_recall_memory_copy_index'] = int(global_copy_index)
    cloned['union_recall_memory_source_copy_index'] = int(local_copy_index)
    cloned['union_recall_memory_source_root'] = str(source.input_root)
    cloned['mix_component'] = 'union_recall_memory_replay'
    cloned['row_category'] = (
        str(cloned.get('row_category') or 'unknown') + ':union_recall_memory'
    )
    try:
        base_weight = float(cloned.get('row_weight') or 1.0)
    except (TypeError, ValueError):
        base_weight = 1.0
    cloned['row_weight'] = max(base_weight, float(memory_row_weight))
    return cloned


def build_replay_rows(
    *,
    sources: list[MemorySource],
    memory_row_weight: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(int(seed))
    replay_rows: list[dict[str, Any]] = []
    source_summaries: list[dict[str, Any]] = []
    global_copy_index = 0
    for source_index, source in enumerate(sources):
        source_memory_rows = memory_rows_from_source(source)
        if source.target_rows > 0 and not source_memory_rows:
            raise SystemExit(f'no recall-memory rows found in {source.input_root}')
        local_rows = list(source_memory_rows)
        source_replay_rows: list[dict[str, Any]] = []
        source_rng = random.Random(int(seed) + 1009 * (source_index + 1))
        source_row_weight = (
            float(source.row_weight)
            if source.row_weight is not None
            else float(memory_row_weight)
        )
        for local_copy_index in range(source.target_rows):
            if local_copy_index % len(local_rows) == 0:
                source_rng.shuffle(local_rows)
            row = local_rows[local_copy_index % len(local_rows)]
            cloned = clone_memory_row(
                row,
                source=source,
                global_copy_index=global_copy_index,
                local_copy_index=local_copy_index,
                memory_row_weight=source_row_weight,
            )
            source_replay_rows.append(cloned)
            replay_rows.append(cloned)
            global_copy_index += 1
        source_family_counts = Counter(
            str(row.get('source_family') or 'unknown')
            for row in source_replay_rows
        )
        source_summaries.append({
            'input_memory_rows': len(source_memory_rows),
            'input_root': str(source.input_root),
            'label': source.label,
            'replayed_family_counts': dict(sorted(source_family_counts.items())),
            'row_weight': source_row_weight,
            'target_rows': int(source.target_rows),
        })
    rng.shuffle(replay_rows)
    return replay_rows, source_summaries


def main() -> int:
    args = parse_args()
    if not args.memory_source:
        raise SystemExit('at least one --memory-source is required')

    base_rows = read_jsonl(args.base_root / 'candidate_rows.jsonl')
    replay_rows, source_summaries = build_replay_rows(
        sources=list(args.memory_source),
        memory_row_weight=float(args.memory_row_weight),
        seed=int(args.seed),
    )
    output_rows = [*base_rows, *replay_rows]
    rng = random.Random(int(args.seed) + 917)
    rng.shuffle(output_rows)

    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as handle:
        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    copy_sidecar_files(args.base_root, args.output_root)

    label_counts = Counter(
        str(row.get('union_recall_memory_source_label') or 'unknown')
        for row in replay_rows
    )
    family_counts = Counter(
        str(row.get('source_family') or 'unknown')
        for row in replay_rows
    )
    summary = {
        'base_root': str(args.base_root),
        'base_rows': len(base_rows),
        'memory_row_weight': float(args.memory_row_weight),
        'memory_rows': len(replay_rows),
        'note': str(args.note),
        'output_root': str(args.output_root),
        'replayed_family_counts': dict(sorted(family_counts.items())),
        'replayed_source_label_counts': dict(sorted(label_counts.items())),
        'rows': len(output_rows),
        'seed': int(args.seed),
        'sources': source_summaries,
    }
    write_json(args.output_root / 'union_recall_memory_summary.json', summary)
    (args.output_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '\n'.join(
            [
                '# QA Union Recall Memory Candidate Root: Do Not Delete',
                '',
                'This directory contains derived QA training data for II-42',
                'anchor-preserving union recall-memory experiments.',
                '',
                f'- Output root: {args.output_root}',
                f'- Base root: {args.base_root}',
                f'- Base rows: {len(base_rows)}',
                f'- Union memory rows: {len(replay_rows)}',
                f'- Total rows: {len(output_rows)}',
                '',
                'Memory sources:',
                *[
                    (
                        f"- {source['label']}: target_rows={source['target_rows']}, "
                        f"row_weight={source['row_weight']}, "
                        f"input_memory_rows={source['input_memory_rows']}, "
                        f"input_root={source['input_root']}"
                    )
                    for source in source_summaries
                ],
                '',
                'Do not delete unless dependent runs and reports are retired.',
                '',
            ],
        ),
        encoding='utf-8',
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
