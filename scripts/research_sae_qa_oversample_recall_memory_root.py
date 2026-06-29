#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Oversample recall-memory rows inside a QA candidate root.',
    )
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--target-memory-rows', type=int, default=16000)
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


def copy_sidecars(input_root: Path, output_root: Path) -> None:
    for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
        src = input_root / name
        if src.exists():
            shutil.copy2(src, output_root / name)


def memory_bucket(row: dict[str, Any]) -> str:
    rank = row.get('recall_memory_teacher_positive_rank')
    try:
        rank_i = int(rank)
    except (TypeError, ValueError):
        return 'unknown'
    if rank_i > 100:
        return '>100'
    if rank_i >= 51:
        return '51-100'
    if rank_i >= 21:
        return '21-50'
    return '<=20'


def clone_memory_row(
    row: dict[str, Any],
    *,
    copy_index: int,
    memory_row_weight: float,
) -> dict[str, Any]:
    cloned = dict(row)
    original_id = str(row.get('id') or row.get('recall_memory_duplicate_of') or copy_index)
    cloned['id'] = f'oversampled_recall_memory:{copy_index}:{original_id}'
    cloned['oversampled_recall_memory_duplicate_of'] = original_id
    cloned['oversampled_recall_memory_copy_index'] = int(copy_index)
    cloned['oversampled_recall_memory_bucket'] = memory_bucket(row)
    cloned['mix_component'] = 'oversampled_recall_memory_replay'
    cloned['row_category'] = (
        str(cloned.get('row_category') or 'unknown') + ':oversampled'
    )
    try:
        base_weight = float(cloned.get('row_weight') or 1.0)
    except (TypeError, ValueError):
        base_weight = 1.0
    cloned['row_weight'] = max(base_weight, float(memory_row_weight))
    return cloned


def main() -> int:
    args = parse_args()
    all_rows = read_jsonl(args.input_root / 'candidate_rows.jsonl')
    base_rows = [
        row for row in all_rows
        if 'recall_memory_duplicate_of' not in row
    ]
    memory_rows = [
        row for row in all_rows
        if 'recall_memory_duplicate_of' in row
    ]
    if not memory_rows:
        raise SystemExit(f'no recall_memory rows found in {args.input_root}')
    target = max(0, int(args.target_memory_rows))
    rng = random.Random(int(args.seed))
    oversampled: list[dict[str, Any]] = []
    for index in range(target):
        if index % len(memory_rows) == 0:
            rng.shuffle(memory_rows)
        source = memory_rows[index % len(memory_rows)]
        oversampled.append(
            clone_memory_row(
                source,
                copy_index=index,
                memory_row_weight=float(args.memory_row_weight),
            ),
        )
    output_rows = [*base_rows, *oversampled]
    rng.shuffle(output_rows)

    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as handle:
        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    copy_sidecars(args.input_root, args.output_root)

    bucket_counts = Counter(memory_bucket(row) for row in oversampled)
    family_counts = Counter(str(row.get('source_family') or 'unknown') for row in oversampled)
    summary = {
        'base_rows': len(base_rows),
        'input_memory_rows': len(memory_rows),
        'input_root': str(args.input_root),
        'memory_row_weight': float(args.memory_row_weight),
        'note': str(args.note),
        'output_root': str(args.output_root),
        'oversampled_bucket_counts': dict(sorted(bucket_counts.items())),
        'oversampled_family_counts': dict(sorted(family_counts.items())),
        'rows': len(output_rows),
        'seed': int(args.seed),
        'target_memory_rows': target,
    }
    write_json(args.output_root / 'oversampled_recall_memory_summary.json', summary)
    (args.output_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '\n'.join(
            [
                '# QA Oversampled Recall Memory Candidate Root: Do Not Delete',
                '',
                'This directory contains derived QA training data for II-42',
                'recall-first oversampling experiments.',
                '',
                f'- Output root: {args.output_root}',
                f'- Input root: {args.input_root}',
                f'- Base rows: {len(base_rows)}',
                f'- Input memory rows: {len(memory_rows)}',
                f'- Oversampled memory rows: {target}',
                f'- Total rows: {len(output_rows)}',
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
