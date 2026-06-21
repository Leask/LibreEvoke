#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any


DATASET_HINTS = (
    'fiqa',
    'nfcorpus',
    'scifact',
    'quora',
    'fever',
    'hotpotqa',
    'msmarco',
    'dbpedia-entity',
)

SIDECAR_FILES = (
    'documents.jsonl',
    'queries.jsonl',
    'quality_qrels.json',
)


def parse_dataset_scale(value: str) -> tuple[str, float]:
    if '=' not in value:
        raise argparse.ArgumentTypeError(
            f'expected DATASET=SCALE, got {value!r}',
        )
    dataset, scale_text = value.split('=', 1)
    dataset = dataset.strip().lower()
    if not dataset:
        raise argparse.ArgumentTypeError(f'missing dataset in {value!r}')
    try:
        scale = float(scale_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'invalid scale in {value!r}',
        ) from exc
    if scale < 0.0:
        raise argparse.ArgumentTypeError(
            f'scale must be non-negative in {value!r}',
        )
    return dataset, scale


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Create a derived candidate-row root by multiplying row_weight for '
            'selected datasets while preserving all candidate rows.'
        ),
    )
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--dataset-scale',
        type=parse_dataset_scale,
        action='append',
        required=True,
        help='Dataset row_weight multiplier, e.g. scifact=3.0. Repeatable.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Allow replacing output candidate_rows.jsonl and summary files.',
    )
    parser.add_argument(
        '--sidecars',
        choices=['symlink', 'copy', 'none'],
        default='symlink',
        help='How to provide documents/queries/qrels sidecar files.',
    )
    return parser.parse_args()


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def infer_dataset(row: dict[str, Any]) -> str:
    haystack = ' '.join(
        str(row.get(key, ''))
        for key in ('source_family', 'row_category', 'id', 'query_id')
    ).lower()
    for dataset in DATASET_HINTS:
        if dataset in haystack:
            return dataset
    return 'unknown'


def row_weight(row: dict[str, Any]) -> float:
    try:
        return max(0.0, float(row.get('row_weight') or 1.0))
    except (TypeError, ValueError):
        return 1.0


def bump(stats: dict[str, dict[str, float]], key: str, before: float, after: float) -> None:
    entry = stats[key]
    entry['rows'] += 1.0
    entry['weight_before'] += before
    entry['weight_after'] += after


def write_sidecar(input_root: Path, output_root: Path, name: str, mode: str) -> None:
    source = input_root / name
    target = output_root / name
    if not source.exists() or mode == 'none':
        return
    if target.exists() or target.is_symlink():
        target.unlink()
    if mode == 'symlink':
        target.symlink_to(source)
        return
    target.write_bytes(source.read_bytes())


def main() -> None:
    args = parse_args()
    input_root = args.input_root
    output_root = args.output_root
    input_rows = input_root / 'candidate_rows.jsonl'
    output_rows = output_root / 'candidate_rows.jsonl'
    if not input_rows.is_file():
        raise FileNotFoundError(f'missing input candidate rows: {input_rows}')
    if output_rows.exists() and not args.overwrite:
        raise FileExistsError(
            f'output candidate_rows.jsonl exists: {output_rows}; pass --overwrite',
        )

    scales = dict(args.dataset_scale)
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {'rows': 0.0, 'weight_before': 0.0, 'weight_after': 0.0},
    )
    category_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {'rows': 0.0, 'weight_before': 0.0, 'weight_after': 0.0},
    )

    rows = 0
    changed_rows = 0
    with output_rows.open('w', encoding='utf-8') as handle:
        for row in read_jsonl(input_rows):
            rows += 1
            dataset = infer_dataset(row)
            before = row_weight(row)
            scale = scales.get(dataset, 1.0)
            after = before * scale
            if scale != 1.0:
                changed_rows += 1
                row['row_weight'] = after
                row['m433_weight_scale'] = scale
                row['m433_original_row_weight'] = before
            else:
                row['row_weight'] = before
            category = str(row.get('row_category') or row.get('category') or 'unknown')
            bump(dataset_stats, dataset, before, after)
            bump(category_stats, f'{dataset}:{category}', before, after)
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')))
            handle.write('\n')

    for name in SIDECAR_FILES:
        write_sidecar(input_root, output_root, name, args.sidecars)

    total_before = sum(item['weight_before'] for item in dataset_stats.values())
    total_after = sum(item['weight_after'] for item in dataset_stats.values())
    summary = {
        'input_root': str(input_root),
        'output_root': str(output_root),
        'rows': rows,
        'changed_rows': changed_rows,
        'dataset_scales': scales,
        'total_weight_before': total_before,
        'total_weight_after': total_after,
        'datasets': {
            key: {
                **value,
                'share_before': (
                    value['weight_before'] / total_before if total_before > 0.0 else 0.0
                ),
                'share_after': (
                    value['weight_after'] / total_after if total_after > 0.0 else 0.0
                ),
            }
            for key, value in sorted(dataset_stats.items())
        },
        'categories': dict(sorted(category_stats.items())),
        'sidecars': {
            name: {
                'path': str(output_root / name),
                'exists': (output_root / name).exists(),
                'is_symlink': (output_root / name).is_symlink(),
                'target': (
                    os.readlink(output_root / name)
                    if (output_root / name).is_symlink()
                    else None
                ),
            }
            for name in SIDECAR_FILES
        },
    }
    for name in ('m433_weighted_candidate_rows_summary.json', 'm130_candidate_rows_summary.json'):
        (output_root / name).write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding='utf-8',
        )


if __name__ == '__main__':
    main()
