#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any


DATASET_HINTS = (
    'climate-fever',
    'trec-covid',
    'trec-dl',
    'cqadupstack',
    'dbpedia-entity',
    'stackexchange',
    'hotpotqa',
    'fiqa',
    'nfcorpus',
    'scifact',
    'quora',
    'fever',
    'msmarco',
    'scidocs',
    'nq',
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


def parse_scale(value: str) -> tuple[str, float]:
    return parse_dataset_scale(value)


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
        default=[],
        help='Dataset row_weight multiplier, e.g. scifact=3.0. Repeatable.',
    )
    parser.add_argument(
        '--family-scale',
        type=parse_scale,
        action='append',
        default=[],
        help='Family row_weight multiplier, e.g. beir15:hotpotqa=1.2. Repeatable.',
    )
    parser.add_argument(
        '--bucket-scale',
        type=parse_scale,
        action='append',
        default=[],
        help='q1_sampler_bucket row_weight multiplier. Repeatable.',
    )
    parser.add_argument(
        '--category-scale',
        type=parse_scale,
        action='append',
        default=[],
        help='row_category row_weight multiplier. Repeatable.',
    )
    parser.add_argument(
        '--component-scale',
        type=parse_scale,
        action='append',
        default=[],
        help='mix_component row_weight multiplier, e.g. old=1.1 or new=0.8. Repeatable.',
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


def infer_family(row: dict[str, Any]) -> str:
    for key in ('family', 'row_family'):
        value = str(row.get(key) or '').strip().lower()
        if value:
            return value
    query_id = str(row.get('query_id') or '').strip().lower()
    if ':q:' in query_id:
        return query_id.split(':q:', 1)[0]
    if query_id:
        parts = query_id.split(':')
        if len(parts) >= 2:
            return ':'.join(parts[:2])
        return parts[0]
    source_family = str(row.get('source_family') or '').strip().lower()
    if source_family:
        return source_family
    return infer_dataset(row)


def lookup_scale(scales: dict[str, float], key: str) -> float:
    key = (key or 'unknown').lower()
    if key in scales:
        return scales[key]
    parts = key.split(':')
    for width in range(len(parts) - 1, 0, -1):
        prefix = ':'.join(parts[:width])
        if prefix in scales:
            return scales[prefix]
    return 1.0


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

    dataset_scales = dict(args.dataset_scale)
    family_scales = dict(args.family_scale)
    bucket_scales = dict(args.bucket_scale)
    category_scales = dict(args.category_scale)
    component_scales = dict(args.component_scale)
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {'rows': 0.0, 'weight_before': 0.0, 'weight_after': 0.0},
    )
    family_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {'rows': 0.0, 'weight_before': 0.0, 'weight_after': 0.0},
    )
    bucket_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {'rows': 0.0, 'weight_before': 0.0, 'weight_after': 0.0},
    )
    category_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {'rows': 0.0, 'weight_before': 0.0, 'weight_after': 0.0},
    )
    component_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {'rows': 0.0, 'weight_before': 0.0, 'weight_after': 0.0},
    )

    rows = 0
    changed_rows = 0
    with output_rows.open('w', encoding='utf-8') as handle:
        for row in read_jsonl(input_rows):
            rows += 1
            dataset = infer_dataset(row)
            family = infer_family(row)
            bucket = str(row.get('q1_sampler_bucket') or 'unknown').lower()
            category = str(row.get('row_category') or row.get('category') or 'unknown').lower()
            component = str(row.get('mix_component') or 'unknown').lower()
            before = row_weight(row)
            dataset_scale = lookup_scale(dataset_scales, dataset)
            family_scale = lookup_scale(family_scales, family)
            bucket_scale = lookup_scale(bucket_scales, bucket)
            category_scale = lookup_scale(category_scales, category)
            component_scale = lookup_scale(component_scales, component)
            scale = (
                dataset_scale
                * family_scale
                * bucket_scale
                * category_scale
                * component_scale
            )
            after = before * scale
            if scale != 1.0:
                changed_rows += 1
                row['row_weight'] = after
                row['m433_weight_scale'] = scale
                row['m433_weight_scales'] = {
                    'dataset': dataset_scale,
                    'family': family_scale,
                    'bucket': bucket_scale,
                    'category': category_scale,
                    'component': component_scale,
                    'combined': scale,
                }
                row['m433_original_row_weight'] = before
            else:
                row['row_weight'] = before
            bump(dataset_stats, dataset, before, after)
            bump(family_stats, family, before, after)
            bump(bucket_stats, bucket, before, after)
            bump(category_stats, category, before, after)
            bump(component_stats, component, before, after)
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
        'dataset_scales': dataset_scales,
        'family_scales': family_scales,
        'bucket_scales': bucket_scales,
        'category_scales': category_scales,
        'component_scales': component_scales,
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
        'families': dict(sorted(family_stats.items())),
        'buckets': dict(sorted(bucket_stats.items())),
        'categories': dict(sorted(category_stats.items())),
        'components': dict(sorted(component_stats.items())),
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
    (output_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '\n'.join(
            [
                '# Derived QA Training Candidate Rows',
                '',
                'This directory is generated training data for II-42 QA sparse-dot experiments.',
                'It preserves the input candidate rows and changes only row_weight according to',
                'the scales recorded in m433_weighted_candidate_rows_summary.json.',
                '',
                'Do not delete this directory unless the corresponding experiments and reports',
                'have been intentionally retired or are known to be reproducible from the source',
                'root and the recorded command.',
                '',
                f'Input root: {input_root}',
                f'Output root: {output_root}',
            ],
        )
        + '\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
