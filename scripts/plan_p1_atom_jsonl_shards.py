#!/usr/bin/env python3
"""Plan P1 atom JSONL shard generation.

This does not run the encoder.  It produces deterministic line ranges and
commands for scripts/run_m603_p1_product_atoms_spark.sh plus the merge command
for scripts/merge_p1_atom_jsonl_shards.py.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any


DEFAULT_SOURCE_ROOT = Path('/home/huoju/leask/runs/ii42-m310b-official-roots-v1')
DEFAULT_ATOM_ROOT = Path('/home/huoju/leask/runs/ii42-m603-p1-product-atoms-v1')
DEFAULT_RUNNER = Path('scripts/run_m603_p1_product_atoms_spark.sh')
DEFAULT_MERGER = Path('scripts/merge_p1_atom_jsonl_shards.py')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Plan line-range shards for P1 atom JSONL generation.',
    )
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--rows-per-shard', type=int, default=100_000)
    parser.add_argument('--runner', type=Path, default=DEFAULT_RUNNER)
    parser.add_argument('--merger', type=Path, default=DEFAULT_MERGER)
    parser.add_argument(
        '--row-counts-json',
        type=Path,
        help=(
            'Optional mapping of dataset to split row counts. '
            'When present, avoids scanning very large source JSONL files.'
        ),
    )
    parser.add_argument('--output-json', type=Path)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def shell_quote(value: object) -> str:
    return shlex.quote(str(value))


def count_lines(path: Path) -> int:
    count = 0
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            count += chunk.count(b'\n')
    return count


def load_row_counts(path: Path | None) -> dict[str, dict[str, int]]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('--row-counts-json must contain a JSON object')
    if 'datasets' in raw and isinstance(raw['datasets'], dict):
        raw = raw['datasets']
    row_counts: dict[str, dict[str, int]] = {}
    for dataset, splits in raw.items():
        if not isinstance(dataset, str) or not isinstance(splits, dict):
            raise ValueError('row-counts entries must map dataset to object')
        row_counts[dataset] = {}
        for split, value in splits.items():
            if split not in {'documents', 'queries'}:
                continue
            if not isinstance(value, int) or value < 0:
                raise ValueError(
                    f'row count for {dataset}/{split} must be a nonnegative int',
                )
            row_counts[dataset][split] = value
    return row_counts


def discover_datasets(source_root: Path, datasets: str) -> list[str]:
    explicit = parse_csv(datasets)
    if explicit:
        return explicit
    return sorted(
        item.name for item in source_root.iterdir()
        if item.is_dir() and (item / 'documents.jsonl').exists()
    )


def shard_label(split: str, start: int, end: int) -> str:
    end_label = 'end' if end == 0 else f'{end:09d}'
    return f'{split}_{start:09d}_{end_label}'


def shard_output_name(split: str, label: str) -> str:
    return f'{split}.p1_atoms.{label}.jsonl'


def final_output_name(split: str) -> str:
    if split == 'documents':
        return 'documents.p1_atoms.jsonl'
    return 'queries.p1_atoms.jsonl'


def runner_command(
    *,
    args: argparse.Namespace,
    dataset: str,
    split: str,
    start: int,
    end: int,
    label: str,
) -> str:
    run_documents = '1' if split == 'documents' else '0'
    run_queries = '1' if split == 'queries' else '0'
    env = {
        'ATOM_ROOT': args.atom_root,
        'DATASETS': dataset,
        'DOCUMENT_LINE_END': end if split == 'documents' else 0,
        'DOCUMENT_LINE_START': start if split == 'documents' else 1,
        'QUERY_LINE_END': end if split == 'queries' else 0,
        'QUERY_LINE_START': start if split == 'queries' else 1,
        'RUN_DOCUMENTS': run_documents,
        'RUN_QUERIES': run_queries,
        'SHARD_LABEL': label,
        'SOURCE_ROOT': args.source_root,
    }
    prefix = ' '.join(f'{key}={shell_quote(value)}' for key, value in env.items())
    return f'{prefix} bash {shell_quote(args.runner)}'


def merge_command(
    *,
    args: argparse.Namespace,
    dataset: str,
    split: str,
    shards: list[dict[str, Any]],
) -> str:
    dataset_root = args.atom_root / dataset
    source = args.source_root / dataset / f'{split}.jsonl'
    output = dataset_root / final_output_name(split)
    parts = [
        'python3',
        shell_quote(args.merger),
        '--source-jsonl',
        shell_quote(source),
        '--output',
        shell_quote(output),
        '--overwrite',
    ]
    for shard in shards:
        parts.extend([
            '--shard',
            shell_quote(
                f"{shard['start']}:{shard['end']}:"
                f"{dataset_root / shard['output_name']}",
            ),
        ])
    return ' '.join(parts)


def plan_split(
    *,
    args: argparse.Namespace,
    dataset: str,
    split: str,
    row_counts: dict[str, dict[str, int]],
) -> dict[str, Any] | None:
    source = args.source_root / dataset / f'{split}.jsonl'
    if not source.exists():
        return None
    total = row_counts.get(dataset, {}).get(split)
    if total is None:
        total = count_lines(source)
    shards: list[dict[str, Any]] = []
    start = 1
    while start <= total:
        end = min(total, start + args.rows_per_shard - 1)
        label = shard_label(split, start, end)
        shards.append({
            'command': runner_command(
                args=args,
                dataset=dataset,
                split=split,
                start=start,
                end=end,
                label=label,
            ),
            'end': end,
            'expected_rows': end - start + 1,
            'label': label,
            'output_name': shard_output_name(split, label),
            'start': start,
        })
        start = end + 1
    return {
        'final_output_name': final_output_name(split),
        'merge_command': merge_command(
            args=args,
            dataset=dataset,
            split=split,
            shards=shards,
        ),
        'shard_count': len(shards),
        'shards': shards,
        'source_jsonl': str(source),
        'split': split,
        'total_rows': total,
    }


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    if args.rows_per_shard < 1:
        raise ValueError('--rows-per-shard must be >= 1')
    if not args.source_root.exists():
        raise FileNotFoundError(args.source_root)
    datasets = discover_datasets(args.source_root, args.datasets)
    row_counts = load_row_counts(args.row_counts_json)
    plan = []
    for dataset in datasets:
        splits = []
        for split in ('documents', 'queries'):
            split_plan = plan_split(
                args=args,
                dataset=dataset,
                split=split,
                row_counts=row_counts,
            )
            if split_plan is not None:
                splits.append(split_plan)
        plan.append({'dataset': dataset, 'splits': splits})
    return {
        'atom_root': str(args.atom_root),
        'datasets': [item['dataset'] for item in plan],
        'manifest': {
            'schema': 'm603_p1_atom_shard_plan_v1',
            'runner': str(args.runner),
            'merger': str(args.merger),
        },
        'rows_per_shard': args.rows_per_shard,
        'source_root': str(args.source_root),
        'units': plan,
    }


def main() -> None:
    args = parse_args()
    payload = build_plan(args)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n', encoding='utf-8')
        print(args.output_json)
    else:
        print(text)


if __name__ == '__main__':
    main()
