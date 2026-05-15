#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path


COMMON_FILES = (
    'documents.jsonl',
    'queries.jsonl',
    'quality_qrels.json',
    'qrels.jsonl',
    'data_inventory.json',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare a data-root/run-name tree for text-atom payload '
            'benchmarks from eval checkpoint latents.'
        ),
    )
    parser.add_argument('--source-data-root', type=Path, required=True)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--active-run', required=True)
    parser.add_argument('--output-data-root', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    return parser.parse_args()


def replace_symlink(*, source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source.resolve())


def main() -> int:
    args = parse_args()
    for dataset in args.datasets:
        source_dataset = args.source_data_root / dataset
        eval_dataset = args.eval_dir / args.active_run / dataset
        output_dataset = args.output_data_root / dataset
        run_dir = output_dataset / args.run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        for filename in COMMON_FILES:
            source = source_dataset / filename
            if source.exists():
                replace_symlink(
                    source=source,
                    target=output_dataset / filename,
                )

        replace_symlink(
            source=eval_dataset / 'student_doc_latents.jsonl',
            target=run_dir / 'doc_latents.jsonl',
        )
        replace_symlink(
            source=eval_dataset / 'student_query_latents.jsonl',
            target=run_dir / 'query_latents.jsonl',
        )

    print(f'prepared payload data root -> {args.output_data_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
