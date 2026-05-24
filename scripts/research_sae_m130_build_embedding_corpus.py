#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build an evaluator corpus root from externally materialized '
            'document/query embedding JSONL files.'
        ),
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_normalized_jsonl(src: Path, dst: Path) -> int:
    count = 0
    with dst.open('w', encoding='utf-8') as output:
        for row in read_jsonl(src):
            embedding = row.get('embedding')
            if not embedding:
                continue
            output.write(
                json.dumps(
                    {
                        'id': str(row['id']),
                        'text': str(row.get('text') or ''),
                        'embedding': embedding,
                        'metadata': row.get('metadata') or {},
                    },
                    sort_keys=True,
                )
                + '\n',
            )
            count += 1
    return count


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    doc_count = write_normalized_jsonl(
        args.documents,
        args.output_root / 'documents.jsonl',
    )
    query_count = write_normalized_jsonl(
        args.queries,
        args.output_root / 'queries.jsonl',
    )
    shutil.copyfile(args.qrels, args.output_root / 'quality_qrels.json')
    print(
        json.dumps(
            {
                'documents': doc_count,
                'output_root': str(args.output_root),
                'queries': query_count,
            },
            indent=2,
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
