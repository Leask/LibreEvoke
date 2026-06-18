#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Filter an existing materialized query-embedding JSONL down to '
            'the query ids required by an M310B official root.'
        ),
    )
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source-queries', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--embedding-dim', type=int, default=1024)
    parser.add_argument(
        '--missing-output',
        type=Path,
        default=None,
        help='Optional JSON file containing qrel query ids not found.',
    )
    parser.add_argument('--fail-on-missing', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> int:
    args = parse_args()
    qrels = json.loads((args.root / 'quality_qrels.json').read_text())
    required_ids = set(qrels)
    output = args.output or (args.root / 'queries.jsonl')
    missing_output = args.missing_output or (args.root / 'missing_queries.json')
    output.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    written = 0
    bad_dim: list[str] = []
    with output.open('w', encoding='utf-8') as handle:
        for row in read_jsonl(args.source_queries):
            row_id = str(row.get('id'))
            if row_id not in required_ids or row_id in seen:
                continue
            dim = len(row.get('embedding') or [])
            if dim != args.embedding_dim:
                bad_dim.append(row_id)
                continue
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            seen.add(row_id)
            written += 1

    missing = sorted(required_ids - seen)
    missing_output.write_text(
        json.dumps(missing, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    summary = {
        'bad_embedding_dim_rows': len(bad_dim),
        'embedding_dim': args.embedding_dim,
        'missing_queries': len(missing),
        'output': str(output),
        'required_queries': len(required_ids),
        'source_queries': str(args.source_queries),
        'written_queries': written,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if bad_dim:
        raise SystemExit(f'bad embedding dims: {bad_dim[:3]}')
    if missing and args.fail_on_missing:
        raise SystemExit(f'missing query embeddings: {len(missing)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
