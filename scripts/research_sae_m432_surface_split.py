#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from research_sae_m310_surface_taxonomy import read_jsonl, surface_files, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Split M310 posting surfaces by stable query id hash.',
    )
    parser.add_argument('--surface-root', type=Path, action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--validation-modulo', type=int, default=5)
    parser.add_argument('--validation-remainder', type=int, default=0)
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def stable_bucket(value: str, *, modulo: int) -> int:
    digest = hashlib.sha256(value.encode('utf-8')).hexdigest()
    return int(digest[:16], 16) % modulo


def iter_surface_rows(roots: Iterable[Path]) -> Iterable[tuple[Path, dict[str, Any]]]:
    for root in roots:
        for path in surface_files(root):
            for row in read_jsonl(path):
                yield path, row


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def main() -> int:
    args = parse_args()
    if args.validation_modulo <= 1:
        raise ValueError('--validation-modulo must be > 1')
    if not 0 <= args.validation_remainder < args.validation_modulo:
        raise ValueError('--validation-remainder outside modulo range')

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    counts: dict[str, dict[str, int]] = {}
    seen_query_ids: set[str] = set()
    duplicate_query_ids: list[str] = []

    for path, row in iter_surface_rows(args.surface_root):
        query_id = str(row.get('query_id') or '')
        dataset = str(row.get('dataset') or path.parent.name)
        if not query_id:
            raise ValueError(f'missing query_id in {path}')
        if query_id in seen_query_ids:
            duplicate_query_ids.append(query_id)
        seen_query_ids.add(query_id)
        split = (
            'validation'
            if stable_bucket(query_id, modulo=args.validation_modulo)
            == args.validation_remainder
            else 'train'
        )
        buckets.setdefault((split, dataset), []).append(row)
        counts.setdefault(dataset, {'train': 0, 'validation': 0})
        counts[dataset][split] += 1

    if args.strict and duplicate_query_ids:
        raise ValueError(f'duplicate query ids: {duplicate_query_ids[:10]}')

    for (split, dataset), rows in sorted(buckets.items()):
        write_jsonl(args.output_root / split / dataset / 'posting_surface.jsonl', rows)

    summary = {
        'config': {
            'surface_root': [str(path) for path in args.surface_root],
            'validation_modulo': args.validation_modulo,
            'validation_remainder': args.validation_remainder,
        },
        'counts': counts,
        'duplicate_query_ids': duplicate_query_ids[:25],
        'duplicate_query_id_count': len(duplicate_query_ids),
    }
    write_json(args.output_root / 'm432_surface_split_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
