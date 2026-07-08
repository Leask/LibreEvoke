#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a balanced mixed RankStage-L2 candidate root.',
    )
    parser.add_argument('--input-root', action='append', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--source-prefix', default='rankstage_l2_balanced_mixed')
    parser.add_argument('--split', default='train')
    parser.add_argument('--max-rows-per-root', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42700)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def collect_ids(rows: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    query_ids = {str(row['query_id']) for row in rows if row.get('query_id')}
    doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in (row.get('candidate_doc_ids') or [])
    }
    return query_ids, doc_ids


def load_records(input_roots: list[Path], name: str, wanted: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in input_roots:
        path = root / name
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            row_id = str(row.get('id') or '')
            if row_id in wanted and row_id not in seen:
                rows.append(row)
                seen.add(row_id)
                if len(seen) >= len(wanted):
                    return rows
    missing = wanted - seen
    if missing:
        sample = ', '.join(sorted(missing)[:5])
        raise RuntimeError(f'{name} missing {len(missing)} requested ids: {sample}')
    return rows


def main() -> int:
    args = parse_args()
    rng = random.Random(int(args.seed))
    args.output_root.mkdir(parents=True, exist_ok=True)

    selected_rows: list[dict[str, Any]] = []
    source_summaries: list[dict[str, Any]] = []
    for root in args.input_root:
        rows = list(read_jsonl(root / 'candidate_rows.jsonl'))
        rng.shuffle(rows)
        if int(args.max_rows_per_root) > 0:
            rows = rows[: int(args.max_rows_per_root)]
        source_counts: dict[str, int] = {}
        for index, row in enumerate(rows):
            source = str(row.get('source_family') or root.name)
            row['source_family'] = f'{args.source_prefix}:{source}'
            row['split'] = str(args.split)
            row['id'] = f'{args.source_prefix}:{root.name}:{index}:{row.get("id")}'
            source_counts[source] = source_counts.get(source, 0) + 1
        selected_rows.extend(rows)
        source_summaries.append(
            {
                'input_root': str(root),
                'selected_rows': len(rows),
                'source_family_counts': source_counts,
            },
        )

    rng.shuffle(selected_rows)
    query_ids, doc_ids = collect_ids(selected_rows)
    query_rows = load_records(list(args.input_root), 'queries.jsonl', query_ids)
    doc_rows = load_records(list(args.input_root), 'documents.jsonl', doc_ids)

    candidate_count = write_jsonl(args.output_root / 'candidate_rows.jsonl', selected_rows)
    query_count = write_jsonl(args.output_root / 'queries.jsonl', query_rows)
    doc_count = write_jsonl(args.output_root / 'documents.jsonl', doc_rows)
    summary = {
        'candidate_rows': candidate_count,
        'documents': doc_count,
        'input_roots': [str(root) for root in args.input_root],
        'max_rows_per_root': int(args.max_rows_per_root),
        'output_root': str(args.output_root),
        'queries': query_count,
        'seed': int(args.seed),
        'source_prefix': str(args.source_prefix),
        'sources': source_summaries,
        'split': str(args.split),
    }
    write_json(args.output_root / 'balanced_mixed_summary.json', summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
