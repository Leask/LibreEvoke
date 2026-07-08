#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Split a RankStage-L2 candidate root into train/eval roots.',
    )
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--train-name', default='train')
    parser.add_argument('--eval-name', default='eval')
    parser.add_argument('--train-fraction', type=float, default=0.80)
    parser.add_argument('--seed', type=int, default=42550)
    parser.add_argument('--max-rows', type=int, default=0)
    return parser.parse_args()


def read_jsonl(path: Path, max_rows: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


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


def filter_records(path: Path, wanted: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    if not wanted:
        return rows
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            row_id = str(row.get('id') or '')
            if row_id in wanted and row_id not in seen:
                rows.append(row)
                seen.add(row_id)
                if len(seen) >= len(wanted):
                    break
    missing = sorted(wanted - seen)
    if missing:
        raise RuntimeError(f'{path} missing {len(missing)} requested ids; first={missing[:5]}')
    return rows


def write_root(input_root: Path, output_root: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    query_ids, doc_ids = collect_ids(rows)
    query_rows = filter_records(input_root / 'queries.jsonl', query_ids)
    doc_rows = filter_records(input_root / 'documents.jsonl', doc_ids)
    candidate_count = write_jsonl(output_root / 'candidate_rows.jsonl', rows)
    query_count = write_jsonl(output_root / 'queries.jsonl', query_rows)
    doc_count = write_jsonl(output_root / 'documents.jsonl', doc_rows)
    manifest = {
        'candidate_rows': candidate_count,
        'documents': doc_count,
        'input_root': str(input_root),
        'queries': query_count,
        'root': str(output_root),
    }
    write_json(output_root / 'manifest.json', manifest)
    return manifest


def main() -> int:
    args = parse_args()
    if not (0.0 < float(args.train_fraction) < 1.0):
        raise ValueError('--train-fraction must be between 0 and 1')
    rows = read_jsonl(args.input_root / 'candidate_rows.jsonl', int(args.max_rows))
    rng = random.Random(int(args.seed))
    rng.shuffle(rows)
    split_index = max(1, min(len(rows) - 1, int(round(len(rows) * float(args.train_fraction)))))
    train_rows = rows[:split_index]
    eval_rows = rows[split_index:]
    train_root = args.output_root / str(args.train_name)
    eval_root = args.output_root / str(args.eval_name)
    summary = {
        'eval': write_root(args.input_root, eval_root, eval_rows),
        'input_root': str(args.input_root),
        'seed': int(args.seed),
        'total_rows': len(rows),
        'train': write_root(args.input_root, train_root, train_rows),
        'train_fraction': float(args.train_fraction),
    }
    write_json(args.output_root / 'split_summary.json', summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
