#!/usr/bin/env python3
"""Prepare a pinned MS MARCO teacher-score subset for M1518."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_DATASET = 'hanhainebula/bge-multilingual-gemma2-data'
DEFAULT_REVISION = 'ef165e19513da39a1e23bd09d78a3f1b38967e93'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dataset', default=DEFAULT_DATASET)
    parser.add_argument('--revision', default=DEFAULT_REVISION)
    parser.add_argument('--config', default='en_msmarco')
    parser.add_argument('--split', default='train')
    parser.add_argument('--train-size', type=int, default=10_000)
    parser.add_argument('--validation-size', type=int, default=1_000)
    parser.add_argument('--n-negs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1518)
    parser.add_argument('--shuffle-buffer', type=int, default=20_000)
    return parser.parse_args()


def normalize_row(
    row: dict[str, Any],
    *,
    n_negs: int,
    seed: int,
) -> dict[str, Any] | None:
    """Convert one BGE training row to the frozen SPLARE trainer schema."""
    query = str(row.get('query') or '').strip()
    positives = list(row.get('pos') or [])
    positive_scores = list(row.get('pos_scores') or [])
    negatives = list(row.get('neg') or [])
    negative_scores = list(row.get('neg_scores') or [])
    if not query or not positives or not positive_scores:
        return None
    available = min(len(negatives), len(negative_scores))
    if available < n_negs:
        return None

    row_seed = int.from_bytes(
        hashlib.sha256(f'{seed}:{query}'.encode()).digest()[:8],
        byteorder='big',
    )
    indices = random.Random(row_seed).sample(range(available), n_negs)
    return {
        'query': query,
        'pos': str(positives[0]),
        'pos_score': float(positive_scores[0]),
        'negs': [str(negatives[index]) for index in indices],
        'neg_scores': [float(negative_scores[index]) for index in indices],
    }


def collect_records(
    rows: Iterable[dict[str, Any]],
    *,
    required: int,
    n_negs: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    """Collect complete, query-unique records from a deterministic stream."""
    records: list[dict[str, Any]] = []
    seen_queries: set[str] = set()
    scanned = 0
    for row in rows:
        scanned += 1
        record = normalize_row(row, n_negs=n_negs, seed=seed)
        if record is None or record['query'] in seen_queries:
            continue
        records.append(record)
        seen_queries.add(record['query'])
        if len(records) >= required:
            break
    return records, scanned


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if args.train_size <= 0 or args.validation_size <= 0:
        raise ValueError('train and validation sizes must be positive')
    if args.n_negs <= 0:
        raise ValueError('n-negs must be positive')

    from datasets import load_dataset

    dataset = load_dataset(
        args.dataset,
        args.config,
        split=args.split,
        revision=args.revision,
        streaming=True,
    )
    dataset = dataset.shuffle(
        seed=args.seed,
        buffer_size=args.shuffle_buffer,
    )
    required = args.train_size + args.validation_size
    records, scanned = collect_records(
        dataset,
        required=required,
        n_negs=args.n_negs,
        seed=args.seed,
    )
    if len(records) < required:
        raise RuntimeError(
            f'only {len(records)} valid records after scanning {scanned}'
        )

    validation = records[: args.validation_size]
    train = records[args.validation_size :]
    write_jsonl(args.output_dir / 'train.jsonl', train)
    write_jsonl(args.output_dir / 'validation.jsonl', validation)
    manifest = {
        'schema_version': 1,
        'experiment': 'M1518-S1',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset': args.dataset,
        'revision': args.revision,
        'config': args.config,
        'split': args.split,
        'seed': args.seed,
        'shuffle_buffer': args.shuffle_buffer,
        'n_negs': args.n_negs,
        'scanned_rows': scanned,
        'train_rows': len(train),
        'validation_rows': len(validation),
        'train_validation_query_disjoint': not (
            {row['query'] for row in train}
            & {row['query'] for row in validation}
        ),
        'train_query_sha256': _query_digest(train),
        'validation_query_sha256': _query_digest(validation),
    }
    (args.output_dir / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


def _query_digest(rows: list[dict[str, Any]]) -> str:
    queries = '\n'.join(sorted(row['query'] for row in rows))
    return hashlib.sha256(queries.encode()).hexdigest()


if __name__ == '__main__':
    main()
