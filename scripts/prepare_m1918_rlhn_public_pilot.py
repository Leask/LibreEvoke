#!/usr/bin/env python3
"""Prepare the leakage-controlled public M1918 retrieval pilot surface."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


DEFAULT_DATASET = 'rlhn/rlhn-400K'
DEFAULT_REVISION = '6286889b5d2c389e466a1b7bb922d28dbd2ade5a'
DEFAULT_SUBSETS = ('fever', 'hotpotqa', 'nq')
SPACE_RE = re.compile(r'\s+')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dataset-id', default=DEFAULT_DATASET)
    parser.add_argument('--dataset-revision', default=DEFAULT_REVISION)
    parser.add_argument(
        '--subsets',
        default=','.join(DEFAULT_SUBSETS),
        help='Comma-separated source subsets to retain.',
    )
    parser.add_argument('--heldout-fraction', type=float, default=0.1)
    parser.add_argument('--split-seed', type=int, default=1918)
    parser.add_argument('--max-negatives', type=int, default=15)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=10_000)
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return SPACE_RE.sub(' ', text.strip().lower())


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode('utf-8')).hexdigest()


def split_name(query_text: str, seed: int, heldout_fraction: float) -> str:
    if not 0.0 < heldout_fraction < 1.0:
        raise ValueError('heldout_fraction must be between zero and one')
    digest = hashlib.sha256(
        f'{seed}\0{normalize_text(query_text)}'.encode('utf-8')
    ).digest()
    value = int.from_bytes(digest[:8], byteorder='big') / float(2**64)
    return 'heldout' if value < heldout_fraction else 'train'


def clean_passages(
    passages: Iterable[dict[str, Any]],
    excluded_ids: set[str] | None = None,
    limit: int = 0,
) -> list[dict[str, str]]:
    excluded_ids = excluded_ids or set()
    cleaned: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for passage in passages:
        doc_id = str(passage.get('docid', '')).strip()
        text = str(passage.get('text', '')).strip()
        if not doc_id or not text or doc_id in excluded_ids or doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        cleaned.append(
            {
                'doc_id': doc_id,
                'title': str(passage.get('title', '')).strip(),
                'text': text,
            }
        )
        if limit and len(cleaned) >= limit:
            break
    return cleaned


def prepare_row(
    row: dict[str, Any],
    split_seed: int,
    heldout_fraction: float,
    max_negatives: int,
) -> dict[str, Any] | None:
    query = str(row.get('query', '')).strip()
    query_id = str(row.get('query_id', '')).strip()
    subset = str(row.get('subset', '')).strip()
    if not query or not query_id or not subset:
        return None

    positives = clean_passages(row.get('positive_passages') or [])
    positive_ids = {passage['doc_id'] for passage in positives}
    negatives = clean_passages(
        row.get('negative_passages') or [],
        excluded_ids=positive_ids,
        limit=max_negatives,
    )
    if not positives or not negatives:
        return None

    return {
        'query_id': query_id,
        'query': query,
        'query_hash': text_hash(query),
        'subset': subset,
        'split': split_name(query, split_seed, heldout_fraction),
        'positive_passages': positives,
        'negative_passages': negatives,
    }


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return {
        'path': str(path),
        'size': path.stat().st_size,
        'sha256': digest.hexdigest(),
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def percentile(values: list[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return float(ordered[index])


def load_stream(dataset_id: str, revision: str) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return load_dataset(
        dataset_id,
        split='train',
        revision=revision,
        streaming=True,
    )


def main() -> None:
    args = parse_args()
    allowed_subsets = {
        value.strip() for value in args.subsets.split(',') if value.strip()
    }
    if not allowed_subsets:
        raise ValueError('at least one subset is required')
    if args.max_negatives <= 0:
        raise ValueError('max_negatives must be positive')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        split: args.output_dir / f'{split}.jsonl'
        for split in ('train', 'heldout')
    }
    temporary_paths = {
        split: path.with_suffix('.jsonl.tmp')
        for split, path in output_paths.items()
    }
    handles = {
        split: path.open('w', encoding='utf-8')
        for split, path in temporary_paths.items()
    }

    counters: Counter[str] = Counter()
    subset_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    query_lengths: list[int] = []
    positive_counts: list[int] = []
    negative_counts: list[int] = []
    seen_query_hashes: set[str] = set()
    split_query_hashes = {'train': set(), 'heldout': set()}

    try:
        for source_index, source_row in enumerate(
            load_stream(args.dataset_id, args.dataset_revision),
            start=1,
        ):
            counters['source_rows'] += 1
            subset = str(source_row.get('subset', '')).strip()
            if subset not in allowed_subsets:
                counters['excluded_subset'] += 1
                continue
            prepared = prepare_row(
                source_row,
                split_seed=args.split_seed,
                heldout_fraction=args.heldout_fraction,
                max_negatives=args.max_negatives,
            )
            if prepared is None:
                counters['invalid_rows'] += 1
                continue
            query_hash = prepared['query_hash']
            if query_hash in seen_query_hashes:
                counters['duplicate_query_text'] += 1
                continue
            seen_query_hashes.add(query_hash)

            split = prepared['split']
            split_query_hashes[split].add(query_hash)
            handles[split].write(
                json.dumps(prepared, ensure_ascii=False, separators=(',', ':'))
            )
            handles[split].write('\n')

            counters['retained_rows'] += 1
            subset_counts[prepared['subset']] += 1
            split_counts[split] += 1
            query_lengths.append(len(prepared['query']))
            positive_counts.append(len(prepared['positive_passages']))
            negative_counts.append(len(prepared['negative_passages']))

            if args.log_every and counters['retained_rows'] % args.log_every == 0:
                print(
                    '[m1918-data] '
                    f"source={source_index} retained={counters['retained_rows']} "
                    f"train={split_counts['train']} "
                    f"heldout={split_counts['heldout']}",
                    flush=True,
                )
            if args.max_rows and counters['retained_rows'] >= args.max_rows:
                break
    finally:
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()

    overlap = split_query_hashes['train'] & split_query_hashes['heldout']
    if overlap:
        raise RuntimeError(f'query text leaked across splits: {len(overlap)}')
    if not split_counts['train'] or not split_counts['heldout']:
        raise RuntimeError('both train and heldout splits must be non-empty')

    for split in ('train', 'heldout'):
        temporary_paths[split].replace(output_paths[split])

    manifest = {
        'schema': 'm1918_rlhn_public_pilot_v1',
        'dataset': {
            'id': args.dataset_id,
            'revision': args.dataset_revision,
            'allowed_subsets': sorted(allowed_subsets),
        },
        'split': {
            'seed': args.split_seed,
            'heldout_fraction': args.heldout_fraction,
            'method': 'sha256_normalized_query_text',
            'cross_split_query_hash_overlap': 0,
        },
        'max_negatives': args.max_negatives,
        'counters': dict(sorted(counters.items())),
        'subset_counts': dict(sorted(subset_counts.items())),
        'split_counts': dict(sorted(split_counts.items())),
        'distribution': {
            'query_characters': {
                'p50': percentile(query_lengths, 0.5),
                'p95': percentile(query_lengths, 0.95),
                'maximum': max(query_lengths, default=0),
            },
            'positive_passages': {
                'p50': percentile(positive_counts, 0.5),
                'p95': percentile(positive_counts, 0.95),
                'maximum': max(positive_counts, default=0),
            },
            'negative_passages': {
                'p50': percentile(negative_counts, 0.5),
                'p95': percentile(negative_counts, 0.95),
                'maximum': max(negative_counts, default=0),
            },
        },
        'outputs': {
            split: file_signature(path)
            for split, path in output_paths.items()
        },
    }
    atomic_write_json(args.output_dir / 'manifest.json', manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
