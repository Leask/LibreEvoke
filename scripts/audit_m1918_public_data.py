#!/usr/bin/env python3
"""Strictly audit the generated M1918 public retrieval pilot files."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.prepare_m1918_rlhn_public_pilot import split_name, text_hash
except ModuleNotFoundError:
    from prepare_m1918_rlhn_public_pilot import split_name, text_hash


EXPECTED_SCHEMA = 'm1918_rlhn_public_pilot_v1'
EXPECTED_SPLITS = ('train', 'heldout')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--log-every', type=int, default=25_000)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != EXPECTED_SCHEMA:
        raise ValueError(f'unexpected manifest schema: {payload.get("schema")}')
    return payload


def validate_passages(
    passages: Any,
    label: str,
    line_number: int,
) -> set[str]:
    if not isinstance(passages, list) or not passages:
        raise ValueError(f'{label} missing at line {line_number}')
    doc_ids: set[str] = set()
    for passage in passages:
        if not isinstance(passage, dict):
            raise ValueError(f'{label} is malformed at line {line_number}')
        doc_id = str(passage.get('doc_id', '')).strip()
        text = str(passage.get('text', '')).strip()
        if not doc_id or not text:
            raise ValueError(f'{label} has an empty field at line {line_number}')
        if doc_id in doc_ids:
            raise ValueError(f'{label} repeats {doc_id} at line {line_number}')
        doc_ids.add(doc_id)
    return doc_ids


def audit_split(
    path: Path,
    split: str,
    manifest: dict[str, Any],
    seen_query_hashes: set[str],
    log_every: int,
) -> dict[str, Any]:
    split_seed = int(manifest['split']['seed'])
    heldout_fraction = float(manifest['split']['heldout_fraction'])
    allowed_subsets = set(manifest['dataset']['allowed_subsets'])
    max_negatives = int(manifest['max_negatives'])

    subset_counts: Counter[str] = Counter()
    positive_counts: Counter[int] = Counter()
    negative_counts: Counter[int] = Counter()
    row_count = 0

    with path.open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            query = str(row.get('query', '')).strip()
            query_hash = str(row.get('query_hash', '')).strip()
            subset = str(row.get('subset', '')).strip()
            if not query or not query_hash:
                raise ValueError(f'query missing at {path}:{line_number}')
            if text_hash(query) != query_hash:
                raise ValueError(f'query hash mismatch at {path}:{line_number}')
            if query_hash in seen_query_hashes:
                raise ValueError(f'duplicate query hash at {path}:{line_number}')
            seen_query_hashes.add(query_hash)
            if row.get('split') != split:
                raise ValueError(f'split label mismatch at {path}:{line_number}')
            if split_name(query, split_seed, heldout_fraction) != split:
                raise ValueError(f'split hash mismatch at {path}:{line_number}')
            if subset not in allowed_subsets:
                raise ValueError(f'unexpected subset at {path}:{line_number}')

            positive_ids = validate_passages(
                row.get('positive_passages'),
                'positive_passages',
                line_number,
            )
            negative_ids = validate_passages(
                row.get('negative_passages'),
                'negative_passages',
                line_number,
            )
            if positive_ids & negative_ids:
                raise ValueError(f'positive/negative overlap at {path}:{line_number}')
            if len(negative_ids) > max_negatives:
                raise ValueError(f'too many negatives at {path}:{line_number}')

            row_count += 1
            subset_counts[subset] += 1
            positive_counts[len(positive_ids)] += 1
            negative_counts[len(negative_ids)] += 1
            if log_every and row_count % log_every == 0:
                print(f'[m1918-audit] split={split} rows={row_count}', flush=True)

    expected_output = manifest['outputs'][split]
    expected_count = int(manifest['split_counts'][split])
    actual_size = path.stat().st_size
    actual_sha256 = file_sha256(path)
    if row_count != expected_count:
        raise ValueError(f'{split} row count mismatch: {row_count} != {expected_count}')
    if actual_size != int(expected_output['size']):
        raise ValueError(f'{split} size mismatch: {actual_size}')
    if actual_sha256 != expected_output['sha256']:
        raise ValueError(f'{split} sha256 mismatch: {actual_sha256}')

    return {
        'rows': row_count,
        'size': actual_size,
        'sha256': actual_sha256,
        'subset_counts': dict(sorted(subset_counts.items())),
        'positive_count_histogram': {
            str(key): value for key, value in sorted(positive_counts.items())
        },
        'negative_count_histogram': {
            str(key): value for key, value in sorted(negative_counts.items())
        },
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    manifest_path = args.data_dir / 'manifest.json'
    manifest = load_manifest(manifest_path)
    seen_query_hashes: set[str] = set()
    split_results = {
        split: audit_split(
            args.data_dir / f'{split}.jsonl',
            split,
            manifest,
            seen_query_hashes,
            args.log_every,
        )
        for split in EXPECTED_SPLITS
    }

    combined_subset_counts: Counter[str] = Counter()
    for result in split_results.values():
        combined_subset_counts.update(result['subset_counts'])
    if dict(sorted(combined_subset_counts.items())) != manifest['subset_counts']:
        raise ValueError('combined subset counts do not match manifest')

    result = {
        'schema': 'm1918_rlhn_public_pilot_audit_v1',
        'status': 'passed',
        'manifest': str(manifest_path),
        'dataset': manifest['dataset'],
        'unique_query_hashes': len(seen_query_hashes),
        'cross_split_query_hash_overlap': 0,
        'split_results': split_results,
        'subset_counts': dict(sorted(combined_subset_counts.items())),
    }
    atomic_write_json(args.output_json, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
