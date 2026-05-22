#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

from research_sae_common import ensure_dir, write_json


DEFAULT_CORPUS_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m81'
    / 'large-stage-a-v0'
)
DEFAULT_OUTPUT_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m81'
    / 'preprocess-shards-v0'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Shard an M81 corpus surface for distributed preprocessing.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--document-shards', type=int, default=8)
    parser.add_argument('--query-shards', type=int, default=4)
    parser.add_argument('--seed', type=int, default=81)
    return parser.parse_args()


def stable_shard(value: str, *, seed: int, shards: int) -> int:
    digest = hashlib.sha1(f'{seed}:{value}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], byteorder='big', signed=False) % shards


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def row_id(row: dict[str, Any], fallback_prefix: str, offset: int) -> str:
    value = row.get('id', row.get('record_id', row.get('query_id')))
    if value is not None:
        return str(value)
    return f'{fallback_prefix}:{offset}'


def open_shard_handles(
    *,
    output_dir: Path,
    label: str,
    shards: int,
) -> list[Any]:
    ensure_dir(output_dir)
    return [
        (output_dir / f'{label}.shard{index:03d}.jsonl').open(
            'w',
            encoding='utf-8',
        )
        for index in range(shards)
    ]


def close_handles(handles: list[Any]) -> None:
    for handle in handles:
        handle.close()


def shard_rows(
    *,
    input_path: Path,
    output_dir: Path,
    label: str,
    shards: int,
    seed: int,
) -> dict[str, Any]:
    handles = open_shard_handles(
        output_dir=output_dir,
        label=label,
        shards=shards,
    )
    counts = [0] * shards
    source_counts: dict[str, int] = {}
    source_family_counts: dict[str, int] = {}
    started = time.perf_counter()
    try:
        for offset, row in enumerate(iter_jsonl(input_path)):
            rid = row_id(row, label, offset)
            shard = stable_shard(rid, seed=seed, shards=shards)
            handles[shard].write(json.dumps(row, sort_keys=True) + '\n')
            counts[shard] += 1
            source = str(row.get('source') or '')
            family = str(row.get('source_family') or '')
            if source:
                source_counts[source] = source_counts.get(source, 0) + 1
            if family:
                source_family_counts[family] = (
                    source_family_counts.get(family, 0) + 1
                )
    finally:
        close_handles(handles)

    shard_rows = [
        {
            'index': index,
            'rows': count,
            'path': str(output_dir / f'{label}.shard{index:03d}.jsonl'),
        }
        for index, count in enumerate(counts)
    ]
    return {
        'label': label,
        'input_path': str(input_path),
        'total_rows': sum(counts),
        'shards': shard_rows,
        'source_counts': source_counts,
        'source_family_counts': source_family_counts,
        'elapsed_seconds': time.perf_counter() - started,
    }


def shard_candidate_rows(
    *,
    input_path: Path,
    output_dir: Path,
    query_shards: int,
    seed: int,
) -> dict[str, Any]:
    label = 'candidate_rows'
    handles = open_shard_handles(
        output_dir=output_dir,
        label=label,
        shards=query_shards,
    )
    counts = [0] * query_shards
    split_counts: dict[str, int] = {}
    started = time.perf_counter()
    try:
        for offset, row in enumerate(iter_jsonl(input_path)):
            qid = row_id(row, label, offset)
            shard = stable_shard(qid, seed=seed, shards=query_shards)
            handles[shard].write(json.dumps(row, sort_keys=True) + '\n')
            counts[shard] += 1
            split = str(row.get('split') or '')
            if split:
                split_counts[split] = split_counts.get(split, 0) + 1
    finally:
        close_handles(handles)

    return {
        'label': label,
        'input_path': str(input_path),
        'total_rows': sum(counts),
        'shards': [
            {
                'index': index,
                'rows': count,
                'path': str(output_dir / f'{label}.shard{index:03d}.jsonl'),
            }
            for index, count in enumerate(counts)
        ],
        'split_counts': split_counts,
        'elapsed_seconds': time.perf_counter() - started,
    }


def main() -> int:
    args = parse_args()
    if args.document_shards <= 0 or args.query_shards <= 0:
        raise ValueError('shard counts must be positive')
    ensure_dir(args.output_dir)
    started = time.perf_counter()
    documents = shard_rows(
        input_path=args.corpus_dir / 'documents.jsonl',
        output_dir=args.output_dir,
        label='documents',
        shards=args.document_shards,
        seed=args.seed,
    )
    queries = shard_rows(
        input_path=args.corpus_dir / 'queries.jsonl',
        output_dir=args.output_dir,
        label='queries',
        shards=args.query_shards,
        seed=args.seed,
    )
    candidate_rows = shard_candidate_rows(
        input_path=args.corpus_dir / 'candidate_rows.jsonl',
        output_dir=args.output_dir,
        query_shards=args.query_shards,
        seed=args.seed,
    )
    manifest = {
        'status': 'm81_preprocess_shards',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'corpus_dir': str(args.corpus_dir),
        'output_dir': str(args.output_dir),
        'seed': args.seed,
        'documents': documents,
        'queries': queries,
        'candidate_rows': candidate_rows,
        'next_step': (
            'Run research_sae_m81_materialize_dense_cache.py per shard, '
            'then merge or train from the shard cache layout.'
        ),
    }
    write_json(args.output_dir / 'manifest.json', manifest)
    print(f'wrote M81 preprocess shards -> {args.output_dir}')
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
