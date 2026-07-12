#!/usr/bin/env python3
"""Build deterministic M1700 positive-pair train and validation manifests."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import unicodedata


SCHEMA = 'm1700_positive_pair_manifests_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--evaluation-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=100_000)
    parser.add_argument('--validation-rows', type=int, default=10_000)
    parser.add_argument('--expected-source-rows', type=int, default=9_259_451)
    parser.add_argument('--seed', type=int, default=1700)
    parser.add_argument('--batch-size', type=int, default=8192)
    return parser.parse_args()


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize('NFKC', str(text)).casefold()
    return ' '.join(normalized.split())


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode('utf-8')).hexdigest()


def sample_rank(query_hash: str, seed: int) -> int:
    digest = hashlib.sha256(f'{seed}:{query_hash}'.encode('ascii')).digest()
    return int.from_bytes(digest[:16], byteorder='big', signed=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterable[Mapping[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_evaluation_query_hashes(root: Path) -> dict[str, set[str]]:
    datasets = {}
    for path in sorted(root.glob('*/queries.jsonl')):
        hashes = set()
        for row in iter_jsonl(path):
            text = row.get('text')
            if text is None:
                raise ValueError(f'missing query text in {path}')
            hashes.add(text_hash(str(text)))
        if not hashes:
            raise ValueError(f'empty evaluation query file: {path}')
        datasets[path.parent.name] = hashes
    if not datasets:
        raise ValueError(f'no evaluation query files under {root}')
    return datasets


def first_positive(value: Any) -> tuple[str, str] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    for passage in value:
        if not isinstance(passage, Mapping):
            continue
        text = str(passage.get('text') or '').strip()
        if not text:
            continue
        return str(passage.get('docid') or ''), text
    return None


def scan_positive_pairs(
    parquet_files: Sequence[Path],
    *,
    evaluation_hashes: set[str],
    capacity: int,
    seed: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyarrow.parquet as parquet

    heap: list[tuple[int, str, dict[str, Any]]] = []
    seen_queries: set[str] = set()
    source_rows = 0
    missing_positive = 0
    duplicate_queries = 0
    query_overlap = 0
    positive_overlap = 0
    for source_file in parquet_files:
        reader = parquet.ParquetFile(source_file)
        for batch in reader.iter_batches(
            batch_size=batch_size,
            columns=('query_id', 'query', 'positive_passages'),
        ):
            rows = batch.to_pylist()
            for row in rows:
                source_index = source_rows
                source_rows += 1
                query = str(row.get('query') or '').strip()
                positive = first_positive(row.get('positive_passages'))
                if not query or positive is None:
                    missing_positive += 1
                    continue
                query_digest = text_hash(query)
                if query_digest in seen_queries:
                    duplicate_queries += 1
                    continue
                seen_queries.add(query_digest)
                positive_id, positive_text = positive
                positive_digest = text_hash(positive_text)
                if query_digest in evaluation_hashes:
                    query_overlap += 1
                    continue
                if positive_digest in evaluation_hashes:
                    positive_overlap += 1
                    continue
                rank = sample_rank(query_digest, seed)
                record = {
                    'source_index': source_index,
                    'source_file': source_file.name,
                    'query_id': str(row.get('query_id') or ''),
                    'query': query,
                    'positive_doc_id': positive_id,
                    'positive_text': positive_text,
                    'query_hash': query_digest,
                    'positive_hash': positive_digest,
                    'sample_rank': str(rank),
                }
                item = (-rank, query_digest, record)
                if len(heap) < capacity:
                    heapq.heappush(heap, item)
                elif rank < -heap[0][0]:
                    heapq.heapreplace(heap, item)
    records = [
        item[2] for item in sorted(heap, key=lambda item: -item[0])
    ]
    stats = {
        'source_rows': source_rows,
        'unique_query_hashes': len(seen_queries),
        'missing_query_or_positive': missing_positive,
        'duplicate_query_hashes': duplicate_queries,
        'excluded_query_overlap': query_overlap,
        'excluded_positive_text_overlap': positive_overlap,
    }
    return records, stats


def write_parquet(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    table = arrow.Table.from_pylist(list(records))
    parquet.write_table(table, path, compression='zstd')


def render(payload: Mapping[str, Any]) -> str:
    sample = payload['sample']
    exclusions = payload['scan']
    return '\n'.join(
        [
            '# M1700 Positive-Pair Manifest Audit',
            '',
            f"Decision: **{payload['decision']}**",
            '',
            f"- source rows: `{exclusions['source_rows']}`",
            f"- train rows: `{sample['train_rows']}`",
            f"- validation rows: `{sample['validation_rows']}`",
            f"- evaluation query hashes: `{sample['evaluation_hashes']}`",
            f"- excluded query overlaps: "
            f"`{exclusions['excluded_query_overlap']}`",
            f"- excluded positive-text overlaps: "
            f"`{exclusions['excluded_positive_text_overlap']}`",
            f"- duplicate query hashes: "
            f"`{exclusions['duplicate_query_hashes']}`",
            '',
            '| Manifest | Rows | SHA-256 |',
            '| --- | ---: | --- |',
            f"| train | {sample['train_rows']} | "
            f"`{payload['outputs']['train']['sha256']}` |",
            f"| validation | {sample['validation_rows']} | "
            f"`{payload['outputs']['validation']['sha256']}` |",
        ]
    ) + '\n'


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.train_rows <= 0 or args.validation_rows <= 0:
        raise ValueError('manifest row counts must be positive')
    args.output_dir.mkdir(parents=True)
    parquet_files = sorted((args.data_root / 'data').glob('*.parquet'))
    if len(parquet_files) != 46:
        raise ValueError(f'expected 46 source shards, found {len(parquet_files)}')
    evaluation_by_dataset = load_evaluation_query_hashes(
        args.evaluation_root
    )
    evaluation_hashes = set().union(*evaluation_by_dataset.values())
    capacity = args.train_rows + args.validation_rows
    records, scan = scan_positive_pairs(
        parquet_files,
        evaluation_hashes=evaluation_hashes,
        capacity=capacity,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    validation = records[:args.validation_rows]
    train = records[args.validation_rows:]
    train_hashes = {row['query_hash'] for row in train}
    validation_hashes = {row['query_hash'] for row in validation}
    train_path = args.output_dir / 'train.parquet'
    validation_path = args.output_dir / 'validation.parquet'
    write_parquet(train_path, train)
    write_parquet(validation_path, validation)
    shard_counts = Counter(row['source_file'] for row in records)
    checks = {
        'source_row_count': scan['source_rows'] == args.expected_source_rows,
        'sample_row_count': len(records) == capacity,
        'train_row_count': len(train) == args.train_rows,
        'validation_row_count': (
            len(validation) == args.validation_rows
        ),
        'query_disjoint': not (train_hashes & validation_hashes),
        'evaluation_query_disjoint': not (
            (train_hashes | validation_hashes) & evaluation_hashes
        ),
        'all_source_shards_represented': len(shard_counts) == 46,
        'no_missing_query_or_positive': (
            scan['missing_query_or_positive'] == 0
        ),
    }
    passed = all(checks.values())
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_s0_resource_canary'
            if passed else 'stop_before_resource_canary'
        ),
        'config': {
            'data_root': str(args.data_root.resolve()),
            'evaluation_root': str(args.evaluation_root.resolve()),
            'train_rows': args.train_rows,
            'validation_rows': args.validation_rows,
            'expected_source_rows': args.expected_source_rows,
            'seed': args.seed,
            'batch_size': args.batch_size,
        },
        'evaluation': {
            'datasets': {
                name: len(hashes)
                for name, hashes in evaluation_by_dataset.items()
            },
        },
        'scan': scan,
        'sample': {
            'train_rows': len(train),
            'validation_rows': len(validation),
            'evaluation_hashes': len(evaluation_hashes),
            'source_shard_counts': dict(sorted(shard_counts.items())),
        },
        'outputs': {
            'train': {
                'path': str(train_path.resolve()),
                'size': train_path.stat().st_size,
                'sha256': sha256_file(train_path),
            },
            'validation': {
                'path': str(validation_path.resolve()),
                'size': validation_path.stat().st_size,
                'sha256': sha256_file(validation_path),
            },
        },
        'gate': {
            'checks': checks,
            'authorize_s0_resource_canary': passed,
        },
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(payload['decision'])


if __name__ == '__main__':
    main()
