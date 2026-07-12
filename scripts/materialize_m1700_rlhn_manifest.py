#!/usr/bin/env python3
"""Build a deterministic, leakage-audited M1700 RLHN 1+15 manifest."""

from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from materialize_m1700_positive_pair_manifests import (
    load_evaluation_query_hashes,
    sample_rank,
    sha256_file,
    text_hash,
)


SCHEMA = 'm1700_rlhn_manifest_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--evaluation-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=4096)
    parser.add_argument('--negatives', type=int, default=15)
    parser.add_argument('--subset', default='msmarco_passage')
    parser.add_argument('--expected-source-rows', type=int, default=648_766)
    parser.add_argument('--expected-subset-rows', type=int, default=455_748)
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=1700)
    return parser.parse_args()


def passage_text(passage: Mapping[str, Any]) -> str:
    title = str(passage.get('title') or '').strip()
    text = str(passage.get('text') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return text or title


def clean_candidate_row(
    row: Mapping[str, Any],
    *,
    evaluation_hashes: set[str],
    negatives: int,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    stats = {
        'missing_query_or_positive': 0,
        'query_overlap': 0,
        'positive_overlap': 0,
        'negative_overlap_removed': 0,
        'duplicate_negative_removed': 0,
        'positive_duplicate_removed': 0,
        'insufficient_negatives': 0,
    }
    query = str(row.get('query') or '').strip()
    query_digest = text_hash(query)
    positives = row.get('positive_passages')
    if (
        not query
        or not isinstance(positives, Sequence)
        or isinstance(positives, (str, bytes))
    ):
        stats['missing_query_or_positive'] += 1
        return None, stats
    positive_records = []
    positive_hashes = set()
    for passage in positives:
        if not isinstance(passage, Mapping):
            continue
        text = passage_text(passage)
        if not text:
            continue
        digest = text_hash(text)
        if digest in positive_hashes:
            continue
        positive_hashes.add(digest)
        positive_records.append(
            {
                'doc_id': str(passage.get('docid') or ''),
                'text': text,
                'hash': digest,
            }
        )
    if not positive_records:
        stats['missing_query_or_positive'] += 1
        return None, stats
    if query_digest in evaluation_hashes:
        stats['query_overlap'] += 1
        return None, stats
    if positive_records[0]['hash'] in evaluation_hashes:
        stats['positive_overlap'] += 1
        return None, stats

    negative_records = []
    negative_hashes = set()
    candidates = row.get('negative_passages')
    if not isinstance(candidates, Sequence) or isinstance(
        candidates,
        (str, bytes),
    ):
        candidates = []
    for passage in candidates:
        if not isinstance(passage, Mapping):
            continue
        text = passage_text(passage)
        if not text:
            continue
        digest = text_hash(text)
        if digest in evaluation_hashes:
            stats['negative_overlap_removed'] += 1
            continue
        if digest in positive_hashes:
            stats['positive_duplicate_removed'] += 1
            continue
        if digest in negative_hashes:
            stats['duplicate_negative_removed'] += 1
            continue
        negative_hashes.add(digest)
        negative_records.append(
            {
                'doc_id': str(passage.get('docid') or ''),
                'text': text,
                'hash': digest,
            }
        )
        if len(negative_records) == negatives:
            break
    if len(negative_records) != negatives:
        stats['insufficient_negatives'] += 1
        return None, stats
    return (
        {
            'query_id': str(row.get('query_id') or ''),
            'query': query,
            'query_hash': query_digest,
            'positive_doc_id': positive_records[0]['doc_id'],
            'positive_text': positive_records[0]['text'],
            'positive_hash': positive_records[0]['hash'],
            'negative_doc_ids': [item['doc_id'] for item in negative_records],
            'negative_texts': [item['text'] for item in negative_records],
            'negative_hashes': [item['hash'] for item in negative_records],
            'subset': str(row.get('subset') or ''),
        },
        stats,
    )


def scan_rows(
    parquet_files: Sequence[Path],
    *,
    subset: str,
    evaluation_hashes: set[str],
    rows: int,
    negatives: int,
    seed: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    import pyarrow.parquet as parquet

    heap: list[tuple[int, str, dict[str, Any]]] = []
    seen_queries = set()
    stats = {
        'source_rows': 0,
        'subset_rows': 0,
        'duplicate_query_hashes': 0,
        'missing_query_or_positive': 0,
        'query_overlap': 0,
        'positive_overlap': 0,
        'negative_overlap_removed': 0,
        'duplicate_negative_removed': 0,
        'positive_duplicate_removed': 0,
        'insufficient_negatives': 0,
    }
    columns = (
        'query_id',
        'query',
        'positive_passages',
        'negative_passages',
        'subset',
    )
    for source_file in parquet_files:
        reader = parquet.ParquetFile(source_file)
        for batch in reader.iter_batches(
            batch_size=batch_size,
            columns=columns,
        ):
            for row in batch.to_pylist():
                source_index = stats['source_rows']
                stats['source_rows'] += 1
                if row.get('subset') != subset:
                    continue
                stats['subset_rows'] += 1
                record, row_stats = clean_candidate_row(
                    row,
                    evaluation_hashes=evaluation_hashes,
                    negatives=negatives,
                )
                for key, value in row_stats.items():
                    stats[key] += value
                if record is None:
                    continue
                query_digest = record['query_hash']
                if query_digest in seen_queries:
                    stats['duplicate_query_hashes'] += 1
                    continue
                seen_queries.add(query_digest)
                rank = sample_rank(query_digest, seed)
                record['source_index'] = source_index
                record['source_file'] = source_file.name
                record['sample_rank'] = str(rank)
                item = (-rank, query_digest, record)
                if len(heap) < rows:
                    heapq.heappush(heap, item)
                elif rank < -heap[0][0]:
                    heapq.heapreplace(heap, item)
    records = [item[2] for item in sorted(heap, key=lambda item: -item[0])]
    stats['unique_eligible_queries'] = len(seen_queries)
    return records, stats


def write_parquet(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    parquet.write_table(
        arrow.Table.from_pylist(list(records)),
        path,
        compression='zstd',
    )


def render(payload: Mapping[str, Any]) -> str:
    scan = payload['scan']
    output = payload['output']
    return '\n'.join(
        [
            '# M1700 RLHN Manifest Audit',
            '',
            f"Decision: **{payload['decision']}**",
            '',
            f"- subset: `{payload['config']['subset']}`",
            f"- source rows: `{scan['source_rows']}`",
            f"- subset rows: `{scan['subset_rows']}`",
            f"- selected rows: `{output['rows']}`",
            f"- negatives per row: `{payload['config']['negatives']}`",
            f"- excluded query overlaps: `{scan['query_overlap']}`",
            f"- excluded positive overlaps: `{scan['positive_overlap']}`",
            f"- removed evaluation-text negatives: "
            f"`{scan['negative_overlap_removed']}`",
            f"- removed positive duplicates: "
            f"`{scan['positive_duplicate_removed']}`",
            f"- SHA-256: `{output['sha256']}`",
            '',
        ]
    )


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.rows <= 0 or args.negatives <= 0:
        raise ValueError('rows and negatives must be positive')
    parquet_files = sorted((args.data_root / 'data').glob('*.parquet'))
    if len(parquet_files) != 11:
        raise ValueError(f'expected 11 RLHN shards, found {len(parquet_files)}')
    evaluation_by_dataset = load_evaluation_query_hashes(
        args.evaluation_root
    )
    evaluation_hashes = set().union(*evaluation_by_dataset.values())
    records, scan = scan_rows(
        parquet_files,
        subset=args.subset,
        evaluation_hashes=evaluation_hashes,
        rows=args.rows,
        negatives=args.negatives,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    checks = {
        'source_rows': scan['source_rows'] == args.expected_source_rows,
        'subset_rows': scan['subset_rows'] == args.expected_subset_rows,
        'selected_rows': len(records) == args.rows,
        'unique_queries': len({row['query_hash'] for row in records}) == len(
            records
        ),
        'negative_count': all(
            len(row['negative_texts']) == args.negatives for row in records
        ),
        'query_disjoint': all(
            row['query_hash'] not in evaluation_hashes for row in records
        ),
    }
    args.output_dir.mkdir(parents=True)
    output_path = args.output_dir / 'hard-negatives.parquet'
    write_parquet(output_path, records)
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_signal_observability'
            if all(checks.values()) else 'stop_before_signal_observability'
        ),
        'config': {
            **vars(args),
            'data_root': str(args.data_root.resolve()),
            'evaluation_root': str(args.evaluation_root.resolve()),
            'output_dir': str(args.output_dir.resolve()),
        },
        'evaluation': {
            'datasets': sorted(evaluation_by_dataset),
            'query_hashes': len(evaluation_hashes),
        },
        'scan': scan,
        'checks': checks,
        'output': {
            'path': str(output_path.resolve()),
            'rows': len(records),
            'bytes': output_path.stat().st_size,
            'sha256': sha256_file(output_path),
        },
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(payload['decision'])


if __name__ == '__main__':
    main()
