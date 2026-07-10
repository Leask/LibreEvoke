#!/usr/bin/env python3
"""Prepare a deterministic MS MARCO subset for the M1513 SSR canary."""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
import urllib.request
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO


DEFAULT_SOURCE = (
    'https://huggingface.co/datasets/'
    'sentence-transformers/msmarco-hard-negatives/resolve/main/'
    'msmarco-hard-negatives-bm25_1k.jsonl.gz'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus-path', type=Path, required=True)
    parser.add_argument('--queries-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--hard-negatives-source', default=DEFAULT_SOURCE)
    parser.add_argument('--train-size', type=int, default=10_000)
    parser.add_argument('--validation-size', type=int, default=1_000)
    parser.add_argument('--candidate-rows', type=int, default=15_000)
    parser.add_argument('--seed', type=int, default=1513)
    parser.add_argument('--experiment', default='M1513-S1')
    return parser.parse_args()


@contextlib.contextmanager
def open_gzip_text(source: str) -> Iterator[TextIO]:
    if source.startswith(('http://', 'https://')):
        request = urllib.request.Request(
            source,
            headers={'User-Agent': 'ii42-m1513/1'},
        )
        response = urllib.request.urlopen(request, timeout=60)
        compressed = gzip.GzipFile(fileobj=response)
        text_stream = io.TextIOWrapper(compressed, encoding='utf-8')
        try:
            yield text_stream
        finally:
            text_stream.close()
            response.close()
        return

    with gzip.open(source, mode='rt', encoding='utf-8') as stream:
        yield stream


def get_row_id(row: dict) -> str:
    for key in ('_id', 'id', 'doc_id', 'qid'):
        value = row.get(key)
        if value is not None:
            return str(value)
    raise KeyError('row has no recognized id field')


def get_text(row: dict) -> str:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or row.get('query') or '').strip()
    return ' '.join(part for part in (title, text) if part)


def parse_negative_ids(row: dict) -> list[str]:
    negative = row.get('neg')
    raw = negative.get('bm25', []) if isinstance(negative, dict) else negative
    if not isinstance(raw, list):
        return []
    result: list[str] = []
    for item in raw:
        value = item.get('pid') if isinstance(item, dict) else item
        if value is not None:
            result.append(str(value))
    return result


def parse_positive_ids(row: dict) -> list[str]:
    raw = row.get('pos', [])
    if not isinstance(raw, list):
        return []
    result: list[str] = []
    for item in raw:
        value = item.get('pid') if isinstance(item, dict) else item
        if value is not None:
            result.append(str(value))
    return result


def collect_candidates(source: str, limit: int) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    seen_qids: set[str] = set()
    with open_gzip_text(source) as stream:
        for line in stream:
            if len(candidates) >= limit:
                break
            row = json.loads(line)
            qid = str(row['qid'])
            if qid in seen_qids:
                continue
            positive_ids = parse_positive_ids(row)
            positive_set = set(positive_ids)
            negative_id = next(
                (
                    doc_id
                    for doc_id in parse_negative_ids(row)
                    if doc_id not in positive_set
                ),
                None,
            )
            if not positive_ids or negative_id is None:
                continue
            candidates.append(
                {
                    'qid': qid,
                    'positive_id': positive_ids[0],
                    'negative_id': negative_id,
                }
            )
            seen_qids.add(qid)
    return candidates


def load_selected_texts(
    path: Path,
    selected_ids: set[str],
) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if len(result) >= len(selected_ids):
                break
            row = json.loads(line)
            row_id = get_row_id(row)
            if row_id not in selected_ids:
                continue
            text = get_text(row)
            if text:
                result[row_id] = text
    return result


def stable_order_key(row: dict[str, str], seed: int) -> bytes:
    return hashlib.sha256(f'{seed}:{row["qid"]}'.encode()).digest()


def materialize_records(
    candidates: list[dict[str, str]],
    queries: dict[str, str],
    documents: dict[str, str],
    seed: int,
) -> list[dict]:
    valid = [
        row
        for row in candidates
        if row['qid'] in queries
        and row['positive_id'] in documents
        and row['negative_id'] in documents
    ]
    valid.sort(key=lambda row: stable_order_key(row, seed))
    return [
        {
            'qid': row['qid'],
            'query': queries[row['qid']],
            'positives': [
                {
                    'doc_id': row['positive_id'],
                    'text': documents[row['positive_id']],
                }
            ],
            'negatives': [
                {
                    'doc_id': row['negative_id'],
                    'text': documents[row['negative_id']],
                    'source': 'hf_bm25_1k_rank0',
                }
            ],
        }
        for row in valid
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    required = args.train_size + args.validation_size
    if args.candidate_rows < required:
        raise ValueError('candidate rows must cover train plus validation')

    candidates = collect_candidates(
        args.hard_negatives_source,
        args.candidate_rows,
    )
    query_ids = {row['qid'] for row in candidates}
    document_ids = {
        doc_id
        for row in candidates
        for doc_id in (row['positive_id'], row['negative_id'])
    }
    queries = load_selected_texts(args.queries_path, query_ids)
    documents = load_selected_texts(args.corpus_path, document_ids)
    records = materialize_records(candidates, queries, documents, args.seed)
    if len(records) < required:
        raise RuntimeError(
            f'only {len(records)} complete records for required {required}'
        )

    validation = records[: args.validation_size]
    train = records[args.validation_size : required]
    hard_negative_dir = args.output_dir / 'passage' / 'hard_negatives'
    write_jsonl(hard_negative_dir / 'train.jsonl', train)
    write_jsonl(hard_negative_dir / 'validation.jsonl', validation)

    selected_qids = sorted(row['qid'] for row in train + validation)
    manifest = {
        'schema_version': 1,
        'experiment': args.experiment,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'source': args.hard_negatives_source,
        'corpus': {
            'path': str(args.corpus_path.resolve()),
            'size': args.corpus_path.stat().st_size,
            'mtime_ns': args.corpus_path.stat().st_mtime_ns,
        },
        'queries': {
            'path': str(args.queries_path.resolve()),
            'size': args.queries_path.stat().st_size,
            'mtime_ns': args.queries_path.stat().st_mtime_ns,
        },
        'candidate_rows': len(candidates),
        'resolved_queries': len(queries),
        'resolved_documents': len(documents),
        'complete_records': len(records),
        'train_records': len(train),
        'validation_records': len(validation),
        'seed': args.seed,
        'selected_qids_sha256': hashlib.sha256(
            '\n'.join(selected_qids).encode()
        ).hexdigest(),
        'train_validation_disjoint': not (
            {row['qid'] for row in train}
            & {row['qid'] for row in validation}
        ),
    }
    manifest_path = args.output_dir / 'passage' / 'manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
