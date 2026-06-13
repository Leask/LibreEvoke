#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_BEIR_ROOT = Path('/home/huoju/leask/data/beir_official')
DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/m150-beir-full-pplx')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Prepare one official BEIR dataset for M150 materialization.',
    )
    parser.add_argument('--beir-root', type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--max-text-chars', type=int, default=6000)
    parser.add_argument('--min-text-chars', type=int, default=1)
    parser.add_argument(
        '--keep-empty-documents',
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            'Keep official corpus rows even when title/text are empty. Some '
            'BEIR qrels reference empty documents; dropping them silently '
            'breaks strict full-corpus training surfaces.'
        ),
    )
    parser.add_argument(
        '--synthetic-query-limit',
        type=int,
        default=50000,
        help='Maximum document-derived synthetic queries for this dataset.',
    )
    parser.add_argument(
        '--synthetic-query-stride',
        type=int,
        default=100,
        help='Take every Nth document as a synthetic query source.',
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def clean_text(value: Any, *, limit: int) -> str:
    text = ' '.join(str(value or '').replace('\x00', ' ').split())
    return text[:limit].strip()


def combine_title_body(row: dict[str, Any], *, limit: int) -> str:
    title = clean_text(row.get('title'), limit=512)
    body = clean_text(row.get('text'), limit=limit)
    if title and body and title.lower() not in body[:512].lower():
        return clean_text(f'{title}\n{body}', limit=limit)
    return body or title


def read_qrel_query_ids(dataset_root: Path, splits: tuple[str, ...]) -> set[str]:
    query_ids: set[str] = set()
    for split in splits:
        path = dataset_root / 'qrels' / f'{split}.tsv'
        if not path.exists():
            continue
        with path.open(encoding='utf-8') as handle:
            header = handle.readline().strip().split('\t')
            if header[:3] != ['query-id', 'corpus-id', 'score']:
                raise ValueError(f'invalid qrels header: {path}')
            for line in handle:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    query_ids.add(parts[0])
    return query_ids


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def document_rows(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    dataset_root = args.beir_root / args.dataset
    for row in read_jsonl(dataset_root / 'corpus.jsonl'):
        raw_id = str(row.get('_id') or row.get('id') or '')
        text = combine_title_body(row, limit=args.max_text_chars)
        if len(text) < args.min_text_chars:
            if not args.keep_empty_documents:
                continue
            text = f'[empty BEIR document] dataset={args.dataset} id={raw_id}'
        yield {
            'id': f'beir15:{args.dataset}:d:{raw_id}',
            'metadata': {
                'dataset': args.dataset,
                'empty_text_placeholder': len(
                    combine_title_body(row, limit=args.max_text_chars),
                ) < args.min_text_chars,
                'm150_source': 'beir15_full_corpus',
                'raw_id': raw_id,
                'title': clean_text(row.get('title'), limit=512),
            },
            'text': text,
        }


def official_query_rows(
    args: argparse.Namespace,
    safe_query_ids: set[str],
) -> Iterable[dict[str, Any]]:
    dataset_root = args.beir_root / args.dataset
    for row in read_jsonl(dataset_root / 'queries.jsonl'):
        raw_id = str(row.get('_id') or row.get('id') or '')
        if raw_id not in safe_query_ids:
            continue
        text = clean_text(row.get('text'), limit=args.max_text_chars)
        if not text:
            continue
        yield {
            'id': f'beir15:{args.dataset}:q:{raw_id}',
            'metadata': {
                'dataset': args.dataset,
                'm150_source': 'beir15_train_dev_query',
                'raw_id': raw_id,
            },
            'text': text,
        }


def synthetic_query_text(row: dict[str, Any]) -> str:
    title = clean_text((row.get('metadata') or {}).get('title'), limit=220)
    if title:
        return f'find relevant information about {title}'
    text = clean_text(row.get('text'), limit=220)
    return f'find relevant information about {text}'


def synthetic_query_rows(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    if args.synthetic_query_limit <= 0:
        return
    emitted = 0
    stride = max(1, int(args.synthetic_query_stride))
    for index, doc in enumerate(document_rows(args)):
        if index % stride != 0:
            continue
        query_text = synthetic_query_text(doc)
        if len(query_text) < args.min_text_chars:
            continue
        yield {
            'id': f'beir15:{args.dataset}:synq:{emitted:08d}',
            'metadata': {
                'dataset': args.dataset,
                'm150_source': 'beir15_synthetic_query',
                'source_doc_id': doc['id'],
            },
            'text': query_text,
        }
        emitted += 1
        if emitted >= args.synthetic_query_limit:
            return


def main() -> int:
    args = parse_args()
    dataset_root = args.beir_root / args.dataset
    if not dataset_root.exists():
        raise FileNotFoundError(dataset_root)
    output_root = args.output_root / args.dataset
    output_root.mkdir(parents=True, exist_ok=True)

    safe_query_ids = read_qrel_query_ids(dataset_root, ('train', 'dev'))
    documents = write_jsonl(output_root / 'documents.input.jsonl', document_rows(args))

    def queries() -> Iterable[dict[str, Any]]:
        yield from official_query_rows(args, safe_query_ids)
        yield from synthetic_query_rows(args)

    query_count = write_jsonl(output_root / 'queries.input.jsonl', queries())
    summary = {
        'beir_root': str(args.beir_root),
        'dataset': args.dataset,
        'documents': documents,
        'max_text_chars': args.max_text_chars,
        'output_root': str(output_root),
        'safe_train_dev_query_ids': len(safe_query_ids),
        'queries': query_count,
        'synthetic_query_limit': args.synthetic_query_limit,
        'synthetic_query_stride': args.synthetic_query_stride,
        'test_qrels_used_for_training': False,
    }
    (output_root / 'm150_prepare_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
