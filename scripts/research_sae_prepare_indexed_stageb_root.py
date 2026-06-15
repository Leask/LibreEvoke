#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Iterable

from research_sae_build_streaming_bm25_dense_sae_qrels_rows import (
    read_qrels,
    select_qrels_for_surface,
    validate_qrel_docs_are_materialized,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare one BEIR dataset/split root for indexed Stage-B row '
            'generation. The document corpus stays full-corpus; only '
            'qrel-backed queries are selected.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--materialized-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--qrel-split', action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--query-pool-size', type=int, default=0)
    parser.add_argument(
        '--query-selection-mode',
        choices=('sorted', 'random'),
        default='sorted',
    )
    parser.add_argument('--seed', type=int, default=1609)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--validate-qrel-docs', action='store_true')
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


def symlink_or_replace(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def main() -> int:
    args = parse_args()
    if args.max_queries < 0 or args.query_pool_size < 0:
        raise ValueError('query limits must be non-negative')

    dataset_root = args.materialized_root / args.dataset
    documents_path = dataset_root / 'documents.jsonl'
    queries_path = dataset_root / 'queries.jsonl'
    if not documents_path.exists():
        raise FileNotFoundError(documents_path)
    if not queries_path.exists():
        raise FileNotFoundError(queries_path)

    rng = random.Random(args.seed)
    all_qrels = read_qrels(
        beir_root=args.beir_root,
        dataset=args.dataset,
        splits=list(args.qrel_split),
    )
    qrels = select_qrels_for_surface(
        all_qrels,
        max_queries=args.max_queries,
        query_pool_size=args.query_pool_size,
        mode=args.query_selection_mode,
        rng=rng,
    )
    if not qrels:
        raise ValueError('no qrel-backed queries selected')

    selected_ids = set(qrels)
    query_rows: list[dict[str, Any]] = []
    seen_queries: set[str] = set()
    for row in read_jsonl(queries_path):
        query_id = str(row.get('id'))
        if query_id not in selected_ids:
            continue
        embedding = row.get('embedding')
        if not isinstance(embedding, list):
            raise ValueError(f'query missing embedding: {query_id}')
        if len(embedding) != args.expected_dim:
            raise ValueError(
                f'query dim mismatch for {query_id}: '
                f'{len(embedding)} != {args.expected_dim}',
            )
        query_rows.append(row)
        seen_queries.add(query_id)
    missing_queries = selected_ids - seen_queries
    if missing_queries:
        sample = ', '.join(sorted(missing_queries)[:5])
        raise ValueError(f'selected queries missing from materialized: {sample}')

    args.output_root.mkdir(parents=True, exist_ok=True)
    symlink_or_replace(documents_path, args.output_root / 'documents.jsonl')
    written_queries = write_jsonl(args.output_root / 'queries.jsonl', query_rows)
    write_json(args.output_root / 'quality_qrels.json', qrels)

    if args.validate_qrel_docs:
        validate_qrel_docs_are_materialized(
            documents_path=documents_path,
            qrels=qrels,
            report_path=args.output_root / 'missing_qrel_docs.json',
        )

    summary = {
        'beir_root': str(args.beir_root),
        'dataset': args.dataset,
        'documents_path': str(documents_path),
        'expected_dim': args.expected_dim,
        'max_queries': args.max_queries,
        'output_root': str(args.output_root),
        'qrel_splits': list(args.qrel_split),
        'qrels': sum(len(values) for values in qrels.values()),
        'queries': len(qrels),
        'query_pool_size': args.query_pool_size,
        'query_selection_mode': args.query_selection_mode,
        'seed': args.seed,
        'validate_qrel_docs': bool(args.validate_qrel_docs),
        'written_queries': written_queries,
    }
    write_json(args.output_root / 'indexed_stageb_prepare_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
