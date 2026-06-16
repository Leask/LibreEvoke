#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable


ID_PATTERN = re.compile(r'"id"\s*:\s*"((?:\\.|[^"\\])*)"')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Materialize quality_qrels.json for a prepared BEIR root by '
            'matching official BEIR qrels to the root id namespace.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument(
        '--beir-root',
        type=Path,
        default=Path('/home/huoju/leask/data/beir_official'),
    )
    parser.add_argument('--target-root', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Defaults to TARGET_ROOT/quality_qrels.json.',
    )
    parser.add_argument(
        '--min-queries',
        type=int,
        default=1,
        help='Fail if fewer than this many qrel queries are materialized.',
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            match = ID_PATTERN.search(line)
            if match is not None:
                ids.add(str(json.loads(f'"{match.group(1)}"')))
                continue
            ids.add(str(json.loads(line)['id']))
    return ids


def matching_id(
    *,
    raw_id: str,
    ids: set[str],
    dataset: str,
    kind: str,
) -> str | None:
    candidates = (
        raw_id,
        f'beir15:{dataset}:{kind}:{raw_id}',
    )
    for candidate in candidates:
        if candidate in ids:
            return candidate
    return None


def read_qrels(path: Path) -> Iterable[tuple[str, str, float]]:
    with path.open(encoding='utf-8') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        for row in reader:
            score = float(row.get('score') or 0.0)
            if score <= 0.0:
                continue
            yield str(row['query-id']), str(row['corpus-id']), score


def main() -> int:
    args = parse_args()
    dataset_root = args.beir_root / args.dataset
    qrels_path = dataset_root / 'qrels' / f'{args.split}.tsv'
    if not qrels_path.exists():
        raise FileNotFoundError(qrels_path)
    query_ids = load_ids(args.target_root / 'queries.jsonl')
    doc_ids = load_ids(args.target_root / 'documents.jsonl')
    output: dict[str, dict[str, float]] = {}
    missing_queries = 0
    missing_docs = 0
    input_qrels = 0
    for raw_query_id, raw_doc_id, score in read_qrels(qrels_path):
        input_qrels += 1
        query_id = matching_id(
            raw_id=raw_query_id,
            ids=query_ids,
            dataset=args.dataset,
            kind='q',
        )
        if query_id is None:
            missing_queries += 1
            continue
        doc_id = matching_id(
            raw_id=raw_doc_id,
            ids=doc_ids,
            dataset=args.dataset,
            kind='d',
        )
        if doc_id is None:
            missing_docs += 1
            continue
        output.setdefault(query_id, {})[doc_id] = score
    if len(output) < args.min_queries:
        raise ValueError(
            f'too few qrel queries materialized: {len(output)} '
            f'< {args.min_queries}',
        )
    output_path = args.output or (args.target_root / 'quality_qrels.json')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    summary = {
        'dataset': args.dataset,
        'input_qrels': input_qrels,
        'materialized_queries': len(output),
        'materialized_qrels': sum(len(docs) for docs in output.values()),
        'missing_doc_qrels': missing_docs,
        'missing_query_qrels': missing_queries,
        'output': str(output_path),
        'query_ids_in_root': len(query_ids),
        'doc_ids_in_root': len(doc_ids),
        'split': args.split,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
