#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_BEIR_ROOT = Path('/home/huoju/leask/data/beir_official')
DEFAULT_M130_EMBEDDING_ROOT = Path(
    '/home/huoju/leask/runs/m130-pplx-all-data-embeddings',
)
DEFAULT_OUTPUT = Path('/home/huoju/leask/runs/m150-stage-a-inventory.json')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Inventory the M150 broad Stage-A data surface before expensive '
            'PPLX materialization.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument(
        '--m130-embedding-root',
        type=Path,
        default=DEFAULT_M130_EMBEDDING_ROOT,
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding='utf-8') as handle:
        return sum(1 for line in handle if line.strip())


def count_qrels(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    query_ids: set[str] = set()
    rows = 0
    with path.open(encoding='utf-8') as handle:
        header = handle.readline()
        if not header:
            return 0, 0
        for line in handle:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            query_ids.add(parts[0])
            rows += 1
    return len(query_ids), rows


def beir_inventory(root: Path) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    totals = Counter()
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        corpus_rows = count_lines(dataset_dir / 'corpus.jsonl')
        query_rows = count_lines(dataset_dir / 'queries.jsonl')
        qrels: dict[str, Any] = {}
        for split_path in sorted((dataset_dir / 'qrels').glob('*.tsv')):
            query_count, row_count = count_qrels(split_path)
            qrels[split_path.stem] = {
                'queries': query_count,
                'rows': row_count,
            }
            totals[f'qrels_{split_path.stem}_queries'] += query_count
            totals[f'qrels_{split_path.stem}_rows'] += row_count
        datasets[dataset_dir.name] = {
            'corpus_documents': corpus_rows,
            'queries': query_rows,
            'qrels': qrels,
        }
        totals['corpus_documents'] += corpus_rows
        totals['queries'] += query_rows
        totals['datasets'] += 1
    return {
        'datasets': datasets,
        'totals': dict(totals),
    }


def source_from_metadata(row: dict[str, Any]) -> str:
    metadata = row.get('metadata') or {}
    for key in ('dataset', 'm52_source', 'source_dataset', 'source'):
        value = metadata.get(key)
        if value:
            return str(value)
    return 'unknown'


def embedding_coverage(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {'exists': False, 'rows': 0, 'sources': {}}
    sources: Counter[str] = Counter()
    rows = 0
    for row in read_jsonl(path):
        sources[source_from_metadata(row)] += 1
        rows += 1
    return {
        'exists': True,
        'rows': rows,
        'sources': dict(sources.most_common()),
    }


def m130_embedding_inventory(root: Path) -> dict[str, Any]:
    return {
        'documents': embedding_coverage(root / 'documents.pplx.jsonl'),
        'queries': embedding_coverage(root / 'queries.pplx.jsonl'),
    }


def main() -> int:
    args = parse_args()
    payload = {
        'beir_root': str(args.beir_root),
        'm130_embedding_root': str(args.m130_embedding_root),
        'beir': beir_inventory(args.beir_root),
        'm130_embedding_coverage': m130_embedding_inventory(
            args.m130_embedding_root,
        ),
        'm150_decision': {
            'use_full_beir_corpus_documents': True,
            'protect_official_test_qrels': True,
            'stage_a_starts_from_checkpoint': False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(json.dumps(payload['beir']['totals'], indent=2, sort_keys=True))
    print(f'wrote {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
