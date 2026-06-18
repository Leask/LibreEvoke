#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable


ID_PATTERN = re.compile(r'"id"\s*:\s*"((?:\\.|[^"\\])*)"')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare an M310B official BEIR evaluation root from official '
            'qrels and an existing PPLX materialized document corpus. The '
            'script writes qrels-backed query inputs and a positive-only '
            'quality_qrels.json; query embeddings are generated separately.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument(
        '--beir-root',
        type=Path,
        default=Path('/home/huoju/leask/data/beir_official'),
    )
    parser.add_argument(
        '--materialized-root',
        type=Path,
        default=Path('/home/huoju/leask/runs/m150-beir-full-pplx'),
    )
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--min-queries', type=int, default=1)
    parser.add_argument(
        '--force',
        action='store_true',
        help='Replace existing output files and document symlink.',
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


def prefixed_id(dataset: str, kind: str, raw_id: str) -> str:
    return f'beir15:{dataset}:{kind}:{raw_id}'


def read_positive_qrels(
    path: Path,
    *,
    dataset: str,
    doc_ids: set[str],
    query_texts: dict[str, str],
) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    output: dict[str, dict[str, float]] = {}
    stats = {
        'input_qrels': 0,
        'positive_input_qrels': 0,
        'missing_doc_qrels': 0,
        'missing_query_qrels': 0,
        'non_positive_qrels': 0,
    }
    with path.open(encoding='utf-8') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        for row in reader:
            stats['input_qrels'] += 1
            score = float(row.get('score') or 0.0)
            if score <= 0.0:
                stats['non_positive_qrels'] += 1
                continue
            stats['positive_input_qrels'] += 1
            raw_query_id = str(row['query-id'])
            raw_doc_id = str(row['corpus-id'])
            if raw_query_id not in query_texts:
                stats['missing_query_qrels'] += 1
                continue
            doc_id = prefixed_id(dataset, 'd', raw_doc_id)
            if doc_id not in doc_ids:
                stats['missing_doc_qrels'] += 1
                continue
            query_id = prefixed_id(dataset, 'q', raw_query_id)
            current = output.setdefault(query_id, {}).get(doc_id)
            if current is None or score > current:
                output.setdefault(query_id, {})[doc_id] = score
    return output, stats


def load_query_texts(path: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    for row in read_jsonl(path):
        texts[str(row['_id'])] = str(row.get('text') or '')
    return texts


def write_query_inputs(
    *,
    output_path: Path,
    qrels: dict[str, dict[str, float]],
    query_texts: dict[str, str],
    dataset: str,
) -> int:
    raw_query_ids = sorted(
        query_id.rsplit(':', 1)[-1]
        for query_id in qrels
    )
    with output_path.open('w', encoding='utf-8') as handle:
        for raw_query_id in raw_query_ids:
            query_id = prefixed_id(dataset, 'q', raw_query_id)
            handle.write(
                json.dumps(
                    {
                        'id': query_id,
                        'metadata': {
                            'beir_dataset': dataset,
                            'raw_query_id': raw_query_id,
                        },
                        'text': query_texts[raw_query_id],
                    },
                    sort_keys=True,
                )
                + '\n',
            )
    return len(raw_query_ids)


def replace_symlink(src: Path, dst: Path, *, force: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not force:
            if dst.is_symlink() and os.readlink(dst) == str(src):
                return
            raise FileExistsError(dst)
        dst.unlink()
    dst.symlink_to(src)


def main() -> int:
    args = parse_args()
    dataset_root = args.beir_root / args.dataset
    materialized_root = args.materialized_root / args.dataset
    official_queries = dataset_root / 'queries.jsonl'
    official_qrels = dataset_root / 'qrels' / f'{args.split}.tsv'
    materialized_docs = materialized_root / 'documents.jsonl'
    for path in (official_queries, official_qrels, materialized_docs):
        if not path.exists():
            raise FileNotFoundError(path)

    args.output_root.mkdir(parents=True, exist_ok=True)
    doc_ids = load_ids(materialized_docs)
    query_texts = load_query_texts(official_queries)
    qrels, qrel_stats = read_positive_qrels(
        official_qrels,
        dataset=args.dataset,
        doc_ids=doc_ids,
        query_texts=query_texts,
    )
    if len(qrels) < args.min_queries:
        raise ValueError(
            f'too few materialized queries: {len(qrels)} < {args.min_queries}',
        )

    replace_symlink(
        materialized_docs,
        args.output_root / 'documents.jsonl',
        force=args.force,
    )
    query_rows = write_query_inputs(
        output_path=args.output_root / 'queries.input.jsonl',
        qrels=qrels,
        query_texts=query_texts,
        dataset=args.dataset,
    )
    (args.output_root / 'quality_qrels.json').write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    summary = {
        'beir_root': str(args.beir_root),
        'dataset': args.dataset,
        'doc_ids_in_materialized_root': len(doc_ids),
        'linked_documents_jsonl': str(materialized_docs),
        'materialized_qrels': sum(len(row) for row in qrels.values()),
        'materialized_queries': len(qrels),
        'output_root': str(args.output_root),
        'query_rows': query_rows,
        'split': args.split,
        **qrel_stats,
    }
    (args.output_root / 'official_prepare_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
