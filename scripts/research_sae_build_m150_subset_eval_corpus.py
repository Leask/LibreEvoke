#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_M150_ROOT = Path('/home/huoju/leask/runs/m150-beir-full-pplx')
DEFAULT_BEIR_ROOT = Path('/home/huoju/leask/data/beir_official')
DEFAULT_OUTPUT_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-stage-d1-m150-subset-eval-corpus-v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a single m110-compatible eval corpus from selected '
            'm150-beir-full-pplx dataset roots and official train/dev qrels.'
        ),
    )
    parser.add_argument('--m150-root', type=Path, default=DEFAULT_M150_ROOT)
    parser.add_argument('--beir-root', type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        '--datasets',
        default='fiqa,nfcorpus,quora,scifact',
        help='Comma-separated m150 dataset names to include.',
    )
    parser.add_argument(
        '--qrel-splits',
        default='train,dev',
        help='Comma-separated official BEIR qrel splits to use.',
    )
    parser.add_argument(
        '--max-qrel-queries-per-dataset',
        type=int,
        default=0,
        help='Deterministically keep at most this many qrel-backed queries per dataset.',
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(',') if part.strip()]


def load_positive_qrels(
    *,
    beir_root: Path,
    dataset: str,
    splits: list[str],
) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for split in splits:
        path = beir_root / dataset / 'qrels' / f'{split}.tsv'
        if not path.exists():
            continue
        with path.open(encoding='utf-8') as handle:
            header = handle.readline().strip().split('\t')
            if header[:3] != ['query-id', 'corpus-id', 'score']:
                raise ValueError(f'invalid qrels header: {path}')
            for line in handle:
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 3:
                    continue
                raw_qid, raw_doc_id, score_text = parts[:3]
                score = float(score_text)
                if score <= 0.0:
                    continue
                qid = f'beir15:{dataset}:q:{raw_qid}'
                doc_id = f'beir15:{dataset}:d:{raw_doc_id}'
                qrels.setdefault(qid, {})[doc_id] = max(
                    qrels.setdefault(qid, {}).get(doc_id, 0.0),
                    score,
                )
    return qrels


def capped_qrels(
    qrels: dict[str, dict[str, float]],
    *,
    limit: int,
) -> dict[str, dict[str, float]]:
    if limit <= 0 or len(qrels) <= limit:
        return qrels
    return {
        qid: qrels[qid]
        for qid in sorted(qrels)[:limit]
    }


def copy_documents(
    *,
    source_root: Path,
    output_path: Path,
    datasets: list[str],
) -> tuple[int, set[str], dict[str, int]]:
    doc_ids: set[str] = set()
    per_dataset: dict[str, int] = {}

    def rows() -> Iterable[dict[str, Any]]:
        for dataset in datasets:
            count = 0
            for row in read_jsonl(source_root / dataset / 'documents.jsonl'):
                row_id = str(row['id'])
                if row_id in doc_ids:
                    raise ValueError(f'duplicate document id: {row_id}')
                doc_ids.add(row_id)
                count += 1
                yield row
            per_dataset[dataset] = count

    total = write_jsonl(output_path, rows())
    return total, doc_ids, per_dataset


def copy_queries(
    *,
    source_root: Path,
    output_path: Path,
    datasets: list[str],
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
) -> tuple[int, set[str], dict[str, int]]:
    query_ids: set[str] = set()
    per_dataset: dict[str, int] = {}

    def rows() -> Iterable[dict[str, Any]]:
        for dataset in datasets:
            wanted = set(qrels_by_dataset[dataset])
            count = 0
            for row in read_jsonl(source_root / dataset / 'queries.jsonl'):
                row_id = str(row['id'])
                if row_id not in wanted:
                    continue
                if row_id in query_ids:
                    raise ValueError(f'duplicate query id: {row_id}')
                query_ids.add(row_id)
                count += 1
                yield row
            per_dataset[dataset] = count

    total = write_jsonl(output_path, rows())
    return total, query_ids, per_dataset


def main() -> int:
    args = parse_args()
    datasets = split_csv(args.datasets)
    qrel_splits = split_csv(args.qrel_splits)
    args.output_root.mkdir(parents=True, exist_ok=True)

    qrels_by_dataset = {
        dataset: capped_qrels(
            load_positive_qrels(
                beir_root=args.beir_root,
                dataset=dataset,
                splits=qrel_splits,
            ),
            limit=args.max_qrel_queries_per_dataset,
        )
        for dataset in datasets
    }

    documents, doc_ids, docs_per_dataset = copy_documents(
        source_root=args.m150_root,
        output_path=args.output_root / 'documents.jsonl',
        datasets=datasets,
    )
    queries, query_ids, queries_per_dataset = copy_queries(
        source_root=args.m150_root,
        output_path=args.output_root / 'queries.jsonl',
        datasets=datasets,
        qrels_by_dataset=qrels_by_dataset,
    )

    qrels: dict[str, dict[str, float]] = {}
    dropped_missing_query = 0
    dropped_missing_doc = 0
    for dataset in datasets:
        for qid, doc_scores in qrels_by_dataset[dataset].items():
            if qid not in query_ids:
                dropped_missing_query += 1
                continue
            kept_docs = {
                doc_id: score
                for doc_id, score in doc_scores.items()
                if doc_id in doc_ids
            }
            dropped_missing_doc += len(doc_scores) - len(kept_docs)
            if kept_docs:
                qrels[qid] = kept_docs

    (args.output_root / 'quality_qrels.json').write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    summary = {
        'beir_root': str(args.beir_root),
        'datasets': datasets,
        'documents': documents,
        'documents_per_dataset': docs_per_dataset,
        'dropped_qrel_docs_missing_from_documents': dropped_missing_doc,
        'dropped_qrel_queries_missing_from_queries': dropped_missing_query,
        'm150_root': str(args.m150_root),
        'output_root': str(args.output_root),
        'qrel_pairs': sum(len(values) for values in qrels.values()),
        'qrel_queries': len(qrels),
        'qrel_splits': qrel_splits,
        'max_qrel_queries_per_dataset': args.max_qrel_queries_per_dataset,
        'queries': queries,
        'queries_per_dataset': queries_per_dataset,
    }
    (args.output_root / 'm150_subset_eval_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
