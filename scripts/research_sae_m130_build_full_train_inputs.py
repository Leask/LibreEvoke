#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build the M130 all-data train root by excluding held-out eval '
            'queries while keeping the full train/index document surface.'
        ),
    )
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--exclude-eval-docs',
        action='store_true',
        help=(
            'Also exclude eval documents. Default keeps them because index-time '
            'document encoding is not a qrel leak.'
        ),
    )
    parser.add_argument(
        '--candidate-split',
        choices=('all_non_eval', 'train_only'),
        default='all_non_eval',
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


def load_ids(path: Path) -> set[str]:
    return {str(row['id']) for row in read_jsonl(path)}


def load_eval_query_ids(eval_root: Path) -> set[str]:
    ids = load_ids(eval_root / 'queries.jsonl')
    qrels_path = eval_root / 'quality_qrels.json'
    if qrels_path.exists():
        ids.update(json.loads(qrels_path.read_text(encoding='utf-8')))
    return ids


def row_positives(row: dict[str, Any]) -> dict[str, float]:
    docs = [str(value) for value in row.get('candidate_doc_ids') or []]
    labels = [float(value) for value in row.get('labels') or []]
    output: dict[str, float] = {}
    for doc_id, label in zip(docs, labels):
        if label > 0.0:
            output[doc_id] = max(output.get(doc_id, 0.0), label)
    return output


def filter_documents(
    *,
    source_root: Path,
    eval_doc_ids: set[str],
    exclude_eval_docs: bool,
) -> Iterable[dict[str, Any]]:
    for row in read_jsonl(source_root / 'documents.jsonl'):
        row_id = str(row['id'])
        if exclude_eval_docs and row_id in eval_doc_ids:
            continue
        yield row


def filter_queries(
    *,
    source_root: Path,
    eval_query_ids: set[str],
) -> Iterable[dict[str, Any]]:
    for row in read_jsonl(source_root / 'queries.jsonl'):
        if str(row['id']) in eval_query_ids:
            continue
        yield row


def filter_candidates(
    *,
    source_root: Path,
    eval_query_ids: set[str],
    candidate_split: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    rows: list[dict[str, Any]] = []
    qrels: dict[str, dict[str, float]] = {}
    for row in read_jsonl(source_root / 'candidate_rows.jsonl'):
        query_id = str(row['query_id'])
        if query_id in eval_query_ids:
            continue
        if candidate_split == 'train_only' and str(row.get('split')) != 'train':
            continue
        positives = row_positives(row)
        if not positives:
            continue
        rows.append(row)
        qrels[query_id] = positives
    return rows, qrels


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    eval_query_ids = load_eval_query_ids(args.eval_root)
    eval_doc_ids = load_ids(args.eval_root / 'documents.jsonl')

    documents = write_jsonl(
        args.output_root / 'documents.jsonl',
        filter_documents(
            source_root=args.source_root,
            eval_doc_ids=eval_doc_ids,
            exclude_eval_docs=bool(args.exclude_eval_docs),
        ),
    )
    queries = write_jsonl(
        args.output_root / 'queries.jsonl',
        filter_queries(
            source_root=args.source_root,
            eval_query_ids=eval_query_ids,
        ),
    )
    candidate_rows, qrels = filter_candidates(
        source_root=args.source_root,
        eval_query_ids=eval_query_ids,
        candidate_split=str(args.candidate_split),
    )
    candidates = write_jsonl(
        args.output_root / 'candidate_rows.jsonl',
        candidate_rows,
    )
    (args.output_root / 'quality_qrels.json').write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    summary = {
        'candidate_rows': candidates,
        'candidate_split': args.candidate_split,
        'documents': documents,
        'eval_doc_ids': len(eval_doc_ids),
        'eval_query_ids': len(eval_query_ids),
        'exclude_eval_docs': bool(args.exclude_eval_docs),
        'output_root': str(args.output_root),
        'qrel_queries': len(qrels),
        'qrel_pairs': sum(len(values) for values in qrels.values()),
        'queries': queries,
        'source_root': str(args.source_root),
    }
    (args.output_root / 'm130_full_train_input_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
