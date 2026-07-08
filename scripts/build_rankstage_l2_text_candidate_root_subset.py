#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a small text-only candidate root subset for RankStage-L2 smoke tests.',
    )
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--max-rows', type=int, default=16)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def select_rows(input_root: Path, max_rows: int, candidate_k: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    dropped = {
        'short_candidates': 0,
        'score_length_mismatch': 0,
        'label_length_mismatch': 0,
    }
    for row in read_jsonl(input_root / 'candidate_rows.jsonl'):
        doc_ids = row.get('candidate_doc_ids') or []
        labels = row.get('labels') or []
        dense_scores = row.get('dense_scores') or []
        bm25_scores = row.get('bm25_scores') or []
        if len(doc_ids) < candidate_k:
            dropped['short_candidates'] += 1
            continue
        if len(labels) < len(doc_ids):
            dropped['label_length_mismatch'] += 1
            continue
        if len(dense_scores) < candidate_k or len(bm25_scores) < candidate_k:
            dropped['score_length_mismatch'] += 1
            continue
        rows.append(row)
        if len(rows) >= max_rows:
            break
    if not rows:
        raise ValueError(f'no usable rows selected from {input_root}')
    return rows, dropped


def filter_jsonl_by_id(input_path: Path, output_path: Path, wanted_ids: set[str]) -> int:
    seen: set[str] = set()
    with output_path.open('w', encoding='utf-8') as output:
        for row in read_jsonl(input_path):
            row_id = str(row.get('id') or '')
            if row_id not in wanted_ids or row_id in seen:
                continue
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
            seen.add(row_id)
            if len(seen) >= len(wanted_ids):
                break
    missing = wanted_ids - seen
    if missing:
        sample = ', '.join(sorted(missing)[:10])
        raise ValueError(f'missing ids in {input_path.name}: {sample}')
    return len(seen)


def write_filtered_qrels(input_root: Path, output_root: Path, query_ids: set[str], doc_ids: set[str]) -> int:
    source = input_root / 'quality_qrels.json'
    target = output_root / 'quality_qrels.json'
    if not source.exists():
        return 0
    payload = json.loads(source.read_text(encoding='utf-8'))
    filtered: dict[str, dict[str, float]] = {}
    for query_id, values in payload.items():
        query_id = str(query_id)
        if query_id not in query_ids or not isinstance(values, dict):
            continue
        kept: dict[str, float] = {}
        for doc_id, score in values.items():
            doc_id = str(doc_id)
            if doc_id in doc_ids:
                kept[doc_id] = float(score)
        if kept:
            filtered[query_id] = kept
    write_json(target, filtered)
    return sum(len(values) for values in filtered.values())


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.force:
        raise FileExistsError(f'output root is not empty, use --force: {args.output_root}')
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows, dropped = select_rows(
        args.input_root,
        max_rows=int(args.max_rows),
        candidate_k=int(args.candidate_k),
    )
    query_ids = {str(row['query_id']) for row in rows}
    doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in (row.get('candidate_doc_ids') or [])
    }
    write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    written_queries = filter_jsonl_by_id(
        args.input_root / 'queries.jsonl',
        args.output_root / 'queries.jsonl',
        query_ids,
    )
    written_docs = filter_jsonl_by_id(
        args.input_root / 'documents.jsonl',
        args.output_root / 'documents.jsonl',
        doc_ids,
    )
    written_qrels = write_filtered_qrels(args.input_root, args.output_root, query_ids, doc_ids)
    source_manifest = args.input_root / 'manifest.json'
    manifest = json.loads(source_manifest.read_text(encoding='utf-8')) if source_manifest.exists() else {}
    manifest.update(
        {
            'kind': 'rankstage_l2_text_candidate_root_subset',
            'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
            'source_root': str(args.input_root),
            'output_root': str(args.output_root),
            'max_rows': int(args.max_rows),
            'candidate_k': int(args.candidate_k),
            'rows': len(rows),
            'queries': written_queries,
            'documents': written_docs,
            'qrels': written_qrels,
            'dropped_rows_before_subset': dropped,
        },
    )
    write_json(args.output_root / 'manifest.json', manifest)
    print(
        json.dumps(
            {
                'documents': written_docs,
                'output_root': str(args.output_root),
                'queries': written_queries,
                'qrels': written_qrels,
                'rows': len(rows),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
