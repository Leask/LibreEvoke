#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any, Iterable

from research_sae_build_streaming_bm25_dense_sae_qrels_rows import (
    build_candidate_row,
    drop_rows_with_missing_docs,
    keep_hard_rows,
    validate_score_surface,
)
from research_sae_common import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Convert indexed full-corpus BM25/dense/SAE rankings into the '
            'strict M160/M180 Stage-B candidate-row schema.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--source-top-k', type=int, default=500)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1609)
    parser.add_argument('--split', default='train')
    parser.add_argument('--source-family', default='ii42_indexed_stageb')
    parser.add_argument('--teacher-dense-weight', type=float, default=0.80)
    parser.add_argument('--teacher-fusion-rank-weight', type=float, default=0.75)
    parser.add_argument('--teacher-bm25-rank-weight', type=float, default=0.05)
    parser.add_argument('--teacher-sae-rank-weight', type=float, default=0.0)
    parser.add_argument('--row-weight-default', type=float, default=1.0)
    parser.add_argument('--row-weight-bm25-sae-hit', type=float, default=1.25)
    parser.add_argument('--row-weight-sae-lost', type=float, default=4.0)
    parser.add_argument('--row-weight-bm25-lost', type=float, default=2.5)
    parser.add_argument('--row-weight-dense-gap', type=float, default=4.0)
    parser.add_argument('--row-weight-rank-regression', type=float, default=4.0)
    parser.add_argument('--row-weight-bm25-false-positive', type=float, default=2.0)
    parser.add_argument('--row-weight-not-retrieved', type=float, default=1.5)
    parser.add_argument('--rank-regression-anchor-top-k', type=int, default=50)
    parser.add_argument('--rank-regression-margin', type=int, default=12)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def rank_pairs(values: Any) -> list[tuple[str, float]]:
    if not isinstance(values, list):
        return []
    output: list[tuple[str, float]] = []
    for value in values:
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            continue
        output.append((str(value[0]), float(value[1])))
    return output


def used_docs(rows: list[dict[str, Any]]) -> set[str]:
    output: set[str] = set()
    for row in rows:
        output.update(str(doc_id) for doc_id in row['candidate_doc_ids'])
    return output


def used_queries(rows: list[dict[str, Any]]) -> set[str]:
    return {str(row['query_id']) for row in rows}


def write_filtered_jsonl(
    *,
    source: Path,
    output: Path,
    wanted: set[str],
) -> int:
    seen: set[str] = set()
    with output.open('w', encoding='utf-8') as handle:
        for row in read_jsonl(source):
            row_id = str(row.get('id'))
            if row_id not in wanted or row_id in seen:
                continue
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            seen.add(row_id)
    missing = wanted - seen
    if missing:
        sample = ', '.join(sorted(missing)[:5])
        raise ValueError(f'missing ids while filtering {source.name}: {sample}')
    return len(seen)


def write_filtered_qrels(
    *,
    source: Path,
    output: Path,
    wanted_queries: set[str],
    wanted_docs: set[str],
) -> int:
    qrels = json.loads(source.read_text(encoding='utf-8'))
    filtered: dict[str, dict[str, float]] = {}
    for query_id, values in qrels.items():
        query_id = str(query_id)
        if query_id not in wanted_queries:
            continue
        kept = {
            str(doc_id): float(score)
            for doc_id, score in values.items()
            if str(doc_id) in wanted_docs
        }
        if kept:
            filtered[query_id] = kept
    output.write_text(
        json.dumps(filtered, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return sum(len(values) for values in filtered.values())


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    args.output_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    categories: Counter[str] = Counter()
    raw_rows = 0
    for ranking_row in read_jsonl(args.rankings):
        raw_rows += 1
        query_id = str(ranking_row['query_id'])
        row = build_candidate_row(
            query_id=query_id,
            relevant=[str(value) for value in ranking_row.get('relevant', [])],
            dense=rank_pairs(ranking_row.get('dense')),
            bm25=rank_pairs(ranking_row.get('bm25')),
            sae=rank_pairs(ranking_row.get('sae')),
            bm25_dense=rank_pairs(ranking_row.get('bm25_dense_score_fusion')),
            bm25_dense_rrf=rank_pairs(ranking_row.get('bm25_dense_rrf')),
            bm25_sae=rank_pairs(ranking_row.get('bm25_sae_score_fusion')),
            bm25_sae_rrf=rank_pairs(ranking_row.get('bm25_sae_rrf')),
            args=args,
            rng=rng,
        )
        rows.append(row)
        categories[str(row.get('row_category') or 'unknown')] += 1

    rows_before_hard_filter = len(rows)
    rows = keep_hard_rows(rows, max_rows=args.max_rows, rng=rng)
    docs = used_docs(rows)
    queries = used_queries(rows)
    missing_docs = set()
    rows, dropped_missing_categories = drop_rows_with_missing_docs(
        rows,
        missing_docs=missing_docs,
    )
    if not rows:
        raise ValueError('indexed rankings produced no candidate rows')
    score_surface = validate_score_surface(rows)

    written_rows = write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    written_docs = write_filtered_jsonl(
        source=args.corpus_root / 'documents.jsonl',
        output=args.output_root / 'documents.jsonl',
        wanted=used_docs(rows),
    )
    written_queries = write_filtered_jsonl(
        source=args.corpus_root / 'queries.jsonl',
        output=args.output_root / 'queries.jsonl',
        wanted=used_queries(rows),
    )
    written_qrels = write_filtered_qrels(
        source=args.corpus_root / 'quality_qrels.json',
        output=args.output_root / 'quality_qrels.json',
        wanted_queries=used_queries(rows),
        wanted_docs=used_docs(rows),
    )

    summary = {
        **score_surface,
        'candidate_k': args.candidate_k,
        'corpus_root': str(args.corpus_root),
        'documents': written_docs,
        'dropped_missing_doc_categories': dict(
            sorted(dropped_missing_categories.items()),
        ),
        'max_rows': args.max_rows,
        'output_root': str(args.output_root),
        'qrels': written_qrels,
        'queries': written_queries,
        'rankings': str(args.rankings),
        'raw_rows': raw_rows,
        'row_category_counts': dict(sorted(categories.items())),
        'rows': written_rows,
        'rows_before_hard_filter': rows_before_hard_filter,
        'source_family': args.source_family,
        'source_top_k': args.source_top_k,
        'split': args.split,
        'writer': 'research_sae_build_indexed_bm25_dense_sae_rows',
    }
    write_json(args.output_root / 'm130_candidate_rows_summary.json', summary)
    write_json(args.output_root / 'indexed_stageb_rows_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
