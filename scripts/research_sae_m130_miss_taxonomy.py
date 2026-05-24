#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Classify full-corpus BM25+dense and BM25+SAE misses from the '
            'ranking JSONL emitted by research_sae_m110_full_corpus_index_eval.'
        ),
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def ids(ranking: Sequence[Sequence[Any]], *, top_k: int) -> list[str]:
    return [str(row[0]) for row in ranking[:top_k]]


def classify_relevant_hit(
    *,
    doc_id: str,
    bm25: set[str],
    dense: set[str],
    sae: set[str],
    bm25_dense: set[str],
    bm25_sae: set[str],
) -> str:
    if doc_id in bm25_sae:
        return 'covered_by_bm25_sae'
    if doc_id in bm25_dense and doc_id not in bm25 and doc_id not in sae:
        return 'dense_hit_sae_candidate_missed'
    if doc_id in dense and doc_id not in sae and doc_id not in bm25:
        return 'dense_only_candidate_missed'
    if doc_id in sae or doc_id in bm25:
        return 'candidate_hit_score_low'
    if doc_id in bm25_dense:
        return 'bm25_dense_only_candidate_missed'
    return 'not_retrieved_by_controls'


def main() -> int:
    args = parse_args()
    totals: Counter[str] = Counter()
    query_rows: list[dict[str, Any]] = []

    for row in read_jsonl(args.rankings):
        relevant = {str(value) for value in row.get('relevant') or []}
        bm25 = set(ids(row.get('bm25') or [], top_k=args.top_k))
        dense = set(ids(row.get('dense') or [], top_k=args.top_k))
        sae = set(ids(row.get('sae') or [], top_k=args.top_k))
        bm25_dense = set(ids(row.get('bm25_dense_score_fusion') or [], top_k=args.top_k))
        bm25_sae = set(ids(row.get('bm25_sae_score_fusion') or [], top_k=args.top_k))

        categories: Counter[str] = Counter()
        dense_relevant = relevant & dense
        bm25_dense_relevant = relevant & bm25_dense
        bm25_sae_relevant = relevant & bm25_sae
        for doc_id in sorted(relevant | dense_relevant | bm25_dense_relevant):
            category = classify_relevant_hit(
                doc_id=doc_id,
                bm25=bm25,
                dense=dense,
                sae=sae,
                bm25_dense=bm25_dense,
                bm25_sae=bm25_sae,
            )
            categories[category] += 1
            totals[category] += 1

        totals['queries'] += 1
        totals['relevant_docs'] += len(relevant)
        totals['dense_relevant_hits'] += len(dense_relevant)
        totals['bm25_dense_relevant_hits'] += len(bm25_dense_relevant)
        totals['bm25_sae_relevant_hits'] += len(bm25_sae_relevant)
        query_rows.append(
            {
                'query_id': row.get('query_id'),
                'query_text': row.get('query_text'),
                'categories': dict(sorted(categories.items())),
                'dense_relevant_hits': len(dense_relevant),
                'bm25_dense_relevant_hits': len(bm25_dense_relevant),
                'bm25_sae_relevant_hits': len(bm25_sae_relevant),
            }
        )

    payload = {
        'config': {
            'rankings': str(args.rankings),
            'top_k': args.top_k,
        },
        'summary': dict(sorted(totals.items())),
        'queries': query_rows,
    }
    write_json(args.output, payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
