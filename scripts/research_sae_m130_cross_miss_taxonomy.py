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
            'Compare a teacher dense/BM25+dense ranking JSONL against a '
            'BM25+SAE ranking JSONL on matched query ids.'
        ),
    )
    parser.add_argument('--teacher-rankings', type=Path, required=True)
    parser.add_argument('--candidate-rankings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_by_query_id(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row['query_id']): row for row in read_jsonl(path)}


def ids(ranking: Sequence[Sequence[Any]], *, top_k: int) -> set[str]:
    return {str(row[0]) for row in ranking[:top_k]}


def main() -> int:
    args = parse_args()
    teacher_rows = load_by_query_id(args.teacher_rankings)
    candidate_rows = load_by_query_id(args.candidate_rankings)
    common_query_ids = sorted(set(teacher_rows) & set(candidate_rows))
    totals: Counter[str] = Counter()
    query_rows: list[dict[str, Any]] = []

    for query_id in common_query_ids:
        teacher = teacher_rows[query_id]
        candidate = candidate_rows[query_id]
        relevant = {str(value) for value in teacher.get('relevant') or []}
        teacher_dense = ids(teacher.get('dense') or [], top_k=args.top_k)
        teacher_fusion = ids(
            teacher.get('bm25_dense_score_fusion') or [],
            top_k=args.top_k,
        )
        candidate_bm25 = ids(candidate.get('bm25') or [], top_k=args.top_k)
        candidate_sae = ids(candidate.get('sae') or [], top_k=args.top_k)
        candidate_fusion = ids(
            candidate.get('bm25_sae_score_fusion') or [],
            top_k=args.top_k,
        )
        candidate_surface = candidate_bm25 | candidate_sae

        categories: Counter[str] = Counter()
        for doc_id in sorted(relevant | (teacher_dense & relevant)):
            if doc_id in candidate_fusion:
                category = 'covered_by_candidate_bm25_sae'
            elif doc_id in candidate_surface:
                category = 'candidate_hit_score_low'
            elif doc_id in teacher_dense and doc_id in teacher_fusion:
                category = 'teacher_dense_and_fusion_candidate_missed'
            elif doc_id in teacher_dense:
                category = 'teacher_dense_candidate_missed'
            elif doc_id in teacher_fusion:
                category = 'teacher_fusion_candidate_missed'
            else:
                category = 'not_retrieved_by_teacher_or_candidate'
            categories[category] += 1
            totals[category] += 1

        totals['queries'] += 1
        totals['relevant_docs'] += len(relevant)
        totals['teacher_dense_relevant_hits'] += len(relevant & teacher_dense)
        totals['teacher_fusion_relevant_hits'] += len(relevant & teacher_fusion)
        totals['candidate_fusion_relevant_hits'] += len(relevant & candidate_fusion)
        query_rows.append(
            {
                'categories': dict(sorted(categories.items())),
                'candidate_fusion_relevant_hits': len(relevant & candidate_fusion),
                'query_id': query_id,
                'query_text': teacher.get('query_text'),
                'teacher_dense_relevant_hits': len(relevant & teacher_dense),
                'teacher_fusion_relevant_hits': len(relevant & teacher_fusion),
            },
        )

    payload = {
        'config': {
            'candidate_rankings': str(args.candidate_rankings),
            'teacher_rankings': str(args.teacher_rankings),
            'top_k': args.top_k,
        },
        'queries': query_rows,
        'summary': dict(sorted(totals.items())),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
