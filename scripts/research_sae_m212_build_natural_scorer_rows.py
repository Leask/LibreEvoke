#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build natural source-scorer rows from official rankings.',
    )
    parser.add_argument('--rankings', type=Path, action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument(
        '--candidate-sources',
        default='bm25,sae,bm25_sae_score_fusion',
    )
    parser.add_argument(
        '--eval-dataset',
        action='append',
        default=[],
        help=(
            'Dataset name to hold out entirely for eval. May be repeated. '
            'When set, eval-modulus is ignored.'
        ),
    )
    parser.add_argument('--eval-modulus', type=int, default=5)
    parser.add_argument('--eval-remainder', type=int, default=0)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def hash_split(value: str, *, modulus: int, remainder: int) -> str:
    digest = hashlib.sha1(value.encode('utf-8')).hexdigest()
    bucket = int(digest[:12], 16) % max(1, modulus)
    return 'eval' if bucket == remainder else 'train'


def append_unique(
    output: list[str],
    seen: set[str],
    ranking: Sequence[Sequence[Any]],
    *,
    limit: int,
) -> None:
    for item in ranking:
        if len(output) >= limit:
            return
        doc_id = str(item[0])
        if doc_id not in seen:
            seen.add(doc_id)
            output.append(doc_id)


def score_map(values: Sequence[Sequence[Any]]) -> dict[str, float]:
    output: dict[str, float] = {}
    for item in values:
        output.setdefault(str(item[0]), float(item[1]))
    return output


def rank_map(values: Sequence[Sequence[Any]]) -> dict[str, int]:
    output: dict[str, int] = {}
    for rank, item in enumerate(values, start=1):
        output.setdefault(str(item[0]), rank)
    return output


def build_row(
    row: dict[str, Any],
    *,
    dataset: str,
    candidate_sources: Sequence[str],
    candidate_k: int,
) -> dict[str, Any]:
    candidates: list[str] = []
    seen: set[str] = set()
    for source in candidate_sources:
        append_unique(
            candidates,
            seen,
            row.get(source) or [],
            limit=candidate_k,
        )
    relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
    bm25_scores = score_map(row.get('bm25') or [])
    dense_scores = score_map(row.get('dense') or [])
    sae_scores = score_map(row.get('sae') or [])
    bm25_sae_scores = score_map(row.get('bm25_sae_score_fusion') or [])
    bm25_ranks = rank_map(row.get('bm25') or [])
    dense_ranks = rank_map(row.get('dense') or [])
    sae_ranks = rank_map(row.get('sae') or [])
    bm25_sae_ranks = rank_map(row.get('bm25_sae_score_fusion') or [])
    labels = [1.0 if doc_id in relevant else 0.0 for doc_id in candidates]
    return {
        'bm25_ranks': [bm25_ranks.get(doc_id, 0) for doc_id in candidates],
        'bm25_sae_ranks': [
            bm25_sae_ranks.get(doc_id, 0) for doc_id in candidates
        ],
        'bm25_sae_scores': [
            bm25_sae_scores.get(doc_id, 0.0) for doc_id in candidates
        ],
        'bm25_scores': [
            bm25_scores.get(doc_id, 0.0) for doc_id in candidates
        ],
        'candidate_doc_ids': candidates,
        'dense_ranks': [dense_ranks.get(doc_id, 0) for doc_id in candidates],
        'dense_scores': [
            dense_scores.get(doc_id, 0.0) for doc_id in candidates
        ],
        'id': f'm212-natural:{dataset}:{row.get("query_id")}',
        'labels': labels,
        'query_id': str(row.get('query_id')),
        'row_category': (
            'native_positive'
            if any(labels)
            else 'native_miss'
        ),
        'row_weight': 1.0,
        'sae_ranks': [sae_ranks.get(doc_id, 0) for doc_id in candidates],
        'sae_source_scores': [
            sae_scores.get(doc_id, 0.0) for doc_id in candidates
        ],
        'source_family': dataset,
    }


def write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    return len(rows)


def main() -> int:
    args = parse_args()
    sources = [
        value.strip()
        for value in args.candidate_sources.split(',')
        if value.strip()
    ]
    splits: dict[str, list[dict[str, Any]]] = {'eval': [], 'train': []}
    summary: dict[str, Any] = {
        'candidate_k': args.candidate_k,
        'candidate_sources': sources,
        'datasets': {},
        'eval_datasets': sorted(set(args.eval_dataset)),
        'eval_modulus': args.eval_modulus,
        'eval_remainder': args.eval_remainder,
    }
    eval_datasets = {str(value) for value in args.eval_dataset}
    for path in args.rankings:
        dataset = path.parent.parent.name
        rows = read_jsonl(path)
        built = 0
        positives = 0
        for source_row in rows:
            query_id = str(source_row.get('query_id'))
            row = build_row(
                source_row,
                dataset=dataset,
                candidate_sources=sources,
                candidate_k=args.candidate_k,
            )
            if eval_datasets:
                split = 'eval' if dataset in eval_datasets else 'train'
            else:
                split = hash_split(
                    f'{dataset}:{query_id}',
                    modulus=args.eval_modulus,
                    remainder=args.eval_remainder,
                )
            row['split'] = split
            splits[split].append(row)
            built += 1
            if any(float(value) > 0.0 for value in row['labels']):
                positives += 1
        summary['datasets'][dataset] = {
            'positive_rows': positives,
            'rankings': str(path),
            'rows': built,
        }
    for split, rows in splits.items():
        written = write_rows(
            args.output_root / split / 'candidate_rows.jsonl',
            rows,
        )
        summary[f'{split}_rows'] = written
        summary[f'{split}_positive_rows'] = sum(
            1 for row in rows
            if any(float(value) > 0.0 for value in row['labels'])
        )
    write_json(args.output_root / 'natural_scorer_rows_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
