#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import (
    LatentRecord,
    bm25_rankings,
    dense_rankings,
    ensure_dir,
    load_embedding_records,
    load_latent_records,
    write_json,
    write_jsonl,
)
from research_sae_text_atom_train import DEFAULT_DATA_ROOT, DEFAULT_DATASETS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build teacher artifacts for text-to-atoms training.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('results') / 'sae' / 'text-atoms' / 'teacher-dataset',
    )
    parser.add_argument('--teacher-run', default='sae_8192_64')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--hard-negative-k', type=int, default=50)
    return parser.parse_args()


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_rankings(
    path: Path,
    rankings: dict[str, list[tuple[str, float]]],
) -> int:
    return write_jsonl(
        path,
        (
            {
                'query_id': query_id,
                'ranking': [
                    {'id': doc_id, 'score': score}
                    for doc_id, score in rows
                ],
            }
            for query_id, rows in rankings.items()
        ),
    )


def hard_negatives_from_bm25(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
    limit: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for query_id, ranking in rankings.items():
        relevant = set(qrels.get(query_id, {}))
        negatives = [
            {'id': doc_id, 'score': score}
            for doc_id, score in ranking
            if doc_id not in relevant
        ][:limit]
        rows.append(
            {
                'query_id': query_id,
                'hard_negatives': negatives,
            }
        )
    return rows


def atom_stats(
    *,
    doc_latents: Sequence[LatentRecord],
    query_latents: Sequence[LatentRecord],
) -> dict[str, Any]:
    doc_df: Counter[int] = Counter()
    query_df: Counter[int] = Counter()
    doc_weights: dict[int, list[float]] = defaultdict(list)
    query_weights: dict[int, list[float]] = defaultdict(list)

    for record in doc_latents:
        for dim, weight in zip(record.dimensions, record.weights):
            doc_df[int(dim)] += 1
            doc_weights[int(dim)].append(float(weight))
    for record in query_latents:
        for dim, weight in zip(record.dimensions, record.weights):
            query_df[int(dim)] += 1
            query_weights[int(dim)].append(float(weight))

    doc_count = max(1, len(doc_latents))
    query_count = max(1, len(query_latents))
    dims = sorted(set(doc_df) | set(query_df))
    rows = []
    for dim in dims:
        dweights = doc_weights.get(dim, [])
        qweights = query_weights.get(dim, [])
        rows.append(
            {
                'dimension': dim,
                'doc_df': int(doc_df.get(dim, 0)),
                'doc_df_ratio': float(doc_df.get(dim, 0) / doc_count),
                'query_df': int(query_df.get(dim, 0)),
                'query_df_ratio': float(query_df.get(dim, 0) / query_count),
                'doc_weight_mean': (
                    statistics.fmean(dweights)
                    if dweights
                    else 0.0
                ),
                'query_weight_mean': (
                    statistics.fmean(qweights)
                    if qweights
                    else 0.0
                ),
            }
        )
    rows.sort(key=lambda row: (-row['doc_df'], row['dimension']))
    return {
        'doc_records': len(doc_latents),
        'query_records': len(query_latents),
        'unique_dimensions': len(dims),
        'top_doc_df': rows[:50],
        'top_query_df': sorted(
            rows,
            key=lambda row: (-row['query_df'], row['dimension']),
        )[:50],
        'all_dimensions': rows,
    }


def build_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    source_dir = args.data_root / dataset
    teacher_dir = source_dir / args.teacher_run
    output_dir = args.output_dir / dataset
    ensure_dir(output_dir)

    documents = load_embedding_records(source_dir / 'documents.jsonl')
    queries = load_embedding_records(source_dir / 'queries.jsonl')
    qrels = load_quality_qrels(source_dir / 'quality_qrels.json')
    doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(teacher_dir / 'query_latents.jsonl')

    dense = dense_rankings(documents, queries, top_k=args.top_k)
    bm25 = bm25_rankings(documents, queries, top_k=args.top_k)
    hard_negatives = hard_negatives_from_bm25(
        rankings=bm25,
        qrels=qrels,
        limit=args.hard_negative_k,
    )
    stats = atom_stats(
        doc_latents=doc_latents,
        query_latents=query_latents,
    )

    write_rankings(output_dir / 'dense_teacher_topk.jsonl', dense)
    write_rankings(output_dir / 'bm25_topk.jsonl', bm25)
    write_jsonl(output_dir / 'bm25_hard_negatives.jsonl', hard_negatives)
    write_json(output_dir / 'atom_stats.json', stats)
    manifest = {
        'dataset': dataset,
        'source_dir': str(source_dir),
        'teacher_run': args.teacher_run,
        'documents': len(documents),
        'queries': len(queries),
        'qrels': sum(len(row) for row in qrels.values()),
        'top_k': args.top_k,
        'hard_negative_k': args.hard_negative_k,
        'paths': {
            'dense_teacher_topk': str(output_dir / 'dense_teacher_topk.jsonl'),
            'bm25_topk': str(output_dir / 'bm25_topk.jsonl'),
            'bm25_hard_negatives': str(
                output_dir / 'bm25_hard_negatives.jsonl'
            ),
            'atom_stats': str(output_dir / 'atom_stats.json'),
        },
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(output_dir / 'manifest.json', manifest)
    return manifest


def render_summary(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# Text-To-Atoms Teacher Dataset',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `teacher_run`: `{payload['teacher_run']}`",
        f"- `datasets`: `{', '.join(payload['datasets'])}`",
        '',
        '| Dataset | Docs | Queries | Qrels | Seconds |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['results'].items():
        lines.append(
            f'| `{dataset}` | {row["documents"]} | {row["queries"]} | '
            f'{row["qrels"]} | {row["elapsed_seconds"]:.3f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    results = {
        dataset: build_dataset(dataset, args)
        for dataset in args.datasets
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'data_root': str(args.data_root),
        'teacher_run': args.teacher_run,
        'datasets': args.datasets,
        'results': results,
    }
    write_json(args.output_dir / 'teacher_dataset_manifest.json', payload)
    render_summary(payload, args.output_dir / 'summary.md')
    print(f'wrote teacher dataset -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
