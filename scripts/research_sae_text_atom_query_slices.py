#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmark_pg18_quality_matrix import (
    average_precision_at,
    ndcg_at,
    recall_at,
)
from research_sae_common import (
    bm25_rankings,
    dense_rankings,
    load_embedding_records,
    load_latent_records,
    tokenize,
    write_json,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate text-atom retrieval by query behavior slices.',
    )
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--active-run', required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--student-sae-weight', type=float, default=0.75)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def mrr_at(ranked_ids: list[str], qrel: dict[str, float], k: int) -> float:
    for index, doc_id in enumerate(ranked_ids[:k], start=1):
        if qrel.get(doc_id, 0.0) > 0.0:
            return 1.0 / float(index)
    return 0.0


def per_query_metrics(
    ranked_ids: list[str],
    qrel: dict[str, float],
) -> dict[str, float]:
    return {
        'recall@100': recall_at(ranked_ids, qrel, 100) or 0.0,
        'mrr@20': mrr_at(ranked_ids, qrel, 20),
        'ndcg@10': ndcg_at(ranked_ids, qrel, 10) or 0.0,
        'map@100': average_precision_at(ranked_ids, qrel, 100) or 0.0,
    }


def query_slices(
    *,
    query_text: str,
    bm25_recall: float,
    dense_recall: float,
) -> list[str]:
    token_count = len(tokenize(query_text))
    labels = ['all']
    if token_count <= 3:
        labels.append('short_query')
    if token_count >= 8:
        labels.append('long_query')
    if bm25_recall >= dense_recall + 0.2 and bm25_recall > 0.0:
        labels.append('lexical_heavy')
    elif dense_recall >= bm25_recall + 0.2 and dense_recall > 0.0:
        labels.append('semantic_heavy')
    else:
        labels.append('balanced_or_hard')
    return labels


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {
            'queries': 0.0,
            'recall@100': 0.0,
            'mrr@20': 0.0,
            'ndcg@10': 0.0,
            'map@100': 0.0,
        }
    return {
        'queries': float(len(rows)),
        'recall@100': statistics.fmean(row['recall@100'] for row in rows),
        'mrr@20': statistics.fmean(row['mrr@20'] for row in rows),
        'ndcg@10': statistics.fmean(row['ndcg@10'] for row in rows),
        'map@100': statistics.fmean(row['map@100'] for row in rows),
    }


def macro_slices(
    datasets: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    accum: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            'queries': 0.0,
            'recall@100': 0.0,
            'mrr@20': 0.0,
            'ndcg@10': 0.0,
            'map@100': 0.0,
        }
    )
    for result in datasets.values():
        for label, row in result['slices'].items():
            queries = float(row['queries'])
            accum[label]['queries'] += queries
            for metric in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100'):
                accum[label][metric] += queries * float(row[metric])

    for row in accum.values():
        queries = max(1.0, row['queries'])
        for metric in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100'):
            row[metric] /= queries
    return dict(sorted(accum.items()))


def evaluate_dataset(
    *,
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    dataset_dir = args.data_root / dataset
    active_dir = args.eval_dir / args.active_run / dataset
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    qrels = load_json(dataset_dir / 'quality_qrels.json')
    doc_latents = load_latent_records(active_dir / 'student_doc_latents.jsonl')
    query_latents = load_latent_records(
        active_dir / 'student_query_latents.jsonl',
    )

    bm25_rows = bm25_rankings(documents, queries, top_k=args.top_k)
    dense_rows = dense_rankings(documents, queries, top_k=args.top_k)
    bm25_postings, _bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode='plain',
        k1=1.2,
        b=0.75,
    )
    sae_postings, _sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    student_rows = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights={'bm25': args.bm25_weight, 'sae': args.student_sae_weight},
        final_k=args.top_k,
        bm25_mode='plain',
    )['bm25+sae']

    by_slice: dict[str, list[dict[str, float]]] = defaultdict(list)
    queries_by_id = {query.record_id: query for query in queries}
    for query_id, query in queries_by_id.items():
        qrel = qrels.get(query_id, {})
        bm25_ids = [doc_id for doc_id, _score in bm25_rows.get(query_id, [])]
        dense_ids = [doc_id for doc_id, _score in dense_rows.get(query_id, [])]
        student_ids = [
            doc_id for doc_id, _score in student_rows.get(query_id, [])
        ]
        bm25_recall = recall_at(bm25_ids, qrel, 100) or 0.0
        dense_recall = recall_at(dense_ids, qrel, 100) or 0.0
        metrics = per_query_metrics(student_ids, qrel)
        for label in query_slices(
            query_text=query.text,
            bm25_recall=bm25_recall,
            dense_recall=dense_recall,
        ):
            by_slice[label].append(metrics)

    return {
        'dataset': dataset,
        'slices': {
            label: summarize(rows)
            for label, rows in sorted(by_slice.items())
        },
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Text-Atom Query Slice Report',
        '',
        '## Macro Slices',
        '',
        '| Slice | Queries | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, row in payload['macro_slices'].items():
        lines.append(
            f'| `{label}` | {row["queries"]:.0f} | '
            f'{row["recall@100"]:.4f} | {row["mrr@20"]:.4f} | '
            f'{row["ndcg@10"]:.4f} | {row["map@100"]:.4f} |'
        )

    lines.extend(
        [
            '',
            '## Dataset Slices',
            '',
            '| Dataset | Slice | Queries | Recall@100 | MRR@20 | '
            'NDCG@10 | MAP@100 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset, result in payload['datasets'].items():
        for label, row in result['slices'].items():
            lines.append(
                f'| `{dataset}` | `{label}` | {row["queries"]:.0f} | '
                f'{row["recall@100"]:.4f} | {row["mrr@20"]:.4f} | '
                f'{row["ndcg@10"]:.4f} | {row["map@100"]:.4f} |'
            )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = {
        dataset: evaluate_dataset(args=args, dataset=dataset)
        for dataset in args.datasets
    }
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'eval_dir': str(args.eval_dir),
            'active_run': args.active_run,
            'student_sae_weight': args.student_sae_weight,
        },
        'macro_slices': macro_slices(datasets),
        'datasets': datasets,
    }
    write_json(args.output_dir / 'query_slice_report.json', payload)
    render_markdown(payload, args.output_dir / 'query_slice_report.md')
    print(f'wrote query slice report -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
