#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    Ranking,
    evaluate_source,
    load_quality_qrels,
    pct_delta,
    timed_rankings,
)
from research_sae_common import (
    EmbeddingRecord,
    l2_normalize,
    load_embedding_records,
    records_to_matrix,
    tokenize,
    write_json,
)
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
)


DEFAULT_BASE_MATRIX = (
    Path('results')
    / 'sae'
    / 'phase416'
    / 'bm25-vs-sae-current'
    / 'bm25_vs_sae_matrix.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Append BM25+dense to an existing BM25/BM25+SAE matrix.',
    )
    parser.add_argument('--base-matrix', type=Path, default=DEFAULT_BASE_MATRIX)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--dense-weight', type=float, default=1.0)
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    return parser.parse_args()


def bm25_score_map(
    *,
    query: EmbeddingRecord,
    postings: Postings,
    bm25_mode: str,
    title_weight: float,
    body_weight: float,
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for term in set(tokenize(query.text)):
        if bm25_mode == 'plain':
            query_dims = [(term, 1.0)]
        else:
            query_dims = [
                (f'title:{term}', title_weight),
                (f'body:{term}', body_weight),
            ]
        for dim_key, query_weight in query_dims:
            for doc_index, impact in postings.get(('bm25', dim_key), []):
                scores[doc_index] = (
                    scores.get(doc_index, 0.0) + query_weight * impact
                )
    return scores


def bm25_dense_query(
    *,
    doc_ids: Sequence[str],
    query: EmbeddingRecord,
    query_vector: np.ndarray,
    doc_matrix: np.ndarray,
    postings: Postings,
    final_k: int,
    bm25_mode: str,
    bm25_weight: float,
    dense_weight: float,
    title_weight: float,
    body_weight: float,
) -> Ranking:
    bm25_scores = bm25_score_map(
        query=query,
        postings=postings,
        bm25_mode=bm25_mode,
        title_weight=title_weight,
        body_weight=body_weight,
    )
    dense_scores = doc_matrix @ query_vector
    max_bm25 = max(bm25_scores.values(), default=0.0)
    max_dense = max(float(np.max(dense_scores)), 0.0)
    rows: list[tuple[str, float]] = []

    for doc_index, dense_score in enumerate(dense_scores):
        final_score = 0.0
        if max_bm25 > 0.0:
            final_score += (
                bm25_weight * bm25_scores.get(doc_index, 0.0) / max_bm25
            )
        if max_dense > 0.0:
            final_score += (
                dense_weight * max(float(dense_score), 0.0) / max_dense
            )
        if final_score > 0.0:
            rows.append((doc_ids[doc_index], final_score))

    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows[:final_k]


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.data_root / dataset
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    doc_ids = [record.record_id for record in documents]
    doc_matrix = l2_normalize(records_to_matrix(documents))
    query_matrix = l2_normalize(records_to_matrix(queries))
    query_vectors = {
        query.record_id: query_vector
        for query, query_vector in zip(queries, query_matrix)
    }
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )

    rankings, perf = timed_rankings(
        queries,
        lambda query: bm25_dense_query(
            doc_ids=doc_ids,
            query=query,
            query_vector=query_vectors[query.record_id],
            doc_matrix=doc_matrix,
            postings=bm25_postings,
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
            bm25_weight=args.bm25_weight,
            dense_weight=args.dense_weight,
            title_weight=args.title_weight,
            body_weight=args.body_weight,
        ),
        repeat=args.repeat,
        warmup=args.warmup,
    )
    return {
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(row) for row in quality_qrels.values()),
        },
        'index': {
            'bm25': bm25_stats,
            'dense': {
                'dimensions': int(doc_matrix.shape[1]),
                'documents': int(doc_matrix.shape[0]),
            },
        },
        'performance': perf,
        'accuracy': evaluate_source(
            rankings=rankings,
            queries=queries,
            quality_qrels=quality_qrels,
            top_k=args.top_k,
        ),
    }


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def aggregate(results: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {'performance': {}, 'accuracy': {}}
    for source in ['bm25', 'bm25_dense', 'bm25_sae']:
        output['performance'][source] = {
            metric: mean([
                result['performance'][source][metric]
                for result in results.values()
            ])
            for metric in ['mean_ms', 'median_ms', 'p95_ms', 'max_ms', 'qps']
        }
        output['accuracy'][source] = {
            'recall_at_20': mean([
                result['accuracy'][source]['research']['recall_at_20']
                for result in results.values()
            ]),
            'recall_at_100': mean([
                result['accuracy'][source]['research']['recall_at_100']
                for result in results.values()
            ]),
            'mrr_at_20': mean([
                result['accuracy'][source]['research']['mrr_at_20']
                for result in results.values()
            ]),
            'ndcg_at_10': mean([
                result['accuracy'][source]['quality']['ndcg@10']
                for result in results.values()
            ]),
            'map_at_100': mean([
                result['accuracy'][source]['quality']['map@100']
                for result in results.values()
            ]),
        }
    return output


def source_label(source: str) -> str:
    if source == 'bm25':
        return 'BM25'
    if source == 'bm25_dense':
        return 'BM25+dense'
    if source == 'bm25_sae':
        return 'BM25+SAE'
    return source


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    sources = ['bm25', 'bm25_dense', 'bm25_sae']
    lines = [
        '# BM25 vs BM25+dense vs BM25+SAE Matrix Report',
        '',
        '## Configuration',
        '',
        f"- `base_matrix`: `{payload['config']['base_matrix']}`",
        f"- `data_root`: `{payload['config']['data_root']}`",
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `top_k`: `{payload['config']['top_k']}`",
        f"- `repeat`: `{payload['config']['repeat']}`",
        f"- `warmup`: `{payload['config']['warmup']}`",
        f"- `bm25_weight`: `{payload['config']['bm25_weight']}`",
        f"- `dense_weight`: `{payload['config']['dense_weight']}`",
        f"- `sae_weight`: `{payload['config'].get('sae_weight')}`",
        '',
        '## Query Performance Matrix',
        '',
        '| Dataset | Source | Mean ms | Median ms | P95 ms | Max ms | QPS |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        for source in sources:
            perf = result['performance'][source]
            lines.append(
                f"| `{dataset}` | `{source_label(source)}` | "
                f"{perf['mean_ms']:.4f} | {perf['median_ms']:.4f} | "
                f"{perf['p95_ms']:.4f} | {perf['max_ms']:.4f} | "
                f"{perf['qps']:.1f} |"
            )
    for source in sources:
        perf = payload['summary']['performance'][source]
        lines.append(
            f"| `mean` | `{source_label(source)}` | "
            f"{perf['mean_ms']:.4f} | {perf['median_ms']:.4f} | "
            f"{perf['p95_ms']:.4f} | {perf['max_ms']:.4f} | "
            f"{perf['qps']:.1f} |"
        )

    lines.extend([
        '',
        '## Recall And Ranking Matrix',
        '',
        '| Dataset | Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['results'].items():
        for source in sources:
            research = result['accuracy'][source]['research']
            quality = result['accuracy'][source]['quality']
            lines.append(
                f"| `{dataset}` | `{source_label(source)}` | "
                f"{research['recall_at_20']:.4f} | "
                f"{research['recall_at_100']:.4f} | "
                f"{research['mrr_at_20']:.4f} | "
                f"{quality['ndcg@10']:.4f} | "
                f"{quality['map@100']:.4f} |"
            )
    for source in sources:
        metrics = payload['summary']['accuracy'][source]
        lines.append(
            f"| `mean` | `{source_label(source)}` | "
            f"{metrics['recall_at_20']:.4f} | "
            f"{metrics['recall_at_100']:.4f} | "
            f"{metrics['mrr_at_20']:.4f} | "
            f"{metrics['ndcg_at_10']:.4f} | "
            f"{metrics['map_at_100']:.4f} |"
        )

    bm25 = payload['summary']['accuracy']['bm25']
    dense = payload['summary']['accuracy']['bm25_dense']
    sae = payload['summary']['accuracy']['bm25_sae']
    lines.extend([
        '',
        '## Mean Quality Delta vs BM25',
        '',
        '| Metric | BM25+dense | BM25+SAE |',
        '| --- | ---: | ---: |',
    ])
    for key in [
        'recall_at_20',
        'recall_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'map_at_100',
    ]:
        lines.append(
            f"| `{key}` | {dense[key] - bm25[key]:+.4f} | "
            f"{sae[key] - bm25[key]:+.4f} |"
        )

    bm25_perf = payload['summary']['performance']['bm25']
    dense_perf = payload['summary']['performance']['bm25_dense']
    sae_perf = payload['summary']['performance']['bm25_sae']
    lines.extend([
        '',
        '## Mean Performance Delta vs BM25',
        '',
        '| Source | Mean ms | Delta |',
        '| --- | ---: | ---: |',
        f"| `BM25+dense` | {dense_perf['mean_ms']:.4f} | "
        f"{pct_delta(dense_perf['mean_ms'], bm25_perf['mean_ms']):+.1f}% |",
        f"| `BM25+SAE` | {sae_perf['mean_ms']:.4f} | "
        f"{pct_delta(sae_perf['mean_ms'], bm25_perf['mean_ms']):+.1f}% |",
    ])
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    base = json.loads(args.base_matrix.read_text(encoding='utf-8'))
    payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'base_matrix': str(args.base_matrix),
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'top_k': args.top_k,
            'repeat': args.repeat,
            'warmup': args.warmup,
            'bm25_mode': args.bm25_mode,
            'bm25_weight': args.bm25_weight,
            'dense_weight': args.dense_weight,
            'sae_weight': base.get('config', {}).get('sae_weight'),
        },
        'results': {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        print(f'[{dataset}] BM25+dense start', flush=True)
        dense_result = run_dataset(dataset, args)
        base_result = base['results'][dataset]
        payload['results'][dataset] = {
            'stats': base_result['stats'],
            'index': {
                'bm25': base_result['index']['bm25'],
                'dense': dense_result['index']['dense'],
                'sae': base_result['index']['sae'],
            },
            'performance': {
                'bm25': base_result['performance']['bm25'],
                'bm25_dense': dense_result['performance'],
                'bm25_sae': base_result['performance']['bm25_sae'],
            },
            'accuracy': {
                'bm25': base_result['accuracy']['bm25'],
                'bm25_dense': dense_result['accuracy'],
                'bm25_sae': base_result['accuracy']['bm25_sae'],
            },
        }
        payload['summary'] = aggregate(payload['results'])
        write_json(args.output_dir / 'bm25_dense_sae_matrix.json', payload)
        render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote three-way matrix -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
