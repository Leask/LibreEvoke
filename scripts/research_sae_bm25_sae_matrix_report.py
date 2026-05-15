#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    tokenize,
    write_json,
)
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
    build_sae_postings,
    scan_query,
)


DEFAULT_DATA_ROOT = Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_quality_matrix'
DEFAULT_DATASETS = ['scifact', 'scidocs', 'nfcorpus', 'arguana', 'fiqa']


Ranking = list[tuple[str, float]]
Rankings = dict[str, Ranking]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare BM25 and BM25+SAE quality/query-cost matrices.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    return parser.parse_args()


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(round((pct / 100.0) * (len(ordered) - 1)))),
    )
    return ordered[index]


def summarize_latencies(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {
            'mean_ms': 0.0,
            'median_ms': 0.0,
            'p95_ms': 0.0,
            'max_ms': 0.0,
            'qps': 0.0,
        }
    mean_ms = statistics.fmean(values)
    return {
        'mean_ms': mean_ms,
        'median_ms': statistics.median(values),
        'p95_ms': percentile(values, 95.0),
        'max_ms': max(values),
        'qps': 1000.0 / mean_ms if mean_ms > 0.0 else 0.0,
    }


def bm25_query(
    *,
    doc_ids: Sequence[str],
    query: EmbeddingRecord,
    postings: Postings,
    final_k: int,
    bm25_mode: str,
    title_weight: float,
    body_weight: float,
) -> Ranking:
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

    rows = [
        (doc_ids[doc_index], score)
        for doc_index, score in scores.items()
        if score > 0.0
    ]
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows[:final_k]


def timed_rankings(
    queries: Sequence[EmbeddingRecord],
    runner: Callable[[EmbeddingRecord], Ranking],
    *,
    repeat: int,
    warmup: int,
) -> tuple[Rankings, dict[str, float]]:
    for _ in range(max(0, warmup)):
        for query in queries:
            runner(query)

    latencies: list[float] = []
    rankings: Rankings = {}
    for _ in range(max(1, repeat)):
        for query in queries:
            started = time.perf_counter()
            rows = runner(query)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies.append(elapsed_ms)
            rankings[query.record_id] = rows
    return rankings, summarize_latencies(latencies)


def evaluate_source(
    *,
    rankings: Rankings,
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
    top_k: int,
) -> dict[str, Any]:
    query_ids = [query.record_id for query in queries]
    set_qrels = qrels_from_queries(queries)
    quality = quality_metrics(rankings, query_ids, quality_qrels)
    research = evaluate_rankings(rankings, set_qrels, ks=(20, top_k))
    return {
        'quality': quality['metrics'],
        'research': research,
    }


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.data_root / dataset
    run_dir = dataset_dir / args.run_name
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(run_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(run_dir / 'query_latents.jsonl')
    quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    query_latents_by_id = {
        latent.record_id: latent
        for latent in query_latents
    }
    doc_ids = [record.record_id for record in documents]

    build_started = time.perf_counter()
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    all_postings: Postings = {}
    all_postings.update(bm25_postings)
    all_postings.update(sae_postings)
    build_seconds = time.perf_counter() - build_started

    bm25_rankings, bm25_perf = timed_rankings(
        queries,
        lambda query: bm25_query(
            doc_ids=doc_ids,
            query=query,
            postings=bm25_postings,
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
            title_weight=args.title_weight,
            body_weight=args.body_weight,
        ),
        repeat=args.repeat,
        warmup=args.warmup,
    )

    def bm25_sae_runner(query: EmbeddingRecord) -> Ranking:
        query_latent = query_latents_by_id[query.record_id]
        return scan_query(
            documents=documents,
            query=query,
            query_latent=query_latent,
            postings=all_postings,
            combos=(('bm25', 'sae'),),
            weights={'bm25': args.bm25_weight, 'sae': args.sae_weight},
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
            title_weight=args.title_weight,
            body_weight=args.body_weight,
        )['bm25+sae']

    bm25_sae_rankings, bm25_sae_perf = timed_rankings(
        queries,
        bm25_sae_runner,
        repeat=args.repeat,
        warmup=args.warmup,
    )

    return {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(row) for row in quality_qrels.values()),
            'build_seconds': build_seconds,
        },
        'index': {
            'bm25': bm25_stats,
            'sae': sae_stats,
        },
        'performance': {
            'bm25': bm25_perf,
            'bm25_sae': bm25_sae_perf,
        },
        'accuracy': {
            'bm25': evaluate_source(
                rankings=bm25_rankings,
                queries=queries,
                quality_qrels=quality_qrels,
                top_k=args.top_k,
            ),
            'bm25_sae': evaluate_source(
                rankings=bm25_sae_rankings,
                queries=queries,
                quality_qrels=quality_qrels,
                top_k=args.top_k,
            ),
        },
    }


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def aggregate(results: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {'performance': {}, 'accuracy': {}}
    for source in ['bm25', 'bm25_sae']:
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


def pct_delta(new: float, old: float) -> float:
    return ((new - old) / old * 100.0) if old else 0.0


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# BM25 vs BM25+SAE Matrix Report',
        '',
        '## Configuration',
        '',
        f"- `data_root`: `{payload['config']['data_root']}`",
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `top_k`: `{payload['config']['top_k']}`",
        f"- `repeat`: `{payload['config']['repeat']}`",
        f"- `warmup`: `{payload['config']['warmup']}`",
        f"- `score_mode`: `{payload['config']['score_mode']}`",
        f"- `bm25_weight`: `{payload['config']['bm25_weight']}`",
        f"- `sae_weight`: `{payload['config']['sae_weight']}`",
        '',
        '## Query Performance Matrix',
        '',
        '| Dataset | Docs | Queries | BM25 mean ms | BM25 p95 ms | BM25 QPS | BM25+SAE mean ms | BM25+SAE p95 ms | BM25+SAE QPS | Mean ms delta |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        stats = result['stats']
        bm25 = result['performance']['bm25']
        hybrid = result['performance']['bm25_sae']
        lines.append(
            f"| `{dataset}` | {stats['documents']} | {stats['queries']} | "
            f"{bm25['mean_ms']:.4f} | {bm25['p95_ms']:.4f} | "
            f"{bm25['qps']:.1f} | {hybrid['mean_ms']:.4f} | "
            f"{hybrid['p95_ms']:.4f} | {hybrid['qps']:.1f} | "
            f"{pct_delta(hybrid['mean_ms'], bm25['mean_ms']):+.1f}% |"
        )
    bm25 = payload['summary']['performance']['bm25']
    hybrid = payload['summary']['performance']['bm25_sae']
    lines.append(
        f"| `mean` | - | - | {bm25['mean_ms']:.4f} | "
        f"{bm25['p95_ms']:.4f} | {bm25['qps']:.1f} | "
        f"{hybrid['mean_ms']:.4f} | {hybrid['p95_ms']:.4f} | "
        f"{hybrid['qps']:.1f} | "
        f"{pct_delta(hybrid['mean_ms'], bm25['mean_ms']):+.1f}% |"
    )
    lines.extend([
        '',
        '## Recall And Ranking Matrix',
        '',
        '| Dataset | Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['results'].items():
        for source in ['bm25', 'bm25_sae']:
            research = result['accuracy'][source]['research']
            quality = result['accuracy'][source]['quality']
            source_name = 'BM25' if source == 'bm25' else 'BM25+SAE'
            lines.append(
                f"| `{dataset}` | `{source_name}` | "
                f"{research['recall_at_20']:.4f} | "
                f"{research['recall_at_100']:.4f} | "
                f"{research['mrr_at_20']:.4f} | "
                f"{quality['ndcg@10']:.4f} | "
                f"{quality['map@100']:.4f} |"
            )
    for source in ['bm25', 'bm25_sae']:
        metrics = payload['summary']['accuracy'][source]
        source_name = 'BM25' if source == 'bm25' else 'BM25+SAE'
        lines.append(
            f"| `mean` | `{source_name}` | "
            f"{metrics['recall_at_20']:.4f} | "
            f"{metrics['recall_at_100']:.4f} | "
            f"{metrics['mrr_at_20']:.4f} | "
            f"{metrics['ndcg_at_10']:.4f} | "
            f"{metrics['map_at_100']:.4f} |"
        )
    bm25_acc = payload['summary']['accuracy']['bm25']
    hybrid_acc = payload['summary']['accuracy']['bm25_sae']
    lines.extend([
        '',
        '## Mean Delta',
        '',
        '| Metric | BM25 | BM25+SAE | Delta |',
        '| --- | ---: | ---: | ---: |',
    ])
    for key in [
        'recall_at_20',
        'recall_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'map_at_100',
    ]:
        lines.append(
            f"| `{key}` | {bm25_acc[key]:.4f} | "
            f"{hybrid_acc[key]:.4f} | "
            f"{hybrid_acc[key] - bm25_acc[key]:+.4f} |"
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'top_k': args.top_k,
            'repeat': args.repeat,
            'warmup': args.warmup,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'bm25_weight': args.bm25_weight,
            'sae_weight': args.sae_weight,
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] start', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        payload['summary'] = aggregate(payload['results'])
        write_json(args.output_dir / 'bm25_vs_sae_matrix.json', payload)
        render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote BM25 vs BM25+SAE matrix -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
