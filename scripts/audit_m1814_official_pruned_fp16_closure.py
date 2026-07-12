#!/usr/bin/env python3
"""Close the official pruned-fp16 CITADEL posting mechanism."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from audit_m1800_token_routed_payload import build_posting_index
from audit_m1811_citadel_learned_routing import (
    exact_route_control,
    prune_routes,
    routed_query_product,
)
from audit_m1813_citadel_key_traversal import (
    load_cached_pool,
    metric_fidelity,
    percentile,
)
from evaluate_m1812_citadel_full_corpus_beir import (
    evaluate_rankings,
    load_qrels,
    load_rows,
)


SCHEMA = 'm1814_official_pruned_fp16_closure_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='scifact,nfcorpus')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1814] {message}', flush=True)


def conditional_overlap_metrics(
    rankings: Sequence[Sequence[int]],
    target: Sequence[Sequence[int]],
) -> dict[str, float]:
    output = {}
    for depth in (10, 100, 256):
        values = []
        for ranking, expected in zip(rankings, target):
            expected_set = set(expected[:depth])
            if not expected_set:
                values.append(float(not ranking))
                continue
            values.append(
                len(set(ranking[:depth]) & expected_set) / len(expected_set)
            )
        output[f'overlap_at_{depth}'] = statistics.fmean(values)
    return output


def evaluate_dataset(
    dataset: str,
    *,
    data_root: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    root = data_root / dataset
    queries = load_rows(root / 'queries.jsonl')
    documents = load_rows(root / 'documents.jsonl')
    qrels = load_qrels(root / 'quality_qrels.json')
    query_pool = load_cached_pool(cache_dir / dataset / 'queries.npz')
    document_pool = load_cached_pool(cache_dir / dataset / 'documents.npz')
    query_routes = prune_routes(
        query_pool.routes,
        route_topk=1,
        threshold=0.0,
    )
    document_routes = prune_routes(
        document_pool.routes,
        route_topk=5,
        threshold=0.9,
    )
    _index, exact_rankings, _scores, _reads = exact_route_control(
        query_pool,
        document_pool,
        query_routes,
        document_routes,
        query_topk=1,
        document_topk=5,
    )
    exact_quality, _exact_rows = evaluate_rankings(
        exact_rankings,
        [set(ranking) for ranking in exact_rankings],
        queries=queries,
        documents=documents,
        qrels=qrels,
    )

    query_payload = query_pool.token_states
    document_payload = document_pool.token_states
    index = build_posting_index(
        document_payload,
        document_routes,
        route_topk=5,
    )
    read_budget = len(index.token_states) + 1
    rankings = []
    candidates = []
    reads = []
    for query_index in range(len(queries.ids)):
        ranking, candidate_set, read_count, _opened, _scores = (
            routed_query_product(
                query_payload,
                query_pool.token_mask,
                query_routes,
                query_index,
                index,
                query_route_topk=1,
                read_budget=read_budget,
            )
        )
        rankings.append(ranking)
        candidates.append(candidate_set)
        reads.append(read_count)
    quality, query_rows = evaluate_rankings(
        rankings,
        candidates,
        queries=queries,
        documents=documents,
        qrels=qrels,
    )
    bytes_per_posting = 2 * 32 + 8
    byte_values = [value * bytes_per_posting for value in reads]
    overlap = conditional_overlap_metrics(rankings, exact_rankings)
    cost = {
        'decoded_entries_mean': statistics.fmean(reads),
        'decoded_payload_bytes_mean': statistics.fmean(byte_values),
        'decoded_payload_bytes_p95': percentile(byte_values, 0.95),
        'decoded_payload_bytes_max': max(byte_values),
        'index_entries': len(index.token_states),
        'index_bytes_per_document': (
            len(index.token_states) * bytes_per_posting / len(documents.ids)
        ),
        'postings_per_document': len(index.token_states) / len(documents.ids),
        'max_posting_length': max(
            (len(value) for value in index.postings.values()),
            default=0,
        ),
    }
    gate = {
        'overlap': min(overlap.values()) >= 0.999,
        'quality': metric_fidelity(quality, exact_quality, 0.001),
        'query_cost': cost['decoded_payload_bytes_mean'] <= 1024 * 1024,
        'index_cost': cost['index_bytes_per_document'] <= 10 * 1024,
    }
    log(f'completed dataset={dataset} gate={all(gate.values())}')
    return {
        'dataset': dataset,
        'counts': {
            'documents': len(documents.ids),
            'queries': len(queries.ids),
            'exact_results_at_100_mean': statistics.fmean(
                min(len(ranking), 100) for ranking in exact_rankings
            ),
        },
        'exact_quality': exact_quality,
        'quality': quality,
        'overlap_vs_exact': overlap,
        'cost': cost,
        'gate': gate,
        'query_rows': query_rows,
    }


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1814 Official Pruned-FP16 Closure Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Dataset | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | O@100 | '
        'KB/query mean | KB/query p95 | KB/doc |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in summary['datasets']:
        quality = dataset['quality']
        cost = dataset['cost']
        lines.append(
            f"| {dataset['dataset']} | {quality['ndcg_at_10']:.6f} | "
            f"{quality['map_at_100']:.6f} | "
            f"{quality['recall_at_100']:.6f} | "
            f"{quality['mrr_at_20']:.6f} | "
            f"{dataset['overlap_vs_exact']['overlap_at_100']:.6f} | "
            f"{cost['decoded_payload_bytes_mean'] / 1024.0:.2f} | "
            f"{cost['decoded_payload_bytes_p95'] / 1024.0:.2f} | "
            f"{cost['index_bytes_per_document'] / 1024.0:.2f} |"
        )
    lines.extend(
        [
            '',
            'The CLS dense branch is not used.',
            'The checkpoint remains research-only and is not promoted.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    datasets = tuple(
        value.strip() for value in args.datasets.split(',') if value.strip()
    )
    results = [
        evaluate_dataset(
            dataset,
            data_root=args.data_root,
            cache_dir=args.cache_dir,
        )
        for dataset in datasets
    ]
    passed = all(all(row['gate'].values()) for row in results)
    decision = (
        'authorize_learned_key_vector_payload_architecture'
        if passed
        else 'stop_vector_payload_posting_route'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'datasets': datasets,
            'query_topk': 1,
            'document_topk': 5,
            'pruning_threshold': 0.9,
            'payload': 'fp16-32',
            'traversal': 'full_selected_keys',
        },
        'datasets': results,
        'elapsed_seconds': time.monotonic() - started,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(f'decision={decision} output={args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
