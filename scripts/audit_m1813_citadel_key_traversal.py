#!/usr/bin/env python3
"""Audit full and impact-ordered CITADEL posting traversal."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from audit_m1800_token_routed_payload import (
    PostingIndex,
    TokenRoutes,
    build_posting_index,
    quantize_dequantize,
)
from audit_m1811_citadel_learned_routing import (
    CITADELPool,
    exact_route_control,
    overlap_metrics,
    prune_routes,
    routed_query_product,
)
from evaluate_m1812_citadel_full_corpus_beir import (
    evaluate_rankings,
    load_qrels,
    load_rows,
)


SCHEMA = 'm1813_citadel_key_traversal_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='scifact,nfcorpus')
    parser.add_argument('--read-budget-ratio', type=float, default=1.0)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1813] {message}', flush=True)


def load_cached_pool(path: Path) -> CITADELPool:
    manifest_path = path.with_suffix('.manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'm1811_citadel_learned_routing_v1_cache_v1':
        raise ValueError(f'{path}: cache schema mismatch')
    payload = np.load(path, allow_pickle=False)
    return CITADELPool(
        token_states=payload['token_states'],
        token_mask=payload['token_mask'],
        cls_states=payload['cls_states'],
        route_keys=payload['route_keys'],
        route_weights=payload['route_weights'],
    )


def impact_ordered_index(index: PostingIndex) -> PostingIndex:
    postings = {}
    for key, values in index.postings.items():
        weights = index.token_weights[values]
        order = np.argsort(-weights, kind='stable')
        postings[key] = values[order]
    return PostingIndex(
        token_states=index.token_states,
        token_documents=index.token_documents,
        token_weights=index.token_weights,
        postings=postings,
        document_count=index.document_count,
        valid_token_count=index.valid_token_count,
        routes_per_token=index.routes_per_token,
    )


def routed_query_impact_prefix(
    query_states: np.ndarray,
    query_mask: np.ndarray,
    query_routes: TokenRoutes,
    query_index: int,
    index: PostingIndex,
    *,
    query_route_topk: int,
    read_budget: int,
) -> tuple[list[int], set[int], int]:
    token_scores: list[dict[int, float]] = []
    probes = []
    for token in np.flatnonzero(query_mask[query_index]).tolist():
        token_scores.append({})
        local = len(token_scores) - 1
        for route_index in range(query_route_topk):
            key = int(query_routes.keys[query_index, token, route_index])
            if key < 0:
                continue
            query_weight = float(
                query_routes.weights[query_index, token, route_index]
            )
            posting = index.postings.get(key)
            if posting is None:
                continue
            utility = query_weight / math.sqrt(max(len(posting), 1))
            probes.append((utility, local, token, key, query_weight))
    probes.sort(key=lambda row: (-row[0], row[3], row[1]))
    reads = 0
    candidates: set[int] = set()
    query_values = query_states[query_index]
    for _utility, local, token, key, query_weight in probes:
        remaining = read_budget - reads
        if remaining <= 0:
            break
        posting = index.postings[key][:remaining]
        if not len(posting):
            continue
        document_ids = index.token_documents[posting]
        dots = index.token_states[posting] @ query_values[token]
        dots *= query_weight * index.token_weights[posting]
        dots = np.maximum(dots, 0.0)
        best = token_scores[local]
        for document, score in zip(document_ids.tolist(), dots.tolist()):
            document = int(document)
            best[document] = max(best.get(document, 0.0), float(score))
            candidates.add(document)
        reads += len(posting)
    scores: dict[int, float] = defaultdict(float)
    for values in token_scores:
        for document, value in values.items():
            scores[document] += value
    ranking = [
        document
        for document, _score in sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:256]
    ]
    return ranking, candidates, reads


def percentile(values: Sequence[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile))


def metric_fidelity(
    actual: dict[str, float],
    expected: dict[str, float],
    tolerance: float,
) -> bool:
    return all(
        actual[name] >= expected[name] - tolerance
        for name in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20')
    )


def evaluate_dataset(
    dataset: str,
    *,
    data_root: Path,
    cache_dir: Path,
    read_budget_ratio: float,
) -> dict[str, Any]:
    root = data_root / dataset
    queries = load_rows(root / 'queries.jsonl')
    documents = load_rows(root / 'documents.jsonl')
    qrels = load_qrels(root / 'quality_qrels.json')
    query_pool = load_cached_pool(cache_dir / dataset / 'queries.npz')
    document_pool = load_cached_pool(cache_dir / dataset / 'documents.npz')
    if len(queries.ids) != len(query_pool.token_states):
        raise ValueError(f'{dataset}: query cache count mismatch')
    if len(documents.ids) != len(document_pool.token_states):
        raise ValueError(f'{dataset}: document cache count mismatch')

    query_routes = prune_routes(
        query_pool.routes,
        route_topk=1,
        threshold=0.0,
    )
    document_routes = prune_routes(
        document_pool.routes,
        route_topk=5,
        threshold=0.5,
    )
    _float_index, exact_rankings, _exact_scores, _exact_reads = (
        exact_route_control(
            query_pool,
            document_pool,
            query_routes,
            document_routes,
            query_topk=1,
            document_topk=5,
        )
    )
    exact_quality, _ = evaluate_rankings(
        exact_rankings,
        [set(ranking) for ranking in exact_rankings],
        queries=queries,
        documents=documents,
        qrels=qrels,
    )

    query_payload, _ = quantize_dequantize(query_pool.token_states)
    document_payload, bytes_per_vector = quantize_dequantize(
        document_pool.token_states
    )
    index = build_posting_index(
        document_payload,
        document_routes,
        route_topk=5,
    )
    impact_index = impact_ordered_index(index)
    bounded_budget = max(1, int(read_budget_ratio * len(documents.ids)))
    full_budget = len(index.token_states) + 1
    variants = {
        'full': {
            'rankings': [],
            'candidates': [],
            'reads': [],
        },
        'whole_list_cap': {
            'rankings': [],
            'candidates': [],
            'reads': [],
        },
        'impact_prefix_cap': {
            'rankings': [],
            'candidates': [],
            'reads': [],
        },
    }
    for query_index in range(len(queries.ids)):
        for name, budget in (
            ('full', full_budget),
            ('whole_list_cap', bounded_budget),
        ):
            ranking, candidates, reads, _opened, _scores = (
                routed_query_product(
                    query_payload,
                    query_pool.token_mask,
                    query_routes,
                    query_index,
                    index,
                    query_route_topk=1,
                    read_budget=budget,
                )
            )
            variants[name]['rankings'].append(ranking)
            variants[name]['candidates'].append(candidates)
            variants[name]['reads'].append(reads)
        ranking, candidates, reads = routed_query_impact_prefix(
            query_payload,
            query_pool.token_mask,
            query_routes,
            query_index,
            impact_index,
            query_route_topk=1,
            read_budget=bounded_budget,
        )
        variants['impact_prefix_cap']['rankings'].append(ranking)
        variants['impact_prefix_cap']['candidates'].append(candidates)
        variants['impact_prefix_cap']['reads'].append(reads)

    bytes_per_posting = bytes_per_vector + 8
    output = {}
    for name, values in variants.items():
        quality, query_rows = evaluate_rankings(
            values['rankings'],
            values['candidates'],
            queries=queries,
            documents=documents,
            qrels=qrels,
        )
        byte_values = [value * bytes_per_posting for value in values['reads']]
        output[name] = {
            'quality': quality,
            'overlap_vs_exact': overlap_metrics(
                values['rankings'],
                exact_rankings,
            ),
            'cost': {
                'decoded_entries_mean': statistics.fmean(values['reads']),
                'decoded_payload_bytes_mean': statistics.fmean(byte_values),
                'decoded_payload_bytes_p95': percentile(byte_values, 0.95),
                'decoded_payload_bytes_max': max(byte_values),
            },
            'query_rows': query_rows,
        }
    index_bytes_per_document = (
        len(index.token_states) * bytes_per_posting / len(documents.ids)
    )
    log(f'completed dataset={dataset}')
    return {
        'dataset': dataset,
        'counts': {
            'documents': len(documents.ids),
            'queries': len(queries.ids),
            'index_entries': len(index.token_states),
        },
        'exact_quality': exact_quality,
        'index': {
            'bytes_per_document': index_bytes_per_document,
            'postings_per_document': len(index.token_states) / len(documents.ids),
            'max_posting_length': max(
                (len(value) for value in index.postings.values()),
                default=0,
            ),
        },
        'variants': output,
    }


def evaluate_gates(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    full_rows = []
    impact_rows = []
    for dataset in datasets:
        exact = dataset['exact_quality']
        full = dataset['variants']['full']
        impact = dataset['variants']['impact_prefix_cap']
        index_ok = dataset['index']['bytes_per_document'] <= 10 * 1024
        full_rows.append(
            {
                'dataset': dataset['dataset'],
                'overlap': full['overlap_vs_exact']['overlap_at_100'] >= 0.95,
                'quality': metric_fidelity(full['quality'], exact, 0.01),
                'query_cost': (
                    full['cost']['decoded_payload_bytes_mean'] <= 1024 * 1024
                ),
                'index_cost': index_ok,
            }
        )
        impact_rows.append(
            {
                'dataset': dataset['dataset'],
                'overlap': (
                    impact['overlap_vs_exact']['overlap_at_100'] >= 0.90
                ),
                'quality': metric_fidelity(impact['quality'], exact, 0.02),
                'query_cost': (
                    impact['cost']['decoded_payload_bytes_mean'] <= 1024 * 1024
                ),
                'index_cost': index_ok,
            }
        )
    full_pass = all(
        all(value for key, value in row.items() if key != 'dataset')
        for row in full_rows
    )
    impact_pass = all(
        all(value for key, value in row.items() if key != 'dataset')
        for row in impact_rows
    )
    return {
        'full_pass': full_pass,
        'full_rows': full_rows,
        'impact_pass': impact_pass,
        'impact_rows': impact_rows,
    }


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1813 CITADEL Key-Traversal Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Dataset | Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
        'O@100 | KB/query mean | KB/query p95 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in summary['datasets']:
        for name in ('full', 'whole_list_cap', 'impact_prefix_cap'):
            row = dataset['variants'][name]
            quality = row['quality']
            cost = row['cost']
            lines.append(
                f"| {dataset['dataset']} | {name} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{row['overlap_vs_exact']['overlap_at_100']:.6f} | "
                f"{cost['decoded_payload_bytes_mean'] / 1024.0:.2f} | "
                f"{cost['decoded_payload_bytes_p95'] / 1024.0:.2f} |"
            )
    lines.extend(
        [
            '',
            '## Gates',
            '',
            f"- full traversal pass: `{summary['gates']['full_pass']}`",
            f"- impact prefix pass: `{summary['gates']['impact_pass']}`",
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
            read_budget_ratio=args.read_budget_ratio,
        )
        for dataset in datasets
    ]
    gates = evaluate_gates(results)
    if gates['full_pass']:
        decision = 'authorize_full_key_unified_posting'
    elif gates['impact_pass']:
        decision = 'authorize_impact_ordered_unified_posting'
    else:
        decision = 'stop_vector_payload_posting_route'
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'datasets': datasets,
            'query_topk': 1,
            'document_topk': 5,
            'pruning_threshold': 0.5,
            'read_budget_ratio': args.read_budget_ratio,
        },
        'sources': {
            'cache_dir': str(args.cache_dir.resolve()),
            'data_root': str(args.data_root.resolve()),
        },
        'datasets': results,
        'gates': gates,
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
