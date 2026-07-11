#!/usr/bin/env python3
"""Audit qrels-free query-document route postings on held-out queries."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1520_ursi_posting_surface import load_qrels, mean_fields
from build_m1520_ursi_codebook import iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    resolve_device,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    dense_rankings,
    encode_dense_rows,
    ordered_ids,
)
from research_sae_m1542_corpus_route_posting_capacity import (
    RouteIndex,
    normalize_rows,
    route_candidates,
    route_storage,
    spherical_kmeans,
)
from research_sae_m1560_dense_neighborhood_posting import (
    build_assigned_route_index,
    new_accumulator,
    oracle_route_candidates,
    record_variant,
    summarize_variant,
    top_routes,
)


SCHEMA = 'm1561_query_document_route_source_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--m1542-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--teacher-k', type=int, default=256)
    parser.add_argument('--candidate-budget', type=float, default=0.15)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--train-fraction', type=float, default=0.5)
    parser.add_argument('--split-seeds', default='1561,2561,3561')
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1542)
    parser.add_argument('--clearml-project', default='II42/M1561')
    parser.add_argument(
        '--clearml-task',
        default='m1561a-query-document-route-source',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1561] {message}', flush=True)


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('split-seeds must contain unique integers')
    return seeds


def split_query_indices(
    query_count: int,
    *,
    train_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if query_count < 4:
        raise ValueError('at least four queries are required')
    if not 0.0 < train_fraction < 1.0:
        raise ValueError('train-fraction must be between zero and one')
    order = np.random.default_rng(seed).permutation(query_count)
    train_count = int(round(query_count * train_fraction))
    train_count = min(max(train_count, 1), query_count - 1)
    return np.sort(order[:train_count]), np.sort(order[train_count:])


def route_load_stats(index: RouteIndex) -> dict[str, float]:
    loads = np.asarray([len(posting) for posting in index.postings])
    probabilities = loads.astype(np.float64) / max(float(loads.sum()), 1.0)
    nonzero = probabilities[probabilities > 0.0]
    entropy = -float(np.sum(nonzero * np.log(nonzero)))
    normalized_entropy = entropy / max(math.log(len(loads)), 1.0)
    return {
        'max': float(loads.max(initial=0)),
        'mean': float(loads.mean()),
        'p95': float(np.percentile(loads, 95)),
        'normalized_entropy': normalized_entropy,
    }


def bipartite_residual_assignments(
    documents: np.ndarray,
    centroids: np.ndarray,
    query_routes: np.ndarray,
    dense_neighbors: np.ndarray,
    source_queries: Sequence[int],
    *,
    base_fanout: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    if base_fanout < 1 or base_fanout >= len(centroids):
        raise ValueError('base-fanout must leave room for one residual route')
    centroid_scores = normalize_rows(documents) @ normalize_rows(centroids).T
    centroid_routes = top_routes(centroid_scores, base_fanout + 1)
    base_routes = centroid_routes[:, :base_fanout]
    mass: list[dict[int, float]] = [defaultdict(float) for _ in documents]
    teacher_edges = 0
    for query_index in source_queries:
        route = int(query_routes[int(query_index), 0])
        for rank, document in enumerate(
            dense_neighbors[int(query_index)].tolist(),
            start=1,
        ):
            mass[int(document)][route] += 1.0 / math.log2(rank + 1.0)
            teacher_edges += 1

    assignments = np.empty_like(centroid_routes)
    weights = np.empty_like(centroid_routes, dtype=np.float32)
    assignments[:, :base_fanout] = base_routes
    teacher_routed = 0
    observed_assignment_edges = 0
    for document in range(len(documents)):
        protected = set(base_routes[document].tolist())
        alternatives = {
            route: value
            for route, value in mass[document].items()
            if route not in protected
        }
        if alternatives:
            secondary = min(
                alternatives,
                key=lambda route: (-alternatives[route], route),
            )
            teacher_routed += 1
        else:
            secondary = int(centroid_routes[document, base_fanout])
        assignments[document, base_fanout] = secondary
        for offset, route in enumerate(assignments[document].tolist()):
            route_mass = mass[document].get(int(route), 0.0)
            if route_mass > 0.0:
                weights[document, offset] = 1.0 + math.log1p(route_mass)
                observed_assignment_edges += 1
            else:
                weights[document, offset] = centroid_scores[
                    document, int(route)
                ]
    stats = {
        'observed_assignment_edges': float(observed_assignment_edges),
        'source_queries': float(len(source_queries)),
        'teacher_edges': float(teacher_edges),
        'teacher_routed_documents': float(teacher_routed),
        'teacher_routed_document_fraction': (
            teacher_routed / float(max(len(documents), 1))
        ),
    }
    return assignments, weights, stats


def bipartite_dual_assignments(
    documents: np.ndarray,
    centroids: np.ndarray,
    query_routes: np.ndarray,
    dense_neighbors: np.ndarray,
    source_queries: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    return bipartite_residual_assignments(
        documents,
        centroids,
        query_routes,
        dense_neighbors,
        source_queries,
        base_fanout=1,
    )


def direct_edge_coverage(
    assignments: np.ndarray,
    query_routes: np.ndarray,
    dense_neighbors: np.ndarray,
    query_indices: Sequence[int],
    *,
    route_depth: int,
    neighbor_depth: int,
) -> float:
    covered = 0
    total = 0
    route_sets = [set(row.tolist()) for row in assignments]
    for query_index in query_indices:
        routes = set(
            query_routes[int(query_index), :route_depth].tolist()
        )
        for document in dense_neighbors[
            int(query_index), :neighbor_depth
        ].tolist():
            covered += int(bool(routes & route_sets[int(document)]))
            total += 1
    return covered / float(max(total, 1))


def evaluate_index(
    index: RouteIndex,
    query_indices: Sequence[int],
    *,
    query_matrix: np.ndarray,
    score_matrix: np.ndarray,
    dense_neighbors: np.ndarray,
    dense_rows: Sequence[Sequence[str]],
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: Mapping[str, dict[str, float]],
    candidate_budget: int,
    candidate_k: int,
) -> dict[str, dict[str, Any]]:
    accumulators = {
        'centroid': new_accumulator(),
        'oracle': new_accumulator(),
    }
    for query_index in query_indices:
        query_index = int(query_index)
        query_id = query_ids[query_index]
        if query_id not in qrels:
            continue
        dense_row = dense_rows[query_index]
        dense_targets = set(
            dense_neighbors[query_index, :100].astype(int).tolist()
        )
        rows = {}
        candidates, _scores, reads, probes = route_candidates(
            index,
            query_matrix[query_index],
            candidate_budget=candidate_budget,
        )
        rows['centroid'] = (candidates, reads, probes)
        candidates, reads, probes = oracle_route_candidates(
            index,
            query_matrix[query_index],
            dense_targets,
            candidate_budget=candidate_budget,
        )
        rows['oracle'] = (candidates, reads, probes)
        for name, (candidates, reads, probes) in rows.items():
            ranking = ordered_ids(
                doc_ids,
                candidates,
                score_matrix[query_index, candidates],
                limit=candidate_k,
            )
            record_variant(
                accumulators[name],
                ranking=ranking,
                candidates=candidates,
                dense=dense_row,
                qrel=qrels[query_id],
                posting_reads=reads,
                probes=probes,
                doc_ids=doc_ids,
            )
    return {
        name: summarize_variant(accumulator)
        for name, accumulator in accumulators.items()
    }


def evaluate_exact_dense(
    query_indices: Sequence[int],
    *,
    dense_rows: Sequence[Sequence[str]],
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: Mapping[str, dict[str, float]],
) -> dict[str, Any]:
    accumulator = new_accumulator()
    candidates = np.arange(len(doc_ids), dtype=np.int64)
    for query_index in query_indices:
        query_index = int(query_index)
        query_id = query_ids[query_index]
        if query_id not in qrels:
            continue
        dense_row = dense_rows[query_index]
        record_variant(
            accumulator,
            ranking=dense_row,
            candidates=candidates,
            dense=dense_row,
            qrel=qrels[query_id],
            posting_reads=len(doc_ids),
            probes=0,
            doc_ids=doc_ids,
        )
    return summarize_variant(accumulator)


def metric_delta(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    field: str,
) -> float:
    return float(candidate[field]) - float(baseline[field])


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    split_seeds: Sequence[int],
    tokenizer: Any,
    encoder: Any,
    device: Any,
) -> dict[str, Any]:
    dataset_root = args.data_root / dataset
    reference_root = args.reference_root / dataset
    documents = list(
        iter_text_rows(dataset_root / 'documents.jsonl', allow_empty=True)
    )
    queries = list(iter_text_rows(dataset_root / 'queries.jsonl'))
    log(f'encoding dataset={dataset} docs={len(documents)} queries={len(queries)}')
    doc_matrix = encode_dense_rows(
        documents,
        kind='document',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        query_prefix=args.query_prefix,
    )
    query_matrix = encode_dense_rows(
        queries,
        kind='query',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=args.batch_size,
        max_length=args.query_max_length,
        query_prefix=args.query_prefix,
    )
    doc_ids = [row.row_id for row in documents]
    query_ids = [row.row_id for row in queries]
    dense_rows = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    id_to_document = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    dense_neighbors = np.asarray(
        [
            [id_to_document[doc_id] for doc_id in row[:args.teacher_k]]
            for row in dense_rows
        ],
        dtype=np.int64,
    )
    score_matrix = query_matrix @ doc_matrix.T
    cluster_count = int(math.ceil(len(documents) / args.target_cell_size))
    seed = args.seed + sum(ord(value) for value in dataset)
    centroids, _assignments, kmeans_history = spherical_kmeans(
        doc_matrix,
        clusters=cluster_count,
        iterations=args.kmeans_iterations,
        seed=seed,
    )
    centroid_scores = normalize_rows(doc_matrix) @ normalize_rows(centroids).T
    centroid_assignments = top_routes(centroid_scores, 2)
    centroid_weights = np.take_along_axis(
        centroid_scores,
        centroid_assignments,
        axis=1,
    ).astype(np.float32)
    centroid_index = build_assigned_route_index(
        centroids,
        centroid_assignments,
        centroid_weights,
    )
    query_route_scores = normalize_rows(query_matrix) @ normalize_rows(
        centroids
    ).T
    query_routes = top_routes(query_route_scores, min(4, cluster_count))
    all_query_indices = np.arange(len(queries), dtype=np.int64)
    all_assignments, all_weights, all_source_stats = (
        bipartite_dual_assignments(
            doc_matrix,
            centroids,
            query_routes,
            dense_neighbors,
            all_query_indices,
        )
    )
    all_index = build_assigned_route_index(
        centroids,
        all_assignments,
        all_weights,
    )

    # Source construction is complete before qrels enter the process.
    qrels = load_qrels(reference_root / 'quality_qrels.json', dataset)
    qrel_indices = np.asarray(
        [index for index, query_id in enumerate(query_ids) if query_id in qrels],
        dtype=np.int64,
    )
    candidate_budget = max(
        100,
        int(math.ceil(len(documents) * args.candidate_budget)),
    )
    full_centroid = evaluate_index(
        centroid_index,
        qrel_indices,
        query_matrix=query_matrix,
        score_matrix=score_matrix,
        dense_neighbors=dense_neighbors,
        dense_rows=dense_rows,
        query_ids=query_ids,
        doc_ids=doc_ids,
        qrels=qrels,
        candidate_budget=candidate_budget,
        candidate_k=args.candidate_k,
    )
    splits = []
    for split_seed in split_seeds:
        train_indices, heldout_indices = split_query_indices(
            len(queries),
            train_fraction=args.train_fraction,
            seed=split_seed,
        )
        train_assignments, train_weights, train_source_stats = (
            bipartite_dual_assignments(
                doc_matrix,
                centroids,
                query_routes,
                dense_neighbors,
                train_indices,
            )
        )
        train_index = build_assigned_route_index(
            centroids,
            train_assignments,
            train_weights,
        )
        eval_indices = np.asarray(
            [
                int(index)
                for index in heldout_indices
                if query_ids[int(index)] in qrels
            ],
            dtype=np.int64,
        )
        if len(eval_indices) == 0:
            raise ValueError(f'split {split_seed} has no qrel evaluation queries')
        variants = {
            'exact_bge_dense': evaluate_exact_dense(
                eval_indices,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
            ),
            'centroid_dual': evaluate_index(
                centroid_index,
                eval_indices,
                query_matrix=query_matrix,
                score_matrix=score_matrix,
                dense_neighbors=dense_neighbors,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
                candidate_budget=candidate_budget,
                candidate_k=args.candidate_k,
            ),
            'train_bipartite_dual': evaluate_index(
                train_index,
                eval_indices,
                query_matrix=query_matrix,
                score_matrix=score_matrix,
                dense_neighbors=dense_neighbors,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
                candidate_budget=candidate_budget,
                candidate_k=args.candidate_k,
            ),
            'all_query_bipartite_dual': evaluate_index(
                all_index,
                eval_indices,
                query_matrix=query_matrix,
                score_matrix=score_matrix,
                dense_neighbors=dense_neighbors,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
                candidate_budget=candidate_budget,
                candidate_k=args.candidate_k,
            ),
        }
        coverage = {}
        for name, assignments in (
            ('centroid_dual', centroid_assignments),
            ('train_bipartite_dual', train_assignments),
            ('all_query_bipartite_dual', all_assignments),
        ):
            coverage[name] = {
                'train_at_1': direct_edge_coverage(
                    assignments,
                    query_routes,
                    dense_neighbors,
                    train_indices,
                    route_depth=1,
                    neighbor_depth=100,
                ),
                'train_at_4': direct_edge_coverage(
                    assignments,
                    query_routes,
                    dense_neighbors,
                    train_indices,
                    route_depth=4,
                    neighbor_depth=100,
                ),
                'heldout_at_1': direct_edge_coverage(
                    assignments,
                    query_routes,
                    dense_neighbors,
                    eval_indices,
                    route_depth=1,
                    neighbor_depth=100,
                ),
                'heldout_at_4': direct_edge_coverage(
                    assignments,
                    query_routes,
                    dense_neighbors,
                    eval_indices,
                    route_depth=4,
                    neighbor_depth=100,
                ),
            }
        splits.append(
            {
                'seed': split_seed,
                'train_queries': len(train_indices),
                'heldout_queries': len(heldout_indices),
                'heldout_qrel_queries': len(eval_indices),
                'train_source': {
                    **train_source_stats,
                    'load': route_load_stats(train_index),
                    'storage': route_storage(
                        train_index,
                        doc_count=len(documents),
                    ),
                },
                'coverage': coverage,
                'variants': variants,
            }
        )
    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(queries),
        'qrel_queries': len(qrel_indices),
        'cluster_count': cluster_count,
        'kmeans_history': kmeans_history,
        'candidate_budget': candidate_budget,
        'centroid_source': {
            'load': route_load_stats(centroid_index),
            'storage': route_storage(
                centroid_index,
                doc_count=len(documents),
            ),
        },
        'all_query_source': {
            **all_source_stats,
            'load': route_load_stats(all_index),
            'storage': route_storage(all_index, doc_count=len(documents)),
        },
        'full_centroid': full_centroid,
        'splits': splits,
    }


def parity_check(
    datasets: Sequence[dict[str, Any]],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    reference_by_name = {
        str(row['dataset']): row for row in reference['datasets']
    }
    comparisons = []
    max_abs = 0.0
    fields = (
        'dense_overlap_at_10',
        'dense_overlap_at_100',
        'posting_read_ratio_mean',
        'raw_union_ratio_mean',
    )
    for dataset in datasets:
        name = str(dataset['dataset'])
        current = dataset['full_centroid']['centroid']
        frozen = reference_by_name[name]['variants']['a2_b15_dense_upper']
        deltas = {}
        for field in fields:
            delta = float(current[field]) - float(frozen[field])
            deltas[field] = delta
            max_abs = max(max_abs, abs(delta))
        comparisons.append({'dataset': name, 'deltas': deltas})
    return {
        'comparisons': comparisons,
        'max_abs_delta': max_abs,
        'passed': max_abs <= 1.0e-9,
    }


def mean_split_delta(
    splits: Sequence[dict[str, Any]],
    source: str,
    policy: str,
    field: str,
) -> float:
    return statistics.fmean(
        metric_delta(
            split['variants'][source][policy],
            split['variants']['centroid_dual'][policy],
            field,
        )
        for split in splits
    )


def source_gates(
    datasets: Sequence[dict[str, Any]],
    parity: Mapping[str, Any],
) -> dict[str, Any]:
    capacity_rows = []
    transfer_rows = []
    for dataset in datasets:
        splits = dataset['splits']
        capacity_deltas = {
            field: mean_split_delta(
                splits,
                'all_query_bipartite_dual',
                'centroid',
                field,
            )
            for field in (
                'dense_overlap_at_10',
                'dense_overlap_at_100',
                'dense_overlap_at_256',
            )
        }
        capacity_oracle_o100 = mean_split_delta(
            splits,
            'all_query_bipartite_dual',
            'oracle',
            'dense_overlap_at_100',
        )
        capacity_cost = all(
            split['variants']['all_query_bipartite_dual']['centroid'][
                'raw_union_ratio_mean'
            ] <= 0.151
            and split['variants']['all_query_bipartite_dual']['centroid'][
                'posting_read_ratio_mean'
            ] <= 0.301
            for split in splits
        )
        capacity_checks = {
            'centroid_o100_gain': capacity_deltas[
                'dense_overlap_at_100'
            ] >= 0.10,
            'oracle_o100_gain': capacity_oracle_o100 >= 0.05,
            'o10_floor': capacity_deltas['dense_overlap_at_10'] >= -0.01,
            'o256_floor': capacity_deltas['dense_overlap_at_256'] >= -0.01,
            'cost': capacity_cost,
        }
        capacity_rows.append(
            {
                'dataset': dataset['dataset'],
                'deltas': {
                    **capacity_deltas,
                    'oracle_dense_overlap_at_100': capacity_oracle_o100,
                },
                'checks': capacity_checks,
                'passed': all(capacity_checks.values()),
            }
        )

        transfer_deltas = {
            field: mean_split_delta(
                splits,
                'train_bipartite_dual',
                'centroid',
                field,
            )
            for field in (
                'dense_overlap_at_10',
                'dense_overlap_at_100',
                'dense_overlap_at_256',
            )
        }
        split_o100 = [
            metric_delta(
                split['variants']['train_bipartite_dual']['centroid'],
                split['variants']['centroid_dual']['centroid'],
                'dense_overlap_at_100',
            )
            for split in splits
        ]
        coverage_gain = statistics.fmean(
            split['coverage']['train_bipartite_dual']['heldout_at_4']
            - split['coverage']['centroid_dual']['heldout_at_4']
            for split in splits
        )
        transfer_cost = all(
            split['variants']['train_bipartite_dual']['centroid'][
                'raw_union_ratio_mean'
            ] <= 0.151
            and split['variants']['train_bipartite_dual']['centroid'][
                'posting_read_ratio_mean'
            ] <= 0.301
            for split in splits
        )
        transfer_checks = {
            'mean_o100_gain': transfer_deltas[
                'dense_overlap_at_100'
            ] >= 0.03,
            'every_split_o100_gain': min(split_o100) >= 0.01,
            'o10_floor': transfer_deltas['dense_overlap_at_10'] >= -0.01,
            'o256_floor': transfer_deltas['dense_overlap_at_256'] >= -0.01,
            'edge_coverage_at_4_gain': coverage_gain > 0.0,
            'cost': transfer_cost,
        }
        transfer_rows.append(
            {
                'dataset': dataset['dataset'],
                'deltas': transfer_deltas,
                'split_o100_deltas': split_o100,
                'edge_coverage_at_4_gain': coverage_gain,
                'checks': transfer_checks,
                'passed': all(transfer_checks.values()),
            }
        )
    capacity_passed = parity['passed'] and all(
        row['passed'] for row in capacity_rows
    )
    transfer_passed = parity['passed'] and all(
        row['passed'] for row in transfer_rows
    )
    return {
        'capacity': {
            'passed': capacity_passed,
            'rows': capacity_rows,
        },
        'heldout_transfer': {
            'passed': transfer_passed,
            'rows': transfer_rows,
        },
    }


def decide(gates: Mapping[str, Any], parity: Mapping[str, Any]) -> str:
    if not parity['passed']:
        return 'stop_evaluator_parity_failure'
    if not gates['capacity']['passed']:
        return 'stop_degree2_bipartite_route_capacity'
    if gates['heldout_transfer']['passed']:
        return 'expand_bipartite_source_then_test_synthetic_queries'
    return 'diagnose_query_coverage_before_training'


def macro_quality(
    datasets: Sequence[dict[str, Any]],
    source: str,
    policy: str,
) -> dict[str, Any]:
    rows = []
    for dataset in datasets:
        for split in dataset['splits']:
            rows.append(split['variants'][source][policy])
    return {
        'dense_overlap_at_10': statistics.fmean(
            row['dense_overlap_at_10'] for row in rows
        ),
        'dense_overlap_at_100': statistics.fmean(
            row['dense_overlap_at_100'] for row in rows
        ),
        'dense_overlap_at_256': statistics.fmean(
            row['dense_overlap_at_256'] for row in rows
        ),
        'posting_read_ratio_mean': statistics.fmean(
            row['posting_read_ratio_mean'] for row in rows
        ),
        'raw_union_ratio_mean': statistics.fmean(
            row['raw_union_ratio_mean'] for row in rows
        ),
        'quality': mean_fields([row['quality'] for row in rows]),
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1561 Query-Document Route Source Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Gates',
        '',
        f"- parity: `{payload['parity']['passed']}`",
        f"- capacity: `{payload['gates']['capacity']['passed']}`",
        '- held-out transfer: '
        f"`{payload['gates']['heldout_transfer']['passed']}`",
        '',
        '## Held-Out Split Matrix',
        '',
        '| Dataset | Seed | Source | Policy | O@10 | O@100 | O@256 | '
        'Recall@100 | NDCG@10 | CUB | Reads |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for split in dataset['splits']:
            for source in (
                'centroid_dual',
                'train_bipartite_dual',
                'all_query_bipartite_dual',
            ):
                for policy in ('centroid', 'oracle'):
                    row = split['variants'][source][policy]
                    quality = row['quality']
                    lines.append(
                        f"| {dataset['dataset']} | {split['seed']} | "
                        f'{source} | {policy} | '
                        f"{row['dense_overlap_at_10']:.6f} | "
                        f"{row['dense_overlap_at_100']:.6f} | "
                        f"{row['dense_overlap_at_256']:.6f} | "
                        f"{quality['recall_at_100']:.6f} | "
                        f"{quality['ndcg_at_10']:.6f} | "
                        f"{quality['candidate_upper_bound']:.6f} | "
                        f"{row['posting_read_ratio_mean']:.6f} |"
                    )
    lines.extend(
        [
            '',
            '## Gate Details',
            '',
            '```json',
            json.dumps(payload['gates'], indent=2, sort_keys=True),
            '```',
            '',
            '## Interpretation',
            '',
            payload['interpretation'],
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    if args.teacher_k < 256 or args.candidate_k < args.teacher_k:
        raise ValueError('M1561 requires candidate-k >= teacher-k >= 256')
    split_seeds = parse_seeds(args.split_seeds)
    if len(split_seeds) != 3 or args.train_fraction != 0.5:
        raise ValueError('M1561 gate requires three seeds and a 50/50 split')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    task = init_clearml(args)
    tokenizer, encoder = load_encoder(args.model_path, device)
    dataset_names = [
        value.strip() for value in args.datasets.split(',') if value.strip()
    ]
    datasets = [
        evaluate_dataset(
            dataset,
            args=args,
            split_seeds=split_seeds,
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
        )
        for dataset in dataset_names
    ]
    reference = json.loads(args.m1542_summary.read_text(encoding='utf-8'))
    parity = parity_check(datasets, reference)
    gates = source_gates(datasets, parity)
    decision = decide(gates, parity)
    if decision == 'stop_degree2_bipartite_route_capacity':
        interpretation = (
            'Even transductive query-document edges cannot produce the '
            'predeclared access gain with two route postings per document. '
            'Do not scale data or train a compiler on this source.'
        )
    elif decision == 'diagnose_query_coverage_before_training':
        interpretation = (
            'The source can encode query access when it sees the query, but '
            'the signal does not transfer across held-out queries. Test '
            'corpus-derived query coverage before any text-head training.'
        )
    elif decision == 'expand_bipartite_source_then_test_synthetic_queries':
        interpretation = (
            'Query-document posting membership improves held-out dense '
            'candidate access. Expand to the frozen three-dataset surface, '
            'then replace benchmark queries with corpus-derived synthetic '
            'queries before authorizing compiler training.'
        )
    else:
        interpretation = (
            'The frozen M1542 row did not reproduce. Stop and repair the '
            'evaluation surface before interpreting the new source.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only_after_source_freeze',
        'datasets': datasets,
        'parity': parity,
        'gates': gates,
        'macro': {
            source: {
                policy: macro_quality(datasets, source, policy)
                for policy in ('centroid', 'oracle')
            }
            for source in (
                'centroid_dual',
                'train_bipartite_dual',
                'all_query_bipartite_dual',
            )
        },
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1561-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
