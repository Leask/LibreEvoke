#!/usr/bin/env python3
"""Audit SOAR orthogonality-amplified spilled routes as postings."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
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
)
from research_sae_m1542_corpus_route_posting_capacity import (
    normalize_rows,
    route_storage,
    spherical_kmeans,
)
from research_sae_m1560_dense_neighborhood_posting import (
    build_assigned_route_index,
    top_routes,
)
from research_sae_m1561_query_document_route_source import (
    evaluate_exact_dense,
    evaluate_index,
    parity_check,
    route_load_stats,
)


SCHEMA = 'm1563_soar_spilled_route_v1'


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
    parser.add_argument('--soar-lambda', type=float, default=1.0)
    parser.add_argument('--candidate-budget', type=float, default=0.15)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1542)
    parser.add_argument('--clearml-project', default='II42/M1563')
    parser.add_argument(
        '--clearml-task',
        default='m1563a-soar-spilled-route',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1563] {message}', flush=True)


def centroid_dual_assignments(
    documents: np.ndarray,
    centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    similarities = normalize_rows(documents) @ normalize_rows(centroids).T
    assignments = top_routes(similarities, 2)
    weights = np.take_along_axis(
        similarities,
        assignments,
        axis=1,
    ).astype(np.float32)
    return assignments, weights


def soar_dual_assignments(
    documents: np.ndarray,
    centroids: np.ndarray,
    *,
    penalty: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    if penalty != 1.0:
        raise ValueError('M1563 predeclared gate requires soar-lambda=1')
    documents = normalize_rows(documents)
    centroids = normalize_rows(centroids)
    similarities = documents @ centroids.T
    primary = np.argmax(similarities, axis=1).astype(np.int64)
    primary_similarity = similarities[np.arange(len(documents)), primary]
    primary_residual_norm = np.maximum(
        2.0 - 2.0 * primary_similarity,
        1.0e-12,
    )
    centroid_products = centroids @ centroids.T
    primary_centroid_products = centroid_products[primary]
    residual_dot = (
        1.0
        - primary_similarity[:, None]
        - similarities
        + primary_centroid_products
    )
    candidate_residual_norm = 2.0 - 2.0 * similarities
    losses = candidate_residual_norm + penalty * (
        np.square(residual_dot) / primary_residual_norm[:, None]
    )
    losses[np.arange(len(documents)), primary] = np.inf
    secondary = np.argmin(losses, axis=1).astype(np.int64)
    assignments = np.stack((primary, secondary), axis=1)
    weights = np.take_along_axis(
        similarities,
        assignments,
        axis=1,
    ).astype(np.float32)
    primary_loss = losses[
        np.arange(len(documents)),
        secondary,
    ]
    return assignments, weights, {
        'lambda': penalty,
        'mean_primary_residual_norm': float(primary_residual_norm.mean()),
        'mean_spilled_loss': float(primary_loss.mean()),
        'mean_spilled_similarity': float(weights[:, 1].mean()),
    }


def score_error_diagnostics(
    assignments: np.ndarray,
    *,
    documents: np.ndarray,
    centroids: np.ndarray,
    queries: np.ndarray,
    dense_neighbors: np.ndarray,
) -> dict[str, float]:
    documents = normalize_rows(documents)
    centroids = normalize_rows(centroids)
    queries = normalize_rows(queries)
    primary_errors = []
    secondary_errors = []
    best_ranks = []
    top_counts = {1: 0, 4: 0, 8: 0}
    pair_count = 0
    for query_index, query in enumerate(queries):
        route_scores = centroids @ query
        route_order = np.argsort(-route_scores, kind='mergesort')
        ranks = np.empty(len(centroids), dtype=np.int64)
        ranks[route_order] = np.arange(1, len(centroids) + 1)
        for document in dense_neighbors[query_index, :100].tolist():
            document = int(document)
            primary, secondary = assignments[document].tolist()
            vector = documents[document]
            primary_errors.append(
                float(query @ (vector - centroids[int(primary)]))
            )
            secondary_errors.append(
                float(query @ (vector - centroids[int(secondary)]))
            )
            best_rank = int(min(ranks[int(primary)], ranks[int(secondary)]))
            best_ranks.append(best_rank)
            for depth in top_counts:
                top_counts[depth] += int(best_rank <= depth)
            pair_count += 1
    correlation = float(
        np.corrcoef(primary_errors, secondary_errors)[0, 1]
    )
    return {
        'error_correlation': correlation,
        'mean_best_route_rank': statistics.fmean(best_ranks),
        'p95_best_route_rank': float(np.percentile(best_ranks, 95)),
        'top1_pair_coverage': top_counts[1] / float(max(pair_count, 1)),
        'top4_pair_coverage': top_counts[4] / float(max(pair_count, 1)),
        'top8_pair_coverage': top_counts[8] / float(max(pair_count, 1)),
    }


def load_matching_qrels(
    path: Path,
    *,
    dataset: str,
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    query_set = set(query_ids)
    doc_set = set(doc_ids)
    candidates = {
        'raw': load_qrels(path, None),
        'canonical': load_qrels(path, dataset),
    }
    scored = []
    for namespace, qrels in candidates.items():
        query_hits = sum(query_id in query_set for query_id in qrels)
        doc_hits = sum(
            doc_id in doc_set
            for values in qrels.values()
            for doc_id in values
        )
        scored.append((query_hits, doc_hits, namespace, qrels))
    query_hits, doc_hits, namespace, qrels = max(
        scored,
        key=lambda item: (item[0], item[1], item[2]),
    )
    if query_hits == 0 or doc_hits == 0:
        raise ValueError(
            f'{path}: no qrels namespace matches query/document ids'
        )
    return qrels, {
        'namespace': namespace,
        'query_hits': query_hits,
        'qrel_queries': len(qrels),
        'document_hits': doc_hits,
        'qrel_edges': sum(len(values) for values in qrels.values()),
    }


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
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
            [id_to_document[doc_id] for doc_id in row[:256]]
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
    naive_assignments, naive_weights = centroid_dual_assignments(
        doc_matrix,
        centroids,
    )
    soar_assignments, soar_weights, soar_stats = soar_dual_assignments(
        doc_matrix,
        centroids,
        penalty=args.soar_lambda,
    )
    naive_index = build_assigned_route_index(
        centroids,
        naive_assignments,
        naive_weights,
    )
    soar_index = build_assigned_route_index(
        centroids,
        soar_assignments,
        soar_weights,
    )
    diagnostics = {
        'centroid_dual': score_error_diagnostics(
            naive_assignments,
            documents=doc_matrix,
            centroids=centroids,
            queries=query_matrix,
            dense_neighbors=dense_neighbors,
        ),
        'soar_dual': score_error_diagnostics(
            soar_assignments,
            documents=doc_matrix,
            centroids=centroids,
            queries=query_matrix,
            dense_neighbors=dense_neighbors,
        ),
    }

    # The codebook, assignments, and diagnostics are frozen before qrels.
    qrels, qrels_identity = load_matching_qrels(
        reference_root / 'quality_qrels.json',
        dataset=dataset,
        query_ids=query_ids,
        doc_ids=doc_ids,
    )
    qrel_indices = np.asarray(
        [index for index, query_id in enumerate(query_ids) if query_id in qrels],
        dtype=np.int64,
    )
    candidate_budget = max(
        100,
        int(math.ceil(len(documents) * args.candidate_budget)),
    )
    variants = {
        'exact_bge_dense': evaluate_exact_dense(
            qrel_indices,
            dense_rows=dense_rows,
            query_ids=query_ids,
            doc_ids=doc_ids,
            qrels=qrels,
        ),
        'centroid_dual': evaluate_index(
            naive_index,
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
        ),
        'soar_dual': evaluate_index(
            soar_index,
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
        ),
    }
    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(queries),
        'qrel_queries': len(qrel_indices),
        'cluster_count': cluster_count,
        'candidate_budget': candidate_budget,
        'qrels_identity': qrels_identity,
        'kmeans_history': kmeans_history,
        'soar_assignment': soar_stats,
        'diagnostics': diagnostics,
        'sources': {
            'centroid_dual': {
                'load': route_load_stats(naive_index),
                'storage': route_storage(
                    naive_index,
                    doc_count=len(documents),
                ),
            },
            'soar_dual': {
                'load': route_load_stats(soar_index),
                'storage': route_storage(
                    soar_index,
                    doc_count=len(documents),
                ),
            },
        },
        'full_centroid': variants['centroid_dual'],
        'variants': variants,
    }


def source_gates(
    datasets: Sequence[dict[str, Any]],
    parity: Mapping[str, Any],
) -> dict[str, Any]:
    rows = []
    for dataset in datasets:
        naive = dataset['variants']['centroid_dual']
        soar = dataset['variants']['soar_dual']
        naive_diagnostics = dataset['diagnostics']['centroid_dual']
        soar_diagnostics = dataset['diagnostics']['soar_dual']
        correlation_ratio = abs(soar_diagnostics['error_correlation']) / max(
            abs(naive_diagnostics['error_correlation']),
            1.0e-12,
        )
        rank_ratio = (
            soar_diagnostics['mean_best_route_rank']
            / naive_diagnostics['mean_best_route_rank']
        )
        deltas = {
            field: float(soar['centroid'][field])
            - float(naive['centroid'][field])
            for field in (
                'dense_overlap_at_10',
                'dense_overlap_at_100',
                'dense_overlap_at_256',
            )
        }
        oracle_o100 = (
            float(soar['oracle']['dense_overlap_at_100'])
            - float(naive['oracle']['dense_overlap_at_100'])
        )
        checks = {
            'error_correlation_reduction': correlation_ratio <= 0.80,
            'mean_best_route_rank_reduction': rank_ratio <= 0.90,
            'centroid_o100_gain': deltas['dense_overlap_at_100'] >= 0.05,
            'oracle_o100_gain': oracle_o100 >= 0.03,
            'o10_floor': deltas['dense_overlap_at_10'] >= -0.01,
            'o256_floor': deltas['dense_overlap_at_256'] >= -0.01,
            'union': soar['centroid']['raw_union_ratio_mean'] <= 0.151,
            'reads': soar['centroid']['posting_read_ratio_mean'] <= 0.301,
        }
        rows.append(
            {
                'dataset': dataset['dataset'],
                'correlation_ratio': correlation_ratio,
                'mean_best_route_rank_ratio': rank_ratio,
                'deltas': {
                    **deltas,
                    'oracle_dense_overlap_at_100': oracle_o100,
                },
                'checks': checks,
                'passed': all(checks.values()),
            }
        )
    return {
        'passed': parity['passed'] and all(row['passed'] for row in rows),
        'rows': rows,
    }


def decide(gates: Mapping[str, Any], parity: Mapping[str, Any]) -> str:
    if not parity['passed']:
        return 'stop_evaluator_parity_failure'
    if gates['passed']:
        return 'expand_soar_to_three_dataset_canary'
    geometry = all(
        row['checks']['error_correlation_reduction']
        and row['checks']['mean_best_route_rank_reduction']
        for row in gates['rows']
    )
    if geometry:
        return 'stop_soar_geometry_not_realized_by_traversal'
    return 'stop_soar_assignment_geometry'


def macro_rows(
    datasets: Sequence[dict[str, Any]],
    source: str,
    policy: str,
) -> dict[str, Any]:
    rows = [dataset['variants'][source][policy] for dataset in datasets]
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
        '# M1563 SOAR Spilled-Route Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Gate',
        '',
        '```json',
        json.dumps(payload['gates'], indent=2, sort_keys=True),
        '```',
        '',
        '## Matrix',
        '',
        '| Dataset | Source | Policy | O@10 | O@100 | O@256 | Recall@100 | '
        'NDCG@10 | CUB | Reads |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    for dataset in payload['datasets']:
        for source in ('centroid_dual', 'soar_dual'):
            for policy in ('centroid', 'oracle'):
                row = dataset['variants'][source][policy]
                quality = row['quality']
                lines.append(
                    f"| {dataset['dataset']} | {source} | {policy} | "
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
            '## Geometry',
            '',
            '```json',
            json.dumps(
                {
                    dataset['dataset']: dataset['diagnostics']
                    for dataset in payload['datasets']
                },
                indent=2,
                sort_keys=True,
            ),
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
    if args.soar_lambda != 1.0 or args.candidate_budget != 0.15:
        raise ValueError('M1563 requires lambda=1 and candidate-budget=0.15')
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
    interpretations = {
        'stop_evaluator_parity_failure': (
            'The frozen M1542 row did not reproduce. Repair the evaluator '
            'before interpreting SOAR.'
        ),
        'stop_soar_assignment_geometry': (
            'SOAR did not produce the predeclared residual-decorrelation and '
            'route-rank improvement on this embedding surface.'
        ),
        'stop_soar_geometry_not_realized_by_traversal': (
            'SOAR improved residual geometry but the fixed posting traversal '
            'did not turn it into candidate access. Stop before training.'
        ),
        'expand_soar_to_three_dataset_canary': (
            'SOAR improves both residual geometry and candidate access at '
            'the same two-edge cost. Expand unchanged to SciFact and FiQA.'
        ),
    }
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'literature_basis': 'arXiv:2404.00774',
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
                policy: macro_rows(datasets, source, policy)
                for policy in ('centroid', 'oracle')
            }
            for source in ('centroid_dual', 'soar_dual')
        },
        'interpretation': interpretations[decision],
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1563-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
