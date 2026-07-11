#!/usr/bin/env python3
"""Audit a product-quantized composite latent posting source."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit_m1566_hi2_unified_source import file_sha256, save_surface
from audit_m1568_document_term_admission import evaluate_candidates
from research_sae_m1540_latent_terms_reproduction import init_clearml
from research_sae_m1541_pooled_dense_posting_capacity import dense_rankings
from research_sae_m1563_soar_spilled_route import load_matching_qrels


SCHEMA = 'm1570_composite_latent_posting_v1'
BUDGETS = (1000, 1256, 2048)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', type=Path, required=True)
    parser.add_argument('--basis-sha256', required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--m1565-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--subspace-clusters', type=int, default=256)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--candidate-budgets', default='1000,1256,2048')
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=1570)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1570')
    parser.add_argument(
        '--clearml-task',
        default='m1570a-composite-latent-posting',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1570] {message}', flush=True)


def parse_budgets(raw: str) -> tuple[int, ...]:
    budgets = tuple(int(value.strip()) for value in raw.split(',') if value)
    if budgets != BUDGETS:
        raise ValueError(f'M1570 budgets must be {BUDGETS}')
    return budgets


def variance_balanced_rotation(
    documents: np.ndarray,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    dimensions = documents.shape[1]
    if dimensions % 2:
        raise ValueError('M1570 requires an even dense dimension')
    second_moment = (documents.T @ documents) / float(len(documents))
    eigenvalues, eigenvectors = np.linalg.eigh(second_moment)
    order = np.argsort(eigenvalues)[::-1]
    half = dimensions // 2
    groups: list[list[int]] = [[], []]
    masses = [0.0, 0.0]
    for component in order.tolist():
        available = [index for index in range(2) if len(groups[index]) < half]
        group = min(available, key=lambda index: (masses[index], index))
        groups[group].append(component)
        masses[group] += max(float(eigenvalues[component]), 0.0)
    columns = groups[0] + groups[1]
    rotation = eigenvectors[:, columns].astype(np.float32, copy=False)
    orthogonality = rotation.T @ rotation
    return rotation, half, {
        'left_variance': masses[0],
        'right_variance': masses[1],
        'variance_ratio': min(masses) / max(max(masses), 1.0e-12),
        'orthogonality_max_error': float(
            np.max(np.abs(orthogonality - np.eye(dimensions)))
        ),
    }


def euclidean_kmeans(
    rows: np.ndarray,
    *,
    clusters: int,
    iterations: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    if clusters <= 0 or clusters > len(rows):
        raise ValueError('invalid M1570 cluster count')
    rng = np.random.default_rng(seed)
    initial = rng.choice(len(rows), size=clusters, replace=False)
    values = torch.from_numpy(rows).to(device=device, dtype=torch.float32)
    centroids = values[torch.from_numpy(initial).to(device=device)].clone()
    row_norms = torch.sum(values * values, dim=1, keepdim=True)
    assignments = torch.zeros((len(rows),), dtype=torch.long, device=device)
    history = []
    for iteration in range(iterations):
        centroid_norms = torch.sum(centroids * centroids, dim=1).unsqueeze(0)
        distances = row_norms + centroid_norms - 2.0 * (values @ centroids.T)
        minimum, new_assignments = torch.min(distances, dim=1)
        counts = torch.bincount(new_assignments, minlength=clusters)
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, new_assignments, values)
        nonempty = counts > 0
        new_centroids = centroids.clone()
        new_centroids[nonempty] = (
            sums[nonempty] / counts[nonempty].to(torch.float32).unsqueeze(1)
        )
        empty = torch.nonzero(~nonempty, as_tuple=False).flatten()
        if empty.numel():
            replacements = torch.argsort(minimum, descending=True)[:empty.numel()]
            new_centroids[empty] = values[replacements]
        changed = float(
            torch.mean((new_assignments != assignments).to(torch.float32)).item()
        )
        history.append({
            'iteration': iteration + 1,
            'changed_fraction': changed,
            'mean_squared_error': float(torch.mean(minimum).item()),
            'empty_clusters': int(empty.numel()),
        })
        assignments = new_assignments
        centroids = new_centroids
        if iteration > 0 and changed == 0.0:
            break
    return (
        centroids.detach().cpu().numpy().astype(np.float32, copy=False),
        assignments.detach().cpu().numpy().astype(np.int16, copy=False),
        history,
    )


def composite_postings(
    left: np.ndarray,
    right: np.ndarray,
    *,
    clusters: int,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    rows: dict[int, list[int]] = defaultdict(list)
    for document, (left_cell, right_cell) in enumerate(zip(left, right, strict=True)):
        key = int(left_cell) * clusters + int(right_cell)
        rows[key].append(document)
    postings = {
        key: np.asarray(documents, dtype=np.int32)
        for key, documents in rows.items()
    }
    loads = np.asarray([len(documents) for documents in postings.values()])
    probabilities = loads.astype(np.float64) / float(np.sum(loads))
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    return postings, {
        'key_space': clusters * clusters,
        'nonempty_keys': len(postings),
        'postings': int(np.sum(loads)),
        'mean_nonempty_key_load': float(np.mean(loads)),
        'p95_nonempty_key_load': float(np.percentile(loads, 95)),
        'max_key_load': int(np.max(loads)),
        'max_df_ratio': float(np.max(loads) / np.sum(loads)),
        'normalized_load_entropy': entropy / math.log(max(len(postings), 2)),
    }


def key_scores(
    query: np.ndarray,
    left_centroids: np.ndarray,
    right_centroids: np.ndarray,
    *,
    split: int,
) -> np.ndarray:
    left = query[:split] @ left_centroids.T
    right = query[split:] @ right_centroids.T
    return (left[:, None] + right[None, :]).reshape(-1)


def take_cells(
    postings: Mapping[int, np.ndarray],
    ordered_keys: Sequence[int],
    *,
    budget: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    selected = []
    probes = 0
    reads = 0
    for raw_key in ordered_keys:
        probes += 1
        documents = postings.get(int(raw_key))
        if documents is None:
            continue
        remaining = budget - reads
        take = documents[:remaining]
        selected.extend(int(value) for value in take.tolist())
        reads += len(take)
        if reads >= budget:
            break
    return np.asarray(selected, dtype=np.int64), (reads, probes)


def deterministic_candidates(
    postings: Mapping[int, np.ndarray],
    scores: np.ndarray,
    *,
    budget: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    keys = np.arange(scores.size, dtype=np.int64)
    order = np.lexsort((keys, -scores))
    return take_cells(postings, order, budget=budget)


def oracle_candidates(
    postings: Mapping[int, np.ndarray],
    scores: np.ndarray,
    dense_neighbors: np.ndarray,
    assignments: np.ndarray,
    *,
    clusters: int,
    budget: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    best_rank = {}
    for rank, document in enumerate(dense_neighbors.tolist()):
        key = (
            int(assignments[int(document), 0]) * clusters
            + int(assignments[int(document), 1])
        )
        best_rank.setdefault(key, rank)
    keys = sorted(
        postings,
        key=lambda key: (
            best_rank.get(key, 1_000_000_000),
            -float(scores[key]),
            key,
        ),
    )
    return take_cells(postings, keys, budget=budget)


def save_basis(
    path: Path,
    *,
    rotation: np.ndarray,
    split: int,
    left_centroids: np.ndarray,
    right_centroids: np.ndarray,
    assignments: np.ndarray,
    doc_ids: Sequence[str],
) -> dict[str, Any]:
    np.savez_compressed(
        path,
        rotation=rotation,
        split=np.asarray([split], dtype=np.int32),
        left_centroids=left_centroids,
        right_centroids=right_centroids,
        assignments=assignments,
        doc_ids=np.asarray(doc_ids),
    )
    return {
        'path': str(path),
        'bytes': path.stat().st_size,
        'sha256': file_sha256(path),
        'qrels_free': True,
    }


def evaluate_gate(
    *,
    frontier: Mapping[str, Mapping[str, Any]],
    source: Mapping[str, Any],
    dot_error: float,
    document_count: int,
    m1565: Mapping[str, Any],
) -> dict[str, Any]:
    primary = frontier['1256']['deterministic']
    oracle = frontier['1256']['oracle']
    route1000 = m1565['frontier']['1000']['centroid']
    row1000 = frontier['1000']['deterministic']
    integrity = {
        'dot_parity': dot_error <= 1.0e-5,
        'one_posting_per_document': source['postings'] == document_count,
        'primary_read_budget': primary['posting_read_ratio_mean'] <= 0.03,
        'primary_probe_budget': primary['route_probes_p95'] <= 4096.0,
        'candidate_counts': all(
            abs(
                frontier[str(budget)]['deterministic']['raw_union_ratio_mean']
                - budget / float(document_count)
            ) <= 1.0e-12
            for budget in BUDGETS
        ),
    }
    primary_checks = {
        'o10': primary['dense_overlap_at_10'] >= 0.98,
        'o100': primary['dense_overlap_at_100'] >= 0.95,
        'o256': primary['dense_overlap_at_256'] >= 0.90,
        'recall': primary['quality']['recall_at_100'] >= 0.72,
        'cub': primary['quality']['candidate_upper_bound'] >= 0.89,
        'route1000_o100_gain': (
            row1000['dense_overlap_at_100']
            - route1000['dense_overlap_at_100']
        ) >= 0.05,
        'route1000_o256_gain': (
            row1000['dense_overlap_at_256']
            - route1000['dense_overlap_at_256']
        ) >= 0.08,
    }
    bridge_checks = {
        'deterministic_o100': primary['dense_overlap_at_100'] >= 0.90,
        'deterministic_o256': primary['dense_overlap_at_256'] >= 0.82,
        'oracle_o100': oracle['dense_overlap_at_100'] >= 0.98,
        'oracle_o256': oracle['dense_overlap_at_256'] >= 0.95,
    }
    if not all(integrity.values()):
        decision = 'stop_m1570_integrity_failure'
    elif all(primary_checks.values()):
        decision = 'authorize_composite_source_canary_replication'
    elif all(bridge_checks.values()):
        decision = 'authorize_one_retrieval_trained_composite_codebook'
    else:
        decision = 'stop_composite_latent_posting_source'
    return {
        'decision': decision,
        'integrity': integrity,
        'primary': primary_checks,
        'training_bridge': bridge_checks,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1570 Composite Latent Posting',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Source',
        '',
        '```json',
        json.dumps(payload['source'], indent=2, sort_keys=True),
        '```',
        '',
        '## Frontier',
        '',
        '```json',
        json.dumps(payload['frontier'], indent=2, sort_keys=True),
        '```',
        '',
        '## Gate',
        '',
        '```json',
        json.dumps(payload['gate'], indent=2, sort_keys=True),
        '```',
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    budgets = parse_budgets(args.candidate_budgets)
    if args.datasets != 'fiqa':
        raise ValueError('M1570 is fixed to official FiQA')
    if (
        args.subspace_clusters != 256
        or args.kmeans_iterations != 20
        or args.candidate_k != 1000
        or args.seed != 1570
    ):
        raise ValueError('M1570 frozen source configuration changed')
    if file_sha256(args.basis) != args.basis_sha256:
        raise ValueError('M1570 route basis SHA-256 mismatch')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task = init_clearml(args)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('M1570 requires the requested CUDA device')

    basis = np.load(args.basis, allow_pickle=False)
    doc_matrix = basis['doc_matrix'].astype(np.float32, copy=False)
    query_matrix = basis['query_matrix'].astype(np.float32, copy=False)
    doc_ids = [str(value) for value in basis['doc_ids'].tolist()]
    query_ids = [str(value) for value in basis['query_ids'].tolist()]

    log('fitting variance-balanced orthogonal split')
    rotation, split, rotation_stats = variance_balanced_rotation(doc_matrix)
    rotated_documents = (doc_matrix @ rotation).astype(np.float32, copy=False)
    rotated_queries = (query_matrix @ rotation).astype(np.float32, copy=False)
    original_scores = query_matrix @ doc_matrix.T
    rotated_scores = rotated_queries @ rotated_documents.T
    dot_error = float(np.max(np.abs(original_scores - rotated_scores)))
    del rotated_scores

    log('fitting left product codebook')
    left_centroids, left_assignments, left_history = euclidean_kmeans(
        rotated_documents[:, :split],
        clusters=args.subspace_clusters,
        iterations=args.kmeans_iterations,
        seed=args.seed,
        device=device,
    )
    log('fitting right product codebook')
    right_centroids, right_assignments, right_history = euclidean_kmeans(
        rotated_documents[:, split:],
        clusters=args.subspace_clusters,
        iterations=args.kmeans_iterations,
        seed=args.seed + 1,
        device=device,
    )
    assignments = np.column_stack((left_assignments, right_assignments))
    postings, source_stats = composite_postings(
        left_assignments,
        right_assignments,
        clusters=args.subspace_clusters,
    )
    reconstructed = np.concatenate(
        (
            left_centroids[left_assignments.astype(np.int64)],
            right_centroids[right_assignments.astype(np.int64)],
        ),
        axis=1,
    )
    reconstruction_mse = float(np.mean((rotated_documents - reconstructed) ** 2))
    reconstruction_cosine = float(np.mean(
        np.sum(rotated_documents * reconstructed, axis=1)
        / np.maximum(
            np.linalg.norm(rotated_documents, axis=1)
            * np.linalg.norm(reconstructed, axis=1),
            1.0e-12,
        )
    ))
    source_stats.update({
        'rotation': rotation_stats,
        'dot_parity_max_error': dot_error,
        'reconstruction_mse': reconstruction_mse,
        'reconstruction_cosine': reconstruction_cosine,
        'left_kmeans_final': left_history[-1],
        'right_kmeans_final': right_history[-1],
    })
    composite_basis = save_basis(
        args.output_dir / 'composite_basis.npz',
        rotation=rotation,
        split=split,
        left_centroids=left_centroids,
        right_centroids=right_centroids,
        assignments=assignments,
        doc_ids=doc_ids,
    )

    dense_rows = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    id_to_document = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    dense_neighbors = np.asarray(
        [
            [id_to_document[doc_id] for doc_id in row]
            for row in dense_rows
        ],
        dtype=np.int64,
    )
    candidates: dict[str, list[np.ndarray]] = {
        f'deterministic_{budget}': [] for budget in budgets
    }
    candidates.update({f'oracle_{budget}': [] for budget in budgets})
    costs: dict[str, list[tuple[int, int]]] = {
        key: [] for key in candidates
    }
    log('enumerating composite posting keys')
    for query_index, query in enumerate(rotated_queries):
        scores = key_scores(
            query,
            left_centroids,
            right_centroids,
            split=split,
        )
        for budget in budgets:
            deterministic, deterministic_cost = deterministic_candidates(
                postings,
                scores,
                budget=budget,
            )
            oracle, oracle_cost = oracle_candidates(
                postings,
                scores,
                dense_neighbors[query_index],
                assignments,
                clusters=args.subspace_clusters,
                budget=budget,
            )
            candidates[f'deterministic_{budget}'].append(deterministic)
            candidates[f'oracle_{budget}'].append(oracle)
            costs[f'deterministic_{budget}'].append(deterministic_cost)
            costs[f'oracle_{budget}'].append(oracle_cost)

    candidate_surface = save_surface(
        args.output_dir / 'candidate_surface.npz',
        candidates,
    )
    qrels, qrels_identity = load_matching_qrels(
        args.reference_root / 'fiqa' / 'quality_qrels.json',
        dataset='fiqa',
        query_ids=query_ids,
        doc_ids=doc_ids,
    )
    all_queries = np.arange(len(query_ids), dtype=np.int64)
    frontier = {}
    for budget in budgets:
        frontier[str(budget)] = {}
        for variant in ('deterministic', 'oracle'):
            name = f'{variant}_{budget}'
            frontier[str(budget)][variant] = evaluate_candidates(
                candidates[name],
                costs[name],
                all_queries,
                score_matrix=original_scores,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
                candidate_k=args.candidate_k,
            )

    m1565 = json.loads(args.m1565_summary.read_text(encoding='utf-8'))
    gate = evaluate_gate(
        frontier=frontier,
        source=source_stats,
        dot_error=dot_error,
        document_count=len(doc_ids),
        m1565=m1565,
    )
    payload = {
        'schema': SCHEMA,
        'decision': gate['decision'],
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'dataset': {
            'dataset': 'fiqa',
            'documents': len(doc_ids),
            'queries': len(query_ids),
            'qrel_queries': len(qrels),
            'qrels_identity': qrels_identity,
        },
        'source': source_stats,
        'basis': composite_basis,
        'candidate_surface': candidate_surface,
        'frontier': frontier,
        'm1565_reference': {
            'route1000': m1565['frontier']['1000']['centroid'],
            'route2048': m1565['frontier']['2048']['centroid'],
            'exact_dense': m1565['exact_dense'],
        },
        'gate': gate,
    }
    summary_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        logger = task.get_logger()
        for budget in budgets:
            for variant in ('deterministic', 'oracle'):
                row = frontier[str(budget)][variant]
                logger.report_scalar(
                    'dense_overlap_at_100',
                    f'{variant}_{budget}',
                    iteration=0,
                    value=row['dense_overlap_at_100'],
                )
                logger.report_scalar(
                    'dense_overlap_at_256',
                    f'{variant}_{budget}',
                    iteration=0,
                    value=row['dense_overlap_at_256'],
                )
        task.upload_artifact('summary', artifact_object=summary_path)
        task.upload_artifact('basis', artifact_object=args.output_dir / 'composite_basis.npz')
        task.upload_artifact(
            'candidate_surface',
            artifact_object=args.output_dir / 'candidate_surface.npz',
        )
        task.close()
    log(f"decision={payload['decision']}")
    log(f'wrote {summary_path}')


if __name__ == '__main__':
    main()
