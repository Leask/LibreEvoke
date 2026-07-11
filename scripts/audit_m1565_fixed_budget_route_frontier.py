#!/usr/bin/env python3
"""Audit corpus-route postings at fixed absolute candidate budgets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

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
from research_sae_m1542_corpus_route_posting_capacity import spherical_kmeans
from research_sae_m1560_dense_neighborhood_posting import (
    build_assigned_route_index,
)
from research_sae_m1561_query_document_route_source import (
    evaluate_exact_dense,
    evaluate_index,
    route_load_stats,
)
from research_sae_m1563_soar_spilled_route import (
    centroid_dual_assignments,
    load_matching_qrels,
)


SCHEMA = 'm1565_fixed_budget_route_frontier_v1'
METRICS = (
    'dense_overlap_at_10',
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'posting_read_ratio_mean',
    'raw_union_ratio_mean',
    'route_probes_mean',
)
QUALITY_METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
    'touched_upper_bound',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--m1564-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--candidate-budgets', default='256,512,1000,2048')
    parser.add_argument('--anchor-ratio', type=float, default=0.15)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1542)
    parser.add_argument('--clearml-project', default='II42/M1565')
    parser.add_argument(
        '--clearml-task',
        default='m1565a-fixed-budget-route-frontier',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1565] {message}', flush=True)


def parse_budgets(raw: str) -> list[int]:
    budgets = sorted({int(value.strip()) for value in raw.split(',') if value})
    if not budgets or any(value < 100 for value in budgets):
        raise ValueError('candidate budgets must be unique integers >= 100')
    if 1000 not in budgets or 2048 not in budgets:
        raise ValueError('M1565 requires the 1000 and 2048 decision budgets')
    return budgets


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_basis(
    path: Path,
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    centroids: np.ndarray,
    assignments: np.ndarray,
    weights: np.ndarray,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
) -> dict[str, Any]:
    np.savez(
        path,
        doc_matrix=doc_matrix.astype(np.float32, copy=False),
        query_matrix=query_matrix.astype(np.float32, copy=False),
        centroids=centroids.astype(np.float32, copy=False),
        assignments=assignments.astype(np.int32, copy=False),
        weights=weights.astype(np.float32, copy=False),
        doc_ids=np.asarray(doc_ids),
        query_ids=np.asarray(query_ids),
    )
    return {
        'path': str(path),
        'bytes': path.stat().st_size,
        'sha256': file_sha256(path),
        'qrels_free': True,
    }


def anchor_delta(
    observed: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    deltas: dict[str, float] = {}
    for policy in ('centroid', 'oracle'):
        for metric in METRICS:
            key = f'{policy}.{metric}'
            deltas[key] = abs(
                float(observed[policy][metric])
                - float(reference[policy][metric])
            )
        for metric in QUALITY_METRICS:
            key = f'{policy}.quality.{metric}'
            deltas[key] = abs(
                float(observed[policy]['quality'][metric])
                - float(reference[policy]['quality'][metric])
            )
    return {
        'maximum_absolute_delta': max(deltas.values(), default=0.0),
        'fields': deltas,
    }


def metric_ratio(value: float, reference: float) -> float:
    return value / max(reference, 1.0e-12)


def policy_checks(
    row: Mapping[str, Any],
    exact: Mapping[str, Any],
    *,
    oracle: bool,
) -> dict[str, bool]:
    if oracle:
        return {
            'o100': float(row['dense_overlap_at_100']) >= 0.98,
            'o256': float(row['dense_overlap_at_256']) >= 0.95,
        }
    quality = row['quality']
    exact_quality = exact['quality']
    return {
        'o10': float(row['dense_overlap_at_10']) >= 0.99,
        'o100': float(row['dense_overlap_at_100']) >= 0.95,
        'o256': float(row['dense_overlap_at_256']) >= 0.90,
        'recall_ratio': metric_ratio(
            float(quality['recall_at_100']),
            float(exact_quality['recall_at_100']),
        ) >= 0.98,
        'ndcg_ratio': metric_ratio(
            float(quality['ndcg_at_10']),
            float(exact_quality['ndcg_at_10']),
        ) >= 0.995,
        'map_ratio': metric_ratio(
            float(quality['map_at_100']),
            float(exact_quality['map_at_100']),
        ) >= 0.995,
        'mrr_ratio': metric_ratio(
            float(quality['mrr_at_20']),
            float(exact_quality['mrr_at_20']),
        ) >= 0.995,
    }


def evaluate_gate(
    *,
    dataset: Mapping[str, Any],
    frontier: Mapping[str, Any],
    exact: Mapping[str, Any],
    anchor: Mapping[str, Any],
) -> dict[str, Any]:
    row1000 = frontier['1000']
    row2048 = frontier['2048']
    integrity = {
        'official_full_root': (
            dataset['documents'] == 57638
            and dataset['qrel_queries'] == 648
        ),
        'anchor_parity': anchor['maximum_absolute_delta'] <= 1.0e-9,
        'budget_1000': (
            row1000['centroid']['raw_union_ratio_mean']
            <= (1000.0 / dataset['documents']) + 1.0e-12
        ),
        'reads_1000': (
            row1000['centroid']['posting_read_ratio_mean'] <= 0.05
        ),
    }
    deterministic1000 = policy_checks(
        row1000['centroid'],
        exact,
        oracle=False,
    )
    oracle1000 = policy_checks(
        row1000['oracle'],
        exact,
        oracle=True,
    )
    deterministic2048 = policy_checks(
        row2048['centroid'],
        exact,
        oracle=False,
    )
    oracle2048 = policy_checks(
        row2048['oracle'],
        exact,
        oracle=True,
    )
    valid = all(integrity.values())
    deterministic_pass = valid and all(deterministic1000.values())
    oracle_pass = valid and all(oracle1000.values())
    high_cost_pass = valid and all(deterministic2048.values())
    if deterministic_pass and oracle_pass:
        decision = 'authorize_m1566_single_index_lexical_replay'
    elif oracle_pass:
        decision = 'authorize_hi2_cluster_selector_distillation'
    elif high_cost_pass:
        decision = 'retain_high_cost_route_diagnostic_only'
    elif valid and all(oracle2048.values()):
        decision = 'retain_high_cost_oracle_diagnostic_only'
    elif valid:
        decision = 'stop_corpus_route_source_capacity'
    else:
        decision = 'stop_m1565_integrity_failure'
    return {
        'decision': decision,
        'passed': decision.startswith('authorize_'),
        'integrity': integrity,
        'deterministic_1000': deterministic1000,
        'oracle_1000': oracle1000,
        'deterministic_2048': deterministic2048,
        'oracle_2048': oracle2048,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    dataset = payload['dataset']
    lines = [
        '# M1565 Fixed-Budget Route Frontier',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Surface',
        '',
        f"- Documents: {dataset['documents']}",
        f"- Queries: {dataset['queries']}",
        f"- Routes: {dataset['cluster_count']}",
        f"- Basis SHA-256: `{payload['basis']['sha256']}`",
        '',
        '## Frontier',
        '',
        '| Budget | Policy | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | '
        'MAP@100 | MRR@20 | CUB | Reads | Probes |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for budget, variants in payload['frontier'].items():
        for policy in ('centroid', 'oracle'):
            row = variants[policy]
            quality = row['quality']
            lines.append(
                f'| {budget} | {policy} | '
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['posting_read_ratio_mean']:.6f} | "
                f"{row['route_probes_mean']:.2f} |"
            )
    lines.extend(
        [
            '',
            '## Gate',
            '',
            '```json',
            json.dumps(payload['gate'], indent=2, sort_keys=True),
            '```',
            '',
            '## M1564 Anchor Parity',
            '',
            '```json',
            json.dumps(payload['anchor_parity'], indent=2, sort_keys=True),
            '```',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    if args.datasets != 'fiqa':
        raise ValueError('M1565 is fixed to official FiQA')
    if args.anchor_ratio != 0.15:
        raise ValueError('M1565 parity anchor is fixed to 15%')
    budgets = parse_budgets(args.candidate_budgets)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    task = init_clearml(args)
    tokenizer, encoder = load_encoder(args.model_path, device)

    root = args.data_root / 'fiqa'
    reference_root = args.reference_root / 'fiqa'
    documents = list(iter_text_rows(root / 'documents.jsonl', allow_empty=True))
    queries = list(iter_text_rows(root / 'queries.jsonl'))
    log(f'encoding docs={len(documents)} queries={len(queries)}')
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
    seed = args.seed + sum(ord(value) for value in 'fiqa')
    log(f'fitting routes={cluster_count} iterations={args.kmeans_iterations}')
    centroids, _primary, kmeans_history = spherical_kmeans(
        doc_matrix,
        clusters=cluster_count,
        iterations=args.kmeans_iterations,
        seed=seed,
    )
    assignments, weights = centroid_dual_assignments(doc_matrix, centroids)
    route_index = build_assigned_route_index(centroids, assignments, weights)
    basis = save_basis(
        args.output_dir / 'route_basis.npz',
        doc_matrix=doc_matrix,
        query_matrix=query_matrix,
        centroids=centroids,
        assignments=assignments,
        weights=weights,
        doc_ids=doc_ids,
        query_ids=query_ids,
    )
    log(f"saved qrels-free basis bytes={basis['bytes']}")

    qrels, qrels_identity = load_matching_qrels(
        reference_root / 'quality_qrels.json',
        dataset='fiqa',
        query_ids=query_ids,
        doc_ids=doc_ids,
    )
    qrel_indices = np.asarray(
        [index for index, query_id in enumerate(query_ids) if query_id in qrels],
        dtype=np.int64,
    )
    exact = evaluate_exact_dense(
        qrel_indices,
        dense_rows=dense_rows,
        query_ids=query_ids,
        doc_ids=doc_ids,
        qrels=qrels,
    )
    anchor_budget = int(math.ceil(len(documents) * args.anchor_ratio))
    all_budgets = sorted(set(budgets + [anchor_budget]))
    frontier = {}
    for budget in all_budgets:
        log(f'evaluating candidate_budget={budget}')
        frontier[str(budget)] = evaluate_index(
            route_index,
            qrel_indices,
            query_matrix=query_matrix,
            score_matrix=score_matrix,
            dense_neighbors=dense_neighbors,
            dense_rows=dense_rows,
            query_ids=query_ids,
            doc_ids=doc_ids,
            qrels=qrels,
            candidate_budget=budget,
            candidate_k=args.candidate_k,
        )

    m1564 = json.loads(args.m1564_summary.read_text(encoding='utf-8'))
    anchor = anchor_delta(
        frontier[str(anchor_budget)],
        m1564['dataset']['variants']['centroid_dual'],
    )
    dataset_identity = {
        'dataset': 'fiqa',
        'documents': len(documents),
        'queries': len(queries),
        'qrel_queries': len(qrel_indices),
        'cluster_count': cluster_count,
        'anchor_budget': anchor_budget,
        'qrels_identity': qrels_identity,
    }
    gate = evaluate_gate(
        dataset=dataset_identity,
        frontier=frontier,
        exact=exact,
        anchor=anchor,
    )
    payload = {
        'schema': SCHEMA,
        'decision': gate['decision'],
        'elapsed_seconds': time.time() - started,
        'literature_basis': ['arXiv:2210.05521', 'arXiv:2404.00774'],
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'dataset': dataset_identity,
        'basis': basis,
        'kmeans_history': kmeans_history,
        'source': {
            'assignments_per_document': 2,
            'load': route_load_stats(route_index),
        },
        'exact_dense': exact,
        'frontier': frontier,
        'anchor_parity': anchor,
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
        task.upload_artifact('m1565_summary', artifact_object=summary_path)
        task.upload_artifact('m1565_report', artifact_object=report_path)
        task.close()
    log(f"decision={payload['decision']} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
