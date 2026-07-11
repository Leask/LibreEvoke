#!/usr/bin/env python3
"""Test a protected third query-residual edge at equal route fanout."""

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
    bipartite_residual_assignments,
    direct_edge_coverage,
    evaluate_exact_dense,
    evaluate_index,
    metric_delta,
    parity_check,
    parse_seeds,
    route_load_stats,
    split_query_indices,
)


SCHEMA = 'm1562_protected_query_residual_route_v1'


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
    parser.add_argument('--split-seeds', default='1562,2562,3562')
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1542)
    parser.add_argument('--clearml-project', default='II42/M1562')
    parser.add_argument(
        '--clearml-task',
        default='m1562a-protected-query-residual-route',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1562] {message}', flush=True)


def build_centroid_index(
    documents: np.ndarray,
    centroids: np.ndarray,
    *,
    fanout: int,
) -> tuple[np.ndarray, Any]:
    scores = normalize_rows(documents) @ normalize_rows(centroids).T
    assignments = top_routes(scores, fanout)
    weights = np.take_along_axis(scores, assignments, axis=1).astype(
        np.float32
    )
    return assignments, build_assigned_route_index(
        centroids,
        assignments,
        weights,
    )


def source_record(
    index: Any,
    *,
    document_count: int,
    source_stats: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    return {
        **dict(source_stats or {}),
        'load': route_load_stats(index),
        'storage': route_storage(index, doc_count=document_count),
    }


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
    dual_assignments, dual_index = build_centroid_index(
        doc_matrix,
        centroids,
        fanout=2,
    )
    triple_assignments, triple_index = build_centroid_index(
        doc_matrix,
        centroids,
        fanout=3,
    )
    query_scores = normalize_rows(query_matrix) @ normalize_rows(centroids).T
    query_routes = top_routes(query_scores, min(4, cluster_count))
    all_query_indices = np.arange(len(queries), dtype=np.int64)
    all_assignments, all_weights, all_stats = (
        bipartite_residual_assignments(
            doc_matrix,
            centroids,
            query_routes,
            dense_neighbors,
            all_query_indices,
            base_fanout=2,
        )
    )
    all_index = build_assigned_route_index(
        centroids,
        all_assignments,
        all_weights,
    )

    # The posting sources are frozen before qrels enter evaluation.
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
        dual_index,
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
        train_assignments, train_weights, train_stats = (
            bipartite_residual_assignments(
                doc_matrix,
                centroids,
                query_routes,
                dense_neighbors,
                train_indices,
                base_fanout=2,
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
        indices = {
            'centroid_dual': dual_index,
            'centroid_triple': triple_index,
            'train_protected_triple': train_index,
            'all_query_protected_triple': all_index,
        }
        variants = {
            'exact_bge_dense': evaluate_exact_dense(
                eval_indices,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
            ),
            **{
                name: evaluate_index(
                    index,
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
                )
                for name, index in indices.items()
            },
        }
        coverage = {}
        for name, assignments in (
            ('centroid_dual', dual_assignments),
            ('centroid_triple', triple_assignments),
            ('train_protected_triple', train_assignments),
            ('all_query_protected_triple', all_assignments),
        ):
            coverage[name] = {
                'train_at_4': direct_edge_coverage(
                    assignments,
                    query_routes,
                    dense_neighbors,
                    train_indices,
                    route_depth=4,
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
                'heldout_qrel_queries': len(eval_indices),
                'train_source': source_record(
                    train_index,
                    document_count=len(documents),
                    source_stats=train_stats,
                ),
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
        'centroid_dual_source': source_record(
            dual_index,
            document_count=len(documents),
        ),
        'centroid_triple_source': source_record(
            triple_index,
            document_count=len(documents),
        ),
        'all_query_source': source_record(
            all_index,
            document_count=len(documents),
            source_stats=all_stats,
        ),
        'full_centroid': full_centroid,
        'splits': splits,
    }


def mean_delta(
    splits: Sequence[dict[str, Any]],
    source: str,
    policy: str,
    field: str,
) -> float:
    return statistics.fmean(
        metric_delta(
            split['variants'][source][policy],
            split['variants']['centroid_triple'][policy],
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
        capacity_delta = {
            field: mean_delta(
                splits,
                'all_query_protected_triple',
                'centroid',
                field,
            )
            for field in (
                'dense_overlap_at_10',
                'dense_overlap_at_100',
                'dense_overlap_at_256',
            )
        }
        capacity_oracle = mean_delta(
            splits,
            'all_query_protected_triple',
            'oracle',
            'dense_overlap_at_100',
        )
        capacity_cost = all(
            split['variants']['all_query_protected_triple']['centroid'][
                'raw_union_ratio_mean'
            ] <= 0.151
            and split['variants']['all_query_protected_triple']['centroid'][
                'posting_read_ratio_mean'
            ] <= 0.451
            for split in splits
        )
        capacity_checks = {
            'centroid_o100_gain': capacity_delta[
                'dense_overlap_at_100'
            ] >= 0.05,
            'oracle_o100_gain': capacity_oracle >= 0.03,
            'o10_floor': capacity_delta['dense_overlap_at_10'] >= -0.01,
            'o256_floor': capacity_delta['dense_overlap_at_256'] >= -0.01,
            'cost': capacity_cost,
        }
        capacity_rows.append(
            {
                'dataset': dataset['dataset'],
                'deltas': {
                    **capacity_delta,
                    'oracle_dense_overlap_at_100': capacity_oracle,
                },
                'checks': capacity_checks,
                'passed': all(capacity_checks.values()),
            }
        )

        transfer_delta = {
            field: mean_delta(
                splits,
                'train_protected_triple',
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
                split['variants']['train_protected_triple']['centroid'],
                split['variants']['centroid_triple']['centroid'],
                'dense_overlap_at_100',
            )
            for split in splits
        ]
        coverage_gain = statistics.fmean(
            split['coverage']['train_protected_triple']['heldout_at_4']
            - split['coverage']['centroid_triple']['heldout_at_4']
            for split in splits
        )
        dual_floor = all(
            split['variants']['train_protected_triple']['centroid'][
                'dense_overlap_at_100'
            ]
            >= split['variants']['centroid_dual']['centroid'][
                'dense_overlap_at_100'
            ]
            for split in splits
        )
        transfer_cost = all(
            split['variants']['train_protected_triple']['centroid'][
                'raw_union_ratio_mean'
            ] <= 0.151
            and split['variants']['train_protected_triple']['centroid'][
                'posting_read_ratio_mean'
            ] <= 0.451
            for split in splits
        )
        transfer_checks = {
            'mean_o100_gain': transfer_delta[
                'dense_overlap_at_100'
            ] >= 0.02,
            'every_split_o100_nonnegative': min(split_o100) >= 0.0,
            'o10_floor': transfer_delta['dense_overlap_at_10'] >= -0.005,
            'o256_floor': transfer_delta['dense_overlap_at_256'] >= -0.005,
            'edge_coverage_at_4_gain': coverage_gain > 0.0,
            'centroid_dual_floor': dual_floor,
            'cost': transfer_cost,
        }
        transfer_rows.append(
            {
                'dataset': dataset['dataset'],
                'deltas': transfer_delta,
                'split_o100_deltas': split_o100,
                'edge_coverage_at_4_gain': coverage_gain,
                'checks': transfer_checks,
                'passed': all(transfer_checks.values()),
            }
        )
    return {
        'capacity': {
            'passed': parity['passed'] and all(
                row['passed'] for row in capacity_rows
            ),
            'rows': capacity_rows,
        },
        'heldout_transfer': {
            'passed': parity['passed'] and all(
                row['passed'] for row in transfer_rows
            ),
            'rows': transfer_rows,
        },
    }


def decide(gates: Mapping[str, Any], parity: Mapping[str, Any]) -> str:
    if not parity['passed']:
        return 'stop_evaluator_parity_failure'
    if not gates['capacity']['passed']:
        return 'stop_query_bipartite_route_teacher'
    if not gates['heldout_transfer']['passed']:
        return 'test_corpus_query_coverage_before_training'
    return 'expand_protected_residual_source'


def macro_rows(
    datasets: Sequence[dict[str, Any]],
    source: str,
    policy: str,
) -> dict[str, Any]:
    rows = [
        split['variants'][source][policy]
        for dataset in datasets
        for split in dataset['splits']
    ]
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
        '# M1562 Protected Query-Residual Route Audit',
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
        '## Held-Out Matrix',
        '',
        '| Dataset | Seed | Source | Policy | O@10 | O@100 | O@256 | '
        'Recall@100 | NDCG@10 | Reads |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    sources = (
        'centroid_dual',
        'centroid_triple',
        'train_protected_triple',
        'all_query_protected_triple',
    )
    for dataset in payload['datasets']:
        for split in dataset['splits']:
            for source in sources:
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
        raise ValueError('M1562 requires candidate-k >= teacher-k >= 256')
    split_seeds = parse_seeds(args.split_seeds)
    if len(split_seeds) != 3 or args.train_fraction != 0.5:
        raise ValueError('M1562 gate requires three seeds and a 50/50 split')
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
    interpretations = {
        'stop_evaluator_parity_failure': (
            'The frozen centroid-dual row did not reproduce. Repair the '
            'evaluator before interpreting residual routes.'
        ),
        'stop_query_bipartite_route_teacher': (
            'Preserving both semantic routes does not give the query-edge '
            'teacher enough equal-cost capacity. Stop this teacher family.'
        ),
        'test_corpus_query_coverage_before_training': (
            'The protected source has transductive capacity but does not '
            'transfer. Test corpus-derived query coverage before training.'
        ),
        'expand_protected_residual_source': (
            'The protected query residual improves held-out access at equal '
            'triple-route cost. Expand to the frozen three-dataset surface.'
        ),
    }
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
                policy: macro_rows(datasets, source, policy)
                for policy in ('centroid', 'oracle')
            }
            for source in (
                'centroid_dual',
                'centroid_triple',
                'train_protected_triple',
                'all_query_protected_triple',
            )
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
        task.upload_artifact('m1562-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
