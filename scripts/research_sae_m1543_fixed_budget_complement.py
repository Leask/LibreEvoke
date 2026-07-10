#!/usr/bin/env python3
"""Measure fixed-budget complementarity of M1542 routes and BM25."""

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

from audit_m1520_ursi_posting_surface import load_qrels, load_rankings, mean_fields
from build_m1520_ursi_codebook import iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    resolve_device,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    build_index,
    dense_rankings,
    document_rotation,
    empty_accumulator,
    encode_dense_rows,
    ordered_ids,
    record,
    summarize,
    tail_scores,
)
from research_sae_m1542_corpus_route_posting_capacity import (
    build_route_index,
    route_candidates,
    spherical_kmeans,
)


SCHEMA = 'm1543_fixed_budget_complement_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--route-budget', type=float, default=0.10)
    parser.add_argument('--total-budget', type=float, default=0.15)
    parser.add_argument('--document-active', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1543)
    parser.add_argument('--clearml-project', default='II42/M1543')
    parser.add_argument(
        '--clearml-task',
        default='m1543-fixed-budget-complement',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1543] {message}', flush=True)


def fixed_union(
    semantic: Sequence[int],
    bm25: Sequence[int],
    *,
    total_budget: int,
) -> tuple[np.ndarray, int]:
    selected = list(dict.fromkeys(int(value) for value in semantic))
    seen = set(selected)
    lexical_added = 0
    for document in bm25:
        value = int(document)
        if value in seen:
            continue
        if len(selected) >= total_budget:
            break
        selected.append(value)
        seen.add(value)
        lexical_added += 1
    return np.asarray(sorted(selected), dtype=np.int64), lexical_added


def weighted_rrf_scores(
    candidates: np.ndarray,
    semantic_ranking: Sequence[int],
    bm25_ranking: Sequence[int],
    *,
    semantic_weight: float,
    bm25_weight: float,
    rrf_k: float,
) -> np.ndarray:
    semantic_rank = {
        int(document): rank
        for rank, document in enumerate(semantic_ranking, start=1)
    }
    bm25_rank = {
        int(document): rank
        for rank, document in enumerate(bm25_ranking, start=1)
    }
    scores = []
    for document in candidates.tolist():
        score = 0.0
        if document in semantic_rank:
            score += semantic_weight / (rrf_k + semantic_rank[document])
        if document in bm25_rank:
            score += bm25_weight / (rrf_k + bm25_rank[document])
        scores.append(score)
    return np.asarray(scores, dtype=np.float32)


def ranked_indices(indices: np.ndarray, scores: np.ndarray) -> list[int]:
    order = sorted(
        range(len(indices)),
        key=lambda offset: (-float(scores[offset]), int(indices[offset])),
    )
    return [int(indices[offset]) for offset in order]


def ids_to_indices(values: Sequence[str], by_id: Mapping[str, int]) -> list[int]:
    return [by_id[value] for value in values if value in by_id]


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
    all_queries = list(iter_text_rows(dataset_root / 'queries.jsonl'))
    qrels = load_qrels(reference_root / 'quality_qrels.json', dataset)
    queries = [row for row in all_queries if row.row_id in qrels]
    reference_bm25 = load_rankings(
        reference_root / 'bm25_rankings.jsonl', dataset
    )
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
    by_id = {value: index for index, value in enumerate(doc_ids)}
    query_ids = [row.row_id for row in queries]
    dense_full = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    rotation = document_rotation(doc_matrix)
    rotated_docs = doc_matrix @ rotation
    rotated_queries = query_matrix @ rotation
    tail_index = build_index(
        doc_ids,
        rotated_docs,
        active=args.document_active,
        sketch_dims=args.sketch_dims,
    )
    cluster_count = int(math.ceil(len(documents) / args.target_cell_size))
    seed = args.seed + sum(ord(value) for value in dataset)
    centroids, _assignments, history = spherical_kmeans(
        doc_matrix,
        clusters=cluster_count,
        iterations=args.kmeans_iterations,
        seed=seed,
    )
    route = build_route_index(
        doc_matrix,
        centroids,
        assignments_per_document=2,
    )
    variants = {
        name: empty_accumulator()
        for name in (
            'dense_equal_budget',
            'bm25_equal_budget',
            'route10_tail256',
            'union_tail256',
            'union_p1_rrf_a0125',
            'union_dense_upper',
        )
    }
    lexical_added_rows = []
    route_read_rows = []
    doc_count = len(documents)
    route_budget = max(100, int(math.ceil(doc_count * args.route_budget)))
    total_budget = max(100, int(math.ceil(doc_count * args.total_budget)))
    for query_index, (query_id, dense_row) in enumerate(
        zip(query_ids, dense_full, strict=True)
    ):
        qrel = qrels[query_id]
        dense_indices = np.asarray(
            ids_to_indices(dense_row[:total_budget], by_id), dtype=np.int64
        )
        dense_scores = doc_matrix[dense_indices] @ query_matrix[query_index]
        bm25_ids = reference_bm25[query_id]
        bm25_indices = ids_to_indices(bm25_ids, by_id)
        bm25_budget_indices = np.asarray(
            bm25_indices[:total_budget], dtype=np.int64
        )
        bm25_budget_scores = np.asarray(
            [-float(rank) for rank in range(1, len(bm25_budget_indices) + 1)],
            dtype=np.float32,
        )
        route_indices, _route_scores, route_reads, _probes = route_candidates(
            route,
            query_matrix[query_index],
            candidate_budget=route_budget,
        )
        route_tail_scores = tail_scores(
            tail_index, route_indices, rotated_queries[query_index]
        )
        route_order = ranked_indices(route_indices, route_tail_scores)
        union, lexical_added = fixed_union(
            route_order,
            bm25_indices,
            total_budget=total_budget,
        )
        lexical_added_rows.append(float(lexical_added))
        route_read_rows.append(float(route_reads))
        union_tail_scores = tail_scores(
            tail_index, union, rotated_queries[query_index]
        )
        union_semantic_order = ranked_indices(union, union_tail_scores)
        union_rrf_scores = weighted_rrf_scores(
            union,
            union_semantic_order,
            bm25_indices,
            semantic_weight=args.semantic_weight,
            bm25_weight=args.bm25_weight,
            rrf_k=args.rrf_k,
        )
        exact_scores = doc_matrix[union] @ query_matrix[query_index]
        rows = {
            'dense_equal_budget': (dense_indices, dense_scores, doc_count),
            'bm25_equal_budget': (
                bm25_budget_indices,
                bm25_budget_scores,
                0,
            ),
            'route10_tail256': (
                route_indices,
                route_tail_scores,
                route_reads,
            ),
            'union_tail256': (union, union_tail_scores, route_reads),
            'union_p1_rrf_a0125': (union, union_rrf_scores, route_reads),
            'union_dense_upper': (union, exact_scores, route_reads),
        }
        for name, (indices, scores, posting_reads) in rows.items():
            ranking = ordered_ids(
                doc_ids, indices, scores, limit=args.candidate_k
            )
            touched = {doc_ids[int(value)] for value in indices}
            record(
                variants[name],
                ranking=ranking,
                touched=touched,
                dense=dense_row,
                qrel=qrel,
                posting_reads=posting_reads,
                raw_union=len(indices),
                reranked=len(indices),
                doc_count=doc_count,
            )
    return {
        'dataset': dataset,
        'documents': doc_count,
        'queries': len(queries),
        'cluster_count': cluster_count,
        'kmeans_history': history,
        'route_budget_documents': route_budget,
        'total_budget_documents': total_budget,
        'lexical_added_mean': statistics.fmean(lexical_added_rows),
        'route_posting_reads_mean': statistics.fmean(route_read_rows),
        'variants': {name: summarize(value) for name, value in variants.items()},
    }


def capacity_gate(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passes = 0
    safe = True
    rows = []
    for dataset in datasets:
        variants = dataset['variants']
        dense_cub = variants['dense_equal_budget']['quality'][
            'candidate_upper_bound'
        ]
        bm25_cub = variants['bm25_equal_budget']['quality'][
            'candidate_upper_bound'
        ]
        union = variants['union_dense_upper']
        union_cub = union['quality']['candidate_upper_bound']
        baseline = max(dense_cub, bm25_cub)
        improvement = union_cub >= baseline + 0.005
        row_safe = union_cub >= baseline - 0.01
        union_safe = union['raw_union_ratio_mean'] <= 0.151
        passed = improvement and union_safe
        passes += int(passed)
        safe &= row_safe and union_safe
        rows.append(
            {
                'dataset': dataset['dataset'],
                'dense_equal_budget_cub': dense_cub,
                'bm25_equal_budget_cub': bm25_cub,
                'union_cub': union_cub,
                'improvement': union_cub - baseline,
                'strict_improvement_pass': improvement,
                'row_safe': row_safe,
                'union_safe': union_safe,
                'pass': passed,
            }
        )
    return {
        'dataset_passes': passes,
        'row_safe': safe,
        'capacity_authorized': passes >= 2 and safe,
        'datasets': rows,
    }


def macro_rows(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for name in datasets[0]['variants']:
        rows = [dataset['variants'][name] for dataset in datasets]
        output[name] = {
            'quality': mean_fields([row['quality'] for row in rows]),
            'dense_overlap_at_10': statistics.fmean(
                row['dense_overlap_at_10'] for row in rows
            ),
            'dense_overlap_at_100': statistics.fmean(
                row['dense_overlap_at_100'] for row in rows
            ),
            'posting_read_ratio_mean': statistics.fmean(
                row['posting_read_ratio_mean'] for row in rows
            ),
            'raw_union_ratio_mean': statistics.fmean(
                row['raw_union_ratio_mean'] for row in rows
            ),
        }
    return output


def retrieval_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
) -> dict[str, Any]:
    dense = macro['dense_equal_budget']['quality']
    bm25 = macro['bm25_equal_budget']['quality']
    fusion = macro['union_p1_rrf_a0125']['quality']
    checks = {
        'macro_recall_improves': fusion['recall_at_100']
        > max(dense['recall_at_100'], bm25['recall_at_100']),
        'macro_map_improves': fusion['map_at_100']
        > max(dense['map_at_100'], bm25['map_at_100']),
        'macro_ndcg_floor': fusion['ndcg_at_10']
        >= 0.98 * max(dense['ndcg_at_10'], bm25['ndcg_at_10']),
        'macro_mrr_floor': fusion['mrr_at_20']
        >= 0.98 * max(dense['mrr_at_20'], bm25['mrr_at_20']),
    }
    rows = []
    row_safe = True
    for dataset in datasets:
        variants = dataset['variants']
        dense_row = variants['dense_equal_budget']['quality']
        bm25_row = variants['bm25_equal_budget']['quality']
        fusion_row = variants['union_p1_rrf_a0125']['quality']
        safe = (
            fusion_row['recall_at_100']
            >= 0.90 * max(dense_row['recall_at_100'], bm25_row['recall_at_100'])
            and fusion_row['ndcg_at_10']
            >= 0.90 * max(dense_row['ndcg_at_10'], bm25_row['ndcg_at_10'])
        )
        row_safe &= safe
        rows.append({'dataset': dataset['dataset'], 'row_safe': safe})
    return {
        **checks,
        'all_rows_safe': row_safe,
        'retrieval_authorized': all(checks.values()) and row_safe,
        'datasets': rows,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1543 Fixed-Budget Complement Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Gates',
        '',
        f"- Capacity rows: `{payload['capacity_gate']['dataset_passes']}/3`",
        f"- Capacity authorized: `{payload['capacity_gate']['capacity_authorized']}`",
        f"- Retrieval authorized: `{payload['retrieval_gate']['retrieval_authorized']}`",
        '',
        '## Equal-Budget Results',
        '',
        '| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Union |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    sources = (
        'dense_equal_budget',
        'bm25_equal_budget',
        'route10_tail256',
        'union_tail256',
        'union_p1_rrf_a0125',
        'union_dense_upper',
    )
    for dataset in payload['datasets']:
        for source in sources:
            row = dataset['variants'][source]
            quality = row['quality']
            lines.append(
                f"| {dataset['dataset']} | {source} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['raw_union_ratio_mean']:.6f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if not math.isclose(args.route_budget, 0.10):
        raise ValueError('M1543 contract fixes route budget at 0.10')
    if not math.isclose(args.total_budget, 0.15):
        raise ValueError('M1543 contract fixes total budget at 0.15')
    if not math.isclose(args.semantic_weight, 0.875):
        raise ValueError('M1543 contract fixes semantic weight at 0.875')
    if not math.isclose(args.bm25_weight, 0.125):
        raise ValueError('M1543 contract fixes BM25 weight at 0.125')
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    task = init_clearml(args)
    tokenizer, encoder = load_encoder(args.model_path, device)
    datasets = []
    names = [value.strip() for value in args.datasets.split(',') if value.strip()]
    for dataset in names:
        datasets.append(
            evaluate_dataset(
                dataset,
                args=args,
                tokenizer=tokenizer,
                encoder=encoder,
                device=device,
            )
        )
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets)
    retrieval = retrieval_gate(datasets, macro)
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_fixed_complement_to_native_validation'
        interpretation = (
            'The fixed semantic/lexical union and frozen P1 rank fusion both '
            'passed. Validate the exact policy through the native index path.'
        )
    elif capacity['capacity_authorized']:
        decision = 'authorize_one_constrained_global_scorer'
        interpretation = (
            'The fixed union contains complementary relevant documents, but '
            'the frozen P1 rank policy cannot place them safely. One global '
            'listwise scorer over this frozen candidate source is authorized.'
        )
    else:
        decision = 'stop_route_complement_family'
        interpretation = (
            'The fixed semantic/lexical union does not add reliable equal-budget '
            'candidate capacity. Do not train a selector or reranker on it.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only',
        'datasets': datasets,
        'macro': macro,
        'capacity_gate': capacity,
        'retrieval_gate': retrieval,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1543-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
