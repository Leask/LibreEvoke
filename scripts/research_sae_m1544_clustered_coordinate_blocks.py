#!/usr/bin/env python3
"""Audit clustered block pruning inside signed coordinate postings."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    CoordinateIndex,
    build_index,
    dense_rankings,
    document_rotation,
    empty_accumulator,
    encode_dense_rows,
    ordered_ids,
    record,
    ratio_at_least,
    summarize,
    tail_scores,
    topk_sparse,
)
from research_sae_m1542_corpus_route_posting_capacity import spherical_kmeans


SCHEMA = 'm1544_clustered_coordinate_blocks_v1'


@dataclass(frozen=True)
class PostingBlock:
    documents: tuple[int, ...]
    centroid: np.ndarray
    max_anchor_abs: float


@dataclass(frozen=True)
class BlockIndex:
    blocks: dict[tuple[int, int], tuple[PostingBlock, ...]]
    total_blocks: int
    total_edges: int
    summary_bytes_fp16: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-active', type=int, default=128)
    parser.add_argument('--query-active', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--block-size', type=int, default=16)
    parser.add_argument('--union-budget', type=float, default=0.15)
    parser.add_argument('--posting-read-budget', type=float, default=0.30)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1544)
    parser.add_argument('--clearml-project', default='II42/M1544')
    parser.add_argument(
        '--clearml-task',
        default='m1544-clustered-coordinate-blocks',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1544] {message}', flush=True)


def normalized_mean(matrix: np.ndarray) -> np.ndarray:
    value = np.mean(matrix, axis=0)
    norm = float(np.linalg.norm(value))
    if norm <= 1.0e-12:
        return value.astype(np.float32)
    return (value / norm).astype(np.float32)


def build_block_index(
    coordinate_index: CoordinateIndex,
    documents: np.ndarray,
    route_assignments: np.ndarray,
    *,
    block_size: int,
) -> BlockIndex:
    if block_size <= 0:
        raise ValueError('block size must be positive')
    output: dict[tuple[int, int], tuple[PostingBlock, ...]] = {}
    total_blocks = 0
    total_edges = 0
    for key, posting in coordinate_index.postings.items():
        by_route: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for document, value in posting:
            by_route[int(route_assignments[int(document)])].append(
                (int(document), float(value))
            )
        blocks = []
        for route in sorted(by_route):
            rows = by_route[route]
            rows.sort(key=lambda item: (-abs(item[1]), item[0]))
            for offset in range(0, len(rows), block_size):
                chunk = rows[offset : offset + block_size]
                indices = np.asarray(
                    [document for document, _value in chunk], dtype=np.int64
                )
                blocks.append(
                    PostingBlock(
                        documents=tuple(int(value) for value in indices),
                        centroid=normalized_mean(documents[indices]),
                        max_anchor_abs=max(abs(value) for _document, value in chunk),
                    )
                )
                total_edges += len(chunk)
        output[key] = tuple(blocks)
        total_blocks += len(blocks)
    summary_bytes = total_blocks * documents.shape[1] * 2
    return BlockIndex(
        blocks=output,
        total_blocks=total_blocks,
        total_edges=total_edges,
        summary_bytes_fp16=int(summary_bytes),
    )


def block_candidates(
    block_index: BlockIndex,
    query_sparse: np.ndarray,
    query_full: np.ndarray,
    *,
    union_budget: int,
    posting_read_budget: int,
) -> tuple[np.ndarray, int, int]:
    scored: list[tuple[float, int, int, PostingBlock]] = []
    summary_scans = 0
    for dimension in np.flatnonzero(query_sparse).tolist():
        query_value = float(query_sparse[dimension])
        sign = 1 if query_value > 0.0 else -1
        for block_index_value, block in enumerate(
            block_index.blocks.get((int(dimension), sign), ())
        ):
            semantic = max(0.0, float(block.centroid @ query_full))
            anchor = abs(query_value) * block.max_anchor_abs
            scored.append(
                (
                    -(semantic * anchor),
                    int(dimension),
                    int(block_index_value),
                    block,
                )
            )
            summary_scans += 1
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    candidates: set[int] = set()
    reads = 0
    for _score, _dimension, _block_ordinal, block in scored:
        if len(candidates) >= union_budget or reads >= posting_read_budget:
            break
        for document in block.documents:
            if len(candidates) >= union_budget or reads >= posting_read_budget:
                break
            reads += 1
            candidates.add(int(document))
    return np.asarray(sorted(candidates), dtype=np.int64), reads, summary_scans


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
    bm25 = load_rankings(reference_root / 'bm25_rankings.jsonl', dataset)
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
    dense = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    rotation = document_rotation(doc_matrix)
    rotated_docs = doc_matrix @ rotation
    rotated_queries = query_matrix @ rotation
    coordinate_index = build_index(
        doc_ids,
        rotated_docs,
        active=args.document_active,
        sketch_dims=args.sketch_dims,
    )
    query_sparse = topk_sparse(rotated_queries, args.query_active)
    cluster_count = int(math.ceil(len(documents) / args.target_cell_size))
    seed = args.seed + sum(ord(value) for value in dataset)
    _centroids, assignments, history = spherical_kmeans(
        doc_matrix,
        clusters=cluster_count,
        iterations=args.kmeans_iterations,
        seed=seed,
    )
    blocks = build_block_index(
        coordinate_index,
        doc_matrix,
        assignments,
        block_size=args.block_size,
    )
    variants = {
        name: empty_accumulator()
        for name in (
            'exact_bge_dense',
            'reference_bm25',
            'block_dense_upper',
            'block_tail256_int8',
        )
    }
    summary_scan_rows = []
    doc_count = len(documents)
    union_budget = max(100, int(math.ceil(doc_count * args.union_budget)))
    read_budget = max(100, int(math.ceil(doc_count * args.posting_read_budget)))
    for query_index, (query_id, dense_row) in enumerate(
        zip(query_ids, dense, strict=True)
    ):
        qrel = qrels[query_id]
        record(
            variants['exact_bge_dense'],
            ranking=dense_row,
            touched=set(dense_row),
            dense=dense_row,
            qrel=qrel,
            posting_reads=doc_count,
            raw_union=doc_count,
            reranked=doc_count,
            doc_count=doc_count,
        )
        bm25_row = bm25[query_id]
        record(
            variants['reference_bm25'],
            ranking=bm25_row,
            touched=set(bm25_row),
            dense=dense_row,
            qrel=qrel,
            posting_reads=0,
            raw_union=len(bm25_row),
            reranked=len(bm25_row),
            doc_count=doc_count,
        )
        candidates, reads, summary_scans = block_candidates(
            blocks,
            query_sparse[query_index],
            query_matrix[query_index],
            union_budget=union_budget,
            posting_read_budget=read_budget,
        )
        summary_scan_rows.append(float(summary_scans))
        exact_scores = doc_matrix[candidates] @ query_matrix[query_index]
        candidate_rows = {
            'block_dense_upper': exact_scores,
            'block_tail256_int8': tail_scores(
                coordinate_index,
                candidates,
                rotated_queries[query_index],
            ),
        }
        touched = {doc_ids[int(value)] for value in candidates}
        for name, scores in candidate_rows.items():
            ranking = ordered_ids(
                doc_ids, candidates, scores, limit=args.candidate_k
            )
            record(
                variants[name],
                ranking=ranking,
                touched=touched,
                dense=dense_row,
                qrel=qrel,
                posting_reads=reads,
                raw_union=len(candidates),
                reranked=len(candidates),
                doc_count=doc_count,
            )
    summaries = {name: summarize(value) for name, value in variants.items()}
    for name in ('block_dense_upper', 'block_tail256_int8'):
        summaries[name]['block_summary_scans_mean'] = statistics.fmean(
            summary_scan_rows
        )
        summaries[name]['block_summary_scans_p95'] = float(
            np.percentile(summary_scan_rows, 95)
        )
    return {
        'dataset': dataset,
        'documents': doc_count,
        'queries': len(queries),
        'cluster_count': cluster_count,
        'kmeans_history': history,
        'block_index': {
            'blocks': blocks.total_blocks,
            'posting_edges': blocks.total_edges,
            'summary_bytes_fp16': blocks.summary_bytes_fp16,
            'summary_bytes_per_document': blocks.summary_bytes_fp16 / doc_count,
        },
        'variants': summaries,
    }


def gate_results(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passes = 0
    safe = True
    rows = []
    for dataset in datasets:
        variants = dataset['variants']
        dense = variants['exact_bge_dense']['quality']
        upper = variants['block_dense_upper']
        tail = variants['block_tail256_int8']
        quality = tail['quality']
        checks = {
            'recall_pass': ratio_at_least(
                quality['recall_at_100'], dense['recall_at_100'], 0.95
            ),
            'ndcg_pass': ratio_at_least(
                quality['ndcg_at_10'], dense['ndcg_at_10'], 0.95
            ),
            'candidate_upper_bound_pass': ratio_at_least(
                quality['candidate_upper_bound'],
                dense['candidate_upper_bound'],
                0.95,
            ),
            'admission_overlap_pass': upper['dense_overlap_at_100'] >= 0.90,
            'union_pass': tail['raw_union_ratio_mean'] <= 0.151,
            'read_pass': tail['posting_read_ratio_mean'] <= 0.301,
        }
        row_safe = (
            ratio_at_least(
                quality['recall_at_100'], dense['recall_at_100'], 0.90
            )
            and ratio_at_least(
                quality['ndcg_at_10'], dense['ndcg_at_10'], 0.90
            )
        )
        passed = all(checks.values())
        passes += int(passed)
        safe &= row_safe
        rows.append(
            {
                'dataset': dataset['dataset'],
                **checks,
                'row_safe': row_safe,
                'pass': passed,
            }
        )
    return {
        'dataset_passes': passes,
        'no_catastrophic_regression': safe,
        'scale_authorized': passes >= 2 and safe,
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
        if 'block_summary_scans_mean' in rows[0]:
            output[name]['block_summary_scans_mean'] = statistics.fmean(
                row['block_summary_scans_mean'] for row in rows
            )
    return output


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1544 Clustered Coordinate-Block Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Gate rows: `{payload['gate']['dataset_passes']}/3`.",
        '',
        '| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Reads | Union | Summary scans |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for source in (
            'exact_bge_dense',
            'reference_bm25',
            'block_dense_upper',
            'block_tail256_int8',
        ):
            row = dataset['variants'][source]
            quality = row['quality']
            scans = row.get('block_summary_scans_mean', 0.0)
            lines.append(
                f"| {dataset['dataset']} | {source} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['posting_read_ratio_mean']:.6f} | "
                f"{row['raw_union_ratio_mean']:.6f} | {scans:.1f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if not math.isclose(args.union_budget, 0.15):
        raise ValueError('M1544 contract fixes union budget at 0.15')
    if not math.isclose(args.posting_read_budget, 0.30):
        raise ValueError('M1544 contract fixes read budget at 0.30')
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
    gate = gate_results(datasets)
    if gate['scale_authorized']:
        decision = 'promote_clustered_blocks_to_native_validation'
        interpretation = (
            'Clustered coordinate blocks passed the quality and honest access '
            'gates. Reproduce the exact access policy in the native index.'
        )
    else:
        decision = 'close_pooled_dense_inverted_equivalence_route'
        interpretation = (
            'Clustered block pruning did not preserve dense-equivalent recall '
            'under the fixed access caps. Do not train another posting head; '
            'retain a proper ANN access path for dense geometry.'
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
        'macro': macro_rows(datasets),
        'gate': gate,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1544-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()

