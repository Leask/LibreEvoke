#!/usr/bin/env python3
"""Audit compact residual scoring and safe blocks over M1727 candidates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from audit_m1710_score_decomposable_posting import (
    first_level_projection,
    grouped_vectors,
    load_frozen_codebook,
)
from audit_m1727_additive_residual_namespace import (
    base_key_ids,
    build_key_surface,
    logit_residual_keys,
    posting_union,
)
from train_m1600_balanced_discrete_posting import resolve_device, source_signature
from train_m1600_balanced_query_router import load_pool, load_source
from train_m1722_residual_native_router import (
    fixed_overlap,
    load_or_build_bm25,
    valid_bm25_indices,
)


SCHEMA = 'm1730_bounded_residual_blocks_v1'
EXPECTED_M1727 = {10: 0.987000, 100: 0.889080, 256: 0.7855390625}


@dataclass(frozen=True)
class PCAProjection:
    mean: np.ndarray
    basis: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class PostingBlock:
    documents: np.ndarray
    summary_codes: np.ndarray
    radius: float


@dataclass(frozen=True)
class BlockIndex:
    blocks: tuple[tuple[PostingBlock, ...], ...]
    total_blocks: int
    total_edges: int
    bytes_total: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--validation-text-data', type=Path, required=True)
    parser.add_argument('--codebook-checkpoint', type=Path, required=True)
    parser.add_argument('--bm25-cache', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--sample-documents', type=int, default=20000)
    parser.add_argument('--projection-rank', type=int, default=96)
    parser.add_argument('--quantile', type=float, default=0.999)
    parser.add_argument('--block-size', type=int, default=16)
    parser.add_argument('--block-iterations', type=int, default=5)
    parser.add_argument('--base-probes', type=int, default=8)
    parser.add_argument('--read-cap', type=float, default=0.18)
    parser.add_argument('--seed', type=int, default=1730)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1730] {message}', flush=True)


def fit_projection(
    values: torch.Tensor,
    *,
    rank: int,
    quantile: float,
) -> PCAProjection:
    if values.ndim != 2 or rank <= 0 or rank >= values.shape[1]:
        raise ValueError('invalid PCA surface')
    mean = values.mean(dim=0)
    centered = values - mean
    covariance = centered.T @ centered / max(len(centered) - 1, 1)
    _eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    basis = eigenvectors[:, -rank:]
    coefficients = centered @ basis
    scale = torch.quantile(
        torch.abs(coefficients),
        quantile,
        dim=0,
    ).clamp_min(1.0e-6) / 127.0
    return PCAProjection(
        mean=mean.cpu().numpy().astype(np.float32),
        basis=basis.cpu().numpy().astype(np.float32),
        scale=scale.cpu().numpy().astype(np.float32),
    )


def encode_projection(
    values: np.ndarray,
    projection: PCAProjection,
) -> np.ndarray:
    coefficients = (values - projection.mean) @ projection.basis
    return np.clip(
        np.rint(coefficients / projection.scale),
        -127,
        127,
    ).astype(np.int8)


def decode_projection(
    codes: np.ndarray,
    projection: PCAProjection,
) -> np.ndarray:
    coefficients = codes.astype(np.float32) * projection.scale
    return projection.mean + coefficients @ projection.basis.T


def compact_documents(
    grouped: np.ndarray,
    base: np.ndarray,
    residual: np.ndarray,
    projection: PCAProjection,
) -> tuple[np.ndarray, np.ndarray]:
    codes = encode_projection(residual.reshape(len(residual), -1), projection)
    residual_hat = decode_projection(codes, projection)
    reconstruction = base.reshape(len(base), -1) + residual_hat
    reconstruction /= np.maximum(
        np.linalg.norm(reconstruction, axis=1, keepdims=True),
        1.0e-12,
    )
    exact = grouped.reshape(len(grouped), -1)
    cosine = np.sum(exact * reconstruction, axis=1)
    return reconstruction.astype(np.float32), cosine.astype(np.float32)


def geometric_chunks(
    documents: np.ndarray,
    vectors: np.ndarray,
    *,
    block_size: int,
    iterations: int,
) -> list[np.ndarray]:
    documents = np.asarray(sorted(int(value) for value in documents), dtype=np.int32)
    if len(documents) <= block_size:
        return [documents]
    values = vectors[documents]
    clusters = math.ceil(len(documents) / block_size)
    chosen = [0]
    nearest = 1.0 - values @ values[0]
    while len(chosen) < clusters:
        candidate = int(np.argmax(nearest))
        chosen.append(candidate)
        nearest = np.minimum(nearest, 1.0 - values @ values[candidate])
    centroids = values[chosen].copy()
    for _step in range(iterations):
        assignments = np.argmax(values @ centroids.T, axis=1)
        for cluster in range(clusters):
            members = values[assignments == cluster]
            if not len(members):
                continue
            centroid = members.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 1.0e-12:
                centroids[cluster] = centroid / norm
    assignments = np.argmax(values @ centroids.T, axis=1)
    output = []
    for cluster in range(clusters):
        offsets = np.flatnonzero(assignments == cluster)
        if not len(offsets):
            continue
        similarities = values[offsets] @ centroids[cluster]
        order = np.lexsort((documents[offsets], -similarities))
        ordered = documents[offsets[order]]
        for start in range(0, len(ordered), block_size):
            output.append(ordered[start:start + block_size])
    return output


def make_block(
    documents: np.ndarray,
    vectors: np.ndarray,
    projection: PCAProjection,
) -> PostingBlock:
    centroid = vectors[documents].mean(axis=0, keepdims=True)
    codes = encode_projection(centroid, projection)[0]
    reconstructed = decode_projection(codes[None, :], projection)[0]
    radius = float(
        np.max(np.linalg.norm(vectors[documents] - reconstructed, axis=1))
    )
    return PostingBlock(
        documents=documents.astype(np.int32, copy=False),
        summary_codes=codes,
        radius=radius,
    )


def build_block_index(
    postings: Sequence[np.ndarray],
    vectors: np.ndarray,
    projection: PCAProjection,
    *,
    block_size: int,
    iterations: int,
) -> BlockIndex:
    output = []
    total_blocks = 0
    total_edges = 0
    for key_id, posting in enumerate(postings):
        blocks = [
            make_block(chunk, vectors, projection)
            for chunk in geometric_chunks(
                posting,
                vectors,
                block_size=block_size,
                iterations=iterations,
            )
            if len(chunk)
        ]
        output.append(tuple(blocks))
        total_blocks += len(blocks)
        total_edges += sum(len(block.documents) for block in blocks)
        if (key_id + 1) % 512 == 0:
            log(f'built blocks for {key_id + 1} keys')
    bytes_total = total_blocks * (len(projection.scale) + 2)
    return BlockIndex(
        blocks=tuple(output),
        total_blocks=total_blocks,
        total_edges=total_edges,
        bytes_total=bytes_total,
    )


def rank_scores(
    candidates: Sequence[int] | set[int],
    scores: np.ndarray,
    *,
    limit: int = 256,
) -> list[int]:
    values = np.asarray(sorted(int(value) for value in candidates), dtype=np.int32)
    if not len(values):
        return []
    order = np.lexsort((values, -scores[values]))[:limit]
    return values[order].tolist()


def prune_blocks(
    query: np.ndarray,
    query_projected: np.ndarray,
    selected_keys: Sequence[int],
    bm25_documents: set[int],
    block_index: BlockIndex,
    summary_projection: PCAProjection,
    exact_documents: np.ndarray,
    *,
    depth: int = 256,
) -> tuple[set[int], dict[str, int]]:
    decoded = set(bm25_documents)
    exact_scores = {
        document: float(exact_documents[document] @ query)
        for document in decoded
    }
    scored_blocks = []
    summary_scans = 0
    for key_id in selected_keys:
        for ordinal, block in enumerate(block_index.blocks[key_id]):
            coefficients = (
                block.summary_codes.astype(np.float32)
                * summary_projection.scale
            )
            upper = float(
                query @ summary_projection.mean
                + query_projected @ coefficients
                + block.radius
            )
            scored_blocks.append((-upper, key_id, ordinal, block))
            summary_scans += 1
    scored_blocks.sort(key=lambda row: (row[0], row[1], row[2]))
    opened_blocks = 0
    decoded_entries = 0
    for negative_upper, _key_id, _ordinal, block in scored_blocks:
        if len(exact_scores) >= depth:
            values = np.fromiter(exact_scores.values(), dtype=np.float32)
            threshold = float(np.partition(values, -depth)[-depth])
            if -negative_upper < threshold - 1.0e-6:
                break
        opened_blocks += 1
        decoded_entries += len(block.documents)
        for document_raw in block.documents.tolist():
            document = int(document_raw)
            decoded.add(document)
            if document not in exact_scores:
                exact_scores[document] = float(
                    exact_documents[document] @ query
                )
    return decoded, {
        'summary_scans': summary_scans,
        'opened_blocks': opened_blocks,
        'decoded_entries': decoded_entries,
    }


def mean_or_zero(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize_cost(values: Sequence[float]) -> dict[str, float]:
    return {
        'mean': mean_or_zero(values),
        'p95': float(np.percentile(values, 95)) if values else 0.0,
    }


def evaluate(
    pool: Any,
    bm25: Any,
    surface: Any,
    exact_documents: np.ndarray,
    compact: np.ndarray,
    exact_queries: np.ndarray,
    compact_queries: np.ndarray,
    summary_projection: PCAProjection,
    block_index: BlockIndex,
    *,
    read_cap: float,
) -> dict[str, Any]:
    names = (
        'exact_all_candidates',
        'compact_all_candidates',
        'exact_safe_blocks',
        'compact_safe_blocks',
    )
    overlaps = {
        name: {depth: [] for depth in (10, 100, 256)}
        for name in names
    }
    base_read_counts = [
        sum(
            int(surface.costs[key_id])
            for key_id in base_key_ids(
                keys,
                keys_per_group=surface.keys_per_group,
            )
        )
        for keys in surface.query_keys
    ]
    document_count = len(pool.documents)
    base_mean_ratio = mean_or_zero(base_read_counts) / document_count
    incremental_limit = max(
        int((read_cap - base_mean_ratio) * document_count),
        0,
    )
    posting_reads = []
    candidate_counts = []
    decoded_counts = []
    summary_scans = []
    opened_blocks = []
    decoded_entries = []

    for query_index, dense_top in enumerate(pool.dense_top256):
        base_ids = base_key_ids(
            surface.query_keys[query_index],
            keys_per_group=surface.keys_per_group,
        )
        extra = logit_residual_keys(
            surface.query_scores[query_index],
            surface.costs,
            set(base_ids),
            read_budget=incremental_limit,
        )
        selected_keys = (*base_ids, *extra)
        bm25_set = {
            int(value)
            for value in valid_bm25_indices(bm25, query_index).tolist()
        }
        candidates = posting_union(selected_keys, surface.postings) | bm25_set
        exact_scores = exact_documents @ exact_queries[query_index]
        compact_scores = compact @ compact_queries[query_index]
        decoded, cost = prune_blocks(
            exact_queries[query_index],
            exact_queries[query_index] @ summary_projection.basis,
            selected_keys,
            bm25_set,
            block_index,
            summary_projection,
            exact_documents,
        )
        rankings = {
            'exact_all_candidates': rank_scores(candidates, exact_scores),
            'compact_all_candidates': rank_scores(candidates, compact_scores),
            'exact_safe_blocks': rank_scores(decoded, exact_scores),
            'compact_safe_blocks': rank_scores(decoded, compact_scores),
        }
        dense_list = dense_top.tolist()
        for name, ranking in rankings.items():
            for depth in (10, 100, 256):
                overlaps[name][depth].append(
                    fixed_overlap(ranking, dense_list, depth)
                )
        extra_reads = sum(int(surface.costs[key_id]) for key_id in extra)
        posting_reads.append(
            (base_read_counts[query_index] + extra_reads) / document_count
        )
        candidate_counts.append(len(candidates))
        decoded_counts.append(len(decoded))
        summary_scans.append(cost['summary_scans'])
        opened_blocks.append(cost['opened_blocks'])
        decoded_entries.append(cost['decoded_entries'])
        if (query_index + 1) % 100 == 0:
            log(f'evaluated {query_index + 1} queries')

    result = {
        name: {
            f'unified_overlap_at_{depth}': mean_or_zero(values[depth])
            for depth in (10, 100, 256)
        }
        for name, values in overlaps.items()
    }
    result['cost'] = {
        'semantic_posting_read_ratio': mean_or_zero(posting_reads),
        'max_df_ratio': float(
            surface.costs.max(initial=0) / max(document_count, 1)
        ),
        'candidate_documents': summarize_cost(candidate_counts),
        'decoded_unique_documents': summarize_cost(decoded_counts),
        'summary_scans': summarize_cost(summary_scans),
        'opened_blocks': summarize_cost(opened_blocks),
        'decoded_posting_entries': summarize_cost(decoded_entries),
    }
    return result


def projection_bytes(projection: PCAProjection) -> int:
    return int(
        projection.basis.size * 2
        + projection.mean.size * 2
        + projection.scale.size * 4
    )


def decide(
    result: Mapping[str, Any],
    *,
    assignment_parity: float,
    bytes_per_document: float,
) -> tuple[str, dict[str, Any]]:
    exact = result['exact_all_candidates']
    compact_all = result['compact_all_candidates']
    exact_blocks = result['exact_safe_blocks']
    compact_blocks = result['compact_safe_blocks']
    expected = {
        f'o{depth}': abs(
            exact[f'unified_overlap_at_{depth}'] - EXPECTED_M1727[depth]
        ) <= 1.0e-9
        for depth in (10, 100, 256)
    }
    block_integrity = {
        f'o{depth}': abs(
            exact_blocks[f'unified_overlap_at_{depth}']
            - exact[f'unified_overlap_at_{depth}']
        ) <= 1.0e-9
        for depth in (10, 100, 256)
    }
    compact_all_gate = {
        f'o{depth}': (
            compact_all[f'unified_overlap_at_{depth}']
            >= 0.95 * exact[f'unified_overlap_at_{depth}']
        )
        for depth in (10, 100, 256)
    }
    compact_block_gate = {
        f'o{depth}': (
            compact_blocks[f'unified_overlap_at_{depth}']
            >= 0.95 * exact_blocks[f'unified_overlap_at_{depth}']
        )
        for depth in (10, 100, 256)
    }
    cost = result['cost']
    cost_gate = {
        'summary_scans_mean': cost['summary_scans']['mean'] <= 256,
        'decoded_mean': cost['decoded_unique_documents']['mean'] <= 512,
        'decoded_p95': cost['decoded_unique_documents']['p95'] <= 1024,
        'bytes_per_document': bytes_per_document <= 256,
        'posting_reads': cost['semantic_posting_read_ratio'] <= 0.18,
        'max_df': cost['max_df_ratio'] <= 0.02,
        'assignment_parity': assignment_parity == 1.0,
    }
    groups = (
        expected,
        block_integrity,
        compact_all_gate,
        compact_block_gate,
        cost_gate,
    )
    passed = all(all(values.values()) for values in groups)
    decision = (
        'authorize_m1731_native_residual_block_prototype'
        if passed
        else 'stop_m1730_bounded_residual_blocks'
    )
    return decision, {
        'm1727_integrity': expected,
        'safe_block_integrity': block_integrity,
        'compact_all_candidates': compact_all_gate,
        'compact_safe_blocks': compact_block_gate,
        'cost': cost_gate,
    }


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1730 Bounded Residual Block Audit',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Surface | O@10 | O@100 | O@256 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name in (
        'exact_all_candidates',
        'compact_all_candidates',
        'exact_safe_blocks',
        'compact_safe_blocks',
    ):
        row = summary['result'][name]
        lines.append(
            f'| {name} | {row["unified_overlap_at_10"]:.6f} | '
            f'{row["unified_overlap_at_100"]:.6f} | '
            f'{row["unified_overlap_at_256"]:.6f} |'
        )
    lines.extend(
        [
            '',
            '## Representation',
            '',
            '```json',
            json.dumps(summary['representation'], indent=2, sort_keys=True),
            '```',
            '',
            '## Cost',
            '',
            '```json',
            json.dumps(summary['result']['cost'], indent=2, sort_keys=True),
            '```',
            '',
            '## Gate',
            '',
            '```json',
            json.dumps(summary['gate'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    if (
        args.sample_documents != 20000
        or args.projection_rank != 96
        or args.quantile != 0.999
        or args.block_size != 16
        or args.block_iterations != 5
    ):
        raise ValueError('M1730 fixed representation parameters changed')

    device = resolve_device(args.device)
    train_pool = load_pool(args.train_cache)
    validation_pool = load_pool(args.validation_cache)
    bm25 = load_or_build_bm25(
        args.bm25_cache,
        text_data=args.validation_text_data,
        dense_cache=args.validation_cache,
        pool=validation_pool,
        documents_per_row=9,
        top_k=256,
        k1=0.9,
        b=0.4,
    )
    rotation_np, codebooks_np, codebook_metadata = load_frozen_codebook(
        args.codebook_checkpoint
    )
    rotation = torch.from_numpy(rotation_np).to(device)
    codebooks = torch.from_numpy(codebooks_np).to(device)
    rng = np.random.default_rng(args.seed)
    sample_indices = rng.choice(
        len(train_pool.documents),
        size=args.sample_documents,
        replace=False,
    )
    sample_groups = grouped_vectors(
        train_pool.documents[sample_indices],
        rotation,
        groups=8,
        device=device,
    )
    _sample_assign, _sample_impacts, sample_residual = first_level_projection(
        sample_groups,
        codebooks,
    )
    log('fitting fixed rank-96 residual projection')
    residual_projection = fit_projection(
        sample_residual.reshape(args.sample_documents, -1),
        rank=args.projection_rank,
        quantile=args.quantile,
    )
    log('fitting fixed rank-96 block-summary projection')
    summary_projection = fit_projection(
        torch.from_numpy(
            train_pool.documents[sample_indices]
        ).to(device=device, dtype=torch.float32),
        rank=args.projection_rank,
        quantile=args.quantile,
    )
    del sample_groups, sample_residual
    torch.cuda.empty_cache() if device.type == 'cuda' else None

    validation_groups_t = grouped_vectors(
        validation_pool.documents,
        rotation,
        groups=8,
        device=device,
    )
    assignments_t, _impacts_t, residual_t = first_level_projection(
        validation_groups_t,
        codebooks,
    )
    base_t = validation_groups_t - residual_t
    validation_groups = validation_groups_t.cpu().numpy().astype(np.float32)
    residual = residual_t.cpu().numpy().astype(np.float32)
    base = base_t.cpu().numpy().astype(np.float32)
    assignments = assignments_t.cpu().numpy().astype(np.int32)
    compact, reconstruction_cosine = compact_documents(
        validation_groups,
        base,
        residual,
        residual_projection,
    )
    exact_documents = validation_pool.documents
    compact_queries = grouped_vectors(
        validation_pool.queries,
        rotation,
        groups=8,
        device=device,
    ).cpu().numpy().reshape(len(validation_pool.queries), -1)

    source_model = load_source(args.codebook_checkpoint, device=device)
    surface = build_key_surface(
        source_model,
        validation_pool,
        device=device,
        base_probes=args.base_probes,
    )
    assignment_parity = float(
        np.mean(assignments == surface.document_keys[:, :, 0])
    )
    log(f'document assignment parity={assignment_parity:.6f}')
    block_index = build_block_index(
        surface.postings,
        exact_documents,
        summary_projection,
        block_size=args.block_size,
        iterations=args.block_iterations,
    )
    result = evaluate(
        validation_pool,
        bm25,
        surface,
        exact_documents,
        compact,
        validation_pool.queries,
        compact_queries,
        summary_projection,
        block_index,
        read_cap=args.read_cap,
    )

    document_payload_bytes = args.projection_rank + 8 * 2 + 2
    global_bytes = (
        projection_bytes(residual_projection)
        + projection_bytes(summary_projection)
    )
    bytes_per_document = (
        document_payload_bytes
        + (block_index.bytes_total + global_bytes)
        / len(validation_pool.documents)
    )
    decision, gate = decide(
        result,
        assignment_parity=assignment_parity,
        bytes_per_document=bytes_per_document,
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'sample_documents': args.sample_documents,
            'projection_rank': args.projection_rank,
            'quantile': args.quantile,
            'block_size': args.block_size,
            'block_iterations': args.block_iterations,
            'base_probes': args.base_probes,
            'read_cap': args.read_cap,
            'seed': args.seed,
        },
        'inputs': {
            'train_cache': source_signature(args.train_cache),
            'validation_cache': source_signature(args.validation_cache),
            'validation_text_data': source_signature(
                args.validation_text_data
            ),
            'codebook_checkpoint': source_signature(
                args.codebook_checkpoint
            ),
        },
        'codebook': codebook_metadata,
        'representation': {
            'assignment_parity': assignment_parity,
            'reconstruction_cosine_mean': float(
                np.mean(reconstruction_cosine)
            ),
            'reconstruction_cosine_p05': float(
                np.percentile(reconstruction_cosine, 5)
            ),
            'document_payload_bytes': document_payload_bytes,
            'block_count': block_index.total_blocks,
            'block_edges': block_index.total_edges,
            'block_summary_bytes': block_index.bytes_total,
            'global_projection_bytes': global_bytes,
            'total_bytes_per_document': bytes_per_document,
        },
        'result': result,
        'gate': gate,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(f'completed decision={decision}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
