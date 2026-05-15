#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Sequence

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_block_max_sim import doc_impacts, latent_df, query_terms
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    load_embedding_records,
    load_latent_records,
    tokenize,
    write_json,
)
from research_sae_unified_sparse_eval import build_bm25_postings_for_mode


MAGIC = b'UBMXM001'
VERSION = 1
SOURCE_BM25 = 1
SOURCE_SAE = 2


@dataclass(frozen=True)
class PayloadConfig:
    top_k: int
    bm25_weight: float
    sae_weight: float
    sae_active_dims: int
    sae_postings_per_dim: int
    bm25_active_terms: int
    bm25_postings_per_term: int
    bm25_candidate_k: int


@dataclass(frozen=True)
class ImpactHeadPair:
    doc_ord: int
    impact: float


@dataclass(frozen=True)
class DocVectorPair:
    global_dim_id: int
    impact: float


@dataclass(frozen=True)
class QueryDim:
    global_dim_id: int
    query_weight: float


@dataclass(frozen=True)
class ExpectedRow:
    doc_ord: int
    score: float


@dataclass(frozen=True)
class UnifiedPayload:
    config: PayloadConfig
    documents: list[EmbeddingRecord]
    dim_sources: dict[int, int]
    doc_vectors: list[list[DocVectorPair]]
    impact_heads: dict[int, list[ImpactHeadPair]]
    query_dims: dict[str, list[QueryDim]]
    expected: dict[str, list[ExpectedRow]]
    rankings: dict[str, list[tuple[str, float]]]
    traces: list[dict[str, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Export a read-only unified BM25+SAE native payload for C parity.'
        ),
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--payload', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--quality-qrels', type=Path)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', default='plain')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=0.75)
    parser.add_argument('--sae-active-dims', type=int, default=8)
    parser.add_argument('--sae-postings-per-dim', type=int, default=128)
    parser.add_argument('--bm25-active-terms', type=int, default=0)
    parser.add_argument('--bm25-postings-per-term', type=int, default=64)
    parser.add_argument('--bm25-candidate-k', type=int, default=200)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def write_u8(handle: BinaryIO, value: int) -> None:
    handle.write(struct.pack('<B', value))


def write_u32(handle: BinaryIO, value: int) -> None:
    handle.write(struct.pack('<I', value))


def write_f32(handle: BinaryIO, value: float) -> None:
    handle.write(struct.pack('<f', value))


def write_string(handle: BinaryIO, value: str) -> None:
    data = value.encode('utf-8')
    write_u32(handle, len(data))
    handle.write(data)


def tie_ord_by_doc(documents: Sequence[EmbeddingRecord]) -> dict[int, int]:
    return {
        doc_ord: tie_ord
        for tie_ord, doc_ord in enumerate(
            sorted(range(len(documents)), key=lambda i: documents[i].record_id)
        )
    }


def build_payload(
    *,
    documents: list[EmbeddingRecord],
    queries: list[EmbeddingRecord],
    doc_latents: list[LatentRecord],
    query_latents: list[LatentRecord],
    score_mode: str,
    bm25_mode: str,
    sae_query_max_df_ratio: float,
    config: PayloadConfig,
) -> UnifiedPayload:
    bm25_postings, _bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=bm25_mode,
        k1=1.2,
        b=0.75,
    )
    bm25_keys = sorted(key for source, key in bm25_postings if source == 'bm25')
    bm25_dim_by_key = {
        key: dim_id + 1
        for dim_id, key in enumerate(bm25_keys)
    }

    impacts = doc_impacts(doc_latents, score_mode=score_mode)
    df = latent_df(doc_latents)
    sae_dims = sorted({dim for row in impacts for dim in row})
    sae_offset = len(bm25_dim_by_key) + 1
    sae_global_by_dim = {
        dim: sae_offset + index
        for index, dim in enumerate(sae_dims)
    }
    max_global_dim_id = sae_offset + len(sae_dims) - 1

    dim_sources: dict[int, int] = {}
    for dim in bm25_dim_by_key.values():
        dim_sources[dim] = SOURCE_BM25
    for dim in sae_global_by_dim.values():
        dim_sources[dim] = SOURCE_SAE

    doc_vectors: list[list[DocVectorPair]] = [[] for _ in documents]
    impact_heads: dict[int, list[ImpactHeadPair]] = {
        dim: []
        for dim in range(1, max_global_dim_id + 1)
    }

    for (_source, key), rows in bm25_postings.items():
        global_dim_id = bm25_dim_by_key[key]
        for doc_ord, impact in rows:
            pair = DocVectorPair(global_dim_id, impact)
            doc_vectors[doc_ord].append(pair)
            impact_heads[global_dim_id].append(
                ImpactHeadPair(doc_ord=doc_ord, impact=impact)
            )

    for doc_ord, row in enumerate(impacts):
        for dim, impact in row.items():
            global_dim_id = sae_global_by_dim[dim]
            pair = DocVectorPair(global_dim_id, impact)
            doc_vectors[doc_ord].append(pair)
            impact_heads[global_dim_id].append(
                ImpactHeadPair(doc_ord=doc_ord, impact=impact)
            )

    ties = tie_ord_by_doc(documents)
    max_head = max(config.sae_postings_per_dim, config.bm25_postings_per_term)
    for dim, rows in impact_heads.items():
        rows.sort(key=lambda row: (-row.impact, ties[row.doc_ord]))
        if max_head > 0:
            impact_heads[dim] = rows[:max_head]
    for rows in doc_vectors:
        rows.sort(key=lambda row: row.global_dim_id)

    max_df = max(1, int(len(documents) * sae_query_max_df_ratio))
    query_latents_by_id = {row.record_id: row for row in query_latents}
    query_dims_by_id: dict[str, list[QueryDim]] = {}
    for query in queries:
        dims: list[QueryDim] = []
        for token in sorted(set(tokenize(query.text))):
            global_dim_id = bm25_dim_by_key.get(token)
            if global_dim_id is not None:
                dims.append(QueryDim(global_dim_id, 1.0))
        query_latent = query_latents_by_id.get(query.record_id)
        if query_latent is not None:
            for dim, weight in query_terms(
                query_latent,
                df=df,
                max_df=max_df,
                active_dims=0,
            ):
                global_dim_id = sae_global_by_dim.get(dim)
                if global_dim_id is not None:
                    dims.append(QueryDim(global_dim_id, weight))
        query_dims_by_id[query.record_id] = sorted(
            dims,
            key=lambda row: row.global_dim_id,
        )

    expected: dict[str, list[ExpectedRow]] = {}
    rankings: dict[str, list[tuple[str, float]]] = {}
    traces: list[dict[str, float]] = []
    for query in queries:
        rows, trace = rank_query(
            documents=documents,
            dim_sources=dim_sources,
            doc_vectors=doc_vectors,
            impact_heads=impact_heads,
            query_dims=query_dims_by_id[query.record_id],
            config=config,
        )
        expected[query.record_id] = [
            ExpectedRow(doc_ord=doc_ord, score=score)
            for doc_ord, score in rows
        ]
        rankings[query.record_id] = [
            (documents[doc_ord].record_id, score)
            for doc_ord, score in rows
        ]
        traces.append(trace)

    return UnifiedPayload(
        config=config,
        documents=documents,
        dim_sources=dim_sources,
        doc_vectors=doc_vectors,
        impact_heads=impact_heads,
        query_dims=query_dims_by_id,
        expected=expected,
        rankings=rankings,
        traces=traces,
    )


def selected_sae_dims(
    query_dims: Sequence[QueryDim],
    dim_sources: dict[int, int],
    active_dims: int,
) -> list[QueryDim]:
    rows = [
        dim
        for dim in query_dims
        if dim_sources.get(dim.global_dim_id) == SOURCE_SAE
    ]
    rows.sort(key=lambda row: (-abs(row.query_weight), row.global_dim_id))
    if active_dims > 0:
        rows = rows[:active_dims]
    return rows


def bm25_query_dims(
    query_dims: Sequence[QueryDim],
    dim_sources: dict[int, int],
    impact_heads: dict[int, list[ImpactHeadPair]],
    active_terms: int,
) -> list[QueryDim]:
    rows = [
        dim
        for dim in query_dims
        if dim_sources.get(dim.global_dim_id) == SOURCE_BM25
    ]
    rows.sort(
        key=lambda row: (
            -(
                impact_heads.get(row.global_dim_id, [ImpactHeadPair(0, 0.0)])[
                    0
                ].impact
            ),
            row.global_dim_id,
        )
    )
    if active_terms > 0:
        rows = rows[:active_terms]
    return rows


def add_candidate(
    target: set[int],
    doc_ord: int,
) -> None:
    target.add(doc_ord)


def collect_sae_candidates(
    *,
    query_dims: Sequence[QueryDim],
    dim_sources: dict[int, int],
    impact_heads: dict[int, list[ImpactHeadPair]],
    config: PayloadConfig,
) -> tuple[set[int], int]:
    candidates: set[int] = set()
    postings = 0
    for dim in selected_sae_dims(
        query_dims,
        dim_sources,
        active_dims=config.sae_active_dims,
    ):
        rows = impact_heads.get(dim.global_dim_id, [])
        for pair in rows[: config.sae_postings_per_dim]:
            postings += 1
            add_candidate(candidates, pair.doc_ord)
    return candidates, postings


def collect_bm25_candidates(
    *,
    documents: Sequence[EmbeddingRecord],
    query_dims: Sequence[QueryDim],
    dim_sources: dict[int, int],
    impact_heads: dict[int, list[ImpactHeadPair]],
    config: PayloadConfig,
) -> tuple[set[int], int, int]:
    scores: dict[int, float] = {}
    postings = 0
    ties = tie_ord_by_doc(documents)
    for dim in bm25_query_dims(
        query_dims,
        dim_sources,
        impact_heads,
        config.bm25_active_terms,
    ):
        rows = impact_heads.get(dim.global_dim_id, [])
        for pair in rows[: config.bm25_postings_per_term]:
            postings += 1
            scores[pair.doc_ord] = (
                scores.get(pair.doc_ord, 0.0)
                + dim.query_weight * pair.impact
            )
    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], ties[item[0]]),
    )
    docs = {
        doc_ord
        for doc_ord, _score in ranked[: config.bm25_candidate_k]
    }
    return docs, postings, len(scores)


def score_doc(
    *,
    dim_sources: dict[int, int],
    doc_vector: Sequence[DocVectorPair],
    query_dims: Sequence[QueryDim],
) -> tuple[float, float]:
    doc_index = 0
    query_index = 0
    bm25_score = 0.0
    sae_score = 0.0
    while doc_index < len(doc_vector) and query_index < len(query_dims):
        doc_pair = doc_vector[doc_index]
        query_dim = query_dims[query_index]
        if doc_pair.global_dim_id < query_dim.global_dim_id:
            doc_index += 1
        elif doc_pair.global_dim_id > query_dim.global_dim_id:
            query_index += 1
        else:
            contribution = query_dim.query_weight * doc_pair.impact
            source = dim_sources.get(doc_pair.global_dim_id)
            if source == SOURCE_BM25:
                bm25_score += contribution
            elif source == SOURCE_SAE:
                sae_score += contribution
            doc_index += 1
            query_index += 1
    return bm25_score, sae_score


def rank_query(
    *,
    documents: Sequence[EmbeddingRecord],
    dim_sources: dict[int, int],
    doc_vectors: Sequence[Sequence[DocVectorPair]],
    impact_heads: dict[int, list[ImpactHeadPair]],
    query_dims: Sequence[QueryDim],
    config: PayloadConfig,
) -> tuple[list[tuple[int, float]], dict[str, float]]:
    sae_candidates, sae_postings = collect_sae_candidates(
        query_dims=query_dims,
        dim_sources=dim_sources,
        impact_heads=impact_heads,
        config=config,
    )
    bm25_candidates, bm25_postings, bm25_docs_touched = (
        collect_bm25_candidates(
            documents=documents,
            query_dims=query_dims,
            dim_sources=dim_sources,
            impact_heads=impact_heads,
            config=config,
        )
    )
    candidates = set(sae_candidates)
    candidates.update(bm25_candidates)
    scored: list[tuple[int, float, float]] = []
    max_bm25 = 0.0
    max_sae = 0.0
    for doc_ord in candidates:
        bm25_score, sae_score = score_doc(
            dim_sources=dim_sources,
            doc_vector=doc_vectors[doc_ord],
            query_dims=query_dims,
        )
        max_bm25 = max(max_bm25, bm25_score)
        max_sae = max(max_sae, sae_score)
        scored.append((doc_ord, bm25_score, sae_score))

    ties = tie_ord_by_doc(documents)
    rows: list[tuple[int, float]] = []
    for doc_ord, bm25_score, sae_score in scored:
        score = 0.0
        if max_bm25 > 0.0:
            score += config.bm25_weight * bm25_score / max_bm25
        if max_sae > 0.0:
            score += config.sae_weight * sae_score / max_sae
        if score > 0.0:
            rows.append((doc_ord, score))
    rows.sort(key=lambda item: (-item[1], ties[item[0]]))
    trace = {
        'candidate_docs': float(len(candidates)),
        'sae_candidate_docs': float(len(sae_candidates)),
        'bm25_candidate_docs': float(len(bm25_candidates)),
        'candidate_overlap_docs': float(
            len(sae_candidates.intersection(bm25_candidates))
        ),
        'sae_postings': float(sae_postings),
        'bm25_postings': float(bm25_postings),
        'bm25_docs_touched': float(bm25_docs_touched),
        'score_docs': float(len(scored)),
    }
    return rows[: config.top_k], trace


def write_payload(path: Path, payload: UnifiedPayload) -> dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    max_global_dim_id = max(payload.dim_sources, default=0)
    doc_vector_starts: list[int] = []
    doc_vector_pairs: list[DocVectorPair] = []
    for rows in payload.doc_vectors:
        doc_vector_starts.append(len(doc_vector_pairs))
        doc_vector_pairs.extend(rows)
    doc_vector_starts.append(len(doc_vector_pairs))

    head_starts: list[int] = []
    head_pairs: list[ImpactHeadPair] = []
    for dim in range(0, max_global_dim_id + 1):
        head_starts.append(len(head_pairs))
        head_pairs.extend(payload.impact_heads.get(dim, []))
    head_starts.append(len(head_pairs))

    expected_count = sum(len(rows) for rows in payload.expected.values())
    query_dim_count = sum(len(rows) for rows in payload.query_dims.values())
    with path.open('wb') as handle:
        handle.write(MAGIC)
        write_u32(handle, VERSION)
        write_u32(handle, payload.config.top_k)
        write_u32(handle, len(payload.documents))
        write_u32(handle, len(payload.query_dims))
        write_u32(handle, max_global_dim_id)
        write_u32(handle, len(doc_vector_pairs))
        write_u32(handle, len(head_pairs))
        write_u32(handle, query_dim_count)
        write_u32(handle, expected_count)
        write_u32(handle, payload.config.sae_active_dims)
        write_u32(handle, payload.config.sae_postings_per_dim)
        write_u32(handle, payload.config.bm25_active_terms)
        write_u32(handle, payload.config.bm25_postings_per_term)
        write_u32(handle, payload.config.bm25_candidate_k)
        write_f32(handle, payload.config.bm25_weight)
        write_f32(handle, payload.config.sae_weight)
        ties = tie_ord_by_doc(payload.documents)
        for doc_ord in range(len(payload.documents)):
            write_u32(handle, doc_ord)
            write_u32(handle, ties[doc_ord])
        for dim in range(0, max_global_dim_id + 1):
            write_u8(handle, payload.dim_sources.get(dim, 0))
        for start in doc_vector_starts:
            write_u32(handle, start)
        for pair in doc_vector_pairs:
            write_u32(handle, pair.global_dim_id)
            write_f32(handle, pair.impact)
        for start in head_starts:
            write_u32(handle, start)
        for pair in head_pairs:
            write_u32(handle, pair.doc_ord)
            write_f32(handle, pair.impact)
        for query_id, dims in payload.query_dims.items():
            write_string(handle, query_id)
            write_u32(handle, len(dims))
            write_u32(handle, len(payload.expected[query_id]))
            for dim in dims:
                write_u32(handle, dim.global_dim_id)
                write_f32(handle, dim.query_weight)
            for row in payload.expected[query_id]:
                write_u32(handle, row.doc_ord)
                write_f32(handle, row.score)

    return {
        'payload_bytes': path.stat().st_size,
        'doc_vector_pairs': len(doc_vector_pairs),
        'impact_head_pairs': len(head_pairs),
        'query_dimensions': query_dim_count,
        'expected_rows': expected_count,
        'max_global_dim_id': max_global_dim_id,
    }


def mean_trace(traces: Sequence[dict[str, float]], key: str) -> float:
    if not traces:
        return 0.0
    return sum(row[key] for row in traces) / len(traces)


def write_summary(
    *,
    path: Path,
    payload: UnifiedPayload,
    payload_stats: dict[str, int],
    quality_qrels_path: Path | None,
) -> None:
    summary: dict[str, object] = {
        'config': {
            'top_k': payload.config.top_k,
            'bm25_weight': payload.config.bm25_weight,
            'sae_weight': payload.config.sae_weight,
            'sae_active_dims': payload.config.sae_active_dims,
            'sae_postings_per_dim': payload.config.sae_postings_per_dim,
            'bm25_active_terms': payload.config.bm25_active_terms,
            'bm25_postings_per_term': (
                payload.config.bm25_postings_per_term
            ),
            'bm25_candidate_k': payload.config.bm25_candidate_k,
        },
        'stats': {
            'documents': len(payload.documents),
            'queries': len(payload.query_dims),
            **payload_stats,
        },
        'mean_trace': {
            key: mean_trace(payload.traces, key)
            for key in (
                'candidate_docs',
                'sae_candidate_docs',
                'bm25_candidate_docs',
                'candidate_overlap_docs',
                'sae_postings',
                'bm25_postings',
                'bm25_docs_touched',
                'score_docs',
            )
        },
    }
    if quality_qrels_path is not None and quality_qrels_path.exists():
        qrels = json.loads(quality_qrels_path.read_text(encoding='utf-8'))
        query_ids = list(payload.query_dims)
        summary['quality_metrics'] = quality_metrics(
            payload.rankings,
            query_ids,
            qrels,
        )['metrics']
    write_json(path, summary)


def main() -> int:
    args = parse_args()
    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
        allowed = {query.record_id for query in queries}
        query_latents = [
            row for row in query_latents
            if row.record_id in allowed
        ]
    config = PayloadConfig(
        top_k=args.top_k,
        bm25_weight=args.bm25_weight,
        sae_weight=args.sae_weight,
        sae_active_dims=args.sae_active_dims,
        sae_postings_per_dim=args.sae_postings_per_dim,
        bm25_active_terms=args.bm25_active_terms,
        bm25_postings_per_term=args.bm25_postings_per_term,
        bm25_candidate_k=args.bm25_candidate_k,
    )
    payload = build_payload(
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        score_mode=args.score_mode,
        bm25_mode=args.bm25_mode,
        sae_query_max_df_ratio=args.sae_query_max_df_ratio,
        config=config,
    )
    payload_stats = write_payload(args.payload, payload)
    write_summary(
        path=args.summary,
        payload=payload,
        payload_stats=payload_stats,
        quality_qrels_path=args.quality_qrels,
    )
    print(f'wrote {args.payload}')
    print(f'wrote {args.summary}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
