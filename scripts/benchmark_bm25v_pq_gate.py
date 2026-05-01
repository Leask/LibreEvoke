#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import time
import uuid
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import numpy as np


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-pq-gate-gist1m-current.json'
)
DEFAULT_SUBVECTOR_COUNTS = (16, 32, 64)
DEFAULT_CENTROIDS = 256
DEFAULT_SEED = 20260424
FLOAT32_BYTES = 4
FULL_VECTOR_DIMENSION_BYTES = 4


@dataclass(frozen=True)
class PqSubspace:
    start: int
    end: int
    centroids: np.ndarray


@dataclass(frozen=True)
class PqIndex:
    docs: list[oracle.Document]
    vectors: np.ndarray
    subspaces: tuple[PqSubspace, ...]
    codes: np.ndarray
    errors: np.ndarray
    build_ms: float
    subvector_count: int
    centroid_count: int
    iterations: int
    code_bytes_per_record: int
    error_bytes_per_record: int
    full_vector_bytes_per_record: int


@dataclass(frozen=True)
class Bm25Posting:
    doc_index: int
    term_freq: int
    doc_len: int


@dataclass(frozen=True)
class Bm25PostingIndex:
    title_postings: dict[str, tuple[Bm25Posting, ...]]
    body_postings: dict[str, tuple[Bm25Posting, ...]]
    build_ms: float
    posting_count: int


@dataclass(frozen=True)
class PqResult:
    query_name: str
    k: int
    hits: list[oracle.Hit]
    elapsed_ms: float
    bounded_documents: int
    exact_rerank_count: int
    compressed_passes: int
    compressed_bytes_scanned: int
    full_vector_bytes_reranked: int
    upper_bound_gate: float | None
    lower_bound_frontier: float | None
    topk_distance_threshold: float | None
    certified: bool
    stop_reason: str


@dataclass(frozen=True)
class AdaptiveSourceResult:
    result: PqResult
    expansions: int
    final_multiplier: float
    final_vector_multiplier: float
    final_bm25_multiplier: float
    exact_score_evaluations: int
    stable_rounds: int
    stop_reason: str


def parse_csv_ints(raw_value: str) -> tuple[int, ...]:
    values = []
    for item in raw_value.split(','):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise argparse.ArgumentTypeError('integer list cannot be empty')
    return tuple(values)


def parse_csv_floats(raw_value: str) -> tuple[float, ...]:
    values = []
    for item in raw_value.split(','):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise argparse.ArgumentTypeError('float list cannot be empty')
    return tuple(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v product-quantized exact gate.',
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'docs.jsonl',
        help='Document fixture JSONL.',
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'queries.jsonl',
        help='Query fixture JSONL.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=5000,
        help='Maximum documents loaded from the fixture.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=5,
        help='Maximum fixture queries loaded.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=10,
        help='Top-k target.',
    )
    parser.add_argument(
        '--subvector-counts',
        type=parse_csv_ints,
        default=DEFAULT_SUBVECTOR_COUNTS,
        help='Comma-separated subvector counts to test.',
    )
    parser.add_argument(
        '--centroids',
        type=int,
        default=DEFAULT_CENTROIDS,
        help='Centroids per subvector codebook.',
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=3,
        help='Lloyd refinement iterations per subvector.',
    )
    parser.add_argument(
        '--shortlist-multipliers',
        type=parse_csv_floats,
        default=(4.0, 8.0, 16.0, 32.0),
        help=(
            'Comma-separated k multipliers for approximate PQ ADC shortlist '
            'probes before exact rerank.'
        ),
    )
    parser.add_argument(
        '--bm25-shortlist-multipliers',
        type=parse_csv_floats,
        default=(4.0, 8.0, 16.0, 32.0),
        help=(
            'Comma-separated k multipliers for BM25 candidate union probes '
            'when --query-mode=hybrid.'
        ),
    )
    parser.add_argument(
        '--bm25-shortlist-mode',
        choices=('full-scan', 'postings'),
        default='postings',
        help=(
            'BM25 candidate source used by hybrid ADC union probes. '
            'postings scans only query-term posting lists and is the '
            'production-shaped path.'
        ),
    )
    parser.add_argument(
        '--check-bm25-postings-parity',
        action='store_true',
        help=(
            'When using postings BM25 shortlist mode, compare postings top-N '
            'against the full-scan BM25 shortlist for the largest configured '
            'BM25 candidate count.'
        ),
    )
    parser.add_argument(
        '--adaptive-source-union',
        action='store_true',
        help=(
            'Probe an adaptive vector-ADC plus BM25 source union that grows '
            'candidate budgets until top-k results are stable.'
        ),
    )
    parser.add_argument(
        '--adaptive-source-mode',
        choices=('symmetric', 'axis', 'frontier'),
        default='axis',
        help=(
            'Adaptive budget policy. symmetric grows vector and BM25 budgets '
            'together; axis expands only the source whose next prefix changes '
            'the current top-k; frontier uses source score frontiers to avoid '
            'reranking both probe branches.'
        ),
    )
    parser.add_argument(
        '--adaptive-source-initial-multiplier',
        type=float,
        default=2.0,
        help='Initial k multiplier for adaptive source-union budgets.',
    )
    parser.add_argument(
        '--adaptive-source-max-multiplier',
        type=float,
        default=32.0,
        help='Maximum k multiplier for adaptive source-union budgets.',
    )
    parser.add_argument(
        '--adaptive-source-growth',
        type=float,
        default=2.0,
        help='Budget growth factor for adaptive source-union probes.',
    )
    parser.add_argument(
        '--adaptive-source-stable-rounds',
        type=int,
        default=1,
        help='Consecutive unchanged top-k rounds required before stopping.',
    )
    parser.add_argument(
        '--query-mode',
        choices=('vector', 'hybrid'),
        default='vector',
        help=(
            'vector keeps the original vector-only PQ gate contract. hybrid '
            'keeps fixture BM25/vector weights and also probes vector-ADC '
            'plus BM25 candidate unions.'
        ),
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help='Deterministic centroid initialization seed.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='Output JSON path.',
    )
    return parser.parse_args()


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def subvector_ranges(
    dimensions: int,
    subvector_count: int,
) -> tuple[tuple[int, int], ...]:
    if subvector_count < 1:
        raise ValueError('subvector_count must be >= 1')
    if dimensions % subvector_count != 0:
        raise ValueError(
            'dimensions must be divisible by subvector_count for this '
            'first PQ harness'
        )
    width = dimensions // subvector_count
    return tuple(
        (start, start + width)
        for start in range(0, dimensions, width)
    )


def squared_distances(
    vectors: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    vector_norms = np.einsum('ij,ij->i', vectors, vectors)[:, None]
    centroid_norms = np.einsum('ij,ij->i', centroids, centroids)[None, :]
    return vector_norms + centroid_norms - 2.0 * vectors @ centroids.T


def initialize_centroids(
    vectors: np.ndarray,
    centroid_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    count = min(max(centroid_count, 1), vectors.shape[0])
    indexes = rng.choice(vectors.shape[0], size=count, replace=False)
    return vectors[indexes].copy()


def train_subspace_codebook(
    vectors: np.ndarray,
    centroid_count: int,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    centroids = initialize_centroids(vectors, centroid_count, rng)
    assignments = np.argmin(squared_distances(vectors, centroids), axis=1)
    for _ in range(max(iterations, 0)):
        for centroid_id in range(centroids.shape[0]):
            mask = assignments == centroid_id
            if np.any(mask):
                centroids[centroid_id] = vectors[mask].mean(axis=0)
        assignments = np.argmin(
            squared_distances(vectors, centroids),
            axis=1,
        )
    return centroids, assignments


def code_dtype(centroid_count: int) -> np.dtype[Any]:
    if centroid_count <= 256:
        return np.dtype(np.uint8)
    if centroid_count <= 65536:
        return np.dtype(np.uint16)
    return np.dtype(np.uint32)


def build_pq_index(
    docs: list[oracle.Document],
    subvector_count: int,
    centroid_count: int,
    iterations: int,
    seed: int,
) -> PqIndex:
    started = time.perf_counter()
    active = oracle.active_documents(docs)
    vectors = np.asarray([doc.vector for doc in active], dtype=np.float32)
    ranges = subvector_ranges(vectors.shape[1], subvector_count)
    dtype = code_dtype(centroid_count)
    codes = np.zeros((vectors.shape[0], len(ranges)), dtype=dtype)
    errors = np.zeros((vectors.shape[0], len(ranges)), dtype=np.float32)
    subspaces: list[PqSubspace] = []
    rng = np.random.default_rng(seed + subvector_count + centroid_count)

    for subspace_id, (start, end) in enumerate(ranges):
        sub_vectors = vectors[:, start:end]
        centroids, assignments = train_subspace_codebook(
            sub_vectors,
            centroid_count,
            iterations,
            rng,
        )
        reconstructed = centroids[assignments]
        deltas = sub_vectors - reconstructed
        distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
        codes[:, subspace_id] = assignments.astype(dtype, copy=False)
        errors[:, subspace_id] = distances.astype(np.float32, copy=False)
        subspaces.append(
            PqSubspace(
                start=start,
                end=end,
                centroids=centroids.astype(np.float32, copy=False),
            )
        )

    return PqIndex(
        docs=active,
        vectors=vectors,
        subspaces=tuple(subspaces),
        codes=codes,
        errors=errors,
        build_ms=(time.perf_counter() - started) * 1000.0,
        subvector_count=subvector_count,
        centroid_count=min(centroid_count, vectors.shape[0]),
        iterations=iterations,
        code_bytes_per_record=int(codes.shape[1] * codes.dtype.itemsize),
        error_bytes_per_record=int(errors.shape[1] * FLOAT32_BYTES),
        full_vector_bytes_per_record=int(
            vectors.shape[1] * FULL_VECTOR_DIMENSION_BYTES
        ),
    )


def pq_l2_bounds(index: PqIndex, query_vector: tuple[float, ...]) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    query = np.asarray(query_vector, dtype=np.float32)
    lower_squared = np.zeros(index.codes.shape[0], dtype=np.float32)
    upper_squared = np.zeros(index.codes.shape[0], dtype=np.float32)
    for subspace_id, subspace in enumerate(index.subspaces):
        query_slice = query[subspace.start:subspace.end]
        centroid_rows = subspace.centroids[index.codes[:, subspace_id]]
        deltas = centroid_rows - query_slice
        centroid_distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
        errors = index.errors[:, subspace_id]
        lower = np.maximum(0.0, centroid_distances - errors)
        upper = centroid_distances + errors
        lower_squared += lower * lower
        upper_squared += upper * upper
    return np.sqrt(lower_squared), np.sqrt(upper_squared)


def pq_adc_distances(
    index: PqIndex,
    query_vector: tuple[float, ...],
) -> np.ndarray:
    query = np.asarray(query_vector, dtype=np.float32)
    squared = np.zeros(index.codes.shape[0], dtype=np.float32)
    for subspace_id, subspace in enumerate(index.subspaces):
        query_slice = query[subspace.start:subspace.end]
        centroid_rows = subspace.centroids[index.codes[:, subspace_id]]
        deltas = centroid_rows - query_slice
        squared += np.einsum('ij,ij->i', deltas, deltas)
    return np.sqrt(squared)


def exact_hits_for_candidates(
    index: PqIndex,
    query: oracle.QuerySpec,
    candidate_indexes: np.ndarray,
    stats: oracle.Bm25Stats,
    vector_metric: str,
) -> list[oracle.Hit]:
    if candidate_indexes.size == 0:
        return []
    lexical_enabled = oracle.has_lexical_component(query)
    vector_enabled = oracle.has_vector_component(query)
    hits: list[oracle.Hit] = []
    for local_index in candidate_indexes:
        doc = index.docs[int(local_index)]
        if not oracle.passes_filter(doc, query):
            continue
        hits.append(
            exact_hit_for_doc(
                doc,
                query,
                stats,
                vector_metric,
                lexical_enabled,
                vector_enabled,
            )
        )
    return sorted(hits, key=lambda hit: (-hit.score, hit.doc_id))[:query.k]


def exact_hit_for_doc(
    doc: oracle.Document,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    lexical_enabled: bool,
    vector_enabled: bool,
) -> oracle.Hit:
    bm25_score, vector_score, title_score, body_score = (
        oracle.raw_components_for_doc(
            doc,
            query,
            stats,
            vector_metric,
            lexical_enabled=lexical_enabled,
            vector_enabled=vector_enabled,
        )
    )
    return oracle.make_fixed_hit_from_raw_components(
        doc,
        query,
        bm25_score,
        vector_score,
        title_score,
        body_score,
        vector_metric,
        oracle.DEFAULT_BM25_FIXED_PIVOT,
    )


def term_freqs(tokens: tuple[str, ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def build_bm25_posting_index(index: PqIndex) -> Bm25PostingIndex:
    started = time.perf_counter()
    mutable = {
        'title': {},
        'body': {},
    }
    posting_count = 0
    for doc_index, doc in enumerate(index.docs):
        for field_name, tokens in (
            ('title', doc.title_tokens),
            ('body', doc.body_tokens),
        ):
            field_postings: dict[str, list[Bm25Posting]] = mutable[field_name]
            for token, term_freq in term_freqs(tokens).items():
                field_postings.setdefault(token, []).append(
                    Bm25Posting(
                        doc_index=doc_index,
                        term_freq=term_freq,
                        doc_len=len(tokens),
                    )
                )
                posting_count += 1
    title_postings = {
        token: tuple(postings)
        for token, postings in mutable['title'].items()
    }
    body_postings = {
        token: tuple(postings)
        for token, postings in mutable['body'].items()
    }
    return Bm25PostingIndex(
        title_postings=title_postings,
        body_postings=body_postings,
        build_ms=(time.perf_counter() - started) * 1000.0,
        posting_count=posting_count,
    )


def empty_bm25_posting_index() -> Bm25PostingIndex:
    return Bm25PostingIndex(
        title_postings={},
        body_postings={},
        build_ms=0.0,
        posting_count=0,
    )


def bm25_full_scan_ranked_candidates(
    index: PqIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
) -> tuple[tuple[float, int], ...]:
    if not oracle.has_lexical_component(query):
        return ()
    scored: list[tuple[float, int, int]] = []
    for row_index, doc in enumerate(index.docs):
        bm25_score, _, _ = oracle.bm25_components(doc, query, stats)
        scored.append((bm25_score, -doc.doc_id, row_index))
    scored.sort(reverse=True)
    return tuple(
        (score, row_index)
        for score, _, row_index in scored
        if score > 0.0
    )


def bm25_full_scan_shortlist_indexes(
    index: PqIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    candidate_count: int,
) -> np.ndarray:
    ranked = bm25_full_scan_ranked_candidates(index, query, stats)
    return np.asarray(
        [row_index for _, row_index in ranked[:candidate_count]],
        dtype=np.int64,
    )


def bm25_postings_ranked_candidates(
    index: PqIndex,
    posting_index: Bm25PostingIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
) -> tuple[tuple[float, int], ...]:
    if not oracle.has_lexical_component(query):
        return ()
    scores: dict[int, float] = {}
    query_counts = term_freqs(query.query_tokens)
    for field_name, field_weight, postings_by_term in (
        ('title', query.title_weight, posting_index.title_postings),
        ('body', query.body_weight, posting_index.body_postings),
    ):
        if field_weight <= 0.0:
            continue
        field_stats = stats.fields[field_name]
        for token, query_freq in query_counts.items():
            postings = postings_by_term.get(token, ())
            for posting in postings:
                contribution = oracle.bm25_term_contribution(
                    posting.term_freq,
                    posting.doc_len,
                    token,
                    field_stats,
                    stats.num_docs,
                )
                weighted = field_weight * query_freq * contribution
                scores[posting.doc_index] = (
                    scores.get(posting.doc_index, 0.0) + weighted
                )
    if not scores:
        return ()
    ranked = sorted(
        (
            (score, -index.docs[doc_index].doc_id, doc_index)
            for doc_index, score in scores.items()
            if score > 0.0
        ),
        reverse=True,
    )
    return tuple((score, doc_index) for score, _, doc_index in ranked)


def bm25_postings_shortlist_indexes(
    index: PqIndex,
    posting_index: Bm25PostingIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    candidate_count: int,
) -> np.ndarray:
    ranked = bm25_postings_ranked_candidates(
        index,
        posting_index,
        query,
        stats,
    )
    return np.asarray(
        [row_index for _, row_index in ranked[:candidate_count]],
        dtype=np.int64,
    )


def bm25_shortlist_indexes(
    index: PqIndex,
    posting_index: Bm25PostingIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    candidate_count: int,
    mode: str,
) -> np.ndarray:
    if mode == 'full-scan':
        return bm25_full_scan_shortlist_indexes(
            index,
            query,
            stats,
            candidate_count,
        )
    return bm25_postings_shortlist_indexes(
        index,
        posting_index,
        query,
        stats,
        candidate_count,
    )


def bm25_ranked_candidates(
    index: PqIndex,
    posting_index: Bm25PostingIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    mode: str,
) -> tuple[tuple[float, int], ...]:
    if mode == 'full-scan':
        return bm25_full_scan_ranked_candidates(index, query, stats)
    return bm25_postings_ranked_candidates(
        index,
        posting_index,
        query,
        stats,
    )


def bm25_ranked_indexes(
    index: PqIndex,
    posting_index: Bm25PostingIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    mode: str,
) -> np.ndarray:
    ranked = bm25_ranked_candidates(
        index,
        posting_index,
        query,
        stats,
        mode,
    )
    return np.asarray([row_index for _, row_index in ranked], dtype=np.int64)


def bm25_postings_parity_summary(
    index: PqIndex,
    posting_index: Bm25PostingIndex,
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    candidate_count: int,
) -> dict[str, Any]:
    mismatches = 0
    overlaps: list[float] = []
    for query in queries:
        full_scan = bm25_full_scan_shortlist_indexes(
            index,
            query,
            stats,
            candidate_count,
        )
        postings = bm25_postings_shortlist_indexes(
            index,
            posting_index,
            query,
            stats,
            candidate_count,
        )
        full_set = set(int(item) for item in full_scan)
        postings_set = set(int(item) for item in postings)
        if list(full_scan) != list(postings):
            mismatches += 1
        denominator = max(len(full_set | postings_set), 1)
        overlaps.append(len(full_set & postings_set) / denominator)
    return {
        'candidate_count': candidate_count,
        'query_count': len(queries),
        'mismatch_count': mismatches,
        'mean_set_overlap': (
            statistics.fmean(overlaps) if overlaps else 1.0
        ),
        'exact_order_match_rate': (
            (len(queries) - mismatches) / max(len(queries), 1)
        ),
    }


def make_pq_result_from_candidates(
    index: PqIndex,
    query: oracle.QuerySpec,
    candidate_indexes: np.ndarray,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    elapsed_ms: float,
    compressed_bytes_scanned: int,
    stop_reason: str,
    lower_bound_frontier: float | None = None,
) -> PqResult:
    candidate_indexes = np.unique(candidate_indexes)
    hits = exact_hits_for_candidates(
        index,
        query,
        candidate_indexes,
        stats,
        vector_metric,
    )
    return PqResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=elapsed_ms,
        bounded_documents=index.codes.shape[0],
        exact_rerank_count=int(candidate_indexes.size),
        compressed_passes=1,
        compressed_bytes_scanned=compressed_bytes_scanned,
        full_vector_bytes_reranked=int(
            candidate_indexes.size * index.full_vector_bytes_per_record
        ),
        upper_bound_gate=None,
        lower_bound_frontier=lower_bound_frontier,
        topk_distance_threshold=None,
        certified=False,
        stop_reason=stop_reason,
    )


def make_pq_result_from_cached_candidates(
    index: PqIndex,
    query: oracle.QuerySpec,
    candidate_indexes: np.ndarray,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    hit_cache: dict[int, oracle.Hit],
    elapsed_ms: float,
    compressed_bytes_scanned: int,
    stop_reason: str,
) -> PqResult:
    candidate_indexes = np.unique(candidate_indexes)
    lexical_enabled = oracle.has_lexical_component(query)
    vector_enabled = oracle.has_vector_component(query)
    hits: list[oracle.Hit] = []
    for local_index in candidate_indexes:
        doc_index = int(local_index)
        cached = hit_cache.get(doc_index)
        if cached is None:
            doc = index.docs[doc_index]
            if not oracle.passes_filter(doc, query):
                continue
            cached = exact_hit_for_doc(
                doc,
                query,
                stats,
                vector_metric,
                lexical_enabled,
                vector_enabled,
            )
            hit_cache[doc_index] = cached
        hits.append(cached)
    ranked = sorted(hits, key=lambda hit: (-hit.score, hit.doc_id))[:query.k]
    return PqResult(
        query_name=query.name,
        k=query.k,
        hits=ranked,
        elapsed_ms=elapsed_ms,
        bounded_documents=index.codes.shape[0],
        exact_rerank_count=int(candidate_indexes.size),
        compressed_passes=1,
        compressed_bytes_scanned=compressed_bytes_scanned,
        full_vector_bytes_reranked=int(
            candidate_indexes.size * index.full_vector_bytes_per_record
        ),
        upper_bound_gate=None,
        lower_bound_frontier=None,
        topk_distance_threshold=None,
        certified=False,
        stop_reason=stop_reason,
    )


def query_pq_adc_shortlist(
    index: PqIndex,
    posting_index: Bm25PostingIndex,
    query: oracle.QuerySpec,
    candidate_count: int,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    bm25_candidate_count: int = 0,
    bm25_shortlist_mode: str = 'postings',
) -> PqResult:
    started = time.perf_counter()
    distances = pq_adc_distances(index, query.query_vector)
    candidate_count = max(query.k, min(candidate_count, distances.shape[0]))
    if candidate_count == distances.shape[0]:
        candidate_indexes = np.arange(distances.shape[0])
    else:
        candidate_indexes = np.argpartition(
            distances,
            candidate_count - 1,
        )[:candidate_count]
    if bm25_candidate_count > 0:
        bm25_indexes = bm25_shortlist_indexes(
            index,
            posting_index,
            query,
            stats,
            bm25_candidate_count,
            bm25_shortlist_mode,
        )
        candidate_indexes = np.unique(
            np.concatenate((candidate_indexes, bm25_indexes))
        )
    threshold = (
        float(np.partition(distances, candidate_count - 1)[candidate_count - 1])
        if candidate_count > 0 else None
    )
    return make_pq_result_from_candidates(
        index,
        query,
        candidate_indexes,
        stats,
        vector_metric,
        (time.perf_counter() - started) * 1000.0,
        int(index.codes.shape[0] * index.code_bytes_per_record),
        (
            'pq_adc_bm25_union_exact_rerank'
            if bm25_candidate_count > 0 else
            'pq_adc_shortlist_exact_rerank'
        ),
        lower_bound_frontier=threshold,
    )


def hit_signature(result: PqResult) -> tuple[int, ...]:
    return tuple(hit.doc_id for hit in result.hits)


def source_union_result_from_orders(
    index: PqIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    adc_order: np.ndarray,
    bm25_order: np.ndarray,
    vector_multiplier: float,
    bm25_multiplier: float,
    started: float,
) -> PqResult:
    vector_count = min(
        int(math.ceil(query.k * max(vector_multiplier, 1.0))),
        adc_order.size,
    )
    bm25_count = min(
        int(math.ceil(query.k * max(bm25_multiplier, 1.0))),
        bm25_order.size,
    )
    candidate_indexes = np.concatenate((
        adc_order[:vector_count],
        bm25_order[:bm25_count],
    ))
    return make_pq_result_from_candidates(
        index,
        query,
        candidate_indexes,
        stats,
        vector_metric,
        (time.perf_counter() - started) * 1000.0,
        int(index.codes.shape[0] * index.code_bytes_per_record),
        'adaptive_pq_adc_bm25_union_exact_rerank',
    )


def cached_source_union_result_from_orders(
    index: PqIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    adc_order: np.ndarray,
    bm25_order: np.ndarray,
    vector_multiplier: float,
    bm25_multiplier: float,
    started: float,
    hit_cache: dict[int, oracle.Hit],
) -> PqResult:
    vector_count = min(
        int(math.ceil(query.k * max(vector_multiplier, 1.0))),
        adc_order.size,
    )
    bm25_count = min(
        int(math.ceil(query.k * max(bm25_multiplier, 1.0))),
        bm25_order.size,
    )
    candidate_indexes = np.concatenate((
        adc_order[:vector_count],
        bm25_order[:bm25_count],
    ))
    return make_pq_result_from_cached_candidates(
        index,
        query,
        candidate_indexes,
        stats,
        vector_metric,
        hit_cache,
        (time.perf_counter() - started) * 1000.0,
        int(index.codes.shape[0] * index.code_bytes_per_record),
        'adaptive_pq_adc_bm25_union_exact_rerank',
    )


def hit_threshold(result: PqResult) -> float:
    if len(result.hits) < result.k:
        return -float('inf')
    return result.hits[-1].score


def choose_axis_result(
    current: PqResult,
    vector_result: PqResult | None,
    bm25_result: PqResult | None,
) -> str | None:
    current_signature = hit_signature(current)
    vector_changed = (
        vector_result is not None and
        hit_signature(vector_result) != current_signature
    )
    bm25_changed = (
        bm25_result is not None and
        hit_signature(bm25_result) != current_signature
    )
    if not vector_changed and not bm25_changed:
        return None
    if vector_changed and not bm25_changed:
        return 'vector'
    if bm25_changed and not vector_changed:
        return 'bm25'
    if vector_result is None or bm25_result is None:
        return 'vector' if vector_changed else 'bm25'
    vector_threshold = hit_threshold(vector_result)
    bm25_threshold = hit_threshold(bm25_result)
    if bm25_threshold > vector_threshold:
        return 'bm25'
    if vector_threshold > bm25_threshold:
        return 'vector'
    return (
        'bm25'
        if bm25_result.exact_rerank_count <= vector_result.exact_rerank_count
        else 'vector'
    )


def adaptive_source_semantics(mode: str) -> str:
    if mode == 'axis':
        return (
            'adaptive PQ ADC plus BM25 postings source union; independently '
            'probes vector and BM25 budget growth, reuses exact probe scores, '
            'and exact fixed-score reranks the final union'
        )
    if mode == 'frontier':
        return (
            'adaptive PQ ADC plus BM25 postings source union; uses exact '
            'source frontier scores with a joint next-source guard before '
            'exact fixed-score reranking the final union'
        )
    return (
        'adaptive PQ ADC plus BM25 postings source union; grows both '
        'candidate budgets until top-k doc ids are stable, then exact '
        'fixed-score reranks the final union'
    )


def source_prefix_count(
    k: int,
    multiplier: float,
    source_size: int,
) -> int:
    return min(int(math.ceil(k * max(multiplier, 1.0))), source_size)


def cached_hit_for_doc_index(
    index: PqIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    hit_cache: dict[int, oracle.Hit],
    doc_index: int,
) -> oracle.Hit | None:
    cached = hit_cache.get(doc_index)
    if cached is not None:
        return cached
    doc = index.docs[doc_index]
    if not oracle.passes_filter(doc, query):
        return None
    cached = exact_hit_for_doc(
        doc,
        query,
        stats,
        vector_metric,
        oracle.has_lexical_component(query),
        oracle.has_vector_component(query),
    )
    hit_cache[doc_index] = cached
    return cached


def exact_source_frontier_score(
    index: PqIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    hit_cache: dict[int, oracle.Hit],
    source_order: np.ndarray,
    current_multiplier: float,
) -> float:
    current_count = source_prefix_count(
        query.k,
        current_multiplier,
        source_order.size,
    )
    if current_count >= source_order.size:
        return -float('inf')
    hit = cached_hit_for_doc_index(
        index,
        query,
        stats,
        vector_metric,
        hit_cache,
        int(source_order[current_count]),
    )
    return hit.score if hit is not None else -float('inf')


def query_adaptive_source_union(
    index: PqIndex,
    posting_index: Bm25PostingIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    vector_metric: str,
    bm25_shortlist_mode: str,
    initial_multiplier: float,
    max_multiplier: float,
    growth: float,
    required_stable_rounds: int,
    mode: str,
) -> AdaptiveSourceResult:
    started = time.perf_counter()
    distances = pq_adc_distances(index, query.query_vector)
    adc_order = np.argsort(distances)
    bm25_candidates = bm25_ranked_candidates(
        index,
        posting_index,
        query,
        stats,
        bm25_shortlist_mode,
    )
    bm25_order = np.asarray(
        [row_index for _, row_index in bm25_candidates],
        dtype=np.int64,
    )
    hit_cache: dict[int, oracle.Hit] = {}

    multiplier = max(initial_multiplier, 1.0)
    max_multiplier = max(max_multiplier, multiplier)
    growth = max(growth, 1.01)
    required_stable_rounds = max(required_stable_rounds, 1)
    stable_rounds = 0
    previous_signature: tuple[int, ...] | None = None
    expansions = 0
    current_vector_multiplier = multiplier
    current_bm25_multiplier = multiplier
    final_result = cached_source_union_result_from_orders(
        index,
        query,
        stats,
        vector_metric,
        adc_order,
        bm25_order,
        current_vector_multiplier,
        current_bm25_multiplier,
        started,
        hit_cache,
    )
    expansions = 1
    if mode == 'frontier':
        while (
            current_vector_multiplier < max_multiplier or
            current_bm25_multiplier < max_multiplier
        ):
            threshold = hit_threshold(final_result)
            next_vector_multiplier = min(
                current_vector_multiplier * growth,
                max_multiplier,
            )
            next_bm25_multiplier = min(
                current_bm25_multiplier * growth,
                max_multiplier,
            )
            vector_frontier = exact_source_frontier_score(
                index,
                query,
                stats,
                vector_metric,
                hit_cache,
                adc_order,
                current_vector_multiplier,
            )
            bm25_frontier = exact_source_frontier_score(
                index,
                query,
                stats,
                vector_metric,
                hit_cache,
                bm25_order,
                current_bm25_multiplier,
            )
            can_grow_vector = next_vector_multiplier > current_vector_multiplier
            can_grow_bm25 = next_bm25_multiplier > current_bm25_multiplier
            if not can_grow_vector:
                vector_frontier = -float('inf')
            if not can_grow_bm25:
                bm25_frontier = -float('inf')
            if max(vector_frontier, bm25_frontier) <= threshold:
                guard_result = cached_source_union_result_from_orders(
                    index,
                    query,
                    stats,
                    vector_metric,
                    adc_order,
                    bm25_order,
                    next_vector_multiplier,
                    next_bm25_multiplier,
                    started,
                    hit_cache,
                )
                expansions += 1
                if hit_signature(guard_result) == hit_signature(final_result):
                    stable_rounds = required_stable_rounds
                    break
                current_vector_multiplier = next_vector_multiplier
                current_bm25_multiplier = next_bm25_multiplier
                final_result = guard_result
                continue
            if bm25_frontier >= vector_frontier:
                current_bm25_multiplier = next_bm25_multiplier
            else:
                current_vector_multiplier = next_vector_multiplier
            final_result = cached_source_union_result_from_orders(
                index,
                query,
                stats,
                vector_metric,
                adc_order,
                bm25_order,
                current_vector_multiplier,
                current_bm25_multiplier,
                started,
                hit_cache,
            )
            expansions += 1
        stop_reason = (
            'adaptive_source_frontier_stable'
            if stable_rounds >= required_stable_rounds else
            'adaptive_source_frontier_max_budget'
        )
        final_multiplier = max(
            current_vector_multiplier,
            current_bm25_multiplier,
        )
        final_result = replace(final_result, stop_reason=stop_reason)
        return AdaptiveSourceResult(
            result=final_result,
            expansions=expansions,
            final_multiplier=final_multiplier,
            final_vector_multiplier=current_vector_multiplier,
            final_bm25_multiplier=current_bm25_multiplier,
            exact_score_evaluations=len(hit_cache),
            stable_rounds=stable_rounds,
            stop_reason=stop_reason,
        )

    if mode == 'axis':
        while (
            current_vector_multiplier < max_multiplier or
            current_bm25_multiplier < max_multiplier
        ):
            next_vector_multiplier = min(
                current_vector_multiplier * growth,
                max_multiplier,
            )
            next_bm25_multiplier = min(
                current_bm25_multiplier * growth,
                max_multiplier,
            )
            vector_result = None
            bm25_result = None
            if next_vector_multiplier > current_vector_multiplier:
                vector_result = cached_source_union_result_from_orders(
                    index,
                    query,
                    stats,
                    vector_metric,
                    adc_order,
                    bm25_order,
                    next_vector_multiplier,
                    current_bm25_multiplier,
                    started,
                    hit_cache,
                )
                expansions += 1
            if next_bm25_multiplier > current_bm25_multiplier:
                bm25_result = cached_source_union_result_from_orders(
                    index,
                    query,
                    stats,
                    vector_metric,
                    adc_order,
                    bm25_order,
                    current_vector_multiplier,
                    next_bm25_multiplier,
                    started,
                    hit_cache,
                )
                expansions += 1
            chosen = choose_axis_result(
                final_result,
                vector_result,
                bm25_result,
            )
            if chosen is None:
                stable_rounds = required_stable_rounds
                break
            if chosen == 'vector' and vector_result is not None:
                current_vector_multiplier = next_vector_multiplier
                final_result = vector_result
            elif chosen == 'bm25' and bm25_result is not None:
                current_bm25_multiplier = next_bm25_multiplier
                final_result = bm25_result
            else:
                break
        stop_reason = (
            'adaptive_source_axis_stable'
            if stable_rounds >= required_stable_rounds else
            'adaptive_source_axis_max_budget'
        )
        final_multiplier = max(
            current_vector_multiplier,
            current_bm25_multiplier,
        )
        final_result = replace(final_result, stop_reason=stop_reason)
        return AdaptiveSourceResult(
            result=final_result,
            expansions=expansions,
            final_multiplier=final_multiplier,
            final_vector_multiplier=current_vector_multiplier,
            final_bm25_multiplier=current_bm25_multiplier,
            exact_score_evaluations=len(hit_cache),
            stable_rounds=stable_rounds,
            stop_reason=stop_reason,
        )

    stop_reason = 'adaptive_source_max_budget'

    while True:
        result = cached_source_union_result_from_orders(
            index,
            query,
            stats,
            vector_metric,
            adc_order,
            bm25_order,
            multiplier,
            multiplier,
            started,
            hit_cache,
        )
        expansions += 1
        signature = hit_signature(result)
        if signature == previous_signature and len(signature) >= query.k:
            stable_rounds += 1
        else:
            stable_rounds = 0
        previous_signature = signature
        final_result = result
        if stable_rounds >= required_stable_rounds:
            stop_reason = 'adaptive_source_topk_stable'
            break
        if multiplier >= max_multiplier:
            break
        multiplier = min(multiplier * growth, max_multiplier)

    final_result = replace(final_result, stop_reason=stop_reason)
    return AdaptiveSourceResult(
        result=final_result,
        expansions=expansions,
        final_multiplier=multiplier,
        final_vector_multiplier=multiplier,
        final_bm25_multiplier=multiplier,
        exact_score_evaluations=len(hit_cache),
        stable_rounds=stable_rounds,
        stop_reason=stop_reason,
    )


def query_pq_index(
    index: PqIndex,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    vector_metric: str,
) -> PqResult:
    started = time.perf_counter()
    lower_bounds, upper_bounds = pq_l2_bounds(index, query.query_vector)
    if upper_bounds.shape[0] < query.k:
        upper_bound_gate = float(np.max(upper_bounds))
    else:
        upper_bound_gate = float(
            np.partition(upper_bounds, query.k - 1)[query.k - 1]
        )
    candidate_indexes = np.flatnonzero(lower_bounds <= upper_bound_gate)
    hits = exact_hits_for_candidates(
        index,
        query,
        candidate_indexes,
        stats,
        vector_metric,
    )
    if hits and len(hits) >= query.k:
        threshold = hits[-1].vector_score
        outside = lower_bounds[lower_bounds > upper_bound_gate]
        frontier = float(np.min(outside)) if outside.size else None
        stop_reason = 'pq_upper_gate_certified'
    else:
        threshold = None
        frontier = None
        stop_reason = 'all_candidates_scored'

    compressed_record_bytes = (
        index.code_bytes_per_record + index.error_bytes_per_record
    )
    return PqResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        bounded_documents=index.codes.shape[0],
        exact_rerank_count=int(candidate_indexes.size),
        compressed_passes=2,
        compressed_bytes_scanned=int(
            index.codes.shape[0] * compressed_record_bytes * 2
        ),
        full_vector_bytes_reranked=int(
            candidate_indexes.size * index.full_vector_bytes_per_record
        ),
        upper_bound_gate=upper_bound_gate,
        lower_bound_frontier=frontier,
        topk_distance_threshold=threshold,
        certified=True,
        stop_reason=stop_reason,
    )


def result_candidate(result: PqResult) -> oracle.CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return oracle.CandidateWindowResult(
        query_name=result.query_name,
        candidate_k=result.exact_rerank_count,
        k=result.k,
        hits=result.hits,
        candidate_ids=returned_ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=result.elapsed_ms,
        candidate_count=result.exact_rerank_count,
    )


def summarize_results(
    results: list[PqResult],
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    failures = sum(
        1 for metric in metrics
        if metric['oracle_miss_count'] > 0
    )
    return {
        'query_ms': {
            'mean': statistics.fmean(r.elapsed_ms for r in results),
            'min': min(r.elapsed_ms for r in results),
            'max': max(r.elapsed_ms for r in results),
        },
        'executor': {
            'mean_bounded_documents': statistics.fmean(
                r.bounded_documents for r in results
            ),
            'mean_exact_rerank_count': statistics.fmean(
                r.exact_rerank_count for r in results
            ),
            'mean_compressed_passes': statistics.fmean(
                r.compressed_passes for r in results
            ),
            'mean_compressed_bytes_scanned': statistics.fmean(
                r.compressed_bytes_scanned for r in results
            ),
            'mean_full_vector_bytes_reranked': statistics.fmean(
                r.full_vector_bytes_reranked for r in results
            ),
            'certified_count': sum(
                1 for r in results
                if r.stop_reason == 'pq_upper_gate_certified'
            ),
        },
        'quality': oracle.aggregate_quality(metrics),
        'certification': {
            'certified_count': sum(1 for r in results if r.certified),
            'certification_failure_count': failures,
            'certification_rate': (
                sum(1 for r in results if r.certified) /
                max(len(results), 1)
            ),
        },
    }


def run_subvector_count(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    exact_results: dict[str, oracle.QueryResult],
    args: argparse.Namespace,
    subvector_count: int,
    stats: oracle.Bm25Stats,
    vector_metric: str,
) -> dict[str, Any]:
    print(
        f'building pq subvector_count={subvector_count} '
        f'centroids={args.centroids} iterations={args.iterations}',
        flush=True,
    )
    index = build_pq_index(
        docs,
        subvector_count,
        args.centroids,
        args.iterations,
        args.seed,
    )
    if args.query_mode == 'hybrid' and args.bm25_shortlist_mode == 'postings':
        posting_index = build_bm25_posting_index(index)
    else:
        posting_index = empty_bm25_posting_index()
    bm25_parity = None
    if (
        args.check_bm25_postings_parity and
        args.query_mode == 'hybrid' and
        args.bm25_shortlist_mode == 'postings'
    ):
        max_multiplier = max(args.bm25_shortlist_multipliers, default=1.0)
        bm25_parity = bm25_postings_parity_summary(
            index,
            posting_index,
            queries,
            stats,
            int(math.ceil(args.k * max(max_multiplier, 1.0))),
        )
    results: list[PqResult] = []
    metrics: list[dict[str, Any]] = []
    queries_payload: dict[str, Any] = {}
    for query in queries:
        result = query_pq_index(index, query, stats, vector_metric)
        metric = oracle.quality_metrics(
            exact_results[query.name],
            result_candidate(result),
        )
        results.append(result)
        metrics.append(metric)
        queries_payload[query.name] = {
            'elapsed_ms': result.elapsed_ms,
            'bounded_documents': result.bounded_documents,
            'exact_rerank_count': result.exact_rerank_count,
            'compressed_bytes_scanned': result.compressed_bytes_scanned,
            'full_vector_bytes_reranked': result.full_vector_bytes_reranked,
            'stop_reason': result.stop_reason,
            'recall_at_k': metric['recall_at_k'],
            'oracle_miss_count': metric['oracle_miss_count'],
        }

    summary = summarize_results(results, metrics)
    shortlist_payloads: list[dict[str, Any]] = []
    for multiplier in args.shortlist_multipliers:
        shortlist_results: list[PqResult] = []
        shortlist_metrics: list[dict[str, Any]] = []
        for query in queries:
            candidate_count = int(math.ceil(query.k * max(multiplier, 1.0)))
            result = query_pq_adc_shortlist(
                index,
                posting_index,
                query,
                candidate_count,
                stats,
                vector_metric,
            )
            metric = oracle.quality_metrics(
                exact_results[query.name],
                result_candidate(result),
            )
            shortlist_results.append(result)
            shortlist_metrics.append(metric)
        payload = summarize_results(shortlist_results, shortlist_metrics)
        payload.update({
            'candidate_multiplier': multiplier,
            'candidate_count': int(math.ceil(args.k * max(multiplier, 1.0))),
            'semantics': (
                'approximate PQ ADC shortlist followed by exact full-vector '
                'rerank; not a certified pruning path'
            ),
        })
        shortlist_payloads.append(payload)
    hybrid_union_payloads: list[dict[str, Any]] = []
    if args.query_mode == 'hybrid':
        for vector_multiplier in args.shortlist_multipliers:
            for bm25_multiplier in args.bm25_shortlist_multipliers:
                union_results: list[PqResult] = []
                union_metrics: list[dict[str, Any]] = []
                for query in queries:
                    vector_count = int(
                        math.ceil(query.k * max(vector_multiplier, 1.0))
                    )
                    bm25_count = int(
                        math.ceil(query.k * max(bm25_multiplier, 1.0))
                    )
                    result = query_pq_adc_shortlist(
                        index,
                        posting_index,
                        query,
                        vector_count,
                        stats,
                        vector_metric,
                        bm25_candidate_count=bm25_count,
                        bm25_shortlist_mode=args.bm25_shortlist_mode,
                    )
                    metric = oracle.quality_metrics(
                        exact_results[query.name],
                        result_candidate(result),
                    )
                    union_results.append(result)
                    union_metrics.append(metric)
                payload = summarize_results(union_results, union_metrics)
                payload.update({
                    'vector_candidate_multiplier': vector_multiplier,
                    'bm25_candidate_multiplier': bm25_multiplier,
                    'vector_candidate_count': int(
                        math.ceil(args.k * max(vector_multiplier, 1.0))
                    ),
                    'bm25_candidate_count': int(
                        math.ceil(args.k * max(bm25_multiplier, 1.0))
                    ),
                    'semantics': (
                        'approximate PQ ADC vector shortlist unioned with '
                        'BM25 candidates, followed by exact fixed-score '
                        'hybrid rerank; not a certified pruning path'
                    ),
                })
                hybrid_union_payloads.append(payload)
    adaptive_payload = None
    if args.query_mode == 'hybrid' and args.adaptive_source_union:
        adaptive_results: list[PqResult] = []
        adaptive_metrics: list[dict[str, Any]] = []
        adaptive_states: list[AdaptiveSourceResult] = []
        for query in queries:
            adaptive = query_adaptive_source_union(
                index,
                posting_index,
                query,
                stats,
                vector_metric,
                args.bm25_shortlist_mode,
                args.adaptive_source_initial_multiplier,
                args.adaptive_source_max_multiplier,
                args.adaptive_source_growth,
                args.adaptive_source_stable_rounds,
                args.adaptive_source_mode,
            )
            metric = oracle.quality_metrics(
                exact_results[query.name],
                result_candidate(adaptive.result),
            )
            adaptive_states.append(adaptive)
            adaptive_results.append(adaptive.result)
            adaptive_metrics.append(metric)
        adaptive_payload = summarize_results(
            adaptive_results,
            adaptive_metrics,
        )
        adaptive_payload.update({
            'initial_multiplier': args.adaptive_source_initial_multiplier,
            'max_multiplier': args.adaptive_source_max_multiplier,
            'growth': args.adaptive_source_growth,
            'mode': args.adaptive_source_mode,
            'required_stable_rounds': args.adaptive_source_stable_rounds,
            'mean_expansions': statistics.fmean(
                item.expansions for item in adaptive_states
            ),
            'mean_final_multiplier': statistics.fmean(
                item.final_multiplier for item in adaptive_states
            ),
            'mean_final_vector_multiplier': statistics.fmean(
                item.final_vector_multiplier for item in adaptive_states
            ),
            'mean_final_bm25_multiplier': statistics.fmean(
                item.final_bm25_multiplier for item in adaptive_states
            ),
            'mean_exact_score_evaluations': statistics.fmean(
                item.exact_score_evaluations for item in adaptive_states
            ),
            'mean_probe_score_overhead': statistics.fmean(
                max(
                    item.exact_score_evaluations -
                    item.result.exact_rerank_count,
                    0,
                )
                for item in adaptive_states
            ),
            'stable_stop_count': sum(
                1 for item in adaptive_states
                if item.stop_reason in {
                    'adaptive_source_topk_stable',
                    'adaptive_source_axis_stable',
                    'adaptive_source_frontier_stable',
                }
            ),
            'max_budget_stop_count': sum(
                1 for item in adaptive_states
                if item.stop_reason in {
                    'adaptive_source_max_budget',
                    'adaptive_source_axis_max_budget',
                    'adaptive_source_frontier_max_budget',
                }
            ),
            'semantics': adaptive_source_semantics(args.adaptive_source_mode),
        })
    summary.update(
        {
            'config': {
                'subvector_count': subvector_count,
                'centroids': index.centroid_count,
                'iterations': args.iterations,
            },
            'metadata': {
                'build_ms': index.build_ms,
                'bm25_posting_build_ms': posting_index.build_ms,
                'bm25_posting_count': posting_index.posting_count,
                'bm25_postings_parity': bm25_parity,
                'bm25_shortlist_mode': args.bm25_shortlist_mode,
                'subvector_count': index.subvector_count,
                'centroid_count': index.centroid_count,
                'code_bytes_per_record': index.code_bytes_per_record,
                'error_bytes_per_record': index.error_bytes_per_record,
                'compressed_bytes_per_record': (
                    index.code_bytes_per_record +
                    index.error_bytes_per_record
                ),
                'full_vector_bytes_per_record': (
                    index.full_vector_bytes_per_record
                ),
            },
            'queries': queries_payload,
            'adc_shortlists': shortlist_payloads,
            'hybrid_adc_bm25_unions': hybrid_union_payloads,
            'adaptive_source_union': adaptive_payload,
        }
    )
    return summary


def best_configs(configs: list[dict[str, Any]]) -> dict[str, Any]:
    safe = [
        item for item in configs
        if item['certification']['certification_failure_count'] == 0
    ]
    pool = safe or configs
    if not pool:
        return {}
    return {
        'by_exact_rerank_count': min(
            pool,
            key=lambda item: (
                float(item['executor']['mean_exact_rerank_count']),
                float(item['executor']['mean_compressed_bytes_scanned']),
            ),
        )['config'],
        'by_compressed_bytes': min(
            pool,
            key=lambda item: float(
                item['executor']['mean_compressed_bytes_scanned']
            ),
        )['config'],
        'by_latency': min(
            pool,
            key=lambda item: float(item['query_ms']['mean']),
        )['config'],
    }


def load_fixture_for_mode(
    args: argparse.Namespace,
) -> tuple[list[oracle.Document], list[oracle.QuerySpec], str, str]:
    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    if args.query_mode == 'vector':
        queries = [
            replace(
                query,
                k=args.k,
                query_tokens=(),
                bm25_weight=0.0,
                vector_weight=1.0,
            )
            for query in queries
        ]
    else:
        queries = [replace(query, k=args.k) for query in queries]
    return oracle.validate_dataset(docs, queries, dataset_name, 'l2')


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    docs, queries, dataset_name, vector_metric = load_fixture_for_mode(args)
    stats = oracle.build_bm25_stats(docs)
    exact_results = {
        query.name: oracle.fixed_oracle(docs, query, stats, vector_metric)
        for query in queries
    }
    started = time.perf_counter()
    configs = [
        run_subvector_count(
            docs,
            queries,
            exact_results,
            args,
            subvector_count,
            stats,
            vector_metric,
        )
        for subvector_count in args.subvector_counts
    ]
    return {
        'run': {
            'id': str(uuid.uuid4()),
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'elapsed_ms': (time.perf_counter() - started) * 1000.0,
            'git_commit': git_commit(),
            'python': platform.python_version(),
            'platform': platform.platform(),
        },
        'dataset': oracle.dataset_payload(
            docs,
            queries,
            dataset_name,
            vector_metric,
        ),
        'parameters': {
            'subvector_counts': list(args.subvector_counts),
            'centroids': args.centroids,
            'iterations': args.iterations,
            'shortlist_multipliers': list(args.shortlist_multipliers),
            'bm25_shortlist_multipliers': list(
                args.bm25_shortlist_multipliers
            ),
            'bm25_shortlist_mode': args.bm25_shortlist_mode,
            'check_bm25_postings_parity': args.check_bm25_postings_parity,
            'query_mode': args.query_mode,
            'adaptive_source_union': args.adaptive_source_union,
            'adaptive_source_mode': args.adaptive_source_mode,
            'adaptive_source_initial_multiplier': (
                args.adaptive_source_initial_multiplier
            ),
            'adaptive_source_max_multiplier': (
                args.adaptive_source_max_multiplier
            ),
            'adaptive_source_growth': args.adaptive_source_growth,
            'adaptive_source_stable_rounds': (
                args.adaptive_source_stable_rounds
            ),
            'k': args.k,
            'contract': (
                'exact fixed-score l2 top-k after certified '
                'product-quantized document pruning'
            ),
        },
        'oracle': {
            'query_ms': {
                'mean': statistics.fmean(
                    result.elapsed_ms for result in exact_results.values()
                ),
                'min': min(
                    result.elapsed_ms for result in exact_results.values()
                ),
                'max': max(
                    result.elapsed_ms for result in exact_results.values()
                ),
            },
        },
        'best': best_configs(configs),
        'configs': configs,
    }


def main() -> int:
    args = parse_args()
    payload = run_benchmark(args)
    write_json(args.output, payload)
    print(json.dumps({
        'output': str(args.output),
        'elapsed_ms': payload['run']['elapsed_ms'],
        'best': payload['best'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
