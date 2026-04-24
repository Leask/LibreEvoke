#!/usr/bin/env python3

from __future__ import annotations

import argparse
import heapq
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import time
import uuid
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import bm25v_vector_sources as vector_sources


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/bm25v-oracle-current.json'
)
DEFAULT_CANDIDATE_KS = '3,10,50,100'
DEFAULT_REPEATS = 10
DEFAULT_DOCS = 5000
DEFAULT_TOP_K = 10
DEFAULT_SEED = 20260423
DEFAULT_ADAPTIVE_INITIAL_K = 10
DEFAULT_ADAPTIVE_MAX_K = 1000
DEFAULT_ADAPTIVE_GROWTH = 2.0
DEFAULT_ADAPTIVE_STABLE_ROUNDS = 1
DEFAULT_BLOCK_SIZE = 128
DEFAULT_BEIR_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official'
)
DEFAULT_FIXTURE_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard'
)
DEFAULT_BEIR_DATASET = 'scifact'
DEFAULT_QUERY_LIMIT = 50
DEFAULT_SQL_DSN = os.environ.get('BM25V_SOURCE_DSN', 'dbname=postgres')
DEFAULT_VECTOR_METRIC = 'cosine'
AUTO_VECTOR_METRIC = 'auto'
VALID_VECTOR_METRICS = {'cosine', 'l2', 'ip'}
DEFAULT_OUTPUT_DETAIL = 'full'
VALID_OUTPUT_DETAILS = ('full', 'summary')
DEFAULT_BM25_FIXED_PIVOT = 8.0
DEFAULT_QUANTIZED_VECTOR_LEVELS = 256
DEFAULT_BLOCK_VECTOR_BOUND_MODE = 'exact-scan'
DEFAULT_BLOCK_VECTOR_CELL_COUNT = 4
DEFAULT_BLOCK_VECTOR_PIVOT_COUNT = 8
DEFAULT_BLOCK_VECTOR_SUBVECTOR_COUNT = 16
DEFAULT_BLOCK_PARTITION_MODE = 'sequential'
DEFAULT_GENERATION_DELTA_DOCS = 32
VALID_BLOCK_VECTOR_BOUND_MODES = (
    'exact-scan',
    'l2-centroid-radius',
    'l2-cells',
    'l2-aabb',
    'l2-pivot-ranges',
    'l2-subvector-balls',
)
VALID_BLOCK_PARTITION_MODES = (
    'sequential',
    'l2-clustered',
)
BM25V_BUFFERED_RECORD_BYTES = 64
BM25V_TOPK_HEAP_ENTRY_BYTES = 32


@dataclass(frozen=True)
class Document:
    doc_id: int
    title_tokens: tuple[str, ...]
    body_tokens: tuple[str, ...]
    vector: tuple[float, ...]
    year: int
    category: str
    deleted: bool = False


@dataclass(frozen=True)
class QuerySpec:
    name: str
    query_tokens: tuple[str, ...]
    query_vector: tuple[float, ...]
    title_weight: float = 2.0
    body_weight: float = 1.0
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    year_start: int | None = None
    year_end: int | None = None
    category: str | None = None
    k: int = DEFAULT_TOP_K


@dataclass(frozen=True)
class FieldStats:
    avgdl: float
    dfs: dict[str, int]


@dataclass(frozen=True)
class Bm25Stats:
    num_docs: int
    fields: dict[str, FieldStats]


@dataclass(frozen=True)
class Hit:
    doc_id: int
    score: float
    bm25_score: float
    vector_score: float
    bm25_norm: float
    vector_norm: float
    title_score: float
    body_score: float
    year: int
    category: str


@dataclass(frozen=True)
class QueryResult:
    query_name: str
    k: int
    hits: list[Hit]
    all_hits: list[Hit]
    elapsed_ms: float


@dataclass(frozen=True)
class CandidateWindowResult:
    query_name: str
    candidate_k: int
    k: int
    hits: list[Hit]
    candidate_ids: list[int]
    bm25_candidate_ids: list[int]
    vector_candidate_ids: list[int]
    elapsed_ms: float
    candidate_count: int | None = None


@dataclass(frozen=True)
class FrontierState:
    query_name: str
    filtered_count: int
    lexical_enabled: bool
    vector_enabled: bool
    vector_higher: bool
    bm25_rank: tuple[tuple[float, int], ...]
    vector_rank: tuple[tuple[float, int], ...]
    bm25_range: tuple[float, float] | None
    vector_range: tuple[float, float] | None


@dataclass(frozen=True)
class AdaptiveWindowResult:
    query_name: str
    initial_candidate_k: int
    final_candidate_k: int
    max_candidate_k: int
    expansions: int
    result: CandidateWindowResult
    stop_reason: str
    stable_rounds: int = 0
    frontier_upper_bound: float | None = None
    topk_threshold: float | None = None
    certified: bool = False


@dataclass(frozen=True)
class BlockBound:
    block_id: int
    docs: tuple[Document, ...]
    bm25_upper: float
    vector_upper: float
    fused_upper_bound: float


@dataclass(frozen=True)
class BlockBoundState:
    query_name: str
    block_size: int
    scanned_documents: int
    filtered_count: int
    lexical_enabled: bool
    vector_enabled: bool
    vector_higher: bool
    bm25_range: tuple[float, float] | None
    vector_range: tuple[float, float] | None
    blocks: tuple[BlockBound, ...]


@dataclass(frozen=True)
class BlockBoundResult:
    query_name: str
    k: int
    hits: list[Hit]
    elapsed_ms: float
    block_size: int
    blocks_total: int
    blocks_scored: int
    blocks_skipped: int
    scored_block_ids: list[int]
    skipped_block_ids: list[int]
    scored_block_upper_bounds: list[float]
    skipped_block_upper_bounds: list[float]
    scanned_documents: int
    filtered_documents: int
    scored_documents: int
    exact_rerank_count: int
    frontier_upper_bound: float | None
    topk_threshold: float | None
    certified: bool
    stop_reason: str


@dataclass(frozen=True)
class QuantizedVectorRecord:
    doc: Document
    reconstructed_vector: tuple[float, ...]
    error: float
    code: bytes


@dataclass(frozen=True)
class QuantizedVectorIndex:
    scanned_documents: int
    records: tuple[QuantizedVectorRecord, ...]
    build_ms: float
    levels: int
    dimensions: int
    mins: tuple[float, ...]
    steps: tuple[float, ...]
    code_bytes_per_record: int
    harness_code_bytes_per_record: int
    full_vector_bytes_per_record: int


@dataclass(frozen=True)
class QuantizedVectorGeneration:
    generation_id: int
    base_index: QuantizedVectorIndex
    delta_docs: tuple[Document, ...]
    deleted_doc_ids: frozenset[int]
    build_ms: float


@dataclass(frozen=True)
class QuantizedVectorBoundResult:
    query_name: str
    k: int
    hits: list[Hit]
    elapsed_ms: float
    scanned_documents: int
    bounded_documents: int
    exact_rerank_count: int
    certified: bool
    stop_reason: str
    lower_bound_frontier: float | None
    topk_distance_threshold: float | None
    upper_bound_gate: float | None
    compressed_passes: int
    compressed_bytes_scanned: int
    full_vector_bytes_reranked: int
    generation_id: int | None = None
    base_records: int | None = None
    delta_records: int = 0
    deleted_base_records: int = 0


@dataclass(frozen=True)
class VectorCellMetadata:
    centroid: tuple[float, ...]
    radius: float
    doc_count: int


@dataclass(frozen=True)
class VectorPivotRange:
    min_distance: float
    max_distance: float


@dataclass(frozen=True)
class VectorSubspaceBall:
    start: int
    end: int
    centroid: tuple[float, ...]
    radius: float


@dataclass(frozen=True)
class BlockMetadata:
    block_id: int
    docs: tuple[Document, ...]
    title_term_upper: dict[str, float]
    body_term_upper: dict[str, float]
    vector_centroid: tuple[float, ...]
    vector_radius: float
    vector_cells: tuple[VectorCellMetadata, ...]
    vector_min: tuple[float, ...]
    vector_max: tuple[float, ...]
    vector_pivot_ranges: tuple[VectorPivotRange, ...]
    vector_subspace_balls: tuple[VectorSubspaceBall, ...]


@dataclass(frozen=True)
class BlockMetadataIndex:
    block_size: int
    scanned_documents: int
    blocks: tuple[BlockMetadata, ...]
    build_ms: float
    vector_cell_count: int
    partition_mode: str
    vector_pivot_count: int
    vector_pivots: tuple[tuple[float, ...], ...]
    vector_subvector_count: int


@dataclass(frozen=True)
class InternalFusionResult:
    query_name: str
    k: int
    hits: list[Hit]
    elapsed_ms: float
    scanned_documents: int
    scored_documents: int
    exact_rerank_count: int
    passes: int
    buffered_records: int = 0
    raw_buffer_bytes: int = 0
    topk_heap_bytes: int = 0
    estimated_workspace_bytes: int = 0
    workspace_budget_bytes: int | None = None
    workspace_budget_exceeded: bool = False


def validate_vector_metric(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in VALID_VECTOR_METRICS:
        raise ValueError(
            f'unsupported vector metric: {value}; '
            f'expected one of {sorted(VALID_VECTOR_METRICS)}'
        )
    return normalized


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float | int]:
    if not latencies_ms:
        return {
            'count': 0,
            'mean_ms': 0.0,
            'p50_ms': 0.0,
            'p95_ms': 0.0,
            'p99_ms': 0.0,
            'qps': 0.0,
        }
    mean_ms = statistics.fmean(latencies_ms)
    return {
        'count': len(latencies_ms),
        'mean_ms': mean_ms,
        'p50_ms': percentile(latencies_ms, 0.50),
        'p95_ms': percentile(latencies_ms, 0.95),
        'p99_ms': percentile(latencies_ms, 0.99),
        'qps': 1000.0 / mean_ms if mean_ms > 0.0 else 0.0,
    }


def run_git(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ['git', *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    value = result.stdout.strip()
    return value or None


def parse_candidate_ks(raw_value: str) -> list[int]:
    values = [int(item.strip()) for item in raw_value.split(',') if item]
    if not values:
        raise ValueError('at least one candidate_k is required')
    if any(value <= 0 for value in values):
        raise ValueError('candidate_k values must be positive')
    return values


def active_documents(docs: list[Document]) -> list[Document]:
    return [doc for doc in docs if not doc.deleted]


def tokens_for_field(doc: Document, field_name: str) -> tuple[str, ...]:
    if field_name == 'title':
        return doc.title_tokens
    if field_name == 'body':
        return doc.body_tokens
    raise ValueError(f'unknown field: {field_name}')


def build_bm25_stats(docs: list[Document]) -> Bm25Stats:
    indexed_docs = active_documents(docs)
    fields: dict[str, FieldStats] = {}
    for field_name in ('title', 'body'):
        lengths: list[int] = []
        dfs: dict[str, int] = {}
        for doc in indexed_docs:
            tokens = tokens_for_field(doc, field_name)
            lengths.append(len(tokens))
            for token in set(tokens):
                dfs[token] = dfs.get(token, 0) + 1
        avgdl = statistics.fmean(lengths) if lengths else 0.0
        fields[field_name] = FieldStats(avgdl=avgdl, dfs=dfs)
    return Bm25Stats(num_docs=len(indexed_docs), fields=fields)


def bm25_idf(num_docs: int, doc_freq: int) -> float:
    if num_docs <= 0 or doc_freq <= 0:
        return 0.0
    return math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))


def bm25_field_score(
    tokens: tuple[str, ...],
    query_tokens: tuple[str, ...],
    field_stats: FieldStats,
    num_docs: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    if not tokens or not query_tokens or field_stats.avgdl <= 0.0:
        return 0.0
    term_freqs: dict[str, int] = {}
    for token in tokens:
        term_freqs[token] = term_freqs.get(token, 0) + 1

    score = 0.0
    doc_len = float(len(tokens))
    for query_token in query_tokens:
        tf = term_freqs.get(query_token, 0)
        if tf <= 0:
            continue
        idf = bm25_idf(num_docs, field_stats.dfs.get(query_token, 0))
        norm = tf + k1 * (1.0 - b + b * doc_len / field_stats.avgdl)
        score += idf * (tf * (k1 + 1.0)) / norm
    return score


def bm25_term_contribution(
    term_freq: int,
    doc_len: int,
    token: str,
    field_stats: FieldStats,
    num_docs: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    if term_freq <= 0 or doc_len <= 0 or field_stats.avgdl <= 0.0:
        return 0.0
    idf = bm25_idf(num_docs, field_stats.dfs.get(token, 0))
    norm = (
        term_freq +
        k1 * (1.0 - b + b * float(doc_len) / field_stats.avgdl)
    )
    return idf * (term_freq * (k1 + 1.0)) / norm


def bm25_components(
    doc: Document,
    query: QuerySpec,
    stats: Bm25Stats,
) -> tuple[float, float, float]:
    title_score = bm25_field_score(
        doc.title_tokens,
        query.query_tokens,
        stats.fields['title'],
        stats.num_docs,
    )
    body_score = bm25_field_score(
        doc.body_tokens,
        query.query_tokens,
        stats.fields['body'],
        stats.num_docs,
    )
    weighted = (
        query.title_weight * title_score +
        query.body_weight * body_score
    )
    return weighted, title_score, body_score


def cosine_similarity(
    left: tuple[float, ...],
    right: tuple[float, ...],
) -> float:
    if len(left) != len(right):
        raise ValueError('vector dimensions do not match')
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def passes_filter(doc: Document, query: QuerySpec) -> bool:
    if doc.deleted:
        return False
    if query.year_start is not None and doc.year < query.year_start:
        return False
    if query.year_end is not None and doc.year >= query.year_end:
        return False
    if query.category is not None and doc.category != query.category:
        return False
    return True


def has_lexical_component(query: QuerySpec) -> bool:
    if math.isclose(query.bm25_weight, 0.0, abs_tol=1e-12):
        return False
    return any(token and token != 'empty' for token in query.query_tokens)


def has_vector_component(query: QuerySpec) -> bool:
    if math.isclose(query.vector_weight, 0.0, abs_tol=1e-12):
        return False
    if not query.query_vector:
        return False
    return any(
        not math.isclose(float(value), 0.0, abs_tol=1e-12)
        for value in query.query_vector
    )


def normalize_minmax(
    values: dict[int, float],
    *,
    higher_is_better: bool,
) -> dict[int, float]:
    if not values:
        return {}
    min_value = min(values.values())
    max_value = max(values.values())
    if math.isclose(min_value, max_value):
        if higher_is_better:
            return {
                doc_id: 1.0 if value > 0.0 else 0.0
                for doc_id, value in values.items()
            }
        return {
            doc_id: 1.0 if math.isfinite(value) else 0.0
            for doc_id, value in values.items()
        }
    scale = max_value - min_value
    if higher_is_better:
        return {
            doc_id: (value - min_value) / scale
            for doc_id, value in values.items()
        }
    return {
        doc_id: (max_value - value) / scale
        for doc_id, value in values.items()
    }


def rank_hits(hits: list[Hit], k: int | None = None) -> list[Hit]:
    ranked = sorted(hits, key=lambda hit: (-hit.score, hit.doc_id))
    return ranked[:k] if k is not None else ranked


def vector_metric_higher_is_better(vector_metric: str) -> bool:
    return validate_vector_metric(vector_metric) in ('cosine', 'ip')


def vector_raw_value(
    left: tuple[float, ...],
    right: tuple[float, ...],
    vector_metric: str,
) -> float:
    metric = validate_vector_metric(vector_metric)
    if metric == 'cosine':
        return cosine_similarity(left, right)
    if metric == 'ip':
        if len(left) != len(right):
            raise ValueError('vector dimensions do not match')
        return sum(a * b for a, b in zip(left, right))
    if len(left) != len(right):
        raise ValueError('vector dimensions do not match')
    squared_distance = sum((a - b) * (a - b) for a, b in zip(left, right))
    return math.sqrt(squared_distance)


def fixture_metadata_path(docs_path: Path) -> Path:
    return docs_path.parent / 'metadata.json'


def read_fixture_metadata(docs_path: Path) -> dict[str, Any]:
    metadata_path = fixture_metadata_path(docs_path)
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text('utf-8'))


def resolve_vector_metric(args: argparse.Namespace) -> str:
    if args.vector_metric != AUTO_VECTOR_METRIC:
        return validate_vector_metric(args.vector_metric)
    if args.dataset_mode == 'vector-source':
        raise ValueError(
            '--vector-metric is required for --dataset-mode=vector-source'
        )
    if args.dataset_mode == 'fixture-jsonl':
        metadata = read_fixture_metadata(args.fixture_docs)
        if 'vector_metric' in metadata:
            return validate_vector_metric(str(metadata['vector_metric']))
        profile = metadata.get('profile')
        if isinstance(profile, dict) and 'vector_metric' in profile:
            return validate_vector_metric(str(profile['vector_metric']))
    return DEFAULT_VECTOR_METRIC


def exact_oracle(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
) -> QueryResult:
    started = time.perf_counter()
    filtered_docs = [doc for doc in docs if passes_filter(doc, query)]
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)

    bm25_raw: dict[int, float] = {}
    vector_raw: dict[int, float] = {}
    title_raw: dict[int, float] = {}
    body_raw: dict[int, float] = {}
    by_doc_id: dict[int, Document] = {}

    for doc in filtered_docs:
        if lexical_enabled:
            bm25_score, title_score, body_score = bm25_components(
                doc,
                query,
                stats,
            )
        else:
            bm25_score = 0.0
            title_score = 0.0
            body_score = 0.0
        vector_score = (
            vector_raw_value(doc.vector, query.query_vector, vector_metric)
            if vector_enabled
            else 0.0
        )
        bm25_raw[doc.doc_id] = bm25_score
        vector_raw[doc.doc_id] = vector_score
        title_raw[doc.doc_id] = title_score
        body_raw[doc.doc_id] = body_score
        by_doc_id[doc.doc_id] = doc

    bm25_norm = normalize_minmax(bm25_raw, higher_is_better=True)
    vector_norm = normalize_minmax(
        vector_raw,
        higher_is_better=vector_metric_higher_is_better(vector_metric),
    )
    all_hits: list[Hit] = []

    for doc_id, doc in by_doc_id.items():
        final_score = (
            query.bm25_weight * bm25_norm.get(doc_id, 0.0) +
            query.vector_weight * vector_norm.get(doc_id, 0.0)
        )
        all_hits.append(
            Hit(
                doc_id=doc_id,
                score=final_score,
                bm25_score=bm25_raw[doc_id],
                vector_score=vector_raw[doc_id],
                bm25_norm=bm25_norm.get(doc_id, 0.0),
                vector_norm=vector_norm.get(doc_id, 0.0),
                title_score=title_raw[doc_id],
                body_score=body_raw[doc_id],
                year=doc.year,
                category=doc.category,
            )
        )

    ranked = rank_hits(all_hits)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return QueryResult(
        query_name=query.name,
        k=query.k,
        hits=ranked[:query.k],
        all_hits=ranked,
        elapsed_ms=elapsed_ms,
    )


def update_range(
    current: tuple[float, float] | None,
    value: float,
) -> tuple[float, float]:
    if current is None:
        return value, value
    return min(current[0], value), max(current[1], value)


def normalize_range_value(
    value: float,
    raw_range: tuple[float, float] | None,
    *,
    higher_is_better: bool,
) -> float:
    if raw_range is None:
        return 0.0
    min_value, max_value = raw_range
    if math.isclose(min_value, max_value):
        if higher_is_better:
            return 1.0 if value > 0.0 else 0.0
        return 1.0 if math.isfinite(value) else 0.0
    scale = max_value - min_value
    if higher_is_better:
        return (value - min_value) / scale
    return (max_value - value) / scale


def estimate_buffered_executor_memory(
    buffered_records: int,
    k: int,
) -> dict[str, int]:
    raw_buffer_bytes = max(buffered_records, 0) * BM25V_BUFFERED_RECORD_BYTES
    topk_heap_bytes = max(k, 0) * BM25V_TOPK_HEAP_ENTRY_BYTES
    return {
        'buffered_record_bytes': BM25V_BUFFERED_RECORD_BYTES,
        'topk_heap_entry_bytes': BM25V_TOPK_HEAP_ENTRY_BYTES,
        'raw_buffer_bytes': raw_buffer_bytes,
        'topk_heap_bytes': topk_heap_bytes,
        'estimated_workspace_bytes': raw_buffer_bytes + topk_heap_bytes,
    }


def raw_components_for_doc(
    doc: Document,
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    *,
    lexical_enabled: bool,
    vector_enabled: bool,
) -> tuple[float, float, float, float]:
    if lexical_enabled:
        bm25_score, title_score, body_score = bm25_components(
            doc,
            query,
            stats,
        )
    else:
        bm25_score = 0.0
        title_score = 0.0
        body_score = 0.0
    vector_score = (
        vector_raw_value(doc.vector, query.query_vector, vector_metric)
        if vector_enabled
        else 0.0
    )
    return bm25_score, vector_score, title_score, body_score


def internal_fusion_exact(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
) -> InternalFusionResult:
    started = time.perf_counter()
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)
    vector_higher = vector_metric_higher_is_better(vector_metric)
    bm25_range: tuple[float, float] | None = None
    vector_range: tuple[float, float] | None = None
    scanned_documents = 0
    scored_documents = 0

    for doc in docs:
        scanned_documents += 1
        if not passes_filter(doc, query):
            continue
        scored_documents += 1
        bm25_score, vector_score, _, _ = raw_components_for_doc(
            doc,
            query,
            stats,
            vector_metric,
            lexical_enabled=lexical_enabled,
            vector_enabled=vector_enabled,
        )
        bm25_range = update_range(bm25_range, bm25_score)
        vector_range = update_range(vector_range, vector_score)

    heap: list[tuple[tuple[float, int], Hit]] = []
    for doc in docs:
        if not passes_filter(doc, query):
            continue
        bm25_score, vector_score, title_score, body_score = (
            raw_components_for_doc(
                doc,
                query,
                stats,
                vector_metric,
                lexical_enabled=lexical_enabled,
                vector_enabled=vector_enabled,
            )
        )
        bm25_norm = normalize_range_value(
            bm25_score,
            bm25_range,
            higher_is_better=True,
        )
        vector_norm = normalize_range_value(
            vector_score,
            vector_range,
            higher_is_better=vector_higher,
        )
        final_score = (
            query.bm25_weight * bm25_norm +
            query.vector_weight * vector_norm
        )
        hit = Hit(
            doc_id=doc.doc_id,
            score=final_score,
            bm25_score=bm25_score,
            vector_score=vector_score,
            bm25_norm=bm25_norm,
            vector_norm=vector_norm,
            title_score=title_score,
            body_score=body_score,
            year=doc.year,
            category=doc.category,
        )
        heap_key = (final_score, -doc.doc_id)
        if len(heap) < query.k:
            heapq.heappush(heap, (heap_key, hit))
        elif heap_key > heap[0][0]:
            heapq.heapreplace(heap, (heap_key, hit))

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return InternalFusionResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=elapsed_ms,
        scanned_documents=scanned_documents,
        scored_documents=scored_documents,
        exact_rerank_count=scored_documents,
        passes=2,
    )


def internal_fusion_buffered(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    workspace_budget_bytes: int | None = None,
) -> InternalFusionResult:
    started = time.perf_counter()
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)
    vector_higher = vector_metric_higher_is_better(vector_metric)
    bm25_range: tuple[float, float] | None = None
    vector_range: tuple[float, float] | None = None
    scanned_documents = 0
    raw_records: list[
        tuple[Document, float, float, float, float]
    ] = []

    for doc in docs:
        scanned_documents += 1
        if not passes_filter(doc, query):
            continue
        bm25_score, vector_score, title_score, body_score = (
            raw_components_for_doc(
                doc,
                query,
                stats,
                vector_metric,
                lexical_enabled=lexical_enabled,
                vector_enabled=vector_enabled,
            )
        )
        bm25_range = update_range(bm25_range, bm25_score)
        vector_range = update_range(vector_range, vector_score)
        raw_records.append(
            (doc, bm25_score, vector_score, title_score, body_score)
        )

    heap: list[tuple[tuple[float, int], Hit]] = []
    for doc, bm25_score, vector_score, title_score, body_score in raw_records:
        bm25_norm = normalize_range_value(
            bm25_score,
            bm25_range,
            higher_is_better=True,
        )
        vector_norm = normalize_range_value(
            vector_score,
            vector_range,
            higher_is_better=vector_higher,
        )
        final_score = (
            query.bm25_weight * bm25_norm +
            query.vector_weight * vector_norm
        )
        hit = Hit(
            doc_id=doc.doc_id,
            score=final_score,
            bm25_score=bm25_score,
            vector_score=vector_score,
            bm25_norm=bm25_norm,
            vector_norm=vector_norm,
            title_score=title_score,
            body_score=body_score,
            year=doc.year,
            category=doc.category,
        )
        heap_key = (final_score, -doc.doc_id)
        if len(heap) < query.k:
            heapq.heappush(heap, (heap_key, hit))
        elif heap_key > heap[0][0]:
            heapq.heapreplace(heap, (heap_key, hit))

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    memory = estimate_buffered_executor_memory(len(raw_records), query.k)
    workspace_budget_exceeded = (
        workspace_budget_bytes is not None and
        memory['estimated_workspace_bytes'] > workspace_budget_bytes
    )
    return InternalFusionResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=elapsed_ms,
        scanned_documents=scanned_documents,
        scored_documents=len(raw_records),
        exact_rerank_count=len(raw_records),
        passes=1,
        buffered_records=len(raw_records),
        raw_buffer_bytes=memory['raw_buffer_bytes'],
        topk_heap_bytes=memory['topk_heap_bytes'],
        estimated_workspace_bytes=memory['estimated_workspace_bytes'],
        workspace_budget_bytes=workspace_budget_bytes,
        workspace_budget_exceeded=workspace_budget_exceeded,
    )


def fixed_bm25_norm(value: float, pivot: float) -> float:
    if value <= 0.0:
        return 0.0
    return value / (value + pivot)


def fixed_vector_norm(value: float, vector_metric: str) -> float:
    metric = validate_vector_metric(vector_metric)
    if metric == 'cosine':
        return max(min((value + 1.0) * 0.5, 1.0), 0.0)
    if metric == 'ip':
        return 1.0 / (1.0 + math.exp(-value))
    if not math.isfinite(value):
        return 0.0
    return 1.0 / (1.0 + max(value, 0.0))


def internal_fusion_fixed(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    bm25_pivot: float = DEFAULT_BM25_FIXED_PIVOT,
) -> InternalFusionResult:
    started = time.perf_counter()
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)
    scanned_documents = 0
    scored_documents = 0
    heap: list[tuple[tuple[float, int], Hit]] = []

    for doc in docs:
        scanned_documents += 1
        if not passes_filter(doc, query):
            continue
        scored_documents += 1
        bm25_score, vector_score, title_score, body_score = (
            raw_components_for_doc(
                doc,
                query,
                stats,
                vector_metric,
                lexical_enabled=lexical_enabled,
                vector_enabled=vector_enabled,
            )
        )
        bm25_norm = fixed_bm25_norm(bm25_score, bm25_pivot)
        vector_norm = fixed_vector_norm(vector_score, vector_metric)
        final_score = (
            query.bm25_weight * bm25_norm +
            query.vector_weight * vector_norm
        )
        hit = Hit(
            doc_id=doc.doc_id,
            score=final_score,
            bm25_score=bm25_score,
            vector_score=vector_score,
            bm25_norm=bm25_norm,
            vector_norm=vector_norm,
            title_score=title_score,
            body_score=body_score,
            year=doc.year,
            category=doc.category,
        )
        heap_key = (final_score, -doc.doc_id)
        if len(heap) < query.k:
            heapq.heappush(heap, (heap_key, hit))
        elif heap_key > heap[0][0]:
            heapq.heapreplace(heap, (heap_key, hit))

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return InternalFusionResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=elapsed_ms,
        scanned_documents=scanned_documents,
        scored_documents=scored_documents,
        exact_rerank_count=scored_documents,
        passes=1,
    )


def make_fixed_hit_from_raw_components(
    doc: Document,
    query: QuerySpec,
    bm25_score: float,
    vector_score: float,
    title_score: float,
    body_score: float,
    vector_metric: str,
    bm25_pivot: float,
) -> Hit:
    bm25_norm = fixed_bm25_norm(bm25_score, bm25_pivot)
    vector_norm = fixed_vector_norm(vector_score, vector_metric)
    final_score = (
        query.bm25_weight * bm25_norm +
        query.vector_weight * vector_norm
    )
    return Hit(
        doc_id=doc.doc_id,
        score=final_score,
        bm25_score=bm25_score,
        vector_score=vector_score,
        bm25_norm=bm25_norm,
        vector_norm=vector_norm,
        title_score=title_score,
        body_score=body_score,
        year=doc.year,
        category=doc.category,
    )


def fixed_oracle(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    bm25_pivot: float = DEFAULT_BM25_FIXED_PIVOT,
) -> QueryResult:
    started = time.perf_counter()
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)
    all_hits: list[Hit] = []

    for doc in docs:
        if not passes_filter(doc, query):
            continue
        bm25_score, vector_score, title_score, body_score = (
            raw_components_for_doc(
                doc,
                query,
                stats,
                vector_metric,
                lexical_enabled=lexical_enabled,
                vector_enabled=vector_enabled,
            )
        )
        all_hits.append(
            make_fixed_hit_from_raw_components(
                doc,
                query,
                bm25_score,
                vector_score,
                title_score,
                body_score,
                vector_metric,
                bm25_pivot,
            )
        )

    ranked = rank_hits(all_hits)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return QueryResult(
        query_name=query.name,
        k=query.k,
        hits=ranked[:query.k],
        all_hits=ranked,
        elapsed_ms=elapsed_ms,
    )


def quantized_code_bytes_per_record(levels: int, dimensions: int) -> int:
    if dimensions <= 0:
        return 0
    bits_per_dimension = max(math.ceil(math.log2(max(levels, 2))), 1)
    return math.ceil(bits_per_dimension * dimensions / 8)


def quantize_scalar_bucket(
    value: float,
    lower: float,
    upper: float,
    levels: int,
) -> int:
    if upper <= lower:
        return 0
    bucket = round((value - lower) / (upper - lower) * (levels - 1))
    return min(max(bucket, 0), levels - 1)


def build_scalar_quantized_vector_index(
    docs: list[Document],
    levels: int = DEFAULT_QUANTIZED_VECTOR_LEVELS,
) -> QuantizedVectorIndex:
    started = time.perf_counter()
    active = active_documents(docs)
    levels = max(levels, 2)
    if not active:
        return QuantizedVectorIndex(
            scanned_documents=len(docs),
            records=(),
            build_ms=(time.perf_counter() - started) * 1000.0,
            levels=levels,
            dimensions=0,
            mins=(),
            steps=(),
            code_bytes_per_record=0,
            harness_code_bytes_per_record=0,
            full_vector_bytes_per_record=0,
        )
    if levels > 256:
        raise ValueError('packed scalar quantization supports up to 256 levels')
    dim = len(active[0].vector)
    mins = [math.inf] * dim
    maxes = [-math.inf] * dim
    for doc in active:
        for index, value in enumerate(doc.vector):
            mins[index] = min(mins[index], value)
            maxes[index] = max(maxes[index], value)

    records: list[QuantizedVectorRecord] = []
    for doc in active:
        reconstructed: list[float] = []
        code: list[int] = []
        squared_error = 0.0
        for index, value in enumerate(doc.vector):
            lower = mins[index]
            upper = maxes[index]
            bucket = quantize_scalar_bucket(value, lower, upper, levels)
            if upper > lower:
                rebuilt = lower + bucket * (upper - lower) / (levels - 1)
            else:
                rebuilt = lower
            code.append(bucket)
            reconstructed.append(rebuilt)
            delta = value - rebuilt
            squared_error += delta * delta
        records.append(
            QuantizedVectorRecord(
                doc=doc,
                reconstructed_vector=tuple(reconstructed),
                error=math.sqrt(squared_error),
                code=bytes(code),
            )
        )

    steps = tuple(
        (
            (maxes[index] - mins[index]) / (levels - 1)
            if maxes[index] > mins[index]
            else 0.0
        )
        for index in range(dim)
    )
    return QuantizedVectorIndex(
        scanned_documents=len(docs),
        records=tuple(records),
        build_ms=(time.perf_counter() - started) * 1000.0,
        levels=levels,
        dimensions=dim,
        mins=tuple(mins),
        steps=steps,
        code_bytes_per_record=quantized_code_bytes_per_record(levels, dim),
        harness_code_bytes_per_record=dim,
        full_vector_bytes_per_record=dim * 4,
    )


def build_quantized_vector_generation(
    base_docs: list[Document],
    delta_docs: list[Document] | None = None,
    deleted_doc_ids: set[int] | None = None,
    levels: int = DEFAULT_QUANTIZED_VECTOR_LEVELS,
    generation_id: int = 1,
) -> QuantizedVectorGeneration:
    started = time.perf_counter()
    base_index = build_scalar_quantized_vector_index(base_docs, levels)
    active_delta = tuple(active_documents(delta_docs or []))
    deleted_ids = frozenset(deleted_doc_ids or set())
    return QuantizedVectorGeneration(
        generation_id=generation_id,
        base_index=base_index,
        delta_docs=active_delta,
        deleted_doc_ids=deleted_ids,
        build_ms=(time.perf_counter() - started) * 1000.0,
    )


def quantized_l2_bounds(
    record: QuantizedVectorRecord,
    query_vector: tuple[float, ...],
) -> tuple[float, float]:
    approximate = vector_raw_value(
        record.reconstructed_vector,
        query_vector,
        'l2',
    )
    return (
        max(0.0, approximate - record.error),
        approximate + record.error,
    )


def packed_quantized_l2_bounds(
    index: QuantizedVectorIndex,
    record: QuantizedVectorRecord,
    query_vector: tuple[float, ...],
) -> tuple[float, float]:
    if len(query_vector) != index.dimensions:
        raise ValueError('vector dimensions do not match')
    squared = 0.0
    for code, lower, step, query_value in zip(
        record.code,
        index.mins,
        index.steps,
        query_vector,
        strict=True,
    ):
        rebuilt = lower + code * step
        delta = rebuilt - query_value
        squared += delta * delta
    approximate = math.sqrt(squared)
    return (
        max(0.0, approximate - record.error),
        approximate + record.error,
    )


def quantized_compressed_scan_bytes(
    index: QuantizedVectorIndex,
    bounded_documents: int,
    compressed_passes: int,
) -> int:
    return bounded_documents * index.code_bytes_per_record * compressed_passes


def quantized_full_vector_rerank_bytes(
    index: QuantizedVectorIndex,
    exact_rerank_count: int,
) -> int:
    return exact_rerank_count * index.full_vector_bytes_per_record


def generation_base_records(
    generation: QuantizedVectorGeneration,
) -> list[QuantizedVectorRecord]:
    deleted_ids = generation.deleted_doc_ids
    return [
        record for record in generation.base_index.records
        if record.doc.doc_id not in deleted_ids
    ]


def generation_searchable_docs(
    generation: QuantizedVectorGeneration,
) -> list[Document]:
    docs = [record.doc for record in generation_base_records(generation)]
    docs.extend(generation.delta_docs)
    return docs


def compact_quantized_vector_generation(
    generation: QuantizedVectorGeneration,
    generation_id: int | None = None,
    levels: int | None = None,
) -> QuantizedVectorGeneration:
    next_generation_id = (
        generation.generation_id + 1
        if generation_id is None
        else generation_id
    )
    return build_quantized_vector_generation(
        generation_searchable_docs(generation),
        delta_docs=[],
        deleted_doc_ids=set(),
        levels=levels or generation.base_index.levels,
        generation_id=next_generation_id,
    )


def push_hit(
    heap: list[tuple[tuple[float, int], Hit]],
    hit: Hit,
    k: int,
) -> None:
    heap_key = (hit.score, -hit.doc_id)
    if len(heap) < k:
        heapq.heappush(heap, (heap_key, hit))
    elif heap_key > heap[0][0]:
        heapq.heapreplace(heap, (heap_key, hit))


def exact_vector_hit(
    doc: Document,
    query: QuerySpec,
    vector_metric: str,
    bm25_pivot: float,
) -> Hit:
    vector_score = vector_raw_value(
        doc.vector,
        query.query_vector,
        vector_metric,
    )
    return make_fixed_hit_from_raw_components(
        doc,
        query,
        0.0,
        vector_score,
        0.0,
        0.0,
        vector_metric,
        bm25_pivot,
    )


def quantized_vector_bound_executor(
    index: QuantizedVectorIndex,
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    bm25_pivot: float = DEFAULT_BM25_FIXED_PIVOT,
) -> QuantizedVectorBoundResult:
    started = time.perf_counter()
    lexical_enabled = has_lexical_component(query)
    metric = validate_vector_metric(vector_metric)
    if metric != 'l2' or lexical_enabled:
        exact = internal_fusion_fixed(
            [record.doc for record in index.records],
            query,
            stats,
            vector_metric,
            bm25_pivot,
        )
        return QuantizedVectorBoundResult(
            query_name=query.name,
            k=query.k,
            hits=exact.hits,
            elapsed_ms=exact.elapsed_ms,
            scanned_documents=index.scanned_documents,
            bounded_documents=len(index.records),
            exact_rerank_count=exact.exact_rerank_count,
            certified=True,
            stop_reason='unsupported_fallback_exact',
            lower_bound_frontier=None,
            topk_distance_threshold=None,
            upper_bound_gate=None,
            compressed_passes=0,
            compressed_bytes_scanned=0,
            full_vector_bytes_reranked=quantized_full_vector_rerank_bytes(
                index,
                exact.exact_rerank_count,
            ),
        )

    lower_bounds: list[tuple[float, int, QuantizedVectorRecord]] = []
    for record in index.records:
        if not passes_filter(record.doc, query):
            continue
        lower_bound, _ = quantized_l2_bounds(record, query.query_vector)
        lower_bounds.append((lower_bound, record.doc.doc_id, record))

    heap: list[tuple[tuple[float, int], Hit]] = []
    exact_rerank_count = 0
    lower_bound_frontier: float | None = None
    topk_distance_threshold: float | None = None
    stop_reason = 'all_bounds_exhausted'

    for lower_bound, _, record in sorted(lower_bounds):
        if len(heap) >= query.k:
            topk_distance_threshold = heap[0][1].vector_score
            if lower_bound > topk_distance_threshold:
                lower_bound_frontier = lower_bound
                stop_reason = 'quantized_bound_certified'
                break

        doc = record.doc
        exact_rerank_count += 1
        vector_score = vector_raw_value(
            doc.vector,
            query.query_vector,
            vector_metric,
        )
        hit = make_fixed_hit_from_raw_components(
            doc,
            query,
            0.0,
            vector_score,
            0.0,
            0.0,
            vector_metric,
            bm25_pivot,
        )
        heap_key = (hit.score, -doc.doc_id)
        if len(heap) < query.k:
            heapq.heappush(heap, (heap_key, hit))
        elif heap_key > heap[0][0]:
            heapq.heapreplace(heap, (heap_key, hit))
    else:
        if len(heap) >= query.k:
            topk_distance_threshold = heap[0][1].vector_score

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return QuantizedVectorBoundResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        scanned_documents=index.scanned_documents,
        bounded_documents=len(lower_bounds),
        exact_rerank_count=exact_rerank_count,
        certified=True,
        stop_reason=stop_reason,
        lower_bound_frontier=lower_bound_frontier,
        topk_distance_threshold=topk_distance_threshold,
        upper_bound_gate=None,
        compressed_passes=1,
        compressed_bytes_scanned=quantized_compressed_scan_bytes(
            index,
            len(lower_bounds),
            1,
        ),
        full_vector_bytes_reranked=quantized_full_vector_rerank_bytes(
            index,
            exact_rerank_count,
        ),
    )


def quantized_vector_upper_gate_executor(
    index: QuantizedVectorIndex,
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    bm25_pivot: float = DEFAULT_BM25_FIXED_PIVOT,
) -> QuantizedVectorBoundResult:
    started = time.perf_counter()
    lexical_enabled = has_lexical_component(query)
    metric = validate_vector_metric(vector_metric)
    if metric != 'l2' or lexical_enabled:
        exact = internal_fusion_fixed(
            [record.doc for record in index.records],
            query,
            stats,
            vector_metric,
            bm25_pivot,
        )
        return QuantizedVectorBoundResult(
            query_name=query.name,
            k=query.k,
            hits=exact.hits,
            elapsed_ms=exact.elapsed_ms,
            scanned_documents=index.scanned_documents,
            bounded_documents=len(index.records),
            exact_rerank_count=exact.exact_rerank_count,
            certified=True,
            stop_reason='unsupported_fallback_exact',
            lower_bound_frontier=None,
            topk_distance_threshold=None,
            upper_bound_gate=None,
            compressed_passes=0,
            compressed_bytes_scanned=0,
            full_vector_bytes_reranked=quantized_full_vector_rerank_bytes(
                index,
                exact.exact_rerank_count,
            ),
        )

    upper_heap: list[tuple[float, int]] = []
    bounded_documents = 0
    for record in index.records:
        if not passes_filter(record.doc, query):
            continue
        bounded_documents += 1
        _, upper_bound = quantized_l2_bounds(record, query.query_vector)
        heap_key = (-upper_bound, -record.doc.doc_id)
        if len(upper_heap) < query.k:
            heapq.heappush(upper_heap, heap_key)
        elif heap_key > upper_heap[0]:
            heapq.heapreplace(upper_heap, heap_key)

    upper_bound_gate = -upper_heap[0][0] if len(upper_heap) >= query.k else None
    heap: list[tuple[tuple[float, int], Hit]] = []
    exact_rerank_count = 0
    lower_bound_frontier: float | None = None
    topk_distance_threshold: float | None = None

    for record in index.records:
        if not passes_filter(record.doc, query):
            continue
        lower_bound, _ = quantized_l2_bounds(record, query.query_vector)
        if upper_bound_gate is not None and lower_bound > upper_bound_gate:
            lower_bound_frontier = (
                lower_bound if lower_bound_frontier is None
                else min(lower_bound_frontier, lower_bound)
            )
            continue

        doc = record.doc
        exact_rerank_count += 1
        vector_score = vector_raw_value(
            doc.vector,
            query.query_vector,
            vector_metric,
        )
        hit = make_fixed_hit_from_raw_components(
            doc,
            query,
            0.0,
            vector_score,
            0.0,
            0.0,
            vector_metric,
            bm25_pivot,
        )
        heap_key = (hit.score, -doc.doc_id)
        if len(heap) < query.k:
            heapq.heappush(heap, (heap_key, hit))
        elif heap_key > heap[0][0]:
            heapq.heapreplace(heap, (heap_key, hit))

    if len(heap) >= query.k:
        topk_distance_threshold = heap[0][1].vector_score

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return QuantizedVectorBoundResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        scanned_documents=index.scanned_documents,
        bounded_documents=bounded_documents,
        exact_rerank_count=exact_rerank_count,
        certified=True,
        stop_reason='quantized_upper_gate_certified',
        lower_bound_frontier=lower_bound_frontier,
        topk_distance_threshold=topk_distance_threshold,
        upper_bound_gate=upper_bound_gate,
        compressed_passes=2,
        compressed_bytes_scanned=quantized_compressed_scan_bytes(
            index,
            bounded_documents,
            2,
        ),
        full_vector_bytes_reranked=quantized_full_vector_rerank_bytes(
            index,
            exact_rerank_count,
        ),
    )


def packed_quantized_vector_upper_gate_executor(
    index: QuantizedVectorIndex,
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    bm25_pivot: float = DEFAULT_BM25_FIXED_PIVOT,
) -> QuantizedVectorBoundResult:
    started = time.perf_counter()
    lexical_enabled = has_lexical_component(query)
    metric = validate_vector_metric(vector_metric)
    if metric != 'l2' or lexical_enabled:
        exact = internal_fusion_fixed(
            [record.doc for record in index.records],
            query,
            stats,
            vector_metric,
            bm25_pivot,
        )
        return QuantizedVectorBoundResult(
            query_name=query.name,
            k=query.k,
            hits=exact.hits,
            elapsed_ms=exact.elapsed_ms,
            scanned_documents=index.scanned_documents,
            bounded_documents=len(index.records),
            exact_rerank_count=exact.exact_rerank_count,
            certified=True,
            stop_reason='unsupported_fallback_exact',
            lower_bound_frontier=None,
            topk_distance_threshold=None,
            upper_bound_gate=None,
            compressed_passes=0,
            compressed_bytes_scanned=0,
            full_vector_bytes_reranked=quantized_full_vector_rerank_bytes(
                index,
                exact.exact_rerank_count,
            ),
        )

    upper_heap: list[tuple[float, int]] = []
    bounded_documents = 0
    for record in index.records:
        if not passes_filter(record.doc, query):
            continue
        bounded_documents += 1
        _, upper_bound = packed_quantized_l2_bounds(
            index,
            record,
            query.query_vector,
        )
        heap_key = (-upper_bound, -record.doc.doc_id)
        if len(upper_heap) < query.k:
            heapq.heappush(upper_heap, heap_key)
        elif heap_key > upper_heap[0]:
            heapq.heapreplace(upper_heap, heap_key)

    upper_bound_gate = -upper_heap[0][0] if len(upper_heap) >= query.k else None
    heap: list[tuple[tuple[float, int], Hit]] = []
    exact_rerank_count = 0
    lower_bound_frontier: float | None = None
    topk_distance_threshold: float | None = None

    for record in index.records:
        if not passes_filter(record.doc, query):
            continue
        lower_bound, _ = packed_quantized_l2_bounds(
            index,
            record,
            query.query_vector,
        )
        if upper_bound_gate is not None and lower_bound > upper_bound_gate:
            lower_bound_frontier = (
                lower_bound if lower_bound_frontier is None
                else min(lower_bound_frontier, lower_bound)
            )
            continue

        doc = record.doc
        exact_rerank_count += 1
        vector_score = vector_raw_value(
            doc.vector,
            query.query_vector,
            vector_metric,
        )
        hit = make_fixed_hit_from_raw_components(
            doc,
            query,
            0.0,
            vector_score,
            0.0,
            0.0,
            vector_metric,
            bm25_pivot,
        )
        heap_key = (hit.score, -doc.doc_id)
        if len(heap) < query.k:
            heapq.heappush(heap, (heap_key, hit))
        elif heap_key > heap[0][0]:
            heapq.heapreplace(heap, (heap_key, hit))

    if len(heap) >= query.k:
        topk_distance_threshold = heap[0][1].vector_score

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return QuantizedVectorBoundResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        scanned_documents=index.scanned_documents,
        bounded_documents=bounded_documents,
        exact_rerank_count=exact_rerank_count,
        certified=True,
        stop_reason='packed_quantized_upper_gate_certified',
        lower_bound_frontier=lower_bound_frontier,
        topk_distance_threshold=topk_distance_threshold,
        upper_bound_gate=upper_bound_gate,
        compressed_passes=2,
        compressed_bytes_scanned=quantized_compressed_scan_bytes(
            index,
            bounded_documents,
            2,
        ),
        full_vector_bytes_reranked=quantized_full_vector_rerank_bytes(
            index,
            exact_rerank_count,
        ),
    )


def generation_packed_quantized_vector_upper_gate_executor(
    generation: QuantizedVectorGeneration,
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    bm25_pivot: float = DEFAULT_BM25_FIXED_PIVOT,
) -> QuantizedVectorBoundResult:
    started = time.perf_counter()
    index = generation.base_index
    base_records = generation_base_records(generation)
    lexical_enabled = has_lexical_component(query)
    metric = validate_vector_metric(vector_metric)
    if metric != 'l2' or lexical_enabled:
        exact = internal_fusion_fixed(
            generation_searchable_docs(generation),
            query,
            stats,
            vector_metric,
            bm25_pivot,
        )
        return QuantizedVectorBoundResult(
            query_name=query.name,
            k=query.k,
            hits=exact.hits,
            elapsed_ms=exact.elapsed_ms,
            scanned_documents=(
                index.scanned_documents + len(generation.delta_docs)
            ),
            bounded_documents=len(base_records) + len(generation.delta_docs),
            exact_rerank_count=exact.exact_rerank_count,
            certified=True,
            stop_reason='unsupported_fallback_exact',
            lower_bound_frontier=None,
            topk_distance_threshold=None,
            upper_bound_gate=None,
            compressed_passes=0,
            compressed_bytes_scanned=0,
            full_vector_bytes_reranked=quantized_full_vector_rerank_bytes(
                index,
                exact.exact_rerank_count,
            ),
            generation_id=generation.generation_id,
            base_records=len(base_records),
            delta_records=len(generation.delta_docs),
            deleted_base_records=len(generation.deleted_doc_ids),
        )

    upper_heap: list[tuple[float, int]] = []
    base_bounded_documents = 0
    for record in base_records:
        if not passes_filter(record.doc, query):
            continue
        base_bounded_documents += 1
        _, upper_bound = packed_quantized_l2_bounds(
            index,
            record,
            query.query_vector,
        )
        heap_key = (-upper_bound, -record.doc.doc_id)
        if len(upper_heap) < query.k:
            heapq.heappush(upper_heap, heap_key)
        elif heap_key > upper_heap[0]:
            heapq.heapreplace(upper_heap, heap_key)

    upper_bound_gate = -upper_heap[0][0] if len(upper_heap) >= query.k else None
    heap: list[tuple[tuple[float, int], Hit]] = []
    exact_rerank_count = 0
    delta_rerank_count = 0
    delta_bounded_documents = 0
    lower_bound_frontier: float | None = None
    topk_distance_threshold: float | None = None

    for record in base_records:
        if not passes_filter(record.doc, query):
            continue
        lower_bound, _ = packed_quantized_l2_bounds(
            index,
            record,
            query.query_vector,
        )
        if upper_bound_gate is not None and lower_bound > upper_bound_gate:
            lower_bound_frontier = (
                lower_bound if lower_bound_frontier is None
                else min(lower_bound_frontier, lower_bound)
            )
            continue

        exact_rerank_count += 1
        push_hit(
            heap,
            exact_vector_hit(record.doc, query, vector_metric, bm25_pivot),
            query.k,
        )

    for doc in generation.delta_docs:
        if not passes_filter(doc, query):
            continue
        delta_bounded_documents += 1
        delta_rerank_count += 1
        exact_rerank_count += 1
        push_hit(
            heap,
            exact_vector_hit(doc, query, vector_metric, bm25_pivot),
            query.k,
        )

    if len(heap) >= query.k:
        topk_distance_threshold = heap[0][1].vector_score

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return QuantizedVectorBoundResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        scanned_documents=index.scanned_documents + len(generation.delta_docs),
        bounded_documents=base_bounded_documents + delta_bounded_documents,
        exact_rerank_count=exact_rerank_count,
        certified=True,
        stop_reason='generation_packed_quantized_upper_gate_certified',
        lower_bound_frontier=lower_bound_frontier,
        topk_distance_threshold=topk_distance_threshold,
        upper_bound_gate=upper_bound_gate,
        compressed_passes=2,
        compressed_bytes_scanned=quantized_compressed_scan_bytes(
            index,
            base_bounded_documents,
            2,
        ),
        full_vector_bytes_reranked=quantized_full_vector_rerank_bytes(
            index,
            exact_rerank_count,
        ),
        generation_id=generation.generation_id,
        base_records=len(base_records),
        delta_records=delta_rerank_count,
        deleted_base_records=len(generation.deleted_doc_ids),
    )


def candidate_window(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    candidate_k: int,
    exact: QueryResult,
    vector_metric: str,
) -> CandidateWindowResult:
    started = time.perf_counter()
    filtered_docs = [doc for doc in docs if passes_filter(doc, query)]
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)

    bm25_rank: list[tuple[float, int]] = []
    vector_rank: list[tuple[float, int]] = []
    for doc in filtered_docs:
        if lexical_enabled:
            bm25_score, _, _ = bm25_components(doc, query, stats)
            bm25_rank.append((bm25_score, doc.doc_id))
        if vector_enabled:
            vector_score = vector_raw_value(
                doc.vector,
                query.query_vector,
                vector_metric,
            )
            vector_rank.append((vector_score, doc.doc_id))

    bm25_candidate_ids = [
        doc_id for _, doc_id in sorted(
            bm25_rank,
            key=lambda item: (-item[0], item[1]),
        )[:candidate_k]
    ]
    vector_candidate_ids = [
        doc_id for _, doc_id in sorted(
            vector_rank,
            key=(
                (lambda item: (-item[0], item[1]))
                if vector_metric_higher_is_better(vector_metric)
                else (lambda item: (item[0], item[1]))
            ),
        )[:candidate_k]
    ]
    candidate_ids = sorted(set(bm25_candidate_ids) | set(vector_candidate_ids))
    candidate_set = set(candidate_ids)
    hits = [hit for hit in exact.all_hits if hit.doc_id in candidate_set]
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return CandidateWindowResult(
        query_name=query.name,
        candidate_k=candidate_k,
        k=query.k,
        hits=hits[:query.k],
        candidate_ids=candidate_ids,
        bm25_candidate_ids=bm25_candidate_ids,
        vector_candidate_ids=vector_candidate_ids,
        elapsed_ms=elapsed_ms,
    )


def build_frontier_state(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
) -> FrontierState:
    filtered_docs = [doc for doc in docs if passes_filter(doc, query)]
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)
    vector_higher = vector_metric_higher_is_better(vector_metric)
    bm25_range: tuple[float, float] | None = None
    vector_range: tuple[float, float] | None = None
    bm25_rank: list[tuple[float, int]] = []
    vector_rank: list[tuple[float, int]] = []

    for doc in filtered_docs:
        if lexical_enabled:
            bm25_score, _, _ = bm25_components(doc, query, stats)
            bm25_rank.append((bm25_score, doc.doc_id))
            bm25_range = update_range(bm25_range, bm25_score)
        if vector_enabled:
            vector_score = vector_raw_value(
                doc.vector,
                query.query_vector,
                vector_metric,
            )
            vector_rank.append((vector_score, doc.doc_id))
            vector_range = update_range(vector_range, vector_score)

    bm25_ranked = tuple(
        sorted(bm25_rank, key=lambda item: (-item[0], item[1]))
    )
    vector_ranked = tuple(
        sorted(
            vector_rank,
            key=(
                (lambda item: (-item[0], item[1]))
                if vector_higher
                else (lambda item: (item[0], item[1]))
            ),
        )
    )
    return FrontierState(
        query_name=query.name,
        filtered_count=len(filtered_docs),
        lexical_enabled=lexical_enabled,
        vector_enabled=vector_enabled,
        vector_higher=vector_higher,
        bm25_rank=bm25_ranked,
        vector_rank=vector_ranked,
        bm25_range=bm25_range,
        vector_range=vector_range,
    )


def candidate_window_from_frontier(
    frontier: FrontierState,
    query: QuerySpec,
    candidate_k: int,
    exact: QueryResult,
) -> CandidateWindowResult:
    started = time.perf_counter()
    bm25_candidate_ids = [
        doc_id for _, doc_id in frontier.bm25_rank[:candidate_k]
    ]
    vector_candidate_ids = [
        doc_id for _, doc_id in frontier.vector_rank[:candidate_k]
    ]
    candidate_ids = sorted(set(bm25_candidate_ids) | set(vector_candidate_ids))
    candidate_set = set(candidate_ids)
    hits = [hit for hit in exact.all_hits if hit.doc_id in candidate_set]
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return CandidateWindowResult(
        query_name=query.name,
        candidate_k=candidate_k,
        k=query.k,
        hits=hits[:query.k],
        candidate_ids=candidate_ids,
        bm25_candidate_ids=bm25_candidate_ids,
        vector_candidate_ids=vector_candidate_ids,
        elapsed_ms=elapsed_ms,
    )


def frontier_upper_bound_from_state(
    frontier: FrontierState,
    query: QuerySpec,
    candidate_k: int,
) -> float:
    if frontier.filtered_count == 0:
        return -math.inf

    if frontier.lexical_enabled and candidate_k >= len(frontier.bm25_rank):
        return -math.inf
    if frontier.vector_enabled and candidate_k >= len(frontier.vector_rank):
        return -math.inf

    bm25_upper = 0.0
    if frontier.lexical_enabled:
        next_bm25 = frontier.bm25_rank[candidate_k][0]
        bm25_upper = normalize_range_value(
            next_bm25,
            frontier.bm25_range,
            higher_is_better=True,
        )

    vector_upper = 0.0
    if frontier.vector_enabled:
        next_vector = frontier.vector_rank[candidate_k][0]
        vector_upper = normalize_range_value(
            next_vector,
            frontier.vector_range,
            higher_is_better=frontier.vector_higher,
        )

    return query.bm25_weight * bm25_upper + query.vector_weight * vector_upper


def frontier_upper_bound(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    candidate_k: int,
    vector_metric: str,
) -> float:
    frontier = build_frontier_state(docs, query, stats, vector_metric)
    return frontier_upper_bound_from_state(frontier, query, candidate_k)


def candidate_topk_threshold(result: CandidateWindowResult) -> float:
    if len(result.hits) < result.k:
        return -math.inf
    return result.hits[-1].score


def adaptive_candidate_window(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    initial_candidate_k: int,
    max_candidate_k: int,
    growth_factor: float,
    exact: QueryResult,
    vector_metric: str,
) -> AdaptiveWindowResult:
    candidate_k = max(initial_candidate_k, 1)
    max_candidate_k = max(max_candidate_k, candidate_k)
    growth_factor = max(growth_factor, 1.01)
    expansions = 0
    started = time.perf_counter()

    while True:
        result = candidate_window(
            docs,
            query,
            stats,
            candidate_k,
            exact,
            vector_metric,
        )
        metrics = quality_metrics(exact, result)
        if metrics['oracle_miss_count'] == 0 or candidate_k >= max_candidate_k:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            stop_reason = (
                'oracle_recovered'
                if metrics['oracle_miss_count'] == 0
                else 'max_candidate_k'
            )
            return AdaptiveWindowResult(
                query_name=query.name,
                initial_candidate_k=initial_candidate_k,
                final_candidate_k=candidate_k,
                max_candidate_k=max_candidate_k,
                expansions=expansions,
                result=replace(result, elapsed_ms=elapsed_ms),
                stop_reason=stop_reason,
            )

        next_k = int(math.ceil(candidate_k * growth_factor))
        candidate_k = min(max_candidate_k, max(next_k, candidate_k + 1))
        expansions += 1


def stable_adaptive_candidate_window(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    initial_candidate_k: int,
    max_candidate_k: int,
    growth_factor: float,
    stable_rounds_required: int,
    exact: QueryResult,
    vector_metric: str,
) -> AdaptiveWindowResult:
    candidate_k = max(initial_candidate_k, 1)
    max_candidate_k = max(max_candidate_k, candidate_k)
    growth_factor = max(growth_factor, 1.01)
    stable_rounds_required = max(stable_rounds_required, 1)
    expansions = 0
    stable_rounds = 0
    previous_ids: list[int] | None = None
    started = time.perf_counter()

    while True:
        result = candidate_window(
            docs,
            query,
            stats,
            candidate_k,
            exact,
            vector_metric,
        )
        current_ids = [hit.doc_id for hit in result.hits]
        if previous_ids == current_ids and len(current_ids) >= query.k:
            stable_rounds += 1
        else:
            stable_rounds = 0
        previous_ids = current_ids

        stop_reason = None
        if stable_rounds >= stable_rounds_required:
            stop_reason = 'stable_topk'
        elif candidate_k >= max_candidate_k:
            stop_reason = 'max_candidate_k'

        if stop_reason is not None:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return AdaptiveWindowResult(
                query_name=query.name,
                initial_candidate_k=initial_candidate_k,
                final_candidate_k=candidate_k,
                max_candidate_k=max_candidate_k,
                expansions=expansions,
                result=replace(result, elapsed_ms=elapsed_ms),
                stop_reason=stop_reason,
                stable_rounds=stable_rounds,
            )

        next_k = int(math.ceil(candidate_k * growth_factor))
        candidate_k = min(max_candidate_k, max(next_k, candidate_k + 1))
        expansions += 1


def bound_adaptive_candidate_window(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    initial_candidate_k: int,
    max_candidate_k: int,
    growth_factor: float,
    exact: QueryResult,
    vector_metric: str,
) -> AdaptiveWindowResult:
    candidate_k = max(initial_candidate_k, 1)
    max_candidate_k = max(max_candidate_k, candidate_k)
    growth_factor = max(growth_factor, 1.01)
    expansions = 0
    started = time.perf_counter()
    frontier = build_frontier_state(docs, query, stats, vector_metric)

    while True:
        result = candidate_window_from_frontier(
            frontier,
            query,
            candidate_k,
            exact,
        )
        upper_bound = frontier_upper_bound_from_state(
            frontier,
            query,
            candidate_k,
        )
        threshold = candidate_topk_threshold(result)
        certified = len(result.hits) >= query.k and upper_bound < threshold
        stop_reason = None
        if certified:
            stop_reason = 'frontier_bound_certified'
        elif candidate_k >= max_candidate_k:
            stop_reason = 'max_candidate_k'

        if stop_reason is not None:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return AdaptiveWindowResult(
                query_name=query.name,
                initial_candidate_k=initial_candidate_k,
                final_candidate_k=candidate_k,
                max_candidate_k=max_candidate_k,
                expansions=expansions,
                result=replace(result, elapsed_ms=elapsed_ms),
                stop_reason=stop_reason,
                frontier_upper_bound=upper_bound,
                topk_threshold=threshold,
                certified=certified,
            )

        next_k = int(math.ceil(candidate_k * growth_factor))
        candidate_k = min(max_candidate_k, max(next_k, candidate_k + 1))
        expansions += 1


def make_hit_from_raw_components(
    doc: Document,
    query: QuerySpec,
    bm25_score: float,
    vector_score: float,
    title_score: float,
    body_score: float,
    bm25_range: tuple[float, float] | None,
    vector_range: tuple[float, float] | None,
    vector_higher: bool,
) -> Hit:
    bm25_norm = normalize_range_value(
        bm25_score,
        bm25_range,
        higher_is_better=True,
    )
    vector_norm = normalize_range_value(
        vector_score,
        vector_range,
        higher_is_better=vector_higher,
    )
    final_score = (
        query.bm25_weight * bm25_norm +
        query.vector_weight * vector_norm
    )
    return Hit(
        doc_id=doc.doc_id,
        score=final_score,
        bm25_score=bm25_score,
        vector_score=vector_score,
        bm25_norm=bm25_norm,
        vector_norm=vector_norm,
        title_score=title_score,
        body_score=body_score,
        year=doc.year,
        category=doc.category,
    )


def build_block_bound_state(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    block_size: int,
) -> BlockBoundState:
    block_size = max(block_size, 1)
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)
    vector_higher = vector_metric_higher_is_better(vector_metric)
    bm25_range: tuple[float, float] | None = None
    vector_range: tuple[float, float] | None = None
    filtered_docs: list[Document] = []
    raw_by_doc_id: dict[int, tuple[float, float]] = {}
    scanned_documents = 0

    for doc in docs:
        scanned_documents += 1
        if not passes_filter(doc, query):
            continue
        filtered_docs.append(doc)
        bm25_score, vector_score, _, _ = raw_components_for_doc(
            doc,
            query,
            stats,
            vector_metric,
            lexical_enabled=lexical_enabled,
            vector_enabled=vector_enabled,
        )
        raw_by_doc_id[doc.doc_id] = (bm25_score, vector_score)
        bm25_range = update_range(bm25_range, bm25_score)
        vector_range = update_range(vector_range, vector_score)

    blocks: list[BlockBound] = []
    for block_id, start in enumerate(range(0, len(filtered_docs), block_size)):
        block_docs = tuple(filtered_docs[start:start + block_size])
        bm25_bound: float | None = None
        vector_bound: float | None = None
        for doc in block_docs:
            bm25_score, vector_score = raw_by_doc_id[doc.doc_id]
            if lexical_enabled:
                bm25_bound = (
                    bm25_score
                    if bm25_bound is None
                    else max(bm25_bound, bm25_score)
                )
            if vector_enabled:
                if vector_bound is None:
                    vector_bound = vector_score
                elif vector_higher:
                    vector_bound = max(vector_bound, vector_score)
                else:
                    vector_bound = min(vector_bound, vector_score)

        bm25_upper = (
            normalize_range_value(
                bm25_bound or 0.0,
                bm25_range,
                higher_is_better=True,
            )
            if lexical_enabled
            else 0.0
        )
        vector_upper = (
            normalize_range_value(
                vector_bound or 0.0,
                vector_range,
                higher_is_better=vector_higher,
            )
            if vector_enabled
            else 0.0
        )
        fused_upper_bound = (
            query.bm25_weight * bm25_upper +
            query.vector_weight * vector_upper
        )
        blocks.append(
            BlockBound(
                block_id=block_id,
                docs=block_docs,
                bm25_upper=bm25_upper,
                vector_upper=vector_upper,
                fused_upper_bound=fused_upper_bound,
            )
        )

    ordered_blocks = tuple(
        sorted(
            blocks,
            key=lambda block: (-block.fused_upper_bound, block.block_id),
        )
    )
    return BlockBoundState(
        query_name=query.name,
        block_size=block_size,
        scanned_documents=scanned_documents,
        filtered_count=len(filtered_docs),
        lexical_enabled=lexical_enabled,
        vector_enabled=vector_enabled,
        vector_higher=vector_higher,
        bm25_range=bm25_range,
        vector_range=vector_range,
        blocks=ordered_blocks,
    )


def heap_topk_threshold(
    heap: list[tuple[tuple[float, int], Hit]],
    k: int,
) -> float:
    if len(heap) < k:
        return -math.inf
    return heap[0][0][0]


def block_bound_executor(
    docs: list[Document],
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    block_size: int,
) -> BlockBoundResult:
    started = time.perf_counter()
    state = build_block_bound_state(
        docs,
        query,
        stats,
        vector_metric,
        block_size,
    )
    heap: list[tuple[tuple[float, int], Hit]] = []
    blocks_scored = 0
    docs_scored = 0
    scored_block_ids: list[int] = []
    skipped_block_ids: list[int] = []
    scored_block_upper_bounds: list[float] = []
    skipped_block_upper_bounds: list[float] = []
    frontier_upper_bound: float | None = None
    topk_threshold: float | None = None
    stop_reason = 'all_blocks_scored'

    for block_index, block in enumerate(state.blocks):
        threshold = heap_topk_threshold(heap, query.k)
        if len(heap) >= query.k and block.fused_upper_bound < threshold:
            frontier_upper_bound = block.fused_upper_bound
            topk_threshold = threshold
            stop_reason = 'block_bound_certified'
            skipped_blocks = state.blocks[block_index:]
            blocks_skipped = len(skipped_blocks)
            skipped_block_ids = [item.block_id for item in skipped_blocks]
            skipped_block_upper_bounds = [
                item.fused_upper_bound for item in skipped_blocks
            ]
            break

        blocks_scored += 1
        scored_block_ids.append(block.block_id)
        scored_block_upper_bounds.append(block.fused_upper_bound)
        for doc in block.docs:
            bm25_score, vector_score, title_score, body_score = (
                raw_components_for_doc(
                    doc,
                    query,
                    stats,
                    vector_metric,
                    lexical_enabled=state.lexical_enabled,
                    vector_enabled=state.vector_enabled,
                )
            )
            docs_scored += 1
            hit = make_hit_from_raw_components(
                doc,
                query,
                bm25_score,
                vector_score,
                title_score,
                body_score,
                state.bm25_range,
                state.vector_range,
                state.vector_higher,
            )
            heap_key = (hit.score, -doc.doc_id)
            if len(heap) < query.k:
                heapq.heappush(heap, (heap_key, hit))
            elif heap_key > heap[0][0]:
                heapq.heapreplace(heap, (heap_key, hit))
    else:
        blocks_skipped = 0
        topk_threshold = heap_topk_threshold(heap, query.k)
        frontier_upper_bound = None
        if not math.isfinite(topk_threshold):
            topk_threshold = None

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return BlockBoundResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=elapsed_ms,
        block_size=state.block_size,
        blocks_total=len(state.blocks),
        blocks_scored=blocks_scored,
        blocks_skipped=blocks_skipped,
        scored_block_ids=scored_block_ids,
        skipped_block_ids=skipped_block_ids,
        scored_block_upper_bounds=scored_block_upper_bounds,
        skipped_block_upper_bounds=skipped_block_upper_bounds,
        scanned_documents=state.scanned_documents,
        filtered_documents=state.filtered_count,
        scored_documents=docs_scored,
        exact_rerank_count=docs_scored,
        frontier_upper_bound=frontier_upper_bound,
        topk_threshold=topk_threshold,
        certified=True,
        stop_reason=stop_reason,
    )


def update_term_upper(
    term_upper: dict[str, float],
    tokens: tuple[str, ...],
    field_stats: FieldStats,
    num_docs: int,
) -> None:
    if not tokens:
        return
    term_freqs: dict[str, int] = {}
    for token in tokens:
        term_freqs[token] = term_freqs.get(token, 0) + 1
    doc_len = len(tokens)
    for token, term_freq in term_freqs.items():
        contribution = bm25_term_contribution(
            term_freq,
            doc_len,
            token,
            field_stats,
            num_docs,
        )
        term_upper[token] = max(term_upper.get(token, 0.0), contribution)


def vector_centroid(docs: tuple[Document, ...]) -> tuple[float, ...]:
    if not docs:
        return ()
    dim = len(docs[0].vector)
    if dim == 0:
        return ()
    sums = [0.0] * dim
    for doc in docs:
        for index, value in enumerate(doc.vector):
            sums[index] += value
    scale = 1.0 / len(docs)
    return tuple(value * scale for value in sums)


def vector_radius(
    docs: tuple[Document, ...],
    centroid: tuple[float, ...],
) -> float:
    if not docs or not centroid:
        return 0.0
    return max(
        vector_raw_value(doc.vector, centroid, 'l2')
        for doc in docs
    )


def vector_bounds(
    docs: tuple[Document, ...],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if not docs:
        return (), ()
    dim = len(docs[0].vector)
    mins = [math.inf] * dim
    maxes = [-math.inf] * dim
    for doc in docs:
        for index, value in enumerate(doc.vector):
            mins[index] = min(mins[index], value)
            maxes[index] = max(maxes[index], value)
    return tuple(mins), tuple(maxes)


def l2_aabb_lower_bound(
    vector_min: tuple[float, ...],
    vector_max: tuple[float, ...],
    query_vector: tuple[float, ...],
) -> float:
    if not vector_min or not vector_max:
        return 0.0
    if len(vector_min) != len(query_vector):
        raise ValueError('vector dimensions do not match')
    squared = 0.0
    for lower, upper, value in zip(vector_min, vector_max, query_vector):
        if value < lower:
            delta = lower - value
        elif value > upper:
            delta = value - upper
        else:
            delta = 0.0
        squared += delta * delta
    return math.sqrt(squared)


def build_l2_pivot_ranges(
    docs: tuple[Document, ...],
    pivots: tuple[tuple[float, ...], ...],
) -> tuple[VectorPivotRange, ...]:
    ranges: list[VectorPivotRange] = []
    if not docs:
        return ()
    for pivot in pivots:
        distances = [
            vector_raw_value(doc.vector, pivot, 'l2')
            for doc in docs
        ]
        ranges.append(
            VectorPivotRange(
                min_distance=min(distances),
                max_distance=max(distances),
            )
        )
    return tuple(ranges)


def l2_pivot_range_lower_bound(
    pivot_ranges: tuple[VectorPivotRange, ...],
    pivots: tuple[tuple[float, ...], ...],
    query_vector: tuple[float, ...],
) -> float:
    lower_bound = 0.0
    for pivot, pivot_range in zip(pivots, pivot_ranges, strict=True):
        query_distance = vector_raw_value(query_vector, pivot, 'l2')
        if query_distance < pivot_range.min_distance:
            candidate = pivot_range.min_distance - query_distance
        elif query_distance > pivot_range.max_distance:
            candidate = query_distance - pivot_range.max_distance
        else:
            candidate = 0.0
        lower_bound = max(lower_bound, candidate)
    return lower_bound


def subvector_ranges(dim: int, subvector_count: int) -> list[tuple[int, int]]:
    if dim <= 0:
        return []
    count = min(max(subvector_count, 1), dim)
    ranges: list[tuple[int, int]] = []
    for index in range(count):
        start = index * dim // count
        end = (index + 1) * dim // count
        if start < end:
            ranges.append((start, end))
    return ranges


def l2_slice_distance(
    left: tuple[float, ...],
    right: tuple[float, ...],
    start: int,
    end: int,
) -> float:
    squared = 0.0
    for index in range(start, end):
        delta = left[index] - right[index - start]
        squared += delta * delta
    return math.sqrt(squared)


def build_l2_subvector_balls(
    docs: tuple[Document, ...],
    subvector_count: int,
) -> tuple[VectorSubspaceBall, ...]:
    if not docs:
        return ()
    dim = len(docs[0].vector)
    balls: list[VectorSubspaceBall] = []
    for start, end in subvector_ranges(dim, subvector_count):
        width = end - start
        sums = [0.0] * width
        for doc in docs:
            for offset, index in enumerate(range(start, end)):
                sums[offset] += doc.vector[index]
        scale = 1.0 / len(docs)
        centroid = tuple(value * scale for value in sums)
        radius = max(
            l2_slice_distance(doc.vector, centroid, start, end)
            for doc in docs
        )
        balls.append(
            VectorSubspaceBall(
                start=start,
                end=end,
                centroid=centroid,
                radius=radius,
            )
        )
    return tuple(balls)


def l2_subvector_balls_lower_bound(
    balls: tuple[VectorSubspaceBall, ...],
    query_vector: tuple[float, ...],
) -> float:
    squared = 0.0
    for ball in balls:
        distance = l2_slice_distance(
            query_vector,
            ball.centroid,
            ball.start,
            ball.end,
        )
        lower = max(0.0, distance - ball.radius)
        squared += lower * lower
    return math.sqrt(squared)


def squared_l2(
    left: tuple[float, ...],
    right: tuple[float, ...],
) -> float:
    if len(left) != len(right):
        raise ValueError('vector dimensions do not match')
    return sum((a - b) * (a - b) for a, b in zip(left, right))


def mean_vector(docs: list[Document]) -> tuple[float, ...]:
    if not docs:
        return ()
    dim = len(docs[0].vector)
    sums = [0.0] * dim
    for doc in docs:
        for index, value in enumerate(doc.vector):
            sums[index] += value
    scale = 1.0 / len(docs)
    return tuple(value * scale for value in sums)


def choose_l2_cell_seeds(
    docs: tuple[Document, ...],
    cell_count: int,
) -> list[tuple[float, ...]]:
    if not docs:
        return []
    seeds = [docs[0].vector]
    target = min(max(cell_count, 1), len(docs))
    while len(seeds) < target:
        best_doc = max(
            docs,
            key=lambda doc: min(squared_l2(doc.vector, seed) for seed in seeds),
        )
        seeds.append(best_doc.vector)
    return seeds


def choose_l2_block_seeds(
    docs: list[Document],
    block_count: int,
) -> list[tuple[float, ...]]:
    if not docs:
        return []
    target = min(max(block_count, 1), len(docs))
    seeds = [docs[0].vector]
    min_distances = [
        squared_l2(doc.vector, seeds[0])
        for doc in docs
    ]
    while len(seeds) < target:
        next_index = max(
            range(len(docs)),
            key=lambda index: (min_distances[index], -docs[index].doc_id),
        )
        next_seed = docs[next_index].vector
        seeds.append(next_seed)
        for index, doc in enumerate(docs):
            min_distances[index] = min(
                min_distances[index],
                squared_l2(doc.vector, next_seed),
            )
    return seeds


def sorted_seed_distances(
    doc: Document,
    seeds: list[tuple[float, ...]],
) -> list[tuple[float, int]]:
    distances = [
        (squared_l2(doc.vector, seed), index)
        for index, seed in enumerate(seeds)
    ]
    return sorted(distances)


def l2_clustered_blocks(
    docs: list[Document],
    block_size: int,
) -> list[tuple[Document, ...]]:
    if not docs:
        return []
    block_size = max(block_size, 1)
    block_count = max(math.ceil(len(docs) / block_size), 1)
    seeds = choose_l2_block_seeds(docs, block_count)
    ordered_preferences: list[tuple[float, int, Document, list[int]]] = []
    for doc in docs:
        distances = sorted_seed_distances(doc, seeds)
        first = distances[0][0]
        second = distances[1][0] if len(distances) > 1 else math.inf
        margin = second - first
        ordered_preferences.append(
            (
                -margin,
                doc.doc_id,
                doc,
                [index for _, index in distances],
            )
        )

    blocks: list[list[Document]] = [[] for _ in seeds]
    for _, _, doc, preference in sorted(ordered_preferences):
        for seed_index in preference:
            if len(blocks[seed_index]) < block_size:
                blocks[seed_index].append(doc)
                break
        else:
            nearest = preference[0]
            blocks[nearest].append(doc)

    return [
        tuple(sorted(block, key=lambda doc: doc.doc_id))
        for block in blocks
        if block
    ]


def partition_block_documents(
    docs: list[Document],
    block_size: int,
    partition_mode: str,
) -> list[tuple[Document, ...]]:
    active = active_documents(docs)
    block_size = max(block_size, 1)
    if partition_mode == 'sequential':
        return [
            tuple(active[start:start + block_size])
            for start in range(0, len(active), block_size)
        ]
    if partition_mode == 'l2-clustered':
        return l2_clustered_blocks(active, block_size)
    raise ValueError(f'unsupported block partition mode: {partition_mode}')


def build_l2_vector_cells(
    docs: tuple[Document, ...],
    cell_count: int,
    iterations: int = 3,
) -> tuple[VectorCellMetadata, ...]:
    if not docs:
        return ()
    centroids = choose_l2_cell_seeds(docs, cell_count)
    assignments: list[list[Document]] = [[] for _ in centroids]
    for _ in range(max(iterations, 1)):
        assignments = [[] for _ in centroids]
        for doc in docs:
            nearest = min(
                range(len(centroids)),
                key=lambda index: squared_l2(doc.vector, centroids[index]),
            )
            assignments[nearest].append(doc)
        centroids = [
            mean_vector(group) if group else centroids[index]
            for index, group in enumerate(assignments)
        ]

    cells: list[VectorCellMetadata] = []
    for centroid, group in zip(centroids, assignments, strict=True):
        if not group:
            continue
        radius = max(
            vector_raw_value(doc.vector, centroid, 'l2')
            for doc in group
        )
        cells.append(
            VectorCellMetadata(
                centroid=centroid,
                radius=radius,
                doc_count=len(group),
            )
        )
    return tuple(cells)


def build_block_metadata_index(
    docs: list[Document],
    stats: Bm25Stats,
    block_size: int,
    vector_cell_count: int = DEFAULT_BLOCK_VECTOR_CELL_COUNT,
    include_vector_centroid: bool = False,
    partition_mode: str = DEFAULT_BLOCK_PARTITION_MODE,
    include_vector_aabb: bool = False,
    vector_pivot_count: int = 0,
    vector_subvector_count: int = 0,
    block_doc_groups: list[tuple[Document, ...]] | None = None,
) -> BlockMetadataIndex:
    started = time.perf_counter()
    block_size = max(block_size, 1)
    active = active_documents(docs)
    vector_pivots = tuple(
        choose_l2_block_seeds(active, vector_pivot_count)
        if vector_pivot_count > 0
        else ()
    )
    blocks: list[BlockMetadata] = []
    if block_doc_groups is None:
        block_doc_groups = partition_block_documents(
            docs,
            block_size,
            partition_mode,
        )
    for block_id, block_docs in enumerate(block_doc_groups):
        title_term_upper: dict[str, float] = {}
        body_term_upper: dict[str, float] = {}
        for doc in block_docs:
            update_term_upper(
                title_term_upper,
                doc.title_tokens,
                stats.fields['title'],
                stats.num_docs,
            )
            update_term_upper(
                body_term_upper,
                doc.body_tokens,
                stats.fields['body'],
                stats.num_docs,
            )
        centroid = vector_centroid(block_docs) if include_vector_centroid else ()
        radius = vector_radius(block_docs, centroid) if centroid else 0.0
        vector_min, vector_max = (
            vector_bounds(block_docs)
            if include_vector_aabb
            else ((), ())
        )
        pivot_ranges = (
            build_l2_pivot_ranges(block_docs, vector_pivots)
            if vector_pivots
            else ()
        )
        subvector_balls = (
            build_l2_subvector_balls(block_docs, vector_subvector_count)
            if vector_subvector_count > 0
            else ()
        )
        vector_cells = (
            build_l2_vector_cells(block_docs, vector_cell_count)
            if vector_cell_count > 0
            else ()
        )
        blocks.append(
            BlockMetadata(
                block_id=block_id,
                docs=block_docs,
                title_term_upper=title_term_upper,
                body_term_upper=body_term_upper,
                vector_centroid=centroid,
                vector_radius=radius,
                vector_cells=vector_cells,
                vector_min=vector_min,
                vector_max=vector_max,
                vector_pivot_ranges=pivot_ranges,
                vector_subspace_balls=subvector_balls,
            )
        )
    build_ms = (time.perf_counter() - started) * 1000.0
    return BlockMetadataIndex(
        block_size=block_size,
        scanned_documents=len(docs),
        blocks=tuple(blocks),
        build_ms=build_ms,
        vector_cell_count=vector_cell_count,
        partition_mode=partition_mode,
        vector_pivot_count=len(vector_pivots),
        vector_pivots=vector_pivots,
        vector_subvector_count=(
            len(blocks[0].vector_subspace_balls) if blocks else 0
        ),
    )


def metadata_bm25_block_upper(
    block: BlockMetadata,
    query: QuerySpec,
) -> float:
    title_upper = sum(
        block.title_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    body_upper = sum(
        block.body_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    return query.title_weight * title_upper + query.body_weight * body_upper


def vector_block_raw_bound(
    block: BlockMetadata,
    docs: tuple[Document, ...],
    query: QuerySpec,
    vector_metric: str,
    vector_higher: bool,
    vector_bound_mode: str,
    vector_pivots: tuple[tuple[float, ...], ...] = (),
) -> float:
    if (
        vector_bound_mode == 'l2-centroid-radius' and
        validate_vector_metric(vector_metric) == 'l2'
    ):
        centroid_distance = vector_raw_value(
            block.vector_centroid,
            query.query_vector,
            vector_metric,
        )
        return max(0.0, centroid_distance - block.vector_radius)
    if (
        vector_bound_mode == 'l2-cells' and
        validate_vector_metric(vector_metric) == 'l2' and
        block.vector_cells
    ):
        return min(
            max(
                0.0,
                vector_raw_value(
                    cell.centroid,
                    query.query_vector,
                    vector_metric,
                ) - cell.radius,
            )
            for cell in block.vector_cells
        )
    if (
        vector_bound_mode == 'l2-aabb' and
        validate_vector_metric(vector_metric) == 'l2' and
        block.vector_min and block.vector_max
    ):
        return l2_aabb_lower_bound(
            block.vector_min,
            block.vector_max,
            query.query_vector,
        )
    if (
        vector_bound_mode == 'l2-pivot-ranges' and
        validate_vector_metric(vector_metric) == 'l2' and
        vector_pivots and block.vector_pivot_ranges
    ):
        return l2_pivot_range_lower_bound(
            block.vector_pivot_ranges,
            vector_pivots,
            query.query_vector,
        )
    if (
        vector_bound_mode == 'l2-subvector-balls' and
        validate_vector_metric(vector_metric) == 'l2' and
        block.vector_subspace_balls
    ):
        return l2_subvector_balls_lower_bound(
            block.vector_subspace_balls,
            query.query_vector,
        )

    raw_values = [
        vector_raw_value(doc.vector, query.query_vector, vector_metric)
        for doc in docs
    ]
    if not raw_values:
        return 0.0
    return max(raw_values) if vector_higher else min(raw_values)


def fixed_block_bound_executor(
    metadata: BlockMetadataIndex,
    query: QuerySpec,
    stats: Bm25Stats,
    vector_metric: str,
    bm25_pivot: float = DEFAULT_BM25_FIXED_PIVOT,
    vector_bound_mode: str = DEFAULT_BLOCK_VECTOR_BOUND_MODE,
) -> BlockBoundResult:
    started = time.perf_counter()
    lexical_enabled = has_lexical_component(query)
    vector_enabled = has_vector_component(query)
    vector_higher = vector_metric_higher_is_better(vector_metric)
    block_bounds: list[BlockBound] = []
    filtered_count = 0

    for block in metadata.blocks:
        filtered_docs = tuple(
            doc for doc in block.docs if passes_filter(doc, query)
        )
        filtered_count += len(filtered_docs)
        if not filtered_docs:
            bm25_upper = 0.0
            vector_upper = 0.0
        else:
            bm25_upper = (
                fixed_bm25_norm(
                    metadata_bm25_block_upper(block, query),
                    bm25_pivot,
                )
                if lexical_enabled
                else 0.0
            )
            vector_upper = (
                fixed_vector_norm(
                    vector_block_raw_bound(
                        block,
                        filtered_docs,
                        query,
                        vector_metric,
                        vector_higher,
                        vector_bound_mode,
                        metadata.vector_pivots,
                    ),
                    vector_metric,
                )
                if vector_enabled
                else 0.0
            )
        block_bounds.append(
            BlockBound(
                block_id=block.block_id,
                docs=filtered_docs,
                bm25_upper=bm25_upper,
                vector_upper=vector_upper,
                fused_upper_bound=(
                    query.bm25_weight * bm25_upper +
                    query.vector_weight * vector_upper
                ),
            )
        )

    ordered_blocks = sorted(
        block_bounds,
        key=lambda block: (-block.fused_upper_bound, block.block_id),
    )
    heap: list[tuple[tuple[float, int], Hit]] = []
    blocks_scored = 0
    docs_scored = 0
    scored_block_ids: list[int] = []
    skipped_block_ids: list[int] = []
    scored_block_upper_bounds: list[float] = []
    skipped_block_upper_bounds: list[float] = []
    frontier_upper_bound: float | None = None
    topk_threshold: float | None = None
    stop_reason = 'all_blocks_scored'

    for block_index, block in enumerate(ordered_blocks):
        threshold = heap_topk_threshold(heap, query.k)
        if len(heap) >= query.k and block.fused_upper_bound < threshold:
            frontier_upper_bound = block.fused_upper_bound
            topk_threshold = threshold
            stop_reason = 'block_bound_certified'
            skipped_blocks = ordered_blocks[block_index:]
            skipped_block_ids = [item.block_id for item in skipped_blocks]
            skipped_block_upper_bounds = [
                item.fused_upper_bound for item in skipped_blocks
            ]
            break

        blocks_scored += 1
        scored_block_ids.append(block.block_id)
        scored_block_upper_bounds.append(block.fused_upper_bound)
        for doc in block.docs:
            bm25_score, vector_score, title_score, body_score = (
                raw_components_for_doc(
                    doc,
                    query,
                    stats,
                    vector_metric,
                    lexical_enabled=lexical_enabled,
                    vector_enabled=vector_enabled,
                )
            )
            docs_scored += 1
            hit = make_fixed_hit_from_raw_components(
                doc,
                query,
                bm25_score,
                vector_score,
                title_score,
                body_score,
                vector_metric,
                bm25_pivot,
            )
            heap_key = (hit.score, -doc.doc_id)
            if len(heap) < query.k:
                heapq.heappush(heap, (heap_key, hit))
            elif heap_key > heap[0][0]:
                heapq.heapreplace(heap, (heap_key, hit))
    else:
        topk_threshold = heap_topk_threshold(heap, query.k)
        frontier_upper_bound = None
        if not math.isfinite(topk_threshold):
            topk_threshold = None

    blocks_skipped = len(skipped_block_ids)
    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return BlockBoundResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=elapsed_ms,
        block_size=metadata.block_size,
        blocks_total=len(metadata.blocks),
        blocks_scored=blocks_scored,
        blocks_skipped=blocks_skipped,
        scored_block_ids=scored_block_ids,
        skipped_block_ids=skipped_block_ids,
        scored_block_upper_bounds=scored_block_upper_bounds,
        skipped_block_upper_bounds=skipped_block_upper_bounds,
        scanned_documents=metadata.scanned_documents,
        filtered_documents=filtered_count,
        scored_documents=docs_scored,
        exact_rerank_count=docs_scored,
        frontier_upper_bound=frontier_upper_bound,
        topk_threshold=topk_threshold,
        certified=True,
        stop_reason=stop_reason,
    )


def dcg(ids: list[int], gains: dict[int, float]) -> float:
    total = 0.0
    for index, doc_id in enumerate(ids, start=1):
        total += gains.get(doc_id, 0.0) / math.log2(index + 1.0)
    return total


def quality_metrics(
    exact: QueryResult,
    candidate: CandidateWindowResult,
) -> dict[str, Any]:
    oracle_ids = [hit.doc_id for hit in exact.hits]
    returned_ids = [hit.doc_id for hit in candidate.hits]
    oracle_set = set(oracle_ids)
    returned_set = set(returned_ids)
    overlap = len(oracle_set & returned_set)
    denominator = max(len(oracle_ids), 1)

    gains = {hit.doc_id: max(hit.score, 0.0) for hit in exact.all_hits}
    ideal_dcg = dcg(oracle_ids, gains)
    ndcg = dcg(returned_ids, gains) / ideal_dcg if ideal_dcg > 0.0 else 1.0

    returned_threshold = (
        candidate.hits[-1].score
        if len(candidate.hits) >= candidate.k and candidate.hits
        else -math.inf
    )
    boundary_miss_ids = [
        hit.doc_id
        for hit in exact.all_hits
        if hit.score >= returned_threshold and hit.doc_id not in returned_set
    ]
    oracle_rank = {doc_id: rank for rank, doc_id in enumerate(oracle_ids, 1)}
    displacements: list[int] = []
    for rank, doc_id in enumerate(returned_ids, 1):
        if doc_id in oracle_rank:
            displacements.append(abs(rank - oracle_rank[doc_id]))
        else:
            displacements.append(candidate.k)

    return {
        'recall_at_k': overlap / denominator,
        'topk_overlap': overlap / denominator,
        'ndcg_at_k': ndcg,
        'oracle_miss_count': len(oracle_set - returned_set),
        'boundary_miss_count': len(boundary_miss_ids),
        'boundary_miss_ids': boundary_miss_ids[:20],
        'mean_rank_displacement': (
            statistics.fmean(displacements) if displacements else 0.0
        ),
        'candidate_count': (
            candidate.candidate_count
            if candidate.candidate_count is not None
            else len(candidate.candidate_ids)
        ),
        'oracle_ids': oracle_ids,
        'returned_ids': returned_ids,
    }


def hit_to_dict(hit: Hit) -> dict[str, Any]:
    payload = asdict(hit)
    for key, value in list(payload.items()):
        if isinstance(value, float):
            payload[key] = round(value, 8)
    return payload


def make_special_documents() -> list[Document]:
    return [
        Document(
            1,
            ('alpha',) * 12 + ('lexical',),
            ('alpha',) * 8,
            (-1.0, 0.0, 0.0),
            2022,
            'science',
        ),
        Document(
            2,
            ('alpha',) * 11 + ('lexical',),
            ('alpha',) * 7,
            (-0.9, 0.1, 0.0),
            2022,
            'science',
        ),
        Document(
            3,
            ('alpha',) * 10 + ('lexical',),
            ('alpha',) * 6,
            (-0.8, -0.1, 0.0),
            2023,
            'science',
        ),
        Document(
            4,
            ('semantic', 'vector'),
            ('semantic', 'vector', 'near'),
            (1.0, 0.0, 0.0),
            2021,
            'science',
        ),
        Document(
            5,
            ('semantic', 'vector'),
            ('semantic', 'vector', 'near'),
            (0.999, 0.035, 0.0),
            2021,
            'science',
        ),
        Document(
            6,
            ('semantic', 'vector'),
            ('semantic', 'vector', 'near'),
            (0.996, 0.08, 0.0),
            2021,
            'science',
        ),
        Document(
            7,
            ('alpha', 'balanced'),
            ('alpha', 'balanced', 'semantic'),
            (0.92, 0.39, 0.0),
            2023,
            'science',
        ),
    ]


def make_generated_document(doc_id: int, rng: random.Random) -> Document:
    topics = [
        'alpha',
        'beta',
        'gamma',
        'policy',
        'medicine',
        'climate',
        'retrieval',
        'vector',
        'database',
        'neural',
    ]
    category = ['science', 'medical', 'policy', 'engineering'][doc_id % 4]
    year = 2019 + (doc_id % 7)
    primary = topics[doc_id % len(topics)]
    secondary = topics[(doc_id * 3) % len(topics)]
    title_tokens = (
        primary,
        secondary,
        category,
        'study' if doc_id % 2 == 0 else 'note',
    )
    body_tokens = tuple(
        topics[(doc_id + offset * 5) % len(topics)]
        for offset in range(8 + (doc_id % 5))
    )
    angle = (doc_id * 0.017 + rng.random() * 0.003) % (2.0 * math.pi)
    vector = (
        math.cos(angle),
        math.sin(angle),
        ((doc_id % 17) - 8) / 8.0,
    )
    deleted = doc_id % 997 == 0
    return Document(
        doc_id=doc_id,
        title_tokens=title_tokens,
        body_tokens=body_tokens,
        vector=vector,
        year=year,
        category=category,
        deleted=deleted,
    )


def make_fixture(num_docs: int, seed: int) -> list[Document]:
    if num_docs < 20:
        raise ValueError('num_docs must be at least 20')
    docs = make_special_documents()
    rng = random.Random(seed)
    for doc_id in range(len(docs) + 1, num_docs + 1):
        docs.append(make_generated_document(doc_id, rng))
    return docs


def make_queries(k: int) -> list[QuerySpec]:
    return [
        QuerySpec(
            name='balanced_alpha_candidate_window_miss',
            query_tokens=('alpha',),
            query_vector=(1.0, 0.0, 0.0),
            title_weight=2.0,
            body_weight=1.0,
            bm25_weight=1.0,
            vector_weight=1.0,
            k=k,
        ),
        QuerySpec(
            name='recent_science_alpha',
            query_tokens=('alpha', 'retrieval'),
            query_vector=(0.92, 0.39, 0.0),
            title_weight=2.0,
            body_weight=1.0,
            bm25_weight=1.0,
            vector_weight=1.0,
            year_start=2022,
            year_end=2025,
            category='science',
            k=k,
        ),
        QuerySpec(
            name='policy_database',
            query_tokens=('policy', 'database'),
            query_vector=(0.1, 0.95, 0.2),
            title_weight=1.5,
            body_weight=1.0,
            bm25_weight=1.2,
            vector_weight=0.8,
            category='policy',
            k=k,
        ),
        QuerySpec(
            name='medical_vector',
            query_tokens=('medicine', 'neural'),
            query_vector=(-0.4, 0.8, 0.1),
            title_weight=1.0,
            body_weight=1.4,
            bm25_weight=0.9,
            vector_weight=1.1,
            category='medical',
            k=k,
        ),
        QuerySpec(
            name='engineering_retrieval',
            query_tokens=('retrieval', 'vector', 'database'),
            query_vector=(-0.8, -0.2, 0.4),
            title_weight=1.0,
            body_weight=1.0,
            bm25_weight=1.0,
            vector_weight=1.0,
            year_start=2020,
            k=k,
        ),
    ]


TOKEN_RE = re.compile(r'[a-z0-9]+')


def simple_tokenize(text: str) -> tuple[str, ...]:
    tokens = tokenize_text(text, allow_empty=False)
    return tokens if tokens else ('empty',)


def tokenize_text(text: str, allow_empty: bool) -> tuple[str, ...]:
    tokens = tuple(TOKEN_RE.findall(text.lower()))
    if tokens or allow_empty:
        return tokens
    return ('empty',)


def combine_beir_text(row: dict[str, Any]) -> tuple[str, str]:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or '').strip()
    return title, text


def token_bucket(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
    raw = int.from_bytes(digest, 'little', signed=False)
    index = raw % dim
    sign = 1.0 if (raw >> 8) & 1 else -1.0
    weight = 0.5 + ((raw >> 16) % 1000) / 1000.0
    return index, sign * weight


def pseudo_vector(text: str, dim: int = 16) -> tuple[float, ...]:
    values = [0.0] * dim
    for token in simple_tokenize(text):
        index, value = token_bucket(token, dim)
        values[index] += value
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return tuple(values)
    return tuple(value / norm for value in values)


def read_jsonl(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if limit is not None and len(rows) >= limit:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_vector_value(value: Any) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(float(item) for item in value)
    text = str(value or '').strip()
    if not text:
        raise ValueError('empty vector value')
    if text[0] in '[{' and text[-1:] in ']}':
        text = text[1:-1]
    values = [
        float(item.strip())
        for item in text.split(',')
        if item.strip()
    ]
    if not values:
        raise ValueError('vector value did not contain any dimensions')
    return tuple(values)


def parse_optional_vector_value(value: Any) -> tuple[float, ...]:
    if value is None:
        return ()
    text = str(value).strip()
    if not text:
        return ()
    return parse_vector_value(value)


def parse_token_value(value: Any, fallback_text: str = '') -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(
            str(item).strip().lower()
            for item in value
            if str(item).strip()
        )
    if value is not None:
        text = str(value).strip()
        if text:
            return tokenize_text(text, allow_empty=True)
    return tokenize_text(fallback_text, allow_empty=True)


def sql_query_text(raw_query: str) -> str:
    query = raw_query.strip()
    if query.endswith(';'):
        query = query[:-1]
    if not query:
        raise ValueError('--sql-query is required for sql-slice mode')
    return query


def query_specs_from_docs(
    docs: list[Document],
    k: int,
    query_limit: int,
) -> list[QuerySpec]:
    active = active_documents(docs)
    if not active:
        raise ValueError('cannot build query specs from an empty document set')
    limit = max(min(query_limit, len(active)), 1)
    step = max(len(active) // limit, 1)
    sampled = active[::step][:limit]
    queries: list[QuerySpec] = []
    for index, doc in enumerate(sampled, start=1):
        tokens = doc.title_tokens
        if tokens == ('empty',):
            tokens = doc.body_tokens[:8]
        queries.append(
            QuerySpec(
                name=f'sql_slice_doc_{doc.doc_id}_{index}',
                query_tokens=tokens[:8],
                query_vector=doc.vector,
                title_weight=2.0,
                body_weight=1.0,
                bm25_weight=1.0,
                vector_weight=1.0,
                k=k,
            )
        )
    return queries


def load_fixture_jsonl(
    docs_path: Path,
    queries_path: Path,
    docs_limit: int,
    query_limit: int,
    default_k: int,
) -> tuple[list[Document], list[QuerySpec], str]:
    doc_rows = read_jsonl(docs_path, docs_limit)
    query_rows = read_jsonl(queries_path, query_limit)
    docs: list[Document] = []
    for index, row in enumerate(doc_rows, start=1):
        title = str(row.get('title') or '')
        body = str(
            row.get('body') or
            row.get('abstract') or
            row.get('text') or
            ''
        )
        docs.append(
            Document(
                doc_id=int(row.get('doc_id') or row.get('id') or index),
                title_tokens=parse_token_value(
                    row.get('title_tokens'),
                    fallback_text=title,
                ),
                body_tokens=parse_token_value(
                    row.get('body_tokens'),
                    fallback_text=body,
                ),
                vector=parse_optional_vector_value(row.get('vector')),
                year=int(row.get('year') or 2020),
                category=str(row.get('category') or 'fixture'),
                deleted=bool(row.get('deleted') or False),
            )
        )

    queries: list[QuerySpec] = []
    for index, row in enumerate(query_rows, start=1):
        query_text = str(
            row.get('query_text') or
            row.get('text') or
            ''
        )
        queries.append(
            QuerySpec(
                name=str(
                    row.get('name') or
                    row.get('query_id') or
                    f'fixture_query_{index}'
                ),
                query_tokens=parse_token_value(
                    row.get('query_tokens'),
                    fallback_text=query_text,
                ),
                query_vector=parse_optional_vector_value(
                    row.get('query_vector')
                ),
                title_weight=float(row.get('title_weight') or 2.0),
                body_weight=float(row.get('body_weight') or 1.0),
                bm25_weight=float(row.get('bm25_weight') or 1.0),
                vector_weight=float(row.get('vector_weight') or 1.0),
                year_start=(
                    int(row['year_start'])
                    if row.get('year_start') is not None
                    else None
                ),
                year_end=(
                    int(row['year_end'])
                    if row.get('year_end') is not None
                    else None
                ),
                category=(
                    str(row['category'])
                    if row.get('category') is not None
                    else None
                ),
                k=int(row.get('k') or default_k),
            )
        )

    dataset_name = (
        docs_path.parent.name
        if docs_path.stem == 'docs'
        else docs_path.stem
    )
    return docs, queries, dataset_name


def load_vector_source_fixture(
    source_name: str,
    base_file: Path | None,
    query_file: Path | None,
    base_format: str,
    query_format: str,
    hdf5_base_key: str,
    hdf5_query_key: str,
    docs_limit: int,
    query_limit: int,
    default_k: int,
) -> tuple[list[Document], list[QuerySpec], str]:
    base_path = vector_sources.ensure_source_file(base_file, '--base-file')
    resolved_base_format = vector_sources.detect_file_format(
        base_path,
        base_format,
    )
    resolved_query_file = query_file
    if resolved_query_file is None and resolved_base_format == 'hdf5':
        resolved_query_file = base_path
    query_path = vector_sources.ensure_source_file(
        resolved_query_file,
        '--query-file',
    )
    resolved_query_format = vector_sources.detect_file_format(
        query_path,
        query_format,
    )
    doc_matrix = vector_sources.load_vector_matrix(
        base_path,
        resolved_base_format,
        docs_limit,
        hdf5_base_key,
    )
    query_matrix = vector_sources.load_vector_matrix(
        query_path,
        resolved_query_format,
        query_limit,
        hdf5_query_key,
    )
    if doc_matrix.size == 0 or query_matrix.size == 0:
        raise ValueError('vector source produced no rows')
    if doc_matrix.shape[1] != query_matrix.shape[1]:
        raise ValueError(
            'document/query vector dimensions do not match: '
            f'{doc_matrix.shape[1]} vs {query_matrix.shape[1]}'
        )

    dataset_name = source_name or base_path.stem
    docs: list[Document] = []
    for index, vector in enumerate(doc_matrix, start=1):
        docs.append(
            Document(
                doc_id=index,
                title_tokens=(),
                body_tokens=(),
                vector=tuple(float(value) for value in vector),
                year=2024,
                category=dataset_name,
                deleted=False,
            )
        )

    queries: list[QuerySpec] = []
    for index, vector in enumerate(query_matrix, start=1):
        queries.append(
            QuerySpec(
                name=f'{dataset_name}_query_{index}',
                query_tokens=(),
                query_vector=tuple(float(value) for value in vector),
                title_weight=0.0,
                body_weight=0.0,
                bm25_weight=0.0,
                vector_weight=1.0,
                k=default_k,
            )
        )
    return docs, queries, dataset_name


def load_sql_slice_fixture(
    dsn: str,
    source_query: str,
    docs_limit: int,
    query_limit: int,
    k: int,
) -> tuple[list[Document], list[QuerySpec], str]:
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError(
            'sql-slice mode requires psycopg to be installed'
        ) from exc

    wrapped_query = sql_query_text(source_query)
    rows: list[dict[str, Any]]
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                'SELECT * FROM '
                f'({wrapped_query}) AS bm25v_source LIMIT {int(docs_limit)}'
            )
            rows = list(cur.fetchall())

    docs: list[Document] = []
    for index, row in enumerate(rows, start=1):
        doc_id = int(row.get('doc_id') or row.get('id') or index)
        title = str(row.get('title') or '')
        body = str(row.get('body') or row.get('abstract') or '')
        vector = parse_vector_value(row.get('vector'))
        year = int(row.get('year') or 2020)
        category = str(row.get('category') or 'sql-slice')
        docs.append(
            Document(
                doc_id=doc_id,
                title_tokens=simple_tokenize(title),
                body_tokens=simple_tokenize(body),
                vector=vector,
                year=year,
                category=category,
                deleted=False,
            )
        )
    if not docs:
        raise ValueError('sql-slice source query returned no rows')
    queries = query_specs_from_docs(docs, k, query_limit)
    return docs, queries, 'sql_slice'


def load_beir_fixture(
    datasets_dir: Path,
    dataset: str,
    docs_limit: int,
    query_limit: int,
) -> tuple[list[Document], list[QuerySpec], str]:
    dataset_dir = datasets_dir / dataset
    corpus_path = dataset_dir / 'corpus.jsonl'
    queries_path = dataset_dir / 'queries.jsonl'
    if not corpus_path.exists() or not queries_path.exists():
        raise FileNotFoundError(
            f'missing BEIR corpus or queries under {dataset_dir}'
        )

    corpus_rows = read_jsonl(corpus_path, docs_limit)
    query_rows = read_jsonl(queries_path, query_limit)
    docs: list[Document] = []
    for index, row in enumerate(corpus_rows, start=1):
        title, text = combine_beir_text(row)
        title_tokens = simple_tokenize(title)
        body_tokens = simple_tokenize(text)
        combined = f'{title}\n{text}'
        docs.append(
            Document(
                doc_id=index,
                title_tokens=title_tokens,
                body_tokens=body_tokens,
                vector=pseudo_vector(combined),
                year=2020 + (index % 5),
                category='beir',
                deleted=False,
            )
        )

    queries: list[QuerySpec] = []
    for index, row in enumerate(query_rows, start=1):
        text = str(row.get('text') or '').strip()
        queries.append(
            QuerySpec(
                name=f'beir_{dataset}_{index}',
                query_tokens=simple_tokenize(text),
                query_vector=pseudo_vector(text),
                title_weight=1.5,
                body_weight=1.0,
                bm25_weight=1.0,
                vector_weight=1.0,
                k=DEFAULT_TOP_K,
            )
        )
    return docs, queries, f'beir_{dataset}_pseudo_vector'


def load_dataset_from_args(args: argparse.Namespace) -> tuple[
    list[Document],
    list[QuerySpec],
    str,
    str,
]:
    vector_metric = resolve_vector_metric(args)
    if args.dataset_mode == 'fixture-jsonl':
        docs, queries, dataset_name = load_fixture_jsonl(
            args.fixture_docs,
            args.fixture_queries,
            args.docs,
            args.query_limit,
            args.k,
        )
        return validate_dataset(docs, queries, dataset_name, vector_metric)
    if args.dataset_mode == 'beir':
        docs, queries, dataset_name = load_beir_fixture(
            args.beir_dir,
            args.beir_dataset,
            args.docs,
            args.query_limit,
        )
        return validate_dataset(
            docs,
            [replace(query, k=args.k) for query in queries],
            dataset_name,
            vector_metric,
        )
    if args.dataset_mode == 'sql-slice':
        docs, queries, dataset_name = load_sql_slice_fixture(
            args.sql_dsn,
            args.sql_query,
            args.docs,
            args.query_limit,
            args.k,
        )
        return validate_dataset(docs, queries, dataset_name, vector_metric)
    if args.dataset_mode == 'vector-source':
        docs, queries, dataset_name = load_vector_source_fixture(
            args.source_name,
            args.base_file,
            args.query_file,
            args.base_format,
            args.query_format,
            args.hdf5_base_key,
            args.hdf5_query_key,
            args.docs,
            args.query_limit,
            args.k,
        )
        return validate_dataset(docs, queries, dataset_name, vector_metric)
    docs = make_fixture(args.docs, args.seed)
    return validate_dataset(
        docs,
        make_queries(args.k),
        'bm25v_deterministic_fixture',
        vector_metric,
    )


def validate_dataset(
    docs: list[Document],
    queries: list[QuerySpec],
    dataset_name: str,
    vector_metric: str,
) -> tuple[list[Document], list[QuerySpec], str, str]:
    if not docs:
        raise ValueError(f'{dataset_name} did not contain any documents')
    if not queries:
        raise ValueError(f'{dataset_name} did not contain any queries')
    doc_dims = {len(doc.vector) for doc in docs}
    if len(doc_dims) != 1:
        raise ValueError(
            f'{dataset_name} has inconsistent document vector dimensions: '
            f'{sorted(doc_dims)}'
        )
    doc_dim = next(iter(doc_dims))
    for query in queries:
        if query.query_vector and len(query.query_vector) != doc_dim:
            raise ValueError(
                f'query {query.name} has vector dim {len(query.query_vector)} '
                f'but docs use {doc_dim}'
            )
    return docs, queries, dataset_name, validate_vector_metric(vector_metric)


def aggregate_quality(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    numeric_keys = [
        'recall_at_k',
        'topk_overlap',
        'ndcg_at_k',
        'oracle_miss_count',
        'boundary_miss_count',
        'mean_rank_displacement',
        'candidate_count',
    ]
    aggregate: dict[str, Any] = {}
    for key in numeric_keys:
        values = [float(metric[key]) for metric in metrics]
        aggregate[key] = statistics.fmean(values) if values else 0.0
    aggregate['worst_recall_at_k'] = min(
        (float(metric['recall_at_k']) for metric in metrics),
        default=0.0,
    )
    aggregate['queries_with_misses'] = sum(
        1 for metric in metrics if metric['oracle_miss_count'] > 0
    )
    return aggregate


def aggregate_adaptive_executor(
    results: list[AdaptiveWindowResult],
) -> dict[str, float | int]:
    if not results:
        return {
            'mean_initial_candidate_k': 0.0,
            'mean_final_candidate_k': 0.0,
            'max_final_candidate_k': 0,
            'mean_expansions': 0.0,
            'max_expansions': 0,
            'oracle_recovered_count': 0,
            'stable_topk_count': 0,
            'frontier_bound_certified_count': 0,
            'max_candidate_k_count': 0,
            'certified_count': 0,
        }
    return {
        'mean_initial_candidate_k': statistics.fmean(
            result.initial_candidate_k for result in results
        ),
        'mean_final_candidate_k': statistics.fmean(
            result.final_candidate_k for result in results
        ),
        'max_final_candidate_k': max(
            result.final_candidate_k for result in results
        ),
        'mean_expansions': statistics.fmean(
            result.expansions for result in results
        ),
        'max_expansions': max(result.expansions for result in results),
        'oracle_recovered_count': sum(
            1 for result in results
            if result.stop_reason == 'oracle_recovered'
        ),
        'stable_topk_count': sum(
            1 for result in results if result.stop_reason == 'stable_topk'
        ),
        'frontier_bound_certified_count': sum(
            1 for result in results
            if result.stop_reason == 'frontier_bound_certified'
        ),
        'max_candidate_k_count': sum(
            1 for result in results
            if result.stop_reason == 'max_candidate_k'
        ),
        'certified_count': sum(1 for result in results if result.certified),
    }


def aggregate_certification(
    results: list[AdaptiveWindowResult],
    metrics: list[dict[str, Any]],
) -> dict[str, float | int]:
    if not results:
        return {
            'certified_count': 0,
            'certification_failure_count': 0,
            'certification_rate': 0.0,
        }
    certified_count = sum(1 for result in results if result.certified)
    failures = sum(
        1
        for result, metric in zip(results, metrics, strict=True)
        if result.certified and metric['oracle_miss_count'] > 0
    )
    return {
        'certified_count': certified_count,
        'certification_failure_count': failures,
        'certification_rate': certified_count / max(len(results), 1),
    }


def internal_fusion_candidate(
    result: InternalFusionResult,
) -> CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return CandidateWindowResult(
        query_name=result.query_name,
        candidate_k=result.scored_documents,
        k=result.k,
        hits=result.hits,
        candidate_ids=returned_ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=result.elapsed_ms,
        candidate_count=result.scored_documents,
    )


def block_bound_candidate(result: BlockBoundResult) -> CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return CandidateWindowResult(
        query_name=result.query_name,
        candidate_k=result.scored_documents,
        k=result.k,
        hits=result.hits,
        candidate_ids=returned_ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=result.elapsed_ms,
        candidate_count=result.scored_documents,
    )


def quantized_vector_bound_candidate(
    result: QuantizedVectorBoundResult,
) -> CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return CandidateWindowResult(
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


def block_bound_executor_payload(result: BlockBoundResult) -> dict[str, Any]:
    return {
        'block_size': result.block_size,
        'blocks_total': result.blocks_total,
        'blocks_scored': result.blocks_scored,
        'blocks_skipped': result.blocks_skipped,
        'scored_block_ids': result.scored_block_ids,
        'skipped_block_ids': result.skipped_block_ids,
        'scored_block_upper_bounds': result.scored_block_upper_bounds,
        'skipped_block_upper_bounds': result.skipped_block_upper_bounds,
        'scanned_documents': result.scanned_documents,
        'filtered_documents': result.filtered_documents,
        'scored_documents': result.scored_documents,
        'exact_rerank_count': result.exact_rerank_count,
        'frontier_upper_bound': result.frontier_upper_bound,
        'topk_threshold': result.topk_threshold,
        'certified': result.certified,
        'stop_reason': result.stop_reason,
    }


def quantized_vector_bound_payload(
    result: QuantizedVectorBoundResult,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'scanned_documents': result.scanned_documents,
        'bounded_documents': result.bounded_documents,
        'exact_rerank_count': result.exact_rerank_count,
        'certified': result.certified,
        'stop_reason': result.stop_reason,
        'lower_bound_frontier': result.lower_bound_frontier,
        'topk_distance_threshold': result.topk_distance_threshold,
        'upper_bound_gate': result.upper_bound_gate,
        'compressed_passes': result.compressed_passes,
        'compressed_bytes_scanned': result.compressed_bytes_scanned,
        'full_vector_bytes_reranked': result.full_vector_bytes_reranked,
    }
    if result.generation_id is not None:
        payload.update(
            {
                'generation_id': result.generation_id,
                'base_records': result.base_records,
                'delta_records': result.delta_records,
                'deleted_base_records': result.deleted_base_records,
            }
        )
    return payload


def aggregate_block_bound_executor(
    results: list[BlockBoundResult],
) -> dict[str, float | int | None]:
    if not results:
        return {
            'block_size': None,
            'mean_blocks_total': 0.0,
            'mean_blocks_scored': 0.0,
            'mean_blocks_skipped': 0.0,
            'mean_scanned_documents': 0.0,
            'mean_filtered_documents': 0.0,
            'mean_scored_documents': 0.0,
            'mean_exact_rerank_count': 0.0,
            'certified_count': 0,
            'block_bound_certified_count': 0,
            'all_blocks_scored_count': 0,
        }
    block_sizes = sorted({result.block_size for result in results})
    return {
        'block_size': block_sizes[0] if len(block_sizes) == 1 else None,
        'mean_blocks_total': statistics.fmean(
            result.blocks_total for result in results
        ),
        'mean_blocks_scored': statistics.fmean(
            result.blocks_scored for result in results
        ),
        'mean_blocks_skipped': statistics.fmean(
            result.blocks_skipped for result in results
        ),
        'mean_scanned_documents': statistics.fmean(
            result.scanned_documents for result in results
        ),
        'mean_filtered_documents': statistics.fmean(
            result.filtered_documents for result in results
        ),
        'mean_scored_documents': statistics.fmean(
            result.scored_documents for result in results
        ),
        'mean_exact_rerank_count': statistics.fmean(
            result.exact_rerank_count for result in results
        ),
        'certified_count': sum(1 for result in results if result.certified),
        'block_bound_certified_count': sum(
            1 for result in results
            if result.stop_reason == 'block_bound_certified'
        ),
        'all_blocks_scored_count': sum(
            1 for result in results
            if result.stop_reason == 'all_blocks_scored'
        ),
    }


def aggregate_quantized_vector_bound_executor(
    results: list[QuantizedVectorBoundResult],
) -> dict[str, float | int]:
    if not results:
        return {
            'mean_scanned_documents': 0.0,
            'mean_bounded_documents': 0.0,
            'mean_exact_rerank_count': 0.0,
            'certified_count': 0,
            'quantized_bound_certified_count': 0,
            'quantized_upper_gate_certified_count': 0,
            'packed_quantized_upper_gate_certified_count': 0,
            'generation_packed_quantized_upper_gate_certified_count': 0,
            'fallback_exact_count': 0,
            'mean_compressed_passes': 0.0,
            'mean_compressed_bytes_scanned': 0.0,
            'mean_full_vector_bytes_reranked': 0.0,
        }
    return {
        'mean_scanned_documents': statistics.fmean(
            result.scanned_documents for result in results
        ),
        'mean_bounded_documents': statistics.fmean(
            result.bounded_documents for result in results
        ),
        'mean_exact_rerank_count': statistics.fmean(
            result.exact_rerank_count for result in results
        ),
        'certified_count': sum(1 for result in results if result.certified),
        'quantized_bound_certified_count': sum(
            1 for result in results
            if result.stop_reason == 'quantized_bound_certified'
        ),
        'quantized_upper_gate_certified_count': sum(
            1 for result in results
            if result.stop_reason == 'quantized_upper_gate_certified'
        ),
        'packed_quantized_upper_gate_certified_count': sum(
            1 for result in results
            if result.stop_reason == 'packed_quantized_upper_gate_certified'
        ),
        'generation_packed_quantized_upper_gate_certified_count': sum(
            1 for result in results
            if result.stop_reason ==
            'generation_packed_quantized_upper_gate_certified'
        ),
        'fallback_exact_count': sum(
            1 for result in results
            if result.stop_reason == 'unsupported_fallback_exact'
        ),
        'mean_compressed_passes': statistics.fmean(
            result.compressed_passes for result in results
        ),
        'mean_compressed_bytes_scanned': statistics.fmean(
            result.compressed_bytes_scanned for result in results
        ),
        'mean_full_vector_bytes_reranked': statistics.fmean(
            result.full_vector_bytes_reranked for result in results
        ),
    }


def aggregate_quantized_vector_bound_certification(
    results: list[QuantizedVectorBoundResult],
    metrics: list[dict[str, Any]],
) -> dict[str, float | int]:
    if not results:
        return {
            'certified_count': 0,
            'certification_failure_count': 0,
            'certification_rate': 0.0,
        }
    certified_count = sum(1 for result in results if result.certified)
    failures = sum(
        1
        for result, metric in zip(results, metrics, strict=True)
        if result.certified and metric['oracle_miss_count'] > 0
    )
    return {
        'certified_count': certified_count,
        'certification_failure_count': failures,
        'certification_rate': certified_count / max(len(results), 1),
    }


def aggregate_block_bound_certification(
    results: list[BlockBoundResult],
    metrics: list[dict[str, Any]],
) -> dict[str, float | int]:
    if not results:
        return {
            'certified_count': 0,
            'certification_failure_count': 0,
            'certification_rate': 0.0,
        }
    certified_count = sum(1 for result in results if result.certified)
    failures = sum(
        1
        for result, metric in zip(results, metrics, strict=True)
        if result.certified and metric['oracle_miss_count'] > 0
    )
    return {
        'certified_count': certified_count,
        'certification_failure_count': failures,
        'certification_rate': certified_count / max(len(results), 1),
    }


def aggregate_executor(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if not metrics:
        return {
            'mean_scanned_documents': 0.0,
            'mean_scored_documents': 0.0,
            'mean_exact_rerank_count': 0.0,
            'mean_buffered_records': 0.0,
            'mean_raw_buffer_bytes': 0.0,
            'mean_topk_heap_bytes': 0.0,
            'mean_estimated_workspace_bytes': 0.0,
            'max_estimated_workspace_bytes': 0,
            'workspace_budget_bytes': None,
            'workspace_budget_exceeded_count': 0,
            'passes': 0,
        }
    workspace_budgets = [
        metric.get('workspace_budget_bytes')
        for metric in metrics
        if metric.get('workspace_budget_bytes') is not None
    ]
    return {
        'mean_scanned_documents': statistics.fmean(
            metric['scanned_documents'] for metric in metrics
        ),
        'mean_scored_documents': statistics.fmean(
            metric['scored_documents'] for metric in metrics
        ),
        'mean_exact_rerank_count': statistics.fmean(
            metric['exact_rerank_count'] for metric in metrics
        ),
        'mean_buffered_records': statistics.fmean(
            metric.get('buffered_records', 0) for metric in metrics
        ),
        'mean_raw_buffer_bytes': statistics.fmean(
            metric.get('raw_buffer_bytes', 0) for metric in metrics
        ),
        'mean_topk_heap_bytes': statistics.fmean(
            metric.get('topk_heap_bytes', 0) for metric in metrics
        ),
        'mean_estimated_workspace_bytes': statistics.fmean(
            metric.get('estimated_workspace_bytes', 0) for metric in metrics
        ),
        'max_estimated_workspace_bytes': max(
            metric.get('estimated_workspace_bytes', 0) for metric in metrics
        ),
        'workspace_budget_bytes': (
            workspace_budgets[0] if workspace_budgets else None
        ),
        'workspace_budget_exceeded_count': sum(
            1 for metric in metrics
            if metric.get('workspace_budget_exceeded', False)
        ),
        'passes': max(metric['passes'] for metric in metrics),
    }


def internal_executor_payload(result: InternalFusionResult) -> dict[str, Any]:
    return {
        'scanned_documents': result.scanned_documents,
        'scored_documents': result.scored_documents,
        'exact_rerank_count': result.exact_rerank_count,
        'passes': result.passes,
        'buffered_records': result.buffered_records,
        'raw_buffer_bytes': result.raw_buffer_bytes,
        'topk_heap_bytes': result.topk_heap_bytes,
        'estimated_workspace_bytes': result.estimated_workspace_bytes,
        'workspace_budget_bytes': result.workspace_budget_bytes,
        'workspace_budget_exceeded': result.workspace_budget_exceeded,
    }


def run_benchmark(
    docs: list[Document],
    queries: list[QuerySpec],
    candidate_ks: list[int],
    repeats: int,
    vector_metric: str,
    include_internal_fusion: bool = False,
    include_buffered_internal_fusion: bool = False,
    include_fixed_internal_fusion: bool = False,
    buffered_workspace_budget_bytes: int | None = None,
    include_adaptive_window: bool = False,
    include_stable_adaptive_window: bool = False,
    include_bound_adaptive_window: bool = False,
    include_block_bound_executor: bool = False,
    include_fixed_block_bound_executor: bool = False,
    include_quantized_vector_bound_executor: bool = False,
    include_quantized_vector_gate_executor: bool = False,
    include_packed_quantized_vector_gate_executor: bool = False,
    include_generation_packed_quantized_vector_gate_executor: bool = False,
    adaptive_initial_k: int = DEFAULT_ADAPTIVE_INITIAL_K,
    adaptive_max_k: int = DEFAULT_ADAPTIVE_MAX_K,
    adaptive_growth_factor: float = DEFAULT_ADAPTIVE_GROWTH,
    adaptive_stable_rounds: int = DEFAULT_ADAPTIVE_STABLE_ROUNDS,
    block_size: int = DEFAULT_BLOCK_SIZE,
    block_vector_bound_mode: str = DEFAULT_BLOCK_VECTOR_BOUND_MODE,
    block_vector_cell_count: int = DEFAULT_BLOCK_VECTOR_CELL_COUNT,
    block_vector_pivot_count: int = DEFAULT_BLOCK_VECTOR_PIVOT_COUNT,
    block_vector_subvector_count: int = (
        DEFAULT_BLOCK_VECTOR_SUBVECTOR_COUNT
    ),
    block_partition_mode: str = DEFAULT_BLOCK_PARTITION_MODE,
    quantized_vector_levels: int = DEFAULT_QUANTIZED_VECTOR_LEVELS,
    generation_delta_docs: int = DEFAULT_GENERATION_DELTA_DOCS,
) -> dict[str, Any]:
    started = time.perf_counter()
    stats = build_bm25_stats(docs)
    build_ms = (time.perf_counter() - started) * 1000.0

    exact_results: dict[str, QueryResult] = {}
    exact_latencies: list[float] = []
    for query in queries:
        first = exact_oracle(docs, query, stats, vector_metric)
        exact_results[query.name] = first
        exact_latencies.append(first.elapsed_ms)
        for _ in range(max(repeats - 1, 0)):
            exact_latencies.append(
                exact_oracle(docs, query, stats, vector_metric).elapsed_ms
            )

    candidate_payload: dict[str, Any] = {}
    for candidate_k in candidate_ks:
        candidate_latencies: list[float] = []
        per_query: dict[str, Any] = {}
        metrics: list[dict[str, Any]] = []
        for query in queries:
            exact = exact_results[query.name]
            first = candidate_window(
                docs,
                query,
                stats,
                candidate_k,
                exact,
                vector_metric,
            )
            candidate_latencies.append(first.elapsed_ms)
            metric = quality_metrics(exact, first)
            metrics.append(metric)
            per_query[query.name] = {
                'quality': metric,
                'hits': [hit_to_dict(hit) for hit in first.hits],
                'candidate_ids': first.candidate_ids[:50],
                'bm25_candidate_ids': first.bm25_candidate_ids[:50],
                'vector_candidate_ids': first.vector_candidate_ids[:50],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = candidate_window(
                    docs,
                    query,
                    stats,
                    candidate_k,
                    exact,
                    vector_metric,
                )
                candidate_latencies.append(repeat_result.elapsed_ms)
        candidate_payload[str(candidate_k)] = {
            'query': summarize_latencies(candidate_latencies),
            'quality': aggregate_quality(metrics),
            'queries': per_query,
        }

    adaptive_payload = None
    if include_adaptive_window:
        adaptive_latencies: list[float] = []
        adaptive_metrics: list[dict[str, Any]] = []
        adaptive_results: list[AdaptiveWindowResult] = []
        adaptive_queries: dict[str, Any] = {}
        for query in queries:
            exact = exact_results[query.name]
            first = adaptive_candidate_window(
                docs,
                query,
                stats,
                adaptive_initial_k,
                adaptive_max_k,
                adaptive_growth_factor,
                exact,
                vector_metric,
            )
            adaptive_latencies.append(first.result.elapsed_ms)
            metric = quality_metrics(exact, first.result)
            adaptive_metrics.append(metric)
            adaptive_results.append(first)
            adaptive_queries[query.name] = {
                'quality': metric,
                'initial_candidate_k': first.initial_candidate_k,
                'final_candidate_k': first.final_candidate_k,
                'max_candidate_k': first.max_candidate_k,
                'expansions': first.expansions,
                'stop_reason': first.stop_reason,
                'candidate_ids': first.result.candidate_ids[:50],
                'bm25_candidate_ids': first.result.bm25_candidate_ids[:50],
                'vector_candidate_ids': first.result.vector_candidate_ids[:50],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = adaptive_candidate_window(
                    docs,
                    query,
                    stats,
                    adaptive_initial_k,
                    adaptive_max_k,
                    adaptive_growth_factor,
                    exact,
                    vector_metric,
                )
                adaptive_latencies.append(repeat_result.result.elapsed_ms)
        adaptive_payload = {
            'query': summarize_latencies(adaptive_latencies),
            'quality': aggregate_quality(adaptive_metrics),
            'executor': aggregate_adaptive_executor(adaptive_results),
            'certification': aggregate_certification(
                adaptive_results,
                adaptive_metrics,
            ),
            'queries': adaptive_queries,
        }

    stable_adaptive_payload = None
    if include_stable_adaptive_window:
        stable_latencies: list[float] = []
        stable_metrics: list[dict[str, Any]] = []
        stable_results: list[AdaptiveWindowResult] = []
        stable_queries: dict[str, Any] = {}
        for query in queries:
            exact = exact_results[query.name]
            first = stable_adaptive_candidate_window(
                docs,
                query,
                stats,
                adaptive_initial_k,
                adaptive_max_k,
                adaptive_growth_factor,
                adaptive_stable_rounds,
                exact,
                vector_metric,
            )
            stable_latencies.append(first.result.elapsed_ms)
            metric = quality_metrics(exact, first.result)
            stable_metrics.append(metric)
            stable_results.append(first)
            stable_queries[query.name] = {
                'quality': metric,
                'initial_candidate_k': first.initial_candidate_k,
                'final_candidate_k': first.final_candidate_k,
                'max_candidate_k': first.max_candidate_k,
                'expansions': first.expansions,
                'stable_rounds': first.stable_rounds,
                'stop_reason': first.stop_reason,
                'candidate_ids': first.result.candidate_ids[:50],
                'bm25_candidate_ids': first.result.bm25_candidate_ids[:50],
                'vector_candidate_ids': first.result.vector_candidate_ids[:50],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = stable_adaptive_candidate_window(
                    docs,
                    query,
                    stats,
                    adaptive_initial_k,
                    adaptive_max_k,
                    adaptive_growth_factor,
                    adaptive_stable_rounds,
                    exact,
                    vector_metric,
                )
                stable_latencies.append(repeat_result.result.elapsed_ms)
        stable_adaptive_payload = {
            'query': summarize_latencies(stable_latencies),
            'quality': aggregate_quality(stable_metrics),
            'executor': aggregate_adaptive_executor(stable_results),
            'certification': aggregate_certification(
                stable_results,
                stable_metrics,
            ),
            'queries': stable_queries,
        }

    bound_adaptive_payload = None
    if include_bound_adaptive_window:
        bound_latencies: list[float] = []
        bound_metrics: list[dict[str, Any]] = []
        bound_results: list[AdaptiveWindowResult] = []
        bound_queries: dict[str, Any] = {}
        for query in queries:
            exact = exact_results[query.name]
            first = bound_adaptive_candidate_window(
                docs,
                query,
                stats,
                adaptive_initial_k,
                adaptive_max_k,
                adaptive_growth_factor,
                exact,
                vector_metric,
            )
            bound_latencies.append(first.result.elapsed_ms)
            metric = quality_metrics(exact, first.result)
            bound_metrics.append(metric)
            bound_results.append(first)
            bound_queries[query.name] = {
                'quality': metric,
                'initial_candidate_k': first.initial_candidate_k,
                'final_candidate_k': first.final_candidate_k,
                'max_candidate_k': first.max_candidate_k,
                'expansions': first.expansions,
                'frontier_upper_bound': first.frontier_upper_bound,
                'topk_threshold': first.topk_threshold,
                'certified': first.certified,
                'stop_reason': first.stop_reason,
                'candidate_ids': first.result.candidate_ids[:50],
                'bm25_candidate_ids': first.result.bm25_candidate_ids[:50],
                'vector_candidate_ids': first.result.vector_candidate_ids[:50],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = bound_adaptive_candidate_window(
                    docs,
                    query,
                    stats,
                    adaptive_initial_k,
                    adaptive_max_k,
                    adaptive_growth_factor,
                    exact,
                    vector_metric,
                )
                bound_latencies.append(repeat_result.result.elapsed_ms)
        bound_adaptive_payload = {
            'query': summarize_latencies(bound_latencies),
            'quality': aggregate_quality(bound_metrics),
            'executor': aggregate_adaptive_executor(bound_results),
            'certification': aggregate_certification(
                bound_results,
                bound_metrics,
            ),
            'queries': bound_queries,
        }

    block_bound_payload = None
    if include_block_bound_executor:
        block_latencies: list[float] = []
        block_metrics: list[dict[str, Any]] = []
        block_results: list[BlockBoundResult] = []
        block_queries: dict[str, Any] = {}
        for query in queries:
            exact = exact_results[query.name]
            first = block_bound_executor(
                docs,
                query,
                stats,
                vector_metric,
                block_size,
            )
            block_latencies.append(first.elapsed_ms)
            candidate = block_bound_candidate(first)
            metric = quality_metrics(exact, candidate)
            block_metrics.append(metric)
            block_results.append(first)
            executor = block_bound_executor_payload(first)
            block_queries[query.name] = {
                'quality': metric,
                'executor': executor,
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = block_bound_executor(
                    docs,
                    query,
                    stats,
                    vector_metric,
                    block_size,
                )
                block_latencies.append(repeat_result.elapsed_ms)
        block_bound_payload = {
            'query': summarize_latencies(block_latencies),
            'quality': aggregate_quality(block_metrics),
            'executor': aggregate_block_bound_executor(block_results),
            'certification': aggregate_block_bound_certification(
                block_results,
                block_metrics,
            ),
            'queries': block_queries,
        }

    fixed_block_payload = None
    if include_fixed_block_bound_executor:
        metadata = build_block_metadata_index(
            docs,
            stats,
            block_size,
            (
                block_vector_cell_count
                if block_vector_bound_mode == 'l2-cells'
                else 0
            ),
            include_vector_centroid=(
                block_vector_bound_mode == 'l2-centroid-radius'
            ),
            partition_mode=block_partition_mode,
            include_vector_aabb=block_vector_bound_mode == 'l2-aabb',
            vector_pivot_count=(
                block_vector_pivot_count
                if block_vector_bound_mode == 'l2-pivot-ranges'
                else 0
            ),
            vector_subvector_count=(
                block_vector_subvector_count
                if block_vector_bound_mode == 'l2-subvector-balls'
                else 0
            ),
        )
        fixed_block_latencies: list[float] = []
        fixed_block_metrics: list[dict[str, Any]] = []
        fixed_block_minmax_metrics: list[dict[str, Any]] = []
        fixed_block_results: list[BlockBoundResult] = []
        fixed_block_queries: dict[str, Any] = {}
        for query in queries:
            minmax_exact = exact_results[query.name]
            fixed_exact = fixed_oracle(
                docs,
                query,
                stats,
                vector_metric,
            )
            first = fixed_block_bound_executor(
                metadata,
                query,
                stats,
                vector_metric,
                vector_bound_mode=block_vector_bound_mode,
            )
            fixed_block_latencies.append(first.elapsed_ms)
            candidate = block_bound_candidate(first)
            metric = quality_metrics(fixed_exact, candidate)
            minmax_metric = quality_metrics(minmax_exact, candidate)
            fixed_block_metrics.append(metric)
            fixed_block_minmax_metrics.append(minmax_metric)
            fixed_block_results.append(first)
            executor = block_bound_executor_payload(first)
            fixed_block_queries[query.name] = {
                'quality': metric,
                'minmax_quality': minmax_metric,
                'executor': executor,
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = fixed_block_bound_executor(
                    metadata,
                    query,
                    stats,
                    vector_metric,
                    vector_bound_mode=block_vector_bound_mode,
                )
                fixed_block_latencies.append(repeat_result.elapsed_ms)
        fixed_block_payload = {
            'query': summarize_latencies(fixed_block_latencies),
            'quality': aggregate_quality(fixed_block_metrics),
            'minmax_quality': aggregate_quality(fixed_block_minmax_metrics),
            'executor': aggregate_block_bound_executor(fixed_block_results),
            'certification': aggregate_block_bound_certification(
                fixed_block_results,
                fixed_block_metrics,
            ),
            'metadata': {
                'block_size': metadata.block_size,
                'blocks_total': len(metadata.blocks),
                'build_ms': metadata.build_ms,
                'normalization': 'fixed_monotonic',
                'bm25_pivot': DEFAULT_BM25_FIXED_PIVOT,
                'lexical_bound_source': 'block_term_max_metadata',
                'vector_bound_source': block_vector_bound_mode,
                'vector_cell_count': metadata.vector_cell_count,
                'vector_pivot_count': metadata.vector_pivot_count,
                'vector_subvector_count': metadata.vector_subvector_count,
                'partition_mode': metadata.partition_mode,
            },
            'queries': fixed_block_queries,
        }

    quantized_vector_payload = None
    if include_quantized_vector_bound_executor:
        quantized_index = build_scalar_quantized_vector_index(
            docs,
            quantized_vector_levels,
        )
        quantized_latencies: list[float] = []
        quantized_metrics: list[dict[str, Any]] = []
        quantized_results: list[QuantizedVectorBoundResult] = []
        quantized_queries: dict[str, Any] = {}
        for query in queries:
            fixed_exact = fixed_oracle(
                docs,
                query,
                stats,
                vector_metric,
            )
            first = quantized_vector_bound_executor(
                quantized_index,
                query,
                stats,
                vector_metric,
            )
            quantized_latencies.append(first.elapsed_ms)
            candidate = quantized_vector_bound_candidate(first)
            metric = quality_metrics(fixed_exact, candidate)
            quantized_metrics.append(metric)
            quantized_results.append(first)
            quantized_queries[query.name] = {
                'quality': metric,
                'executor': quantized_vector_bound_payload(first),
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = quantized_vector_bound_executor(
                    quantized_index,
                    query,
                    stats,
                    vector_metric,
                )
                quantized_latencies.append(repeat_result.elapsed_ms)
        quantized_vector_payload = {
            'query': summarize_latencies(quantized_latencies),
            'quality': aggregate_quality(quantized_metrics),
            'executor': aggregate_quantized_vector_bound_executor(
                quantized_results,
            ),
            'certification': aggregate_quantized_vector_bound_certification(
                quantized_results,
                quantized_metrics,
            ),
            'metadata': {
                'levels': quantized_index.levels,
                'dimensions': quantized_index.dimensions,
                'records': len(quantized_index.records),
                'build_ms': quantized_index.build_ms,
                'bound_source': 'scalar_quantization_error_bounds',
                'normalization': 'fixed_monotonic',
                'code_bytes_per_record': (
                    quantized_index.code_bytes_per_record
                ),
                'harness_code_bytes_per_record': (
                    quantized_index.harness_code_bytes_per_record
                ),
                'full_vector_bytes_per_record': (
                    quantized_index.full_vector_bytes_per_record
                ),
                'estimated_code_bytes': (
                    quantized_index.code_bytes_per_record *
                    len(quantized_index.records)
                ),
                'estimated_harness_code_bytes': (
                    quantized_index.harness_code_bytes_per_record *
                    len(quantized_index.records)
                ),
                'estimated_full_vector_bytes': (
                    quantized_index.full_vector_bytes_per_record *
                    len(quantized_index.records)
                ),
            },
            'queries': quantized_queries,
        }

    quantized_gate_payload = None
    if include_quantized_vector_gate_executor:
        quantized_index = build_scalar_quantized_vector_index(
            docs,
            quantized_vector_levels,
        )
        quantized_gate_latencies: list[float] = []
        quantized_gate_metrics: list[dict[str, Any]] = []
        quantized_gate_results: list[QuantizedVectorBoundResult] = []
        quantized_gate_queries: dict[str, Any] = {}
        for query in queries:
            fixed_exact = fixed_oracle(
                docs,
                query,
                stats,
                vector_metric,
            )
            first = quantized_vector_upper_gate_executor(
                quantized_index,
                query,
                stats,
                vector_metric,
            )
            quantized_gate_latencies.append(first.elapsed_ms)
            candidate = quantized_vector_bound_candidate(first)
            metric = quality_metrics(fixed_exact, candidate)
            quantized_gate_metrics.append(metric)
            quantized_gate_results.append(first)
            quantized_gate_queries[query.name] = {
                'quality': metric,
                'executor': quantized_vector_bound_payload(first),
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = quantized_vector_upper_gate_executor(
                    quantized_index,
                    query,
                    stats,
                    vector_metric,
                )
                quantized_gate_latencies.append(repeat_result.elapsed_ms)
        quantized_gate_payload = {
            'query': summarize_latencies(quantized_gate_latencies),
            'quality': aggregate_quality(quantized_gate_metrics),
            'executor': aggregate_quantized_vector_bound_executor(
                quantized_gate_results,
            ),
            'certification': aggregate_quantized_vector_bound_certification(
                quantized_gate_results,
                quantized_gate_metrics,
            ),
            'metadata': {
                'levels': quantized_index.levels,
                'dimensions': quantized_index.dimensions,
                'records': len(quantized_index.records),
                'build_ms': quantized_index.build_ms,
                'bound_source': 'scalar_quantization_upper_gate',
                'normalization': 'fixed_monotonic',
                'code_bytes_per_record': (
                    quantized_index.code_bytes_per_record
                ),
                'harness_code_bytes_per_record': (
                    quantized_index.harness_code_bytes_per_record
                ),
                'full_vector_bytes_per_record': (
                    quantized_index.full_vector_bytes_per_record
                ),
                'estimated_code_bytes': (
                    quantized_index.code_bytes_per_record *
                    len(quantized_index.records)
                ),
                'estimated_harness_code_bytes': (
                    quantized_index.harness_code_bytes_per_record *
                    len(quantized_index.records)
                ),
                'estimated_full_vector_bytes': (
                    quantized_index.full_vector_bytes_per_record *
                    len(quantized_index.records)
                ),
            },
            'queries': quantized_gate_queries,
        }

    packed_quantized_gate_payload = None
    if include_packed_quantized_vector_gate_executor:
        quantized_index = build_scalar_quantized_vector_index(
            docs,
            quantized_vector_levels,
        )
        packed_gate_latencies: list[float] = []
        packed_gate_metrics: list[dict[str, Any]] = []
        packed_gate_results: list[QuantizedVectorBoundResult] = []
        packed_gate_queries: dict[str, Any] = {}
        for query in queries:
            fixed_exact = fixed_oracle(
                docs,
                query,
                stats,
                vector_metric,
            )
            first = packed_quantized_vector_upper_gate_executor(
                quantized_index,
                query,
                stats,
                vector_metric,
            )
            packed_gate_latencies.append(first.elapsed_ms)
            candidate = quantized_vector_bound_candidate(first)
            metric = quality_metrics(fixed_exact, candidate)
            packed_gate_metrics.append(metric)
            packed_gate_results.append(first)
            packed_gate_queries[query.name] = {
                'quality': metric,
                'executor': quantized_vector_bound_payload(first),
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = packed_quantized_vector_upper_gate_executor(
                    quantized_index,
                    query,
                    stats,
                    vector_metric,
                )
                packed_gate_latencies.append(repeat_result.elapsed_ms)
        packed_quantized_gate_payload = {
            'query': summarize_latencies(packed_gate_latencies),
            'quality': aggregate_quality(packed_gate_metrics),
            'executor': aggregate_quantized_vector_bound_executor(
                packed_gate_results,
            ),
            'certification': aggregate_quantized_vector_bound_certification(
                packed_gate_results,
                packed_gate_metrics,
            ),
            'metadata': {
                'levels': quantized_index.levels,
                'dimensions': quantized_index.dimensions,
                'records': len(quantized_index.records),
                'build_ms': quantized_index.build_ms,
                'bound_source': 'packed_scalar_quantization_upper_gate',
                'normalization': 'fixed_monotonic',
                'code_bytes_per_record': (
                    quantized_index.code_bytes_per_record
                ),
                'harness_code_bytes_per_record': (
                    quantized_index.harness_code_bytes_per_record
                ),
                'full_vector_bytes_per_record': (
                    quantized_index.full_vector_bytes_per_record
                ),
                'estimated_code_bytes': (
                    quantized_index.code_bytes_per_record *
                    len(quantized_index.records)
                ),
                'estimated_harness_code_bytes': (
                    quantized_index.harness_code_bytes_per_record *
                    len(quantized_index.records)
                ),
                'estimated_full_vector_bytes': (
                    quantized_index.full_vector_bytes_per_record *
                    len(quantized_index.records)
                ),
            },
            'queries': packed_gate_queries,
        }

    generation_packed_gate_payload = None
    if include_generation_packed_quantized_vector_gate_executor:
        delta_count = min(max(generation_delta_docs, 0), max(len(docs) - 1, 0))
        if delta_count > 0:
            base_docs = docs[:-delta_count]
            delta_docs = docs[-delta_count:]
        else:
            base_docs = docs
            delta_docs = []
        generation = build_quantized_vector_generation(
            base_docs,
            delta_docs,
            levels=quantized_vector_levels,
            generation_id=1,
        )
        generation_latencies: list[float] = []
        generation_metrics: list[dict[str, Any]] = []
        generation_results: list[QuantizedVectorBoundResult] = []
        generation_queries: dict[str, Any] = {}
        for query in queries:
            fixed_exact = fixed_oracle(
                docs,
                query,
                stats,
                vector_metric,
            )
            first = generation_packed_quantized_vector_upper_gate_executor(
                generation,
                query,
                stats,
                vector_metric,
            )
            generation_latencies.append(first.elapsed_ms)
            candidate = quantized_vector_bound_candidate(first)
            metric = quality_metrics(fixed_exact, candidate)
            generation_metrics.append(metric)
            generation_results.append(first)
            generation_queries[query.name] = {
                'quality': metric,
                'executor': quantized_vector_bound_payload(first),
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = (
                    generation_packed_quantized_vector_upper_gate_executor(
                        generation,
                        query,
                        stats,
                        vector_metric,
                    )
                )
                generation_latencies.append(repeat_result.elapsed_ms)
        base_index = generation.base_index
        compacted_generation = compact_quantized_vector_generation(generation)
        compacted_index = compacted_generation.base_index
        generation_packed_gate_payload = {
            'query': summarize_latencies(generation_latencies),
            'quality': aggregate_quality(generation_metrics),
            'executor': aggregate_quantized_vector_bound_executor(
                generation_results,
            ),
            'certification': aggregate_quantized_vector_bound_certification(
                generation_results,
                generation_metrics,
            ),
            'metadata': {
                'generation_id': generation.generation_id,
                'levels': base_index.levels,
                'dimensions': base_index.dimensions,
                'base_records': len(base_index.records),
                'delta_records': len(generation.delta_docs),
                'deleted_base_records': len(generation.deleted_doc_ids),
                'build_ms': generation.build_ms,
                'base_build_ms': base_index.build_ms,
                'compaction_build_ms': compacted_generation.build_ms,
                'compacted_generation_id': (
                    compacted_generation.generation_id
                ),
                'compacted_base_records': len(compacted_index.records),
                'compacted_delta_records': len(
                    compacted_generation.delta_docs
                ),
                'compacted_deleted_base_records': len(
                    compacted_generation.deleted_doc_ids
                ),
                'bound_source': (
                    'generation_packed_scalar_quantization_upper_gate'
                ),
                'normalization': 'fixed_monotonic',
                'code_bytes_per_record': base_index.code_bytes_per_record,
                'harness_code_bytes_per_record': (
                    base_index.harness_code_bytes_per_record
                ),
                'full_vector_bytes_per_record': (
                    base_index.full_vector_bytes_per_record
                ),
                'estimated_code_bytes': (
                    base_index.code_bytes_per_record *
                    len(base_index.records)
                ),
                'estimated_delta_full_vector_bytes': (
                    base_index.full_vector_bytes_per_record *
                    len(generation.delta_docs)
                ),
            },
            'queries': generation_queries,
        }

    internal_payload = None
    if include_internal_fusion:
        internal_latencies: list[float] = []
        internal_metrics: list[dict[str, Any]] = []
        executor_metrics: list[dict[str, Any]] = []
        internal_queries: dict[str, Any] = {}
        for query in queries:
            exact = exact_results[query.name]
            first = internal_fusion_exact(
                docs,
                query,
                stats,
                vector_metric,
            )
            internal_latencies.append(first.elapsed_ms)
            candidate = internal_fusion_candidate(first)
            metric = quality_metrics(exact, candidate)
            internal_metrics.append(metric)
            executor = internal_executor_payload(first)
            executor_metrics.append(executor)
            internal_queries[query.name] = {
                'quality': metric,
                'executor': executor,
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = internal_fusion_exact(
                    docs,
                    query,
                    stats,
                    vector_metric,
                )
                internal_latencies.append(repeat_result.elapsed_ms)
        internal_payload = {
            'query': summarize_latencies(internal_latencies),
            'quality': aggregate_quality(internal_metrics),
            'executor': aggregate_executor(executor_metrics),
            'queries': internal_queries,
        }

    buffered_payload = None
    if include_buffered_internal_fusion:
        buffered_latencies: list[float] = []
        buffered_metrics: list[dict[str, Any]] = []
        executor_metrics: list[dict[str, Any]] = []
        buffered_queries: dict[str, Any] = {}
        for query in queries:
            exact = exact_results[query.name]
            first = internal_fusion_buffered(
                docs,
                query,
                stats,
                vector_metric,
                buffered_workspace_budget_bytes,
            )
            buffered_latencies.append(first.elapsed_ms)
            candidate = internal_fusion_candidate(first)
            metric = quality_metrics(exact, candidate)
            buffered_metrics.append(metric)
            executor = internal_executor_payload(first)
            executor_metrics.append(executor)
            buffered_queries[query.name] = {
                'quality': metric,
                'executor': executor,
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = internal_fusion_buffered(
                    docs,
                    query,
                    stats,
                    vector_metric,
                    buffered_workspace_budget_bytes,
                )
                buffered_latencies.append(repeat_result.elapsed_ms)
        buffered_payload = {
            'query': summarize_latencies(buffered_latencies),
            'quality': aggregate_quality(buffered_metrics),
            'executor': aggregate_executor(executor_metrics),
            'queries': buffered_queries,
        }

    fixed_payload = None
    if include_fixed_internal_fusion:
        fixed_latencies: list[float] = []
        fixed_metrics: list[dict[str, Any]] = []
        executor_metrics: list[dict[str, Any]] = []
        fixed_queries: dict[str, Any] = {}
        for query in queries:
            exact = exact_results[query.name]
            first = internal_fusion_fixed(
                docs,
                query,
                stats,
                vector_metric,
            )
            fixed_latencies.append(first.elapsed_ms)
            candidate = internal_fusion_candidate(first)
            metric = quality_metrics(exact, candidate)
            fixed_metrics.append(metric)
            executor = internal_executor_payload(first)
            executor_metrics.append(executor)
            fixed_queries[query.name] = {
                'quality': metric,
                'executor': executor,
                'hits': [hit_to_dict(hit) for hit in first.hits],
            }
            for _ in range(max(repeats - 1, 0)):
                repeat_result = internal_fusion_fixed(
                    docs,
                    query,
                    stats,
                    vector_metric,
                )
                fixed_latencies.append(repeat_result.elapsed_ms)
        fixed_payload = {
            'query': summarize_latencies(fixed_latencies),
            'quality': aggregate_quality(fixed_metrics),
            'executor': aggregate_executor(executor_metrics),
            'queries': fixed_queries,
            'normalization': {
                'bm25': 'score/(score+pivot)',
                'bm25_pivot': DEFAULT_BM25_FIXED_PIVOT,
                'vector_cosine': '(cosine+1)/2',
                'vector_l2': '1/(1+distance)',
                'vector_ip': 'logistic(inner_product)',
            },
        }

    exact_queries = {
        query_name: {
            'hits': [hit_to_dict(hit) for hit in result.hits],
            'all_hit_count': len(result.all_hits),
        }
        for query_name, result in exact_results.items()
    }
    payload = {
        'build': {
            'oracle_prepare_ms': build_ms,
            'index_bytes': None,
        },
        'oracle': {
            'query': summarize_latencies(exact_latencies),
            'queries': exact_queries,
        },
        'candidate_windows': candidate_payload,
    }
    if adaptive_payload is not None:
        payload['adaptive_window'] = adaptive_payload
    if stable_adaptive_payload is not None:
        payload['stable_adaptive_window'] = stable_adaptive_payload
    if bound_adaptive_payload is not None:
        payload['bound_adaptive_window'] = bound_adaptive_payload
    if block_bound_payload is not None:
        payload['block_bound_executor'] = block_bound_payload
    if fixed_block_payload is not None:
        payload['fixed_block_bound_executor'] = fixed_block_payload
    if quantized_vector_payload is not None:
        payload['quantized_vector_bound_executor'] = quantized_vector_payload
    if quantized_gate_payload is not None:
        payload['quantized_vector_gate_executor'] = quantized_gate_payload
    if packed_quantized_gate_payload is not None:
        payload['packed_quantized_vector_gate_executor'] = (
            packed_quantized_gate_payload
        )
    if generation_packed_gate_payload is not None:
        payload['generation_packed_quantized_vector_gate_executor'] = (
            generation_packed_gate_payload
        )
    if internal_payload is not None:
        payload['internal_fusion'] = internal_payload
    if buffered_payload is not None:
        payload['internal_fusion_buffered'] = buffered_payload
    if fixed_payload is not None:
        payload['internal_fusion_fixed'] = fixed_payload
    return payload


def dataset_payload(
    docs: list[Document],
    queries: list[QuerySpec],
    dataset_name: str,
    vector_metric: str,
) -> dict[str, Any]:
    active = active_documents(docs)
    categories = sorted({doc.category for doc in docs})
    years = [doc.year for doc in docs]
    return {
        'name': dataset_name,
        'documents': len(docs),
        'active_documents': len(active),
        'deleted_documents': len(docs) - len(active),
        'queries': len(queries),
        'vector_dim': len(docs[0].vector) if docs else 0,
        'vector_metric': vector_metric,
        'has_filters': any(
            query.year_start is not None or
            query.year_end is not None or
            query.category is not None
            for query in queries
        ),
        'has_lexical_queries': any(
            has_lexical_component(query)
            for query in queries
        ),
        'has_vector_queries': any(
            has_vector_component(query)
            for query in queries
        ),
        'has_qrels': False,
        'categories': categories,
        'year_min': min(years) if years else None,
        'year_max': max(years) if years else None,
    }


def trim_benchmark_detail(payload: dict[str, Any]) -> dict[str, Any]:
    oracle_section = payload.get('oracle')
    if isinstance(oracle_section, dict):
        oracle_section.pop('queries', None)

    internal = payload.get('internal_fusion')
    if isinstance(internal, dict):
        internal.pop('queries', None)

    buffered = payload.get('internal_fusion_buffered')
    if isinstance(buffered, dict):
        buffered.pop('queries', None)

    adaptive = payload.get('adaptive_window')
    if isinstance(adaptive, dict):
        adaptive.pop('queries', None)

    stable_adaptive = payload.get('stable_adaptive_window')
    if isinstance(stable_adaptive, dict):
        stable_adaptive.pop('queries', None)

    bound_adaptive = payload.get('bound_adaptive_window')
    if isinstance(bound_adaptive, dict):
        bound_adaptive.pop('queries', None)

    block_bound = payload.get('block_bound_executor')
    if isinstance(block_bound, dict):
        block_bound.pop('queries', None)

    fixed_block = payload.get('fixed_block_bound_executor')
    if isinstance(fixed_block, dict):
        fixed_block.pop('queries', None)

    quantized_vector = payload.get('quantized_vector_bound_executor')
    if isinstance(quantized_vector, dict):
        quantized_vector.pop('queries', None)

    quantized_gate = payload.get('quantized_vector_gate_executor')
    if isinstance(quantized_gate, dict):
        quantized_gate.pop('queries', None)

    packed_quantized_gate = payload.get(
        'packed_quantized_vector_gate_executor'
    )
    if isinstance(packed_quantized_gate, dict):
        packed_quantized_gate.pop('queries', None)

    generation_packed_gate = payload.get(
        'generation_packed_quantized_vector_gate_executor'
    )
    if isinstance(generation_packed_gate, dict):
        generation_packed_gate.pop('queries', None)

    fixed = payload.get('internal_fusion_fixed')
    if isinstance(fixed, dict):
        fixed.pop('queries', None)

    windows = payload.get('candidate_windows')
    if isinstance(windows, dict):
        for window in windows.values():
            if isinstance(window, dict):
                window.pop('queries', None)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the BM25v exact oracle and candidate-window harness.'
    )
    parser.add_argument(
        '--dataset-mode',
        default='synthetic',
        choices=[
            'synthetic',
            'beir',
            'sql-slice',
            'fixture-jsonl',
            'vector-source',
        ],
        help='Use synthetic, BEIR, SQL, JSONL, or direct vector source data.',
    )
    parser.add_argument(
        '--vector-metric',
        default=AUTO_VECTOR_METRIC,
        choices=[AUTO_VECTOR_METRIC, *sorted(VALID_VECTOR_METRICS)],
        help='Vector metric for fusion and exact ranking. fixture-jsonl can auto-detect it from metadata.',
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=DEFAULT_FIXTURE_DIR / 'docs.jsonl',
        help='Document fixture JSONL used when --dataset-mode=fixture-jsonl.',
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=DEFAULT_FIXTURE_DIR / 'queries.jsonl',
        help='Query fixture JSONL used when --dataset-mode=fixture-jsonl.',
    )
    parser.add_argument(
        '--source-name',
        default='',
        help='Dataset name for --dataset-mode=vector-source.',
    )
    parser.add_argument(
        '--base-file',
        type=Path,
        help='Base/document vector source for --dataset-mode=vector-source.',
    )
    parser.add_argument(
        '--query-file',
        type=Path,
        help='Query vector source for --dataset-mode=vector-source.',
    )
    parser.add_argument(
        '--base-format',
        default=vector_sources.AUTO_FILE_FORMAT,
        choices=vector_sources.VALID_FILE_FORMATS,
        help='Input format for --base-file.',
    )
    parser.add_argument(
        '--query-format',
        default=vector_sources.AUTO_FILE_FORMAT,
        choices=vector_sources.VALID_FILE_FORMATS,
        help='Input format for --query-file.',
    )
    parser.add_argument(
        '--hdf5-base-key',
        default=vector_sources.HDF5_BASE_KEY,
        help='Dataset key inside HDF5 used for document vectors.',
    )
    parser.add_argument(
        '--hdf5-query-key',
        default=vector_sources.HDF5_QUERY_KEY,
        help='Dataset key inside HDF5 used for query vectors.',
    )
    parser.add_argument(
        '--beir-dir',
        type=Path,
        default=DEFAULT_BEIR_DIR,
        help='Directory containing BEIR dataset subdirectories.',
    )
    parser.add_argument(
        '--beir-dataset',
        default=DEFAULT_BEIR_DATASET,
        help='BEIR dataset name used when --dataset-mode=beir.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=DEFAULT_QUERY_LIMIT,
        help='Maximum BEIR queries or SQL-slice sampled queries to load.',
    )
    parser.add_argument(
        '--sql-dsn',
        default=DEFAULT_SQL_DSN,
        help='Source PostgreSQL DSN used when --dataset-mode=sql-slice.',
    )
    parser.add_argument(
        '--sql-query',
        default='',
        help=(
            'Source SQL for sql-slice mode. It must return doc_id or id, '
            'title, body or abstract, and vector columns. year and category '
            'are optional.'
        ),
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=DEFAULT_DOCS,
        help='Synthetic document count or BEIR document limit.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=DEFAULT_TOP_K,
        help='Top-k for all generated queries.',
    )
    parser.add_argument(
        '--candidate-ks',
        default=DEFAULT_CANDIDATE_KS,
        help='Comma-separated candidate window sizes to test.',
    )
    parser.add_argument(
        '--repeats',
        type=int,
        default=DEFAULT_REPEATS,
        help='Repeated timing runs per query.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help='Seed for deterministic generated rows.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    parser.add_argument(
        '--output-detail',
        default=DEFAULT_OUTPUT_DETAIL,
        choices=VALID_OUTPUT_DETAILS,
        help='Use summary to omit per-query hits from the JSON output.',
    )
    parser.add_argument(
        '--include-internal-fusion',
        action='store_true',
        help='Measure the Phase 1 exact internal-fusion prototype.',
    )
    parser.add_argument(
        '--include-buffered-internal-fusion',
        action='store_true',
        help='Measure exact internal fusion with buffered raw scores.',
    )
    parser.add_argument(
        '--buffered-workspace-budget-bytes',
        type=int,
        default=None,
        help='Optional advisory workspace budget for buffered internal fusion.',
    )
    parser.add_argument(
        '--include-adaptive-window',
        action='store_true',
        help='Measure an oracle-guided adaptive candidate-window prototype.',
    )
    parser.add_argument(
        '--include-stable-adaptive-window',
        action='store_true',
        help='Measure a stable-top-k adaptive candidate-window prototype.',
    )
    parser.add_argument(
        '--include-bound-adaptive-window',
        action='store_true',
        help='Measure a source-frontier-bound adaptive window prototype.',
    )
    parser.add_argument(
        '--include-block-bound-executor',
        action='store_true',
        help='Measure a block-bound certified executor prototype.',
    )
    parser.add_argument(
        '--include-fixed-block-bound-executor',
        action='store_true',
        help='Measure a fixed-normalization block metadata executor.',
    )
    parser.add_argument(
        '--include-quantized-vector-bound-executor',
        action='store_true',
        help='Measure scalar-quantized L2 vector error-bound pruning.',
    )
    parser.add_argument(
        '--include-quantized-vector-gate-executor',
        action='store_true',
        help='Measure no-sort scalar-quantized L2 upper-gate pruning.',
    )
    parser.add_argument(
        '--include-packed-quantized-vector-gate-executor',
        action='store_true',
        help='Measure packed-code scalar-quantized L2 upper-gate pruning.',
    )
    parser.add_argument(
        '--include-generation-packed-quantized-vector-gate-executor',
        action='store_true',
        help=(
            'Measure immutable-generation packed-code upper-gate pruning '
            'plus an exact delta tail.'
        ),
    )
    parser.add_argument(
        '--adaptive-initial-k',
        type=int,
        default=DEFAULT_ADAPTIVE_INITIAL_K,
        help='Initial candidate_k for oracle-guided adaptive windows.',
    )
    parser.add_argument(
        '--adaptive-max-k',
        type=int,
        default=DEFAULT_ADAPTIVE_MAX_K,
        help='Maximum candidate_k for oracle-guided adaptive windows.',
    )
    parser.add_argument(
        '--adaptive-growth-factor',
        type=float,
        default=DEFAULT_ADAPTIVE_GROWTH,
        help='Candidate window multiplier for each adaptive expansion.',
    )
    parser.add_argument(
        '--adaptive-stable-rounds',
        type=int,
        default=DEFAULT_ADAPTIVE_STABLE_ROUNDS,
        help='Stable top-k rounds required by stable adaptive windows.',
    )
    parser.add_argument(
        '--block-size',
        type=int,
        default=DEFAULT_BLOCK_SIZE,
        help='Filtered-row block size for block-bound executor runs.',
    )
    parser.add_argument(
        '--block-vector-bound-mode',
        default=DEFAULT_BLOCK_VECTOR_BOUND_MODE,
        choices=VALID_BLOCK_VECTOR_BOUND_MODES,
        help='Vector bound source used by fixed block-bound executor.',
    )
    parser.add_argument(
        '--block-vector-cell-count',
        type=int,
        default=DEFAULT_BLOCK_VECTOR_CELL_COUNT,
        help='L2 cells per block when --block-vector-bound-mode=l2-cells.',
    )
    parser.add_argument(
        '--block-vector-pivot-count',
        type=int,
        default=DEFAULT_BLOCK_VECTOR_PIVOT_COUNT,
        help=(
            'Global L2 pivots when '
            '--block-vector-bound-mode=l2-pivot-ranges.'
        ),
    )
    parser.add_argument(
        '--block-vector-subvector-count',
        type=int,
        default=DEFAULT_BLOCK_VECTOR_SUBVECTOR_COUNT,
        help=(
            'Subspace balls per block when '
            '--block-vector-bound-mode=l2-subvector-balls.'
        ),
    )
    parser.add_argument(
        '--block-partition-mode',
        default=DEFAULT_BLOCK_PARTITION_MODE,
        choices=VALID_BLOCK_PARTITION_MODES,
        help='Document partitioning strategy for fixed block metadata.',
    )
    parser.add_argument(
        '--quantized-vector-levels',
        type=int,
        default=DEFAULT_QUANTIZED_VECTOR_LEVELS,
        help='Scalar quantization levels for vector error-bound pruning.',
    )
    parser.add_argument(
        '--generation-delta-docs',
        type=int,
        default=DEFAULT_GENERATION_DELTA_DOCS,
        help=(
            'Tail documents modeled as exact delta records when measuring '
            'the generation packed-code executor.'
        ),
    )
    parser.add_argument(
        '--include-fixed-internal-fusion',
        action='store_true',
        help='Measure the one-pass fixed-normalization fusion prototype.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate_ks = parse_candidate_ks(args.candidate_ks)
    workspace_budget = args.buffered_workspace_budget_bytes
    if workspace_budget is not None and workspace_budget < 0:
        workspace_budget = None
    docs, queries, dataset_name, vector_metric = load_dataset_from_args(args)
    benchmark = run_benchmark(
        docs,
        queries,
        candidate_ks,
        args.repeats,
        vector_metric,
        include_internal_fusion=args.include_internal_fusion,
        include_buffered_internal_fusion=(
            args.include_buffered_internal_fusion
        ),
        include_fixed_internal_fusion=args.include_fixed_internal_fusion,
        buffered_workspace_budget_bytes=workspace_budget,
        include_adaptive_window=args.include_adaptive_window,
        include_stable_adaptive_window=args.include_stable_adaptive_window,
        include_bound_adaptive_window=args.include_bound_adaptive_window,
        include_block_bound_executor=args.include_block_bound_executor,
        include_fixed_block_bound_executor=(
            args.include_fixed_block_bound_executor
        ),
        include_quantized_vector_bound_executor=(
            args.include_quantized_vector_bound_executor
        ),
        include_quantized_vector_gate_executor=(
            args.include_quantized_vector_gate_executor
        ),
        include_packed_quantized_vector_gate_executor=(
            args.include_packed_quantized_vector_gate_executor
        ),
        include_generation_packed_quantized_vector_gate_executor=(
            args.include_generation_packed_quantized_vector_gate_executor
        ),
        adaptive_initial_k=args.adaptive_initial_k,
        adaptive_max_k=args.adaptive_max_k,
        adaptive_growth_factor=args.adaptive_growth_factor,
        adaptive_stable_rounds=args.adaptive_stable_rounds,
        block_size=args.block_size,
        block_vector_bound_mode=args.block_vector_bound_mode,
        block_vector_cell_count=args.block_vector_cell_count,
        block_vector_pivot_count=args.block_vector_pivot_count,
        block_vector_subvector_count=args.block_vector_subvector_count,
        block_partition_mode=args.block_partition_mode,
        quantized_vector_levels=args.quantized_vector_levels,
        generation_delta_docs=args.generation_delta_docs,
    )
    engine_version = (
        'phase4'
        if args.include_generation_packed_quantized_vector_gate_executor
        else
        'phase3'
        if (
            args.include_block_bound_executor or
            args.include_fixed_block_bound_executor or
            args.include_quantized_vector_bound_executor or
            args.include_quantized_vector_gate_executor or
            args.include_packed_quantized_vector_gate_executor
        )
        else 'phase2'
        if (
            args.include_adaptive_window or
            args.include_stable_adaptive_window or
            args.include_bound_adaptive_window
        )
        else 'phase1'
        if (
            args.include_internal_fusion or
            args.include_buffered_internal_fusion or
            args.include_fixed_internal_fusion
        )
        else 'phase0'
    )

    payload = {
        'run_id': str(uuid.uuid4()),
        'git_commit': run_git(['rev-parse', 'HEAD']),
        'branch': run_git(['branch', '--show-current']),
        'started_at': datetime.now(timezone.utc).isoformat(),
        'host': platform.node(),
        'platform': platform.platform(),
        'python': platform.python_version(),
        'postgres_version': None,
        'dataset': dataset_payload(docs, queries, dataset_name, vector_metric),
        'engine': {
            'name': 'bm25v_oracle_python',
            'version': engine_version,
            'parameters': {
                'bm25_method': 'lucene_like',
                'k1': 1.5,
                'b': 0.75,
                'fusion': 'weighted_minmax_score',
                'candidate_ks': candidate_ks,
                'repeats': args.repeats,
                'seed': args.seed,
                'vector_metric': vector_metric,
                'buffered_record_bytes': BM25V_BUFFERED_RECORD_BYTES,
                'topk_heap_entry_bytes': BM25V_TOPK_HEAP_ENTRY_BYTES,
                'buffered_workspace_budget_bytes': workspace_budget,
                'include_adaptive_window': args.include_adaptive_window,
                'include_stable_adaptive_window': (
                    args.include_stable_adaptive_window
                ),
                'include_bound_adaptive_window': (
                    args.include_bound_adaptive_window
                ),
                'include_block_bound_executor': (
                    args.include_block_bound_executor
                ),
                'include_fixed_block_bound_executor': (
                    args.include_fixed_block_bound_executor
                ),
                'include_quantized_vector_bound_executor': (
                    args.include_quantized_vector_bound_executor
                ),
                'include_quantized_vector_gate_executor': (
                    args.include_quantized_vector_gate_executor
                ),
                'include_packed_quantized_vector_gate_executor': (
                    args.include_packed_quantized_vector_gate_executor
                ),
                'include_generation_packed_quantized_vector_gate_executor': (
                    args.include_generation_packed_quantized_vector_gate_executor
                ),
                'adaptive_initial_k': args.adaptive_initial_k,
                'adaptive_max_k': args.adaptive_max_k,
                'adaptive_growth_factor': args.adaptive_growth_factor,
                'adaptive_stable_rounds': args.adaptive_stable_rounds,
                'block_size': args.block_size,
                'block_vector_bound_mode': args.block_vector_bound_mode,
                'block_vector_cell_count': args.block_vector_cell_count,
                'block_vector_pivot_count': args.block_vector_pivot_count,
                'block_vector_subvector_count': (
                    args.block_vector_subvector_count
                ),
                'block_partition_mode': args.block_partition_mode,
                'quantized_vector_levels': args.quantized_vector_levels,
                'generation_delta_docs': args.generation_delta_docs,
                'include_internal_fusion': args.include_internal_fusion,
                'include_buffered_internal_fusion': (
                    args.include_buffered_internal_fusion
                ),
                'include_fixed_internal_fusion': (
                    args.include_fixed_internal_fusion
                ),
            },
        },
        **benchmark,
    }
    if args.output_detail == 'summary':
        payload = trim_benchmark_detail(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + '\n', 'utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
