#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import struct
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_hivf_hybrid as hybrid
import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_pq_gate as pq
import bm25v_segment_format as segment_format
import numpy as np
import test_bm25v_postgres_diagnostic as pgdiag
import psycopg


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_segment_scan_bench.c'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-postgres-segment-current.json'
)
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_postgres_segment')
DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_segment_bench'
FIELD_TERM_COMPACT_BLOCK_ROWS = 16
FIELD_TERM_COMPACT_BLOCK_ROW_OPTIONS = (8, 16, 32, 64)
FIELD_TERM_COMPACT_POINTER_BYTE_OPTIONS = (2, 4, 8)
FIELD_TERM_COMPACT_MAX_STORAGE_RATIO = 3.0
FIELD_TERM_COMPACT_MAX_OVERREAD_RATIO = 1.0
FIELD_TERM_ROW_UPPER_PAYLOAD_BYTES = 16
FIELD_TERM_ROW_POINTER_BYTES = 4
FIELD_TERM_LABEL_HEADER_BYTES = 16


@dataclass(frozen=True)
class QueryVector:
    query_vector: tuple[float, ...]


@dataclass(frozen=True)
class ShardForestPayload:
    metadata: bytes
    record_order: list[int] | None
    summary: dict[str, Any] | None


@dataclass(frozen=True)
class VectorHivfShardForestCache:
    records: list[Any]
    dimensions: int
    shard_payloads: list[dict[str, Any]]
    shard_sizes: list[int]
    record_order: list[int]
    ordered_records: list[Any]
    node_rows: list[tuple[int, int]]
    stats: Any | None
    field_term_postings: dict[str, list[tuple[int, float]]] | None
    layout_metadata: dict[str, Any]
    lexical_upper_metadata: bytes
    lexical_row_metadata: bytes
    lexical_row_block_metadata: bytes
    field_term_block_metadata: bytes
    field_term_block_summary: dict[str, Any] | None
    field_term_block_stream_metadata: bytes
    field_term_block_stream_summary: dict[str, Any] | None
    tail_compact_metadata: bytes
    tail_aware_proof_metadata: bytes
    tail_vector_upper_metadata: bytes
    vector_pq_metadata: bytes
    vector_rq_affine_metadata: bytes
    vector_affine_quant_metadata: bytes
    vector_field_metadata: bytes
    full_vector_metadata: bytes


@dataclass(frozen=True)
class FusedDiagnosticPayload:
    node_bm25_upper: tuple[float, ...]
    row_scores: tuple[float, ...]
    query_terms: tuple[str, ...]
    field_names: tuple[str, ...]
    field_weights: tuple[float, ...]
    bm25_weight: float
    vector_weight: float
    expected_doc_ids: tuple[int, ...]
    upper_model: dict[str, Any]
    source_coverage: dict[str, Any] | None


@dataclass(frozen=True)
class NodeLexicalUpper:
    title_term_upper: dict[str, float]
    body_term_upper: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v SQL diagnostics against native scan.',
    )
    parser.add_argument(
        '--dataset-mode',
        choices=('synthetic', 'clustered-synthetic', 'fixture-jsonl'),
        default='synthetic',
        help=(
            'Use deterministic synthetic vectors, clustered synthetic vectors, '
            'or prepared fixture JSONL.'
        ),
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'docs.jsonl',
        help='Document fixture JSONL used with --dataset-mode=fixture-jsonl.',
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'queries.jsonl',
        help='Query fixture JSONL used with --dataset-mode=fixture-jsonl.',
    )
    parser.add_argument(
        '--admin-dsn',
        default=DEFAULT_ADMIN_DSN,
        help='PostgreSQL DSN used to create the isolated benchmark database.',
    )
    parser.add_argument(
        '--database',
        default=DEFAULT_DATABASE,
        help='Temporary database name. It is dropped and recreated.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=4096,
        help='Synthetic vector count, or fixture document limit.',
    )
    parser.add_argument(
        '--dimensions',
        type=int,
        default=64,
        help='Synthetic vector dimensions. Ignored for fixture JSONL.',
    )
    parser.add_argument(
        '--query-index',
        type=int,
        default=0,
        help='Zero-based fixture query index.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=5,
        help='Maximum fixture queries loaded before --query-index selection.',
    )
    parser.add_argument(
        '--levels',
        type=int,
        default=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        help='Scalar quantization levels for the segment.',
    )
    parser.add_argument(
        '--generation-delta-docs',
        type=int,
        default=0,
        help='Tail docs first modeled as delta records before compaction.',
    )
    parser.add_argument(
        '--segment-partition-mode',
        choices=('sequential', 'l2-clustered'),
        default='sequential',
        help='Physical document ordering used before segment serialization.',
    )
    parser.add_argument(
        '--segment-block-size',
        type=int,
        default=segment_format.DEFAULT_BLOCK_SIZE,
        help='Block size used for segment block metadata.',
    )
    parser.add_argument(
        '--shard-forest-metadata',
        action='store_true',
        help=(
            'Attach deterministic shard-forest metadata so SQL diagnostics '
            'can validate layout metadata through file, bytea, and index '
            'relation paths.'
        ),
    )
    parser.add_argument(
        '--shard-forest-source',
        choices=(
            'diagnostic-halves',
            'vector-hivf',
            'field-term-family-hivf',
        ),
        default='diagnostic-halves',
        help=(
            'Shard-forest layout source used when --shard-forest-metadata is '
            'enabled. diagnostic-halves keeps the original two-shard smoke '
            'layout; vector-hivf builds query-independent vector shards from '
            'a top-level hIVF partition and stores records in shard order; '
            'field-term-family-hivf builds static lexical shards with nested '
            'vector hIVF trees.'
        ),
    )
    parser.add_argument(
        '--shard-selector-config',
        type=hivf.parse_config,
        default=hivf.parse_config('8x1x1'),
        help=(
            'Top-level hIVF config used by --shard-forest-source=vector-hivf '
            'to choose generation shards.'
        ),
    )
    parser.add_argument(
        '--shard-hivf-config',
        type=hivf.parse_config,
        default=hivf.parse_config('4x2x32'),
        help=(
            'Per-shard hIVF config embedded into vector-hivf shard metadata.'
        ),
    )
    parser.add_argument(
        '--shard-forest-iterations',
        type=int,
        default=1,
        help='Lloyd refinement iterations for vector-hivf shard metadata.',
    )
    parser.add_argument(
        '--shard-hivf-qbox',
        action='store_true',
        help=(
            'Attach quantized-box metadata to per-shard hIVF trees. This is a '
            'diagnostic selector-bound option and is not the default path.'
        ),
    )
    parser.add_argument(
        '--index-query-label-scheduler',
        action='store_true',
        help=(
            'Use query field/term labels to prioritize matching shard labels '
            'in the index-relation path. Final candidate semantics remain L2.'
        ),
    )
    parser.add_argument(
        '--index-fused-diagnostic',
        action='store_true',
        help=(
            'Run the PostgreSQL index-relation fused-frontier diagnostic. '
            'The benchmark supplies exact row scores and query-local BM25 '
            'node upper bounds; this is a storage-path bridge, not the final '
            'BM25v product API.'
        ),
    )
    parser.add_argument(
        '--index-source-union-diagnostic',
        action='store_true',
        help=(
            'Run the PostgreSQL index-relation source-union diagnostic over '
            'generation-owned BM25VR2 lexical rows and BM25VP1 vector PQ '
            'metadata. This is the current BM25v bridge benchmark, not the '
            'default L2 path.'
        ),
    )
    parser.add_argument(
        '--index-source-union-public-wrapper',
        action='store_true',
        help=(
            'Also run psql_bm25s_bm25v_query/explain over the same '
            'generation-owned Source-Union V0 metadata.'
        ),
    )
    parser.add_argument(
        '--index-source-union-metadata-profile',
        choices=('diagnostic', 'product'),
        default='diagnostic',
        help=(
            'diagnostic emits all source-union research sections; product '
            'keeps only Source-Union V0 runtime sections.'
        ),
    )
    parser.add_argument(
        '--index-source-union-pq-subvectors',
        type=int,
        default=16,
        help='Subvector count for BM25VP1 source-union diagnostic metadata.',
    )
    parser.add_argument(
        '--index-source-union-pq-centroids',
        type=int,
        default=64,
        help='Centroids per subvector for BM25VP1 diagnostic metadata.',
    )
    parser.add_argument(
        '--index-source-union-pq-iterations',
        type=int,
        default=2,
        help='Lloyd iterations for BM25VP1 diagnostic metadata.',
    )
    parser.add_argument(
        '--index-source-union-full-vector-rerank',
        action='store_true',
        help=(
            'Attach BM25VV1 original float32 vectors and let source-union '
            'final scoring use full-vector L2 when the C bridge supports it.'
        ),
    )
    parser.add_argument(
        '--index-source-union-rq-affine',
        action='store_true',
        help=(
            'Attach BM25VP2 row-affine uint8 vector metadata for the '
            'source-aware RQ-affine diagnostic scheduler.'
        ),
    )
    parser.add_argument(
        '--index-source-union-affine-quant-bits',
        type=int,
        choices=(0, 4, 8),
        default=0,
        help=(
            'Attach BM25VQ1 generic affine-quantized vector metadata with '
            'the requested code width. 0 disables this section.'
        ),
    )
    parser.add_argument(
        '--index-source-union-initial-multiplier',
        type=float,
        default=1.0,
        help='Initial k multiplier for source-union source budgets.',
    )
    parser.add_argument(
        '--index-source-union-max-multiplier',
        type=float,
        default=16.0,
        help='Maximum k multiplier for source-union source budgets.',
    )
    parser.add_argument(
        '--index-source-union-growth',
        type=float,
        default=2.0,
        help='Growth factor for adaptive source-union source budgets.',
    )
    parser.add_argument(
        '--index-source-union-scheduler',
        choices=(
            'adaptive_stable',
            'lexical_biased_verify',
            'source_aware_verify',
            'source_aware_verify_tail_prefetch',
            'source_aware_verify_exact_eval',
            'source_aware_verify_half_vector',
            'source_aware_verify_tail_vector_upper',
            'source_aware_verify_scalar_bound',
            'source_aware_verify_rq_affine',
        ),
        default='adaptive_stable',
        help=(
            'Source-union scheduler diagnostic mode. adaptive_stable is the '
            'default stable-window path; lexical_biased_verify is an opt-in '
            'BM25-heavy prototype with vector verification; '
            'source_aware_verify uses a smaller lexical seed before the same '
            'verification and adaptive fallback path; '
            'source_aware_verify_exact_eval tests an exact-eval-heavy direct '
            'BM25 ladder prototype; '
            'source_aware_verify_half_vector starts verification with a 0.5x '
            'vector prefix before adaptive fallback; '
            'source_aware_verify_tail_prefetch disables BM25VC1 stream '
            'prewarm for A/B comparison; '
            'source_aware_verify_tail_vector_upper consumes BM25VU2 direct '
            'vector-upper rows only when its guard beats legacy range reads.'
        ),
    )
    parser.add_argument(
        '--index-source-union-stream-prefetch-row-cap',
        type=int,
        default=0,
        help=(
            'Optional BM25VC1 stream prefetch row cap override for '
            'source_aware_verify. Use 0 for the built-in dynamic cap.'
        ),
    )
    parser.add_argument(
        '--index-source-union-active-gather-only',
        action='store_true',
        help=(
            'Emit BM25VU4 active-gather metadata without the full BM25VU3 '
            'gather fallback. Correctness can still fall back to the static '
            'tail-vector-upper section, but VU3-specific page-read metrics are '
            'not available for that query.'
        ),
    )
    parser.add_argument(
        '--index-source-union-compact-proof-prefix-multiplier',
        type=float,
        default=0.0,
        help=(
            'Emit BM25VU5 compact proof metadata for the first ceil(k * '
            'multiplier) BM25 source-order rows. Use 0 to disable.'
        ),
    )
    parser.add_argument(
        '--index-fused-upper-mode',
        choices=(
            'row-exact',
            'term-exact',
            'term-centric-exact',
            'topn-residual',
            'family',
            'workload-exact-family',
            'half-workload-exact-family',
        ),
        default='row-exact',
        help=(
            'Lexical node-upper model used by --index-fused-diagnostic. '
            'row-exact preserves the existing oracle path. Other modes '
            'derive safe node upper bounds from generation lexical metadata.'
        ),
    )
    parser.add_argument(
        '--index-fused-family-buckets',
        type=int,
        default=hybrid.DEFAULT_TERM_FAMILY_BUCKETS,
        help=(
            'Family bucket count for family and workload-exact-family fused '
            'upper modes.'
        ),
    )
    parser.add_argument(
        '--index-fused-topn',
        type=int,
        default=64,
        help='Top-N terms per node and field for topn-residual fused upper.',
    )
    parser.add_argument(
        '--field-term-layout-mode',
        choices=(
            'adaptive',
            'fixed',
            'workload',
            'score-query',
            'value',
        ),
        default='adaptive',
        help=(
            'Field/term-family allocator used when '
            '--shard-forest-source=field-term-family-hivf.'
        ),
    )
    parser.add_argument(
        '--term-shards',
        type=int,
        default=256,
        help='Maximum static field/term-family shards.',
    )
    parser.add_argument(
        '--term-family-buckets',
        type=int,
        default=hybrid.DEFAULT_TERM_FAMILY_BUCKETS,
        help='Residual family buckets for fixed field/term-family layout.',
    )
    parser.add_argument(
        '--query-label-boost',
        type=float,
        default=8.0,
        help='Query-distribution boost for workload field/term layout.',
    )
    parser.add_argument(
        '--label-value-weight',
        type=float,
        default=2.0,
        help='Value allocator weight for generation-local field/term value.',
    )
    parser.add_argument(
        '--label-query-weight',
        type=float,
        default=8.0,
        help='Value allocator weight for workload query distribution.',
    )
    parser.add_argument(
        '--label-tightness-weight',
        type=float,
        default=2.0,
        help='Value allocator weight for label selectivity/tightness.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=10,
        help='Top-k gate target.',
    )
    parser.add_argument(
        '--warmup',
        type=int,
        default=2,
        help='Native scanner warmup iterations.',
    )
    parser.add_argument(
        '--repeats',
        type=int,
        default=5,
        help='Repeated timing runs.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=20260424,
        help='Deterministic synthetic vector seed.',
    )
    parser.add_argument(
        '--cc',
        default='cc',
        help='C compiler command for the native scanner.',
    )
    parser.add_argument(
        '--cflags',
        default='-O3 -std=c11 -Wall -Wextra -pedantic',
        help='Compiler flags used for the native scanner.',
    )
    parser.add_argument(
        '--build-dir',
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help='Directory for temporary native scanner artifacts.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the isolated database in place after the run.',
    )
    parser.add_argument(
        '--reuse-database',
        action='store_true',
        help=(
            'Reuse the benchmark database instead of dropping it before the '
            'run. The benchmark tables are recreated inside the database.'
        ),
    )
    parser.add_argument(
        '--keep-segment-dir',
        type=Path,
        default=None,
        help=(
            'Write segment artifacts into this directory and keep them after '
            'the run. This is intended for diagnostic analyzers.'
        ),
    )
    return parser.parse_args()


def run(args: list[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        args,
        cwd=cwd,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            'command failed with exit code '
            f'{completed.returncode}: {args!r}\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    return completed


def git_text(args: list[str]) -> str:
    try:
        completed = run(['git', *args])
    except (RuntimeError, FileNotFoundError):
        return ''
    return completed.stdout.strip()


def compile_native(args: argparse.Namespace, build_dir: Path) -> Path:
    binary = build_dir / 'bm25v_segment_scan_bench'
    build_dir.mkdir(parents=True, exist_ok=True)
    run(
        [
            args.cc,
            *args.cflags.split(),
            str(SOURCE),
            '-o',
            str(binary),
            '-lm',
        ]
    )
    return binary


def ensure_database(admin_dsn: str, database: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT 1 FROM pg_database WHERE datname = %s
                """,
                (database,),
            )
            if cur.fetchone() is None:
                cur.execute(
                    pgdiag.sql.SQL(
                        'CREATE DATABASE {} TEMPLATE template0'
                    ).format(pgdiag.quote_database_name(database))
                )


def make_documents(
    docs: int,
    dimensions: int,
    seed: int,
) -> list[oracle.Document]:
    if docs <= 0:
        raise ValueError('--docs must be positive')
    if dimensions <= 0:
        raise ValueError('--dimensions must be positive')

    documents: list[oracle.Document] = []
    for doc_id in range(1, docs + 1):
        vector = tuple(
            ((doc_id * 17 + dim * 31 + seed * 13) % 997) / 997.0
            for dim in range(dimensions)
        )
        documents.append(
            oracle.Document(doc_id, (), (), vector, 2024, 'segment-bench')
        )
    return documents


def make_clustered_documents(
    docs: int,
    dimensions: int,
    block_size: int,
) -> list[oracle.Document]:
    if docs <= 0:
        raise ValueError('--docs must be positive')
    if dimensions <= 0:
        raise ValueError('--dimensions must be positive')

    documents: list[oracle.Document] = []
    for doc_id in range(1, docs + 1):
        block_id = (doc_id - 1) // block_size
        within = (doc_id - 1) % block_size
        if block_id == 0:
            base = float(within % 7) / 100.0
        else:
            base = 1000.0 + float(block_id * 17) + float(within % 7)
        vector = tuple(
            base + (float(dim % 3) / 1000.0)
            for dim in range(dimensions)
        )
        documents.append(
            oracle.Document(doc_id, (), (), vector, 2024, 'clustered')
        )
    return documents


def make_query(dimensions: int, seed: int) -> tuple[float, ...]:
    return tuple(
        ((dim * 29 + seed * 7 + 11) % 997) / 997.0
        for dim in range(dimensions)
    )


def partition_documents(
    documents: list[oracle.Document],
    args: argparse.Namespace,
) -> list[oracle.Document]:
    if args.segment_partition_mode == 'sequential':
        return documents

    groups = oracle.partition_block_documents(
        documents,
        args.segment_block_size,
        args.segment_partition_mode,
    )
    return [doc for group in groups for doc in group]


def build_compacted_generation(
    documents: list[oracle.Document],
    args: argparse.Namespace,
) -> oracle.QuantizedVectorGeneration:
    delta_count = min(
        max(args.generation_delta_docs, 0),
        max(len(documents) - 1, 0),
    )
    if delta_count > 0:
        base_docs = documents[:-delta_count]
        delta_docs = documents[-delta_count:]
    else:
        base_docs = documents
        delta_docs = []
    generation = oracle.build_quantized_vector_generation(
        base_docs,
        delta_docs,
        levels=args.levels,
        generation_id=1,
    )
    return oracle.compact_quantized_vector_generation(generation)


def needs_generation_fusion_metadata(args: argparse.Namespace) -> bool:
    return bool(
        args.index_fused_diagnostic or args.index_source_union_diagnostic
    )


def source_union_metadata_profile(args: argparse.Namespace) -> str:
    profile = getattr(args, 'index_source_union_metadata_profile', 'diagnostic')
    if profile not in ('diagnostic', 'product'):
        raise ValueError(f'unsupported source-union metadata profile: {profile}')
    return profile


def emits_source_union_research_metadata(args: argparse.Namespace) -> bool:
    return source_union_metadata_profile(args) == 'diagnostic'


def emits_lexical_upper_metadata(args: argparse.Namespace) -> bool:
    return bool(
        args.index_fused_diagnostic or
        emits_source_union_research_metadata(args)
    )


def pack_vector_pq_for_records(
    records: list[oracle.QuantizedVectorRecord],
    args: argparse.Namespace,
) -> tuple[bytes, float]:
    pq_index = pq.build_pq_index(
        [record.doc for record in records],
        subvector_count=args.index_source_union_pq_subvectors,
        centroid_count=args.index_source_union_pq_centroids,
        iterations=args.index_source_union_pq_iterations,
        seed=args.seed,
    )
    payload = segment_format.pack_vector_pq_metadata(
        [subspace.centroids for subspace in pq_index.subspaces],
        np.ascontiguousarray(pq_index.codes),
    )
    return payload, pq_index.build_ms


def pack_full_vector_for_records(
    records: list[oracle.QuantizedVectorRecord],
) -> bytes:
    vectors = np.asarray(
        [record.doc.vector for record in records],
        dtype=np.float32,
    )
    return segment_format.pack_full_vector_metadata(vectors)


def pack_vector_rq_affine_for_records(
    records: list[oracle.QuantizedVectorRecord],
) -> bytes:
    vectors = np.asarray(
        [record.doc.vector for record in records],
        dtype=np.float32,
    )
    return segment_format.pack_vector_rq_affine_metadata(vectors)


def pack_vector_affine_quant_for_records(
    records: list[oracle.QuantizedVectorRecord],
    code_bits: int,
) -> bytes:
    vectors = np.asarray(
        [record.doc.vector for record in records],
        dtype=np.float32,
    )
    return segment_format.pack_vector_affine_quant_metadata(
        vectors,
        code_bits=code_bits,
    )


def optional_shard_forest_metadata(
    generation: oracle.QuantizedVectorGeneration,
    args: argparse.Namespace,
    workload_queries: list[oracle.QuerySpec] | None = None,
    score_query: oracle.QuerySpec | None = None,
    heap_tid_by_doc_id: dict[int, tuple[int, int]] | None = None,
) -> ShardForestPayload:
    if not args.shard_forest_metadata:
        return ShardForestPayload(b'', None, None)
    if len(generation.base_index.records) < 2:
        raise ValueError('--shard-forest-metadata requires at least 2 docs')
    if args.shard_forest_source == 'vector-hivf':
        return build_vector_hivf_shard_forest(
            generation,
            args,
            score_query,
            heap_tid_by_doc_id,
        )
    if args.shard_forest_source == 'field-term-family-hivf':
        return build_field_term_family_shard_forest(
            generation,
            args,
            workload_queries,
            score_query,
        )
    return ShardForestPayload(
        pgdiag.build_shard_forest_metadata(generation),
        None,
        {
            'source': 'diagnostic-halves',
            'shard_count': 2,
            'record_order': 'identity',
        },
    )


def field_term_query_labels(query: oracle.QuerySpec) -> list[str]:
    labels: list[str] = []
    tokens = tuple(dict.fromkeys(query.query_tokens))
    if query.title_weight > 0.0:
        labels.extend(f'title:{token}' for token in tokens)
    if query.body_weight > 0.0:
        labels.extend(f'body:{token}' for token in tokens)
    return labels


def field_term_query_active_rows(
    field_term_postings: dict[str, list[tuple[int, float]]],
    query: oracle.QuerySpec,
) -> set[int]:
    active_rows: set[int] = set()
    for label in set(field_term_query_labels(query)):
        for row_id, contribution in field_term_postings.get(label, ()):
            if contribution > 0.0:
                active_rows.add(int(row_id))
    return active_rows


def tail_vector_upper_scores_for_query(
    records: list[oracle.QuantizedVectorRecord],
    query: oracle.QuerySpec,
) -> list[float]:
    scores: list[float] = []
    for record in records:
        lower, _upper = oracle.quantized_l2_bounds(
            record,
            query.query_vector,
        )
        scores.append(
            query.vector_weight * oracle.fixed_vector_norm(lower, 'l2')
        )
    return scores


def build_shard_forest_from_partitions(
    generation: oracle.QuantizedVectorGeneration,
    partitions: list[tuple[str, list[oracle.Document]]],
    args: argparse.Namespace,
    layout_metadata: dict[str, Any],
    source: str,
    score_query: oracle.QuerySpec | None = None,
) -> ShardForestPayload:
    records = list(generation.base_index.records)
    dimensions = generation.base_index.dimensions
    doc_row_by_id = {
        int(record.doc.doc_id): row
        for row, record in enumerate(records)
    }
    record_by_doc_id = {
        int(record.doc.doc_id): record
        for record in records
    }
    record_order: list[int] = []
    shard_payloads: list[dict[str, Any]] = []
    shard_sizes: list[int] = []

    for shard_id, (label, shard_docs) in enumerate(partitions):
        if not shard_docs:
            continue
        shard_index = hivf.build_hivf_index(
            shard_docs,
            args.shard_hivf_config,
            args.shard_forest_iterations,
        )
        local_leaf_order = segment_format.hivf_leaf_row_order(
            shard_index,
            len(shard_docs),
        )
        row_start = len(record_order)
        for local_row in local_leaf_order:
            doc_id = int(shard_index.docs[local_row].doc_id)
            record_order.append(doc_row_by_id[doc_id])
        row_map = {
            int(local_row): row_start + offset
            for offset, local_row in enumerate(local_leaf_order)
        }
        local_quantized_index = (
            SimpleNamespace(
                records=tuple(
                    record_by_doc_id[int(doc.doc_id)]
                    for doc in shard_index.docs
                )
            )
            if args.shard_hivf_qbox else None
        )
        hivf_blob = segment_format.pack_hivf_metadata(
            shard_index,
            dimensions,
            len(records),
            row_map=row_map,
            leaf_contiguous=True,
            quantized_index=local_quantized_index,
        )
        shard_sizes.append(len(local_leaf_order))
        shard_payloads.append({
            'label': label or f'{source}_{shard_id:03d}',
            'row_start': row_start,
            'row_count': len(local_leaf_order),
            'hivf_metadata': hivf_blob,
            'node_count': shard_index.root.subtree_node_count,
            'leaf_count': shard_index.root.leaf_count,
            'dimensions': dimensions,
        })

    if sorted(record_order) != list(range(len(records))):
        raise ValueError(f'{source} shard order must cover all records')

    layout_payload = {
        'allocator_kind': f'postgres_segment_{source}',
        'active_documents': len(records),
        'shard_hivf_config': hivf.config_label(args.shard_hivf_config),
        'iterations': args.shard_forest_iterations,
        'shard_count': len(shard_payloads),
        'largest_shard': max(shard_sizes) if shard_sizes else 0,
        'smallest_shard': min(shard_sizes) if shard_sizes else 0,
        **layout_metadata,
    }
    if score_query is not None:
        query_labels = set(field_term_query_labels(score_query))
        retained_labels = sorted(
            query_labels & {label for label, _ in partitions}
        )
        layout_payload['score_query_label_count'] = len(query_labels)
        layout_payload['score_query_labels_retained'] = len(retained_labels)
        layout_payload['score_query_label_retention_ratio'] = (
            len(retained_labels) / len(query_labels) if query_labels else 0.0
        )
        layout_payload['score_query_labels_retained_top'] = (
            retained_labels[:16]
        )
    lexical_upper_metadata = b''
    lexical_row_metadata = b''
    lexical_row_block_metadata = b''
    field_term_block_metadata = b''
    field_term_block_stream_metadata = b''
    tail_compact_metadata = b''
    tail_aware_proof_metadata = b''
    tail_vector_upper_metadata = b''
    tail_vector_upper_gather_metadata = b''
    tail_vector_upper_active_gather_metadata = b''
    score_table_metadata = b''
    vector_pq_metadata = b''
    vector_rq_affine_metadata = b''
    vector_affine_quant_metadata = getattr(
        args,
        'index_source_union_vector_affine_quant_metadata',
        b'',
    )
    if vector_affine_quant_metadata:
        layout_payload['vector_affine_quant_metadata_bytes'] = len(
            vector_affine_quant_metadata
        )
    vector_field_metadata = getattr(
        args,
        'index_source_union_vector_field_metadata',
        b'',
    )
    if vector_field_metadata:
        layout_payload['vector_field_metadata_bytes'] = len(
            vector_field_metadata
        )
    full_vector_metadata = b''
    if needs_generation_fusion_metadata(args):
        ordered_records = [records[index] for index in record_order]
        fused_scores_for_storage = (
            fused_row_scores_for_query(generation, score_query, record_order)
            if score_query is not None else None
        )
        stats = oracle.build_bm25_stats(
            [record.doc for record in ordered_records]
        )
        if emits_lexical_upper_metadata(args):
            node_rows = fused_node_rows_from_shard_payloads(
                shard_payloads,
                dimensions,
                len(records),
            )
            lexical_upper_metadata = pack_lexical_upper_for_node_rows(
                ordered_records,
                node_rows,
                stats,
            )
            layout_payload['lexical_upper_metadata_bytes'] = len(
                lexical_upper_metadata
            )
        field_term_postings = field_term_row_postings(ordered_records, stats)
        lexical_row_metadata = segment_format.pack_lexical_row_metadata(
            field_term_postings,
            len(ordered_records),
        )
        layout_payload['lexical_row_metadata_bytes'] = len(
            lexical_row_metadata
        )
        lexical_row_block_metadata = (
            segment_format.pack_lexical_row_block_metadata(
                field_term_postings,
                len(ordered_records),
                block_rows=8,
            )
        )
        lexical_row_block_summary = (
            segment_format.read_lexical_row_block_metadata_summary_from_blob(
                lexical_row_block_metadata,
                0,
                len(lexical_row_block_metadata),
                len(ordered_records),
            )
        )
        layout_payload['lexical_row_block_metadata_bytes'] = (
            lexical_row_block_summary['bytes']
        )
        layout_payload['lexical_row_block_rows'] = (
            lexical_row_block_summary['block_rows']
        )
        if args.index_source_union_diagnostic:
            layout_payload['source_union_metadata_profile'] = (
                source_union_metadata_profile(args)
            )
        if (
            args.index_source_union_diagnostic and
            emits_source_union_research_metadata(args)
        ):
            field_term_block_metadata = (
                segment_format.pack_field_term_block_metadata(
                    field_term_postings,
                    len(ordered_records),
                )
            )
            field_term_block_summary = (
                segment_format.read_field_term_block_metadata_summary_from_blob(
                    field_term_block_metadata,
                    0,
                    len(field_term_block_metadata),
                    len(ordered_records),
                )
            )
            layout_payload['field_term_block_metadata_bytes'] = (
                field_term_block_summary['bytes']
            )
            field_term_block_stream_metadata = (
                segment_format.pack_field_term_block_stream_metadata(
                    field_term_postings,
                    len(ordered_records),
                )
            )
            field_term_block_stream_summary = (
                segment_format.read_field_term_block_stream_metadata_summary_from_blob(
                    field_term_block_stream_metadata,
                    0,
                    len(field_term_block_stream_metadata),
                    len(ordered_records),
                )
            )
            layout_payload['field_term_block_stream_metadata_bytes'] = (
                field_term_block_stream_summary['bytes']
            )
            tail_compact_metadata = segment_format.pack_tail_compact_metadata(
                field_term_postings,
                len(ordered_records),
            )
            tail_compact_summary = (
                segment_format.read_tail_compact_metadata_summary_from_blob(
                    tail_compact_metadata,
                    0,
                    len(tail_compact_metadata),
                    len(ordered_records),
                )
            )
            layout_payload['tail_compact_metadata_bytes'] = (
                tail_compact_summary['bytes']
            )
            tail_aware_proof_metadata = (
                segment_format.pack_tail_aware_proof_metadata(
                    len(ordered_records),
                    lexical_upper_by_row=tail_aware_upper_by_row(
                        field_term_postings,
                        len(ordered_records),
                    ),
                )
            )
            tail_aware_summary = (
                segment_format.read_tail_aware_proof_metadata_summary_from_blob(
                    tail_aware_proof_metadata,
                    0,
                    len(tail_aware_proof_metadata),
                    len(ordered_records),
                )
            )
            layout_payload['tail_aware_proof_metadata_bytes'] = (
                tail_aware_summary['bytes']
            )
            tail_vector_upper_metadata = (
                segment_format.pack_tail_vector_upper_metadata(
                    ordered_records,
                )
            )
            tail_vector_upper_summary = (
                segment_format.read_tail_vector_upper_metadata_summary_from_blob(
                    tail_vector_upper_metadata,
                    0,
                    len(tail_vector_upper_metadata),
                    len(ordered_records),
                    dimensions,
                )
            )
            layout_payload['tail_vector_upper_metadata_bytes'] = (
                tail_vector_upper_summary['bytes']
            )
            layout_payload['tail_vector_upper_row_record_bytes'] = (
                tail_vector_upper_summary['row_record_bytes']
            )
            if score_query is not None:
                assert fused_scores_for_storage is not None
                tail_vector_upper_gather_metadata = (
                    segment_format.pack_tail_vector_upper_gather_metadata(
                        ordered_records,
                        tail_vector_upper_gather_order(
                            ordered_records,
                            fused_scores_for_storage[1]
                        ),
                    )
                )
                tail_vector_upper_gather_summary = (
                    segment_format.read_tail_vector_upper_gather_metadata_summary_from_blob(
                        tail_vector_upper_gather_metadata,
                        0,
                        len(tail_vector_upper_gather_metadata),
                        len(ordered_records),
                        dimensions,
                    )
                )
                layout_payload[
                    'tail_vector_upper_gather_metadata_bytes'
                ] = tail_vector_upper_gather_summary['bytes']
                layout_payload[
                    'tail_vector_upper_gather_row_record_bytes'
                ] = tail_vector_upper_gather_summary['row_record_bytes']
                active_rows = field_term_query_active_rows(
                    field_term_postings,
                    score_query,
                )
                if active_rows:
                    tail_vector_upper_active_gather_metadata = (
                        segment_format.pack_tail_vector_upper_active_gather_metadata(
                            ordered_records,
                            tail_vector_upper_gather_order(
                                ordered_records,
                                fused_scores_for_storage[1],
                            ),
                            active_rows,
                            tail_vector_upper_scores_for_query(
                                ordered_records,
                                score_query,
                            ),
                        )
                    )
                    active_gather_summary = (
                        segment_format.read_tail_vector_upper_active_gather_metadata_summary_from_blob(
                            tail_vector_upper_active_gather_metadata,
                            0,
                            len(tail_vector_upper_active_gather_metadata),
                            len(ordered_records),
                            dimensions,
                        )
                    )
                    layout_payload[
                        'tail_vector_upper_active_gather_metadata_bytes'
                    ] = active_gather_summary['bytes']
                    layout_payload[
                        'tail_vector_upper_active_gather_row_record_bytes'
                    ] = active_gather_summary['row_record_bytes']
                    layout_payload[
                        'tail_vector_upper_active_gather_record_count'
                    ] = active_gather_summary['record_count']
                    layout_payload[
                        'tail_vector_upper_active_gather_active_row_ratio'
                    ] = active_gather_summary['active_row_ratio']
                layout_payload['field_term_block_query_metadata'] = (
                    field_term_block_query_metadata_summary(
                        field_term_postings,
                        len(ordered_records),
                        score_query,
                        field_term_block_summary,
                    )
                )
                layout_payload['field_term_block_stream_query_metadata'] = (
                    field_term_block_stream_query_metadata_summary(
                        field_term_postings,
                        len(ordered_records),
                        score_query,
                        field_term_block_stream_summary,
                    )
                )
        if args.index_source_union_diagnostic:
            vector_pq_metadata, vector_pq_build_ms = pack_vector_pq_for_records(
                ordered_records,
                args,
            )
            layout_payload['vector_pq_metadata_bytes'] = len(
                vector_pq_metadata
            )
            layout_payload['vector_pq_build_ms'] = vector_pq_build_ms
            layout_payload['vector_pq_subvector_count'] = (
                args.index_source_union_pq_subvectors
            )
            layout_payload['vector_pq_centroid_count'] = (
                args.index_source_union_pq_centroids
            )
            if args.index_source_union_rq_affine:
                vector_rq_affine_metadata = pack_vector_rq_affine_for_records(
                    ordered_records,
                )
                layout_payload['vector_rq_affine_metadata_bytes'] = len(
                    vector_rq_affine_metadata
                )
                layout_payload['vector_rq_affine_bytes_per_record'] = (
                    dimensions + 12
                )
            affine_quant_bits = int(getattr(
                args,
                'index_source_union_affine_quant_bits',
                0,
            ))
            if affine_quant_bits:
                vector_affine_quant_metadata = (
                    pack_vector_affine_quant_for_records(
                        ordered_records,
                        affine_quant_bits,
                    )
                )
                layout_payload['vector_affine_quant_metadata_bytes'] = len(
                    vector_affine_quant_metadata
                )
                layout_payload['vector_affine_quant_bits'] = affine_quant_bits
            if args.index_source_union_full_vector_rerank:
                full_vector_metadata = pack_full_vector_for_records(
                    ordered_records,
                )
                layout_payload['full_vector_metadata_bytes'] = len(
                    full_vector_metadata
                )
                layout_payload['full_vector_bytes_per_record'] = (
                    dimensions * 4
                )
        if score_query is not None:
            assert fused_scores_for_storage is not None
            score_table_metadata = segment_format.pack_score_table_metadata(
                fused_scores_for_storage[0]
            )
            layout_payload['score_table_metadata_bytes'] = len(
                score_table_metadata
            )
    metadata = segment_format.pack_shard_forest_metadata(
        shard_payloads,
        len(records),
        layout_metadata=layout_payload,
        lexical_upper_metadata=lexical_upper_metadata,
        lexical_row_metadata=lexical_row_metadata,
        lexical_row_block_metadata=lexical_row_block_metadata,
        field_term_block_metadata=field_term_block_metadata,
        field_term_block_stream_metadata=field_term_block_stream_metadata,
        tail_compact_metadata=tail_compact_metadata,
        tail_aware_proof_metadata=tail_aware_proof_metadata,
        tail_vector_upper_metadata=tail_vector_upper_metadata,
        tail_vector_upper_gather_metadata=tail_vector_upper_gather_metadata,
        tail_vector_upper_active_gather_metadata=(
            tail_vector_upper_active_gather_metadata
        ),
        score_table_metadata=score_table_metadata,
        vector_pq_metadata=vector_pq_metadata,
        vector_rq_affine_metadata=vector_rq_affine_metadata,
        vector_affine_quant_metadata=vector_affine_quant_metadata,
        vector_field_metadata=vector_field_metadata,
        full_vector_metadata=full_vector_metadata,
    )
    return ShardForestPayload(
        metadata,
        record_order,
        {
            'source': source,
            'shard_hivf_config': hivf.config_label(args.shard_hivf_config),
            'iterations': args.shard_forest_iterations,
            'shard_count': len(shard_payloads),
            'largest_shard': max(shard_sizes) if shard_sizes else 0,
            'smallest_shard': min(shard_sizes) if shard_sizes else 0,
            'layout': layout_payload,
        },
    )


def build_vector_hivf_shard_forest(
    generation: oracle.QuantizedVectorGeneration,
    args: argparse.Namespace,
    score_query: oracle.QuerySpec | None = None,
    heap_tid_by_doc_id: dict[int, tuple[int, int]] | None = None,
) -> ShardForestPayload:
    cache = build_vector_hivf_shard_forest_cache(generation, args)
    return build_vector_hivf_shard_forest_from_cache(
        cache,
        generation,
        args,
        score_query,
        heap_tid_by_doc_id=heap_tid_by_doc_id,
    )


def build_vector_hivf_shard_forest_cache(
    generation: oracle.QuantizedVectorGeneration,
    args: argparse.Namespace,
) -> VectorHivfShardForestCache:
    records = list(generation.base_index.records)
    docs = [record.doc for record in records]
    dimensions = generation.base_index.dimensions
    doc_row_by_id = {
        int(record.doc.doc_id): row
        for row, record in enumerate(records)
    }
    record_by_doc_id = {
        int(record.doc.doc_id): record
        for record in records
    }
    selector_index = hivf.build_hivf_index(
        docs,
        args.shard_selector_config,
        args.shard_forest_iterations,
    )
    selector_children = tuple(selector_index.root.children)
    selector_nodes = selector_children if selector_children else (
        selector_index.root,
    )
    record_order: list[int] = []
    shard_payloads: list[dict[str, Any]] = []
    shard_sizes: list[int] = []

    for shard_id, selector_node in enumerate(selector_nodes):
        shard_docs = [
            docs[int(local_index)]
            for local_index in selector_node.doc_indices
        ]
        if not shard_docs:
            continue
        shard_index = hivf.build_hivf_index(
            shard_docs,
            args.shard_hivf_config,
            args.shard_forest_iterations,
        )
        local_leaf_order = segment_format.hivf_leaf_row_order(
            shard_index,
            len(shard_docs),
        )
        row_start = len(record_order)
        for local_row in local_leaf_order:
            doc_id = int(shard_index.docs[local_row].doc_id)
            record_order.append(doc_row_by_id[doc_id])
        row_map = {
            int(local_row): row_start + offset
            for offset, local_row in enumerate(local_leaf_order)
        }
        local_quantized_index = (
            SimpleNamespace(
                records=tuple(
                    record_by_doc_id[int(doc.doc_id)]
                    for doc in shard_index.docs
                )
            )
            if args.shard_hivf_qbox else None
        )
        hivf_blob = segment_format.pack_hivf_metadata(
            shard_index,
            dimensions,
            len(records),
            row_map=row_map,
            leaf_contiguous=True,
            quantized_index=local_quantized_index,
        )
        shard_sizes.append(len(local_leaf_order))
        shard_payloads.append({
            'label': f'vector_hivf_{shard_id:03d}',
            'row_start': row_start,
            'row_count': len(local_leaf_order),
            'hivf_metadata': hivf_blob,
            'node_count': shard_index.root.subtree_node_count,
            'leaf_count': shard_index.root.leaf_count,
            'dimensions': dimensions,
        })

    if sorted(record_order) != list(range(len(records))):
        raise ValueError('vector-hivf shard order must cover all records')
    layout_metadata = {
        'allocator_kind': 'postgres_segment_vector_hivf',
        'selection_reason': 'query_independent_vector_hivf',
        'active_documents': len(records),
        'selector_config': hivf.config_label(args.shard_selector_config),
        'shard_hivf_config': hivf.config_label(args.shard_hivf_config),
        'iterations': args.shard_forest_iterations,
        'shard_count': len(shard_payloads),
        'largest_shard': max(shard_sizes) if shard_sizes else 0,
        'smallest_shard': min(shard_sizes) if shard_sizes else 0,
    }
    lexical_upper_metadata = b''
    lexical_row_metadata = b''
    lexical_row_block_metadata = b''
    field_term_block_metadata = b''
    field_term_block_summary = None
    field_term_block_stream_metadata = b''
    field_term_block_stream_summary = None
    tail_compact_metadata = b''
    tail_aware_proof_metadata = b''
    tail_vector_upper_metadata = b''
    vector_pq_metadata = b''
    vector_rq_affine_metadata = b''
    vector_affine_quant_metadata = getattr(
        args,
        'index_source_union_vector_affine_quant_metadata',
        b'',
    )
    if vector_affine_quant_metadata:
        layout_metadata['vector_affine_quant_metadata_bytes'] = len(
            vector_affine_quant_metadata
        )
    vector_field_metadata = getattr(
        args,
        'index_source_union_vector_field_metadata',
        b'',
    )
    if vector_field_metadata:
        layout_metadata['vector_field_metadata_bytes'] = len(
            vector_field_metadata
        )
    full_vector_metadata = b''
    ordered_records: list[Any] = [records[index] for index in record_order]
    stats = None
    field_term_postings = None
    node_rows: list[tuple[int, int]] = []
    if needs_generation_fusion_metadata(args):
        stats = oracle.build_bm25_stats(
            [record.doc for record in ordered_records]
        )
        if emits_lexical_upper_metadata(args):
            node_rows = fused_node_rows_from_shard_payloads(
                shard_payloads,
                dimensions,
                len(records),
            )
            lexical_upper_metadata = pack_lexical_upper_for_node_rows(
                ordered_records,
                node_rows,
                stats,
            )
            layout_metadata['lexical_upper_metadata_bytes'] = len(
                lexical_upper_metadata
            )
        field_term_postings = field_term_row_postings(ordered_records, stats)
        lexical_row_metadata = segment_format.pack_lexical_row_metadata(
            field_term_postings,
            len(ordered_records),
        )
        layout_metadata['lexical_row_metadata_bytes'] = len(
            lexical_row_metadata
        )
        lexical_row_block_metadata = (
            segment_format.pack_lexical_row_block_metadata(
                field_term_postings,
                len(ordered_records),
                block_rows=8,
            )
        )
        lexical_row_block_summary = (
            segment_format.read_lexical_row_block_metadata_summary_from_blob(
                lexical_row_block_metadata,
                0,
                len(lexical_row_block_metadata),
                len(ordered_records),
            )
        )
        layout_metadata['lexical_row_block_metadata_bytes'] = (
            lexical_row_block_summary['bytes']
        )
        layout_metadata['lexical_row_block_rows'] = (
            lexical_row_block_summary['block_rows']
        )
        if args.index_source_union_diagnostic:
            layout_metadata['source_union_metadata_profile'] = (
                source_union_metadata_profile(args)
            )
        if (
            args.index_source_union_diagnostic and
            emits_source_union_research_metadata(args)
        ):
            field_term_block_metadata = (
                segment_format.pack_field_term_block_metadata(
                    field_term_postings,
                    len(ordered_records),
                )
            )
            field_term_block_summary = (
                segment_format.read_field_term_block_metadata_summary_from_blob(
                    field_term_block_metadata,
                    0,
                    len(field_term_block_metadata),
                    len(ordered_records),
                )
            )
            layout_metadata['field_term_block_metadata_bytes'] = (
                field_term_block_summary['bytes']
            )
            field_term_block_stream_metadata = (
                segment_format.pack_field_term_block_stream_metadata(
                    field_term_postings,
                    len(ordered_records),
                )
            )
            field_term_block_stream_summary = (
                segment_format.read_field_term_block_stream_metadata_summary_from_blob(
                    field_term_block_stream_metadata,
                    0,
                    len(field_term_block_stream_metadata),
                    len(ordered_records),
                )
            )
            layout_metadata['field_term_block_stream_metadata_bytes'] = (
                field_term_block_stream_summary['bytes']
            )
            tail_compact_metadata = segment_format.pack_tail_compact_metadata(
                field_term_postings,
                len(ordered_records),
            )
            tail_compact_summary = (
                segment_format.read_tail_compact_metadata_summary_from_blob(
                    tail_compact_metadata,
                    0,
                    len(tail_compact_metadata),
                    len(ordered_records),
                )
            )
            layout_metadata['tail_compact_metadata_bytes'] = (
                tail_compact_summary['bytes']
            )
            tail_aware_proof_metadata = (
                segment_format.pack_tail_aware_proof_metadata(
                    len(ordered_records),
                    lexical_upper_by_row=tail_aware_upper_by_row(
                        field_term_postings,
                        len(ordered_records),
                    ),
                )
            )
            tail_aware_summary = (
                segment_format.read_tail_aware_proof_metadata_summary_from_blob(
                    tail_aware_proof_metadata,
                    0,
                    len(tail_aware_proof_metadata),
                    len(ordered_records),
                )
            )
            layout_metadata['tail_aware_proof_metadata_bytes'] = (
                tail_aware_summary['bytes']
            )
            tail_vector_upper_metadata = (
                segment_format.pack_tail_vector_upper_metadata(
                    ordered_records,
                )
            )
            tail_vector_upper_summary = (
                segment_format.read_tail_vector_upper_metadata_summary_from_blob(
                    tail_vector_upper_metadata,
                    0,
                    len(tail_vector_upper_metadata),
                    len(ordered_records),
                    dimensions,
                )
            )
            layout_metadata['tail_vector_upper_metadata_bytes'] = (
                tail_vector_upper_summary['bytes']
            )
            layout_metadata['tail_vector_upper_row_record_bytes'] = (
                tail_vector_upper_summary['row_record_bytes']
            )
        if args.index_source_union_diagnostic:
            vector_pq_metadata, vector_pq_build_ms = pack_vector_pq_for_records(
                ordered_records,
                args,
            )
            layout_metadata['vector_pq_metadata_bytes'] = len(
                vector_pq_metadata
            )
            layout_metadata['vector_pq_build_ms'] = vector_pq_build_ms
            layout_metadata['vector_pq_subvector_count'] = (
                args.index_source_union_pq_subvectors
            )
            layout_metadata['vector_pq_centroid_count'] = (
                args.index_source_union_pq_centroids
            )
            if args.index_source_union_rq_affine:
                vector_rq_affine_metadata = pack_vector_rq_affine_for_records(
                    ordered_records,
                )
                layout_metadata['vector_rq_affine_metadata_bytes'] = len(
                    vector_rq_affine_metadata
                )
                layout_metadata['vector_rq_affine_bytes_per_record'] = (
                    dimensions + 12
                )
            affine_quant_bits = int(getattr(
                args,
                'index_source_union_affine_quant_bits',
                0,
            ))
            if affine_quant_bits:
                vector_affine_quant_metadata = (
                    pack_vector_affine_quant_for_records(
                        ordered_records,
                        affine_quant_bits,
                    )
                )
                layout_metadata['vector_affine_quant_metadata_bytes'] = len(
                    vector_affine_quant_metadata
                )
                layout_metadata['vector_affine_quant_bits'] = affine_quant_bits
            if args.index_source_union_full_vector_rerank:
                full_vector_metadata = pack_full_vector_for_records(
                    ordered_records,
                )
                layout_metadata['full_vector_metadata_bytes'] = len(
                    full_vector_metadata
                )
            layout_metadata['full_vector_bytes_per_record'] = (
                dimensions * 4
            )
    return VectorHivfShardForestCache(
        records=records,
        dimensions=dimensions,
        shard_payloads=shard_payloads,
        shard_sizes=shard_sizes,
        record_order=record_order,
        ordered_records=ordered_records,
        node_rows=node_rows,
        stats=stats,
        field_term_postings=field_term_postings,
        layout_metadata=layout_metadata,
        lexical_upper_metadata=lexical_upper_metadata,
        lexical_row_metadata=lexical_row_metadata,
        lexical_row_block_metadata=lexical_row_block_metadata,
        field_term_block_metadata=field_term_block_metadata,
        field_term_block_summary=field_term_block_summary,
        field_term_block_stream_metadata=field_term_block_stream_metadata,
        field_term_block_stream_summary=field_term_block_stream_summary,
        tail_compact_metadata=tail_compact_metadata,
        tail_aware_proof_metadata=tail_aware_proof_metadata,
        tail_vector_upper_metadata=tail_vector_upper_metadata,
        vector_pq_metadata=vector_pq_metadata,
        vector_rq_affine_metadata=vector_rq_affine_metadata,
        vector_affine_quant_metadata=vector_affine_quant_metadata,
        vector_field_metadata=vector_field_metadata,
        full_vector_metadata=full_vector_metadata,
    )


def build_vector_hivf_shard_forest_from_cache(
    cache: VectorHivfShardForestCache,
    generation: oracle.QuantizedVectorGeneration,
    args: argparse.Namespace,
    score_query: oracle.QuerySpec | None = None,
    fused_scores_for_storage: (
        tuple[list[float], list[float], list[tuple[float, int]]] | None
    ) = None,
    heap_tid_by_doc_id: dict[int, tuple[int, int]] | None = None,
) -> ShardForestPayload:
    layout_metadata = dict(cache.layout_metadata)
    tail_vector_upper_gather_metadata = b''
    tail_vector_upper_active_gather_metadata = b''
    tail_vector_upper_compact_proof_metadata = b''
    score_table_metadata = b''
    heap_tid_map_metadata = b''
    if heap_tid_by_doc_id is not None:
        ordered_ctids = [
            heap_tid_by_doc_id.get(int(record.doc.doc_id))
            for record in cache.ordered_records
        ]
        heap_tid_map_metadata = segment_format.pack_heap_tid_map_metadata(
            ordered_ctids,
        )
        layout_metadata['heap_tid_map_metadata_bytes'] = len(
            heap_tid_map_metadata,
        )
    if needs_generation_fusion_metadata(args) and score_query is not None:
        if cache.field_term_postings is None:
            raise ValueError('source-union cache lacks field-term postings')
        if fused_scores_for_storage is None:
            fused_scores_for_storage = fused_row_scores_for_query(
                generation,
                score_query,
                cache.record_order,
            )
        if (
            args.index_source_union_diagnostic and
            emits_source_union_research_metadata(args)
        ):
            tail_vector_order = tail_vector_upper_gather_order(
                cache.ordered_records,
                fused_scores_for_storage[1],
            )
            if not args.index_source_union_active_gather_only:
                tail_vector_upper_gather_metadata = (
                    segment_format.pack_tail_vector_upper_gather_metadata(
                        cache.ordered_records,
                        tail_vector_order,
                    )
                )
                tail_vector_upper_gather_summary = (
                    segment_format.read_tail_vector_upper_gather_metadata_summary_from_blob(
                        tail_vector_upper_gather_metadata,
                        0,
                        len(tail_vector_upper_gather_metadata),
                        len(cache.ordered_records),
                        cache.dimensions,
                    )
                )
                layout_metadata[
                    'tail_vector_upper_gather_metadata_bytes'
                ] = tail_vector_upper_gather_summary['bytes']
                layout_metadata[
                    'tail_vector_upper_gather_row_record_bytes'
                ] = tail_vector_upper_gather_summary['row_record_bytes']
            active_rows = field_term_query_active_rows(
                cache.field_term_postings,
                score_query,
            )
            if active_rows:
                tail_vector_upper_scores = tail_vector_upper_scores_for_query(
                    cache.ordered_records,
                    score_query,
                )
                active_order = [
                    int(row_id)
                    for row_id in tail_vector_order
                    if int(row_id) in active_rows
                ]
                compact_proof_multiplier = (
                    args.index_source_union_compact_proof_prefix_multiplier
                )
                if compact_proof_multiplier > 0.0 and active_order:
                    compact_proof_count = min(
                        len(active_order),
                        max(
                            score_query.k,
                            math.ceil(score_query.k * compact_proof_multiplier),
                        ),
                    )
                    tail_vector_upper_compact_proof_metadata = (
                        segment_format.pack_tail_vector_upper_compact_proof_metadata(
                            cache.ordered_records,
                            active_order[:compact_proof_count],
                            tail_vector_upper_scores,
                        )
                    )
                    compact_proof_summary = (
                        segment_format.read_tail_vector_upper_compact_proof_metadata_summary_from_blob(
                            tail_vector_upper_compact_proof_metadata,
                            0,
                            len(tail_vector_upper_compact_proof_metadata),
                            len(cache.ordered_records),
                            cache.dimensions,
                        )
                    )
                    layout_metadata[
                        'tail_vector_upper_compact_proof_metadata_bytes'
                    ] = compact_proof_summary['bytes']
                    layout_metadata[
                        'tail_vector_upper_compact_proof_row_record_bytes'
                    ] = compact_proof_summary['row_record_bytes']
                    layout_metadata[
                        'tail_vector_upper_compact_proof_record_count'
                    ] = compact_proof_summary['record_count']
                    layout_metadata[
                        'tail_vector_upper_compact_proof_compact_row_ratio'
                    ] = compact_proof_summary['compact_row_ratio']
                else:
                    tail_vector_upper_active_gather_metadata = (
                        segment_format.pack_tail_vector_upper_active_gather_metadata(
                            cache.ordered_records,
                            tail_vector_order,
                            active_rows,
                            tail_vector_upper_scores,
                        )
                )
                    active_gather_summary = (
                        segment_format.read_tail_vector_upper_active_gather_metadata_summary_from_blob(
                            tail_vector_upper_active_gather_metadata,
                            0,
                            len(tail_vector_upper_active_gather_metadata),
                            len(cache.ordered_records),
                            cache.dimensions,
                        )
                    )
                    layout_metadata[
                        'tail_vector_upper_active_gather_metadata_bytes'
                    ] = active_gather_summary['bytes']
                    layout_metadata[
                        'tail_vector_upper_active_gather_row_record_bytes'
                    ] = active_gather_summary['row_record_bytes']
                    layout_metadata[
                        'tail_vector_upper_active_gather_record_count'
                    ] = active_gather_summary['record_count']
                    layout_metadata[
                        'tail_vector_upper_active_gather_active_row_ratio'
                    ] = active_gather_summary['active_row_ratio']
            if cache.field_term_block_summary is not None:
                layout_metadata['field_term_block_query_metadata'] = (
                    field_term_block_query_metadata_summary(
                        cache.field_term_postings,
                        len(cache.ordered_records),
                        score_query,
                        cache.field_term_block_summary,
                    )
                )
            if cache.field_term_block_stream_summary is not None:
                layout_metadata['field_term_block_stream_query_metadata'] = (
                    field_term_block_stream_query_metadata_summary(
                        cache.field_term_postings,
                        len(cache.ordered_records),
                        score_query,
                        cache.field_term_block_stream_summary,
                    )
                )
        score_table_metadata = segment_format.pack_score_table_metadata(
            fused_scores_for_storage[0]
        )
        layout_metadata['score_table_metadata_bytes'] = len(
            score_table_metadata
        )
    metadata = segment_format.pack_shard_forest_metadata(
        cache.shard_payloads,
        len(cache.records),
        layout_metadata=layout_metadata,
        lexical_upper_metadata=cache.lexical_upper_metadata,
        lexical_row_metadata=cache.lexical_row_metadata,
        lexical_row_block_metadata=cache.lexical_row_block_metadata,
        field_term_block_metadata=cache.field_term_block_metadata,
        field_term_block_stream_metadata=cache.field_term_block_stream_metadata,
        tail_compact_metadata=cache.tail_compact_metadata,
        tail_aware_proof_metadata=cache.tail_aware_proof_metadata,
        tail_vector_upper_metadata=cache.tail_vector_upper_metadata,
        tail_vector_upper_gather_metadata=tail_vector_upper_gather_metadata,
        tail_vector_upper_active_gather_metadata=(
            tail_vector_upper_active_gather_metadata
        ),
        tail_vector_upper_compact_proof_metadata=(
            tail_vector_upper_compact_proof_metadata
        ),
        score_table_metadata=score_table_metadata,
        vector_pq_metadata=cache.vector_pq_metadata,
        vector_rq_affine_metadata=cache.vector_rq_affine_metadata,
        vector_affine_quant_metadata=cache.vector_affine_quant_metadata,
        vector_field_metadata=cache.vector_field_metadata,
        full_vector_metadata=cache.full_vector_metadata,
        heap_tid_map_metadata=heap_tid_map_metadata,
    )
    return ShardForestPayload(
        metadata,
        cache.record_order,
        {
            'source': 'vector-hivf',
            'selector_config': hivf.config_label(args.shard_selector_config),
            'shard_hivf_config': hivf.config_label(args.shard_hivf_config),
            'iterations': args.shard_forest_iterations,
            'shard_count': len(cache.shard_payloads),
            'largest_shard': max(cache.shard_sizes) if cache.shard_sizes else 0,
            'smallest_shard': min(cache.shard_sizes) if cache.shard_sizes else 0,
        },
    )


def build_field_term_family_shard_forest(
    generation: oracle.QuantizedVectorGeneration,
    args: argparse.Namespace,
    workload_queries: list[oracle.QuerySpec] | None,
    score_query: oracle.QuerySpec | None = None,
) -> ShardForestPayload:
    docs = [record.doc for record in generation.base_index.records]
    stats = oracle.build_bm25_stats(docs)

    if args.field_term_layout_mode == 'fixed':
        partitions, layout_metadata = hybrid.partition_field_term_family_shards(
            docs,
            stats,
            args.term_shards,
            args.term_family_buckets,
        )
    elif args.field_term_layout_mode == 'workload':
        if workload_queries is None:
            raise ValueError(
                'workload field/term layout requires fixture queries'
            )
        partitions, layout_metadata = (
            hybrid.partition_workload_adaptive_field_term_family_shards(
                docs,
                workload_queries,
                stats,
                args.term_shards,
                args.query_label_boost,
            )
        )
    elif args.field_term_layout_mode == 'score-query':
        if score_query is None:
            raise ValueError(
                'score-query field/term layout requires a score query'
            )
        partitions, layout_metadata = (
            hybrid.partition_workload_adaptive_field_term_family_shards(
                docs,
                [score_query],
                stats,
                args.term_shards,
                args.query_label_boost,
            )
        )
        layout_metadata['score_query_forced_layout'] = True
    elif args.field_term_layout_mode == 'value':
        if workload_queries is None:
            raise ValueError(
                'value field/term layout requires fixture queries'
            )
        partitions, layout_metadata = (
            hybrid.partition_value_adaptive_field_term_family_shards(
                docs,
                workload_queries,
                stats,
                args.term_shards,
                args.label_value_weight,
                args.label_query_weight,
                args.label_tightness_weight,
            )
        )
    else:
        partitions, layout_metadata = (
            hybrid.partition_adaptive_field_term_family_shards(
                docs,
                stats,
                args.term_shards,
            )
        )

    layout_metadata = {
        'selection_reason': (
            f'field_term_family_{args.field_term_layout_mode}'
        ),
        'field_term_layout_mode': args.field_term_layout_mode,
        'term_shards': args.term_shards,
        'term_family_buckets': args.term_family_buckets,
        **layout_metadata,
    }
    return build_shard_forest_from_partitions(
        generation,
        partitions,
        args,
        layout_metadata,
        'field_term_family_hivf',
        score_query,
    )


def make_vector_only_query(
    name: str,
    query_vector: tuple[float, ...],
    k: int,
) -> oracle.QuerySpec:
    return oracle.QuerySpec(
        name=name,
        query_tokens=(),
        query_vector=query_vector,
        bm25_weight=0.0,
        vector_weight=1.0,
        k=k,
    )


def ordered_generation_records(
    generation: oracle.QuantizedVectorGeneration,
    record_order: list[int] | None,
) -> list[Any]:
    records = list(generation.base_index.records)
    if record_order is None:
        return records
    return [records[index] for index in record_order]


def fused_rows_for_hivf_node(
    nodes: list[segment_format.HivfMetadataNode],
    child_ids: tuple[int, ...],
    node_id: int,
    memo: dict[int, tuple[int, ...]],
) -> tuple[int, ...]:
    cached = memo.get(node_id)
    if cached is not None:
        return cached

    node = nodes[node_id]
    if node.child_count == 0:
        rows = tuple(
            range(
                node.leaf_row_offset,
                node.leaf_row_offset + node.leaf_row_count,
            )
        )
    else:
        ranges: list[int] = []
        for child_id in child_ids[
            node.child_offset:node.child_offset + node.child_count
        ]:
            ranges.extend(
                fused_rows_for_hivf_node(nodes, child_ids, child_id, memo)
            )
        rows = tuple(ranges)

    memo[node_id] = rows
    return rows


def fused_node_rows_from_hivf_blob(
    data: bytes,
    dimensions: int,
    base_records: int,
) -> list[tuple[int, ...]]:
    header = segment_format.validate_hivf_metadata_blob(
        data,
        0,
        len(data),
        dimensions,
        base_records,
    )
    nodes = [
        segment_format.HivfMetadataNode(*struct.unpack(
            segment_format.HIVF_NODE_FORMAT,
            data[
                header.nodes_offset + index * segment_format.HIVF_NODE_BYTES:
                header.nodes_offset + (index + 1) *
                segment_format.HIVF_NODE_BYTES
            ],
        ))
        for index in range(header.node_count)
    ]
    child_payload = data[
        header.child_ids_offset:
        header.child_ids_offset + header.child_count * 4
    ]
    child_ids = (
        struct.unpack(f'<{header.child_count}I', child_payload)
        if header.child_count else ()
    )
    memo: dict[int, tuple[int, ...]] = {}
    return [
        fused_rows_for_hivf_node(nodes, child_ids, node_id, memo)
        for node_id in range(header.node_count)
    ]


def fused_node_rows_from_shard_payloads(
    shard_payloads: list[dict[str, Any]],
    dimensions: int,
    base_records: int,
) -> list[tuple[int, ...]]:
    node_rows: list[tuple[int, ...]] = []
    for shard in shard_payloads:
        node_rows.extend(fused_node_rows_from_hivf_blob(
            bytes(shard['hivf_metadata']),
            dimensions,
            base_records,
        ))
    return node_rows


def fused_node_rows_from_segment(segment_path: Path) -> list[tuple[int, ...]]:
    data = segment_path.read_bytes()
    header = segment_format.unpack_header(
        data[:segment_format.SEGMENT_HEADER_BYTES]
    )
    if not header.has_shard_forest_metadata:
        raise ValueError('fused diagnostic requires shard-forest metadata')

    metadata_offset = header.shard_forest_metadata_offset
    forest = segment_format.validate_shard_forest_metadata_blob(
        data,
        metadata_offset,
        header.shard_forest_metadata_bytes,
        header.dimensions,
        header.base_records,
    )
    node_rows: list[tuple[int, ...]] = []
    for shard in range(forest.shard_count):
        record = segment_format.unpack_shard_forest_record(
            data,
            metadata_offset + forest.shard_records_offset +
            shard * segment_format.SHARD_FOREST_RECORD_BYTES,
        )
        hivf_offset = metadata_offset + record.hivf_offset
        hivf_header = segment_format.validate_hivf_metadata_blob(
            data,
            hivf_offset,
            record.hivf_bytes,
            header.dimensions,
            header.base_records,
        )
        nodes = [
            segment_format.HivfMetadataNode(*struct.unpack(
                segment_format.HIVF_NODE_FORMAT,
                data[
                    hivf_offset + hivf_header.nodes_offset +
                    index * segment_format.HIVF_NODE_BYTES:
                    hivf_offset + hivf_header.nodes_offset +
                    (index + 1) * segment_format.HIVF_NODE_BYTES
                ],
            ))
            for index in range(hivf_header.node_count)
        ]
        child_payload = data[
            hivf_offset + hivf_header.child_ids_offset:
            hivf_offset + hivf_header.child_ids_offset +
            hivf_header.child_count * 4
        ]
        child_ids = (
            struct.unpack(f'<{hivf_header.child_count}I', child_payload)
            if hivf_header.child_count else ()
        )
        memo: dict[int, tuple[int, ...]] = {}
        for node_id in range(hivf_header.node_count):
            node_rows.append(
                fused_rows_for_hivf_node(nodes, child_ids, node_id, memo)
            )

    return node_rows


def fused_node_bm25_upper_from_segment(
    segment_path: Path,
    bm25_upper_by_row: list[float],
) -> tuple[float, ...]:
    return tuple(
        float(max((bm25_upper_by_row[row] for row in rows), default=0.0))
        for rows in fused_node_rows_from_segment(segment_path)
    )


def field_term_upper_for_rows(
    records: list[Any],
    stats: oracle.Bm25Stats,
    rows: tuple[int, ...],
    field_name: str,
) -> dict[str, float]:
    upper: dict[str, float] = {}
    field_stats = stats.fields[field_name]

    for row in rows:
        tokens = (
            records[row].doc.title_tokens
            if field_name == 'title'
            else records[row].doc.body_tokens
        )
        if not tokens:
            continue
        term_freqs: dict[str, int] = {}
        for token in tokens:
            term_freqs[token] = term_freqs.get(token, 0) + 1
        for token, term_freq in term_freqs.items():
            value = oracle.bm25_term_contribution(
                term_freq,
                len(tokens),
                token,
                field_stats,
                stats.num_docs,
            )
            upper[token] = max(upper.get(token, 0.0), float(value))

    return upper


def fused_node_lexical_upper_from_segment(
    segment_path: Path,
    records: list[Any],
    stats: oracle.Bm25Stats,
) -> list[NodeLexicalUpper]:
    return [
        NodeLexicalUpper(
            title_term_upper=field_term_upper_for_rows(
                records,
                stats,
                rows,
                'title',
            ),
            body_term_upper=field_term_upper_for_rows(
                records,
                stats,
                rows,
                'body',
            ),
        )
        for rows in fused_node_rows_from_segment(segment_path)
    ]


def pack_lexical_upper_for_node_rows(
    records: list[Any],
    node_rows: list[tuple[int, ...]],
    stats: oracle.Bm25Stats,
) -> bytes:
    field_term_postings: dict[str, list[tuple[int, float]]] = {}
    for node_id, rows in enumerate(node_rows):
        for field_name in ('title', 'body'):
            field_upper = field_term_upper_for_rows(
                records,
                stats,
                rows,
                field_name,
            )
            for term, upper in field_upper.items():
                if upper > 0.0:
                    field_term_postings.setdefault(
                        f'{field_name}:{term}',
                        [],
                    ).append((node_id, float(upper)))
    return segment_format.pack_lexical_upper_metadata(field_term_postings)


def field_term_row_postings(
    records: list[Any],
    stats: oracle.Bm25Stats,
) -> dict[str, list[tuple[int, float]]]:
    field_term_postings: dict[str, list[tuple[int, float]]] = {}
    for row, record in enumerate(records):
        for field_name in ('title', 'body'):
            tokens = (
                record.doc.title_tokens
                if field_name == 'title'
                else record.doc.body_tokens
            )
            if not tokens:
                continue
            field_stats = stats.fields[field_name]
            term_freqs: dict[str, int] = {}
            for token in tokens:
                term_freqs[token] = term_freqs.get(token, 0) + 1
            for token, term_freq in term_freqs.items():
                contribution = oracle.bm25_term_contribution(
                    term_freq,
                    len(tokens),
                    token,
                    field_stats,
                    stats.num_docs,
                )
                if contribution > 0.0:
                    field_term_postings.setdefault(
                        f'{field_name}:{token}',
                        [],
                    ).append((row, float(contribution)))
    return field_term_postings


def tail_aware_upper_by_row(
    field_term_postings: dict[str, list[tuple[int, float]]],
    base_records: int,
) -> list[float]:
    row_uppers = [0.0] * base_records
    for postings in field_term_postings.values():
        for row_id, contribution in postings:
            row = int(row_id)
            if row < 0 or row >= base_records:
                raise ValueError('tail-aware upper row is outside records')
            row_uppers[row] += float(contribution)
    return row_uppers


def pack_lexical_row_scores(
    records: list[Any],
    stats: oracle.Bm25Stats,
) -> bytes:
    return segment_format.pack_lexical_row_metadata(
        field_term_row_postings(records, stats),
        len(records),
    )


def pack_field_term_block_directory(
    records: list[Any],
    stats: oracle.Bm25Stats,
) -> bytes:
    return segment_format.pack_field_term_block_metadata(
        field_term_row_postings(records, stats),
        len(records),
    )


def pack_field_term_block_stream_directory(
    records: list[Any],
    stats: oracle.Bm25Stats,
) -> bytes:
    return segment_format.pack_field_term_block_stream_metadata(
        field_term_row_postings(records, stats),
        len(records),
    )


def field_term_block_query_metadata_summary(
    field_term_postings: dict[str, list[tuple[int, float]]],
    base_records: int,
    query: oracle.QuerySpec,
    global_metadata_summary: dict[str, Any],
) -> dict[str, Any]:
    query_labels = set(field_term_query_labels(query))
    matched_postings = {
        label: field_term_postings[label]
        for label in sorted(query_labels)
        if label in field_term_postings
    }
    payload: dict[str, Any] = {
        'format': 'bm25v_field_term_block_query_label_projection_v1',
        'query_label_count': len(query_labels),
        'matched_label_count': len(matched_postings),
        'missing_label_count': len(query_labels) - len(matched_postings),
        'global_metadata_bytes': global_metadata_summary.get('bytes', 0),
        'global_block_ref_count': global_metadata_summary.get(
            'block_ref_count',
            0,
        ),
    }
    if not matched_postings:
        payload.update({
            'bytes': 0,
            'block_ref_count': 0,
            'block_refs_bytes': 0,
            'bytes_to_global_ratio': 0.0,
        })
        return payload

    metadata = segment_format.pack_field_term_block_metadata(
        matched_postings,
        base_records,
    )
    summary = segment_format.read_field_term_block_metadata_summary_from_blob(
        metadata,
        0,
        len(metadata),
        base_records,
    )
    payload.update({
        'bytes': summary['bytes'],
        'label_record_count': summary['label_record_count'],
        'block_ref_count': summary['block_ref_count'],
        'block_refs_bytes': summary['block_refs_bytes'],
        'best_single_layout_block_rows': (
            summary.get('best_single_layout_block_rows')
        ),
        'best_single_layout_bytes': (
            summary.get('best_single_layout_bytes')
        ),
        'best_single_layout_block_refs': (
            summary.get('best_single_layout_block_refs')
        ),
        'bytes_to_global_ratio': (
            summary['bytes'] / global_metadata_summary['bytes']
            if global_metadata_summary.get('bytes') else 0.0
        ),
        'best_single_layout_bytes_to_global_ratio': (
            summary['best_single_layout_bytes'] /
            global_metadata_summary['bytes']
            if global_metadata_summary.get('bytes') and
            summary.get('best_single_layout_bytes') else 0.0
        ),
        'block_refs_to_global_ratio': (
            summary['block_ref_count'] /
            max(1, int(global_metadata_summary.get('block_ref_count', 0)))
        ),
        'layouts': summary['layouts'],
    })
    return payload


def field_term_block_stream_query_metadata_summary(
    field_term_postings: dict[str, list[tuple[int, float]]],
    base_records: int,
    query: oracle.QuerySpec,
    global_metadata_summary: dict[str, Any],
) -> dict[str, Any]:
    query_labels = set(field_term_query_labels(query))
    matched_postings = {
        label: field_term_postings[label]
        for label in sorted(query_labels)
        if label in field_term_postings
    }
    payload: dict[str, Any] = {
        'format': 'bm25v_field_term_block_stream_query_projection_v1',
        'query_label_count': len(query_labels),
        'matched_label_count': len(matched_postings),
        'missing_label_count': len(query_labels) - len(matched_postings),
        'global_metadata_bytes': global_metadata_summary.get('bytes', 0),
        'global_block_ref_count': global_metadata_summary.get(
            'block_ref_count',
            0,
        ),
    }
    if not matched_postings:
        payload.update({
            'bytes': 0,
            'block_ref_count': 0,
            'streams_bytes': 0,
            'bytes_to_global_ratio': 0.0,
            'block_refs_to_global_ratio': 0.0,
        })
        return payload

    summaries: list[dict[str, Any]] = []
    for block_rows in (8, 16, 32, 64):
        metadata = segment_format.pack_field_term_block_stream_metadata(
            matched_postings,
            base_records,
            block_rows=block_rows,
        )
        summaries.append(
            segment_format.read_field_term_block_stream_metadata_summary_from_blob(
                metadata,
                0,
                len(metadata),
                base_records,
            )
        )
    default_summary = next(
        (
            item for item in summaries
            if item['block_rows'] ==
            segment_format.FIELD_TERM_BLOCK_STREAM_DEFAULT_ROWS
        ),
        summaries[0],
    )
    best_summary = min(summaries, key=lambda item: item['bytes'])
    payload.update({
        'block_rows': default_summary['block_rows'],
        'bytes': default_summary['bytes'],
        'label_count': default_summary['label_count'],
        'block_ref_count': default_summary['block_ref_count'],
        'streams_bytes': default_summary['streams_bytes'],
        'stream_to_fixed_ref_ratio': (
            default_summary['stream_to_fixed_ref_ratio']
        ),
        'bytes_to_global_ratio': (
            default_summary['bytes'] / global_metadata_summary['bytes']
            if global_metadata_summary.get('bytes') else 0.0
        ),
        'block_refs_to_global_ratio': (
            default_summary['block_ref_count'] /
            max(1, int(global_metadata_summary.get('block_ref_count', 0)))
        ),
        'best_block_rows': best_summary['block_rows'],
        'best_bytes': best_summary['bytes'],
        'best_block_ref_count': best_summary['block_ref_count'],
        'best_streams_bytes': best_summary['streams_bytes'],
        'best_bytes_to_global_ratio': (
            best_summary['bytes'] / global_metadata_summary['bytes']
            if global_metadata_summary.get('bytes') else 0.0
        ),
        'layouts': summaries,
    })
    return payload


def node_raw_bm25_upper(
    metadata: NodeLexicalUpper,
    query: oracle.QuerySpec,
    args: argparse.Namespace,
    exact_terms_by_field: dict[str, set[str]],
) -> float:
    mode = args.index_fused_upper_mode
    if mode == 'topn-residual':
        title_upper = hybrid.topn_residual_field_upper(
            metadata.title_term_upper,
            query.query_tokens,
            args.index_fused_topn,
        )
        body_upper = hybrid.topn_residual_field_upper(
            metadata.body_term_upper,
            query.query_tokens,
            args.index_fused_topn,
        )
    elif mode in {
        'family',
        'workload-exact-family',
        'half-workload-exact-family',
    }:
        title_upper = hybrid.field_family_upper(
            metadata.title_term_upper,
            query.query_tokens,
            args.index_fused_family_buckets,
            exact_terms_by_field.get('title', set()),
        )
        body_upper = hybrid.field_family_upper(
            metadata.body_term_upper,
            query.query_tokens,
            args.index_fused_family_buckets,
            exact_terms_by_field.get('body', set()),
        )
    else:
        title_upper = sum(
            metadata.title_term_upper.get(token, 0.0)
            for token in query.query_tokens
        )
        body_upper = sum(
            metadata.body_term_upper.get(token, 0.0)
            for token in query.query_tokens
        )

    return query.title_weight * title_upper + query.body_weight * body_upper


def fused_node_upper_from_lexical_metadata(
    metadata_items: list[NodeLexicalUpper],
    query: oracle.QuerySpec,
    args: argparse.Namespace,
    exact_terms_by_field: dict[str, set[str]],
) -> tuple[float, ...]:
    upper: list[float] = []
    for metadata in metadata_items:
        raw_upper = node_raw_bm25_upper(
            metadata,
            query,
            args,
            exact_terms_by_field,
        )
        upper.append(
            float(
                query.bm25_weight *
                oracle.fixed_bm25_norm(
                    raw_upper,
                    oracle.DEFAULT_BM25_FIXED_PIVOT,
                )
            )
        )
    return tuple(upper)


def fused_term_centric_node_upper(
    metadata_items: list[NodeLexicalUpper],
    query: oracle.QuerySpec,
) -> tuple[tuple[float, ...], dict[str, Any]]:
    title_postings: dict[str, list[tuple[int, float]]] = {}
    body_postings: dict[str, list[tuple[int, float]]] = {}
    for node_id, metadata in enumerate(metadata_items):
        for term, upper in metadata.title_term_upper.items():
            title_postings.setdefault(term, []).append((node_id, upper))
        for term, upper in metadata.body_term_upper.items():
            body_postings.setdefault(term, []).append((node_id, upper))

    token_counts: dict[str, int] = {}
    for token in query.query_tokens:
        token_counts[token] = token_counts.get(token, 0) + 1

    raw_upper = [0.0 for _ in metadata_items]
    accessed_postings = 0
    if query.title_weight > 0.0:
        for token, token_count in token_counts.items():
            postings = title_postings.get(token, ())
            accessed_postings += len(postings)
            for node_id, upper in postings:
                raw_upper[node_id] += query.title_weight * token_count * upper
    if query.body_weight > 0.0:
        for token, token_count in token_counts.items():
            postings = body_postings.get(token, ())
            accessed_postings += len(postings)
            for node_id, upper in postings:
                raw_upper[node_id] += query.body_weight * token_count * upper

    node_upper = tuple(
        float(
            query.bm25_weight *
            oracle.fixed_bm25_norm(
                value,
                oracle.DEFAULT_BM25_FIXED_PIVOT,
            )
        )
        for value in raw_upper
    )
    total_postings = (
        sum(len(postings) for postings in title_postings.values()) +
        sum(len(postings) for postings in body_postings.values())
    )
    unique_field_terms = len(title_postings) + len(body_postings)
    fixed_bytes = total_postings * 8 + (unique_field_terms + 1) * 8
    delta_varint_bytes = 0
    for postings in (
        list(title_postings.values()) + list(body_postings.values())
    ):
        previous = 0
        for offset, (node_id, _) in enumerate(sorted(postings)):
            delta = node_id if offset == 0 else node_id - previous
            delta_varint_bytes += hybrid.varint_u32_bytes(delta) + 4
            previous = node_id
    delta_varint_bytes += (unique_field_terms + 1) * 8
    summary = {
        'term_centric_total_postings': total_postings,
        'term_centric_unique_field_terms': unique_field_terms,
        'term_centric_fixed_u32_f32_bytes_excluding_vocab': fixed_bytes,
        'term_centric_delta_varint_node_f32_bytes_excluding_vocab': (
            delta_varint_bytes
        ),
        'term_centric_query_postings_accessed': accessed_postings,
        'term_centric_query_fixed_access_bytes_excluding_vocab': (
            accessed_postings * 8
        ),
    }
    return node_upper, summary


def fused_exact_terms_by_field(
    mode: str,
    queries: list[oracle.QuerySpec],
) -> dict[str, set[str]]:
    if mode == 'workload-exact-family':
        return hybrid.workload_exact_terms_by_field(queries)
    if mode == 'half-workload-exact-family':
        return hybrid.workload_exact_terms_by_field(
            queries,
            max(1, len(queries) // 2),
        )
    return {'title': set(), 'body': set()}


def fused_upper_model_size(
    metadata_items: list[NodeLexicalUpper],
    args: argparse.Namespace,
    exact_terms_by_field: dict[str, set[str]],
) -> tuple[int, int]:
    mode = args.index_fused_upper_mode
    entries = 0

    for metadata in metadata_items:
        for field_name, term_upper in (
            ('title', metadata.title_term_upper),
            ('body', metadata.body_term_upper),
        ):
            exact_terms = exact_terms_by_field.get(field_name, set())
            if mode == 'topn-residual':
                entries += min(args.index_fused_topn, len(term_upper)) + 1
            elif mode in {
                'family',
                'workload-exact-family',
                'half-workload-exact-family',
            }:
                buckets = {
                    hybrid.stable_family_label(
                        term,
                        args.index_fused_family_buckets,
                    )
                    for term in term_upper
                    if term not in exact_terms
                }
                exact_present = set(term_upper) & exact_terms
                entries += len(buckets) + len(exact_present)
            else:
                entries += len(term_upper)

    compact_bytes = entries * 8 + (len(metadata_items) + 1) * 8
    return entries, compact_bytes


def fused_upper_model_summary(
    mode: str,
    node_upper: tuple[float, ...],
    exact_node_upper: tuple[float, ...],
    metadata_items: list[NodeLexicalUpper] | None,
    args: argparse.Namespace,
    exact_terms_by_field: dict[str, set[str]],
) -> dict[str, Any]:
    slacks: list[float] = []
    ratios: list[float] = []
    false_positive_bounds = 0
    violations = 0
    max_violation = 0.0

    for upper, exact in zip(node_upper, exact_node_upper):
        if upper + 1e-6 < exact:
            violations += 1
            max_violation = max(max_violation, exact - upper)
        slacks.append(max(0.0, upper - exact))
        if exact > 0.0:
            ratios.append(upper / exact)
        elif upper > 0.0:
            false_positive_bounds += 1

    if metadata_items is None:
        entries = 0
        compact_bytes = 0
    else:
        entries, compact_bytes = fused_upper_model_size(
            metadata_items,
            args,
            exact_terms_by_field,
        )

    return {
        'mode': mode,
        'node_count': len(node_upper),
        'entries': entries,
        'compact_u32_f32_bytes_excluding_vocab': compact_bytes,
        'family_buckets': args.index_fused_family_buckets,
        'topn_per_field': args.index_fused_topn,
        'workload_exact_title_terms': len(
            exact_terms_by_field.get('title', set())
        ),
        'workload_exact_body_terms': len(
            exact_terms_by_field.get('body', set())
        ),
        'mean_additive_slack': (
            sum(slacks) / len(slacks) if slacks else 0.0
        ),
        'max_additive_slack': max(slacks, default=0.0),
        'mean_ratio_when_exact_positive': (
            sum(ratios) / len(ratios) if ratios else 0.0
        ),
        'max_ratio_when_exact_positive': max(ratios, default=0.0),
        'false_positive_bound_count': false_positive_bounds,
        'bound_violations': violations,
        'max_bound_violation': max_violation,
    }


def fused_row_scores_for_query(
    generation: oracle.QuantizedVectorGeneration,
    query: oracle.QuerySpec,
    record_order: list[int] | None,
) -> tuple[list[float], list[float], list[tuple[float, int]]]:
    records = ordered_generation_records(generation, record_order)
    stats = oracle.build_bm25_stats([record.doc for record in records])
    lexical_enabled = oracle.has_lexical_component(query)
    # SQL vector queries treat an all-zero vector as a valid L2 query. The
    # generic Python oracle keeps all-zero vectors as a lexical-only sentinel,
    # so the PostgreSQL segment diagnostic uses this narrower rule.
    vector_enabled = (
        not math.isclose(query.vector_weight, 0.0, abs_tol=1e-12) and
        bool(query.query_vector)
    )
    row_scores: list[float] = []
    bm25_upper_by_row: list[float] = []
    ranked: list[tuple[float, int]] = []

    for record in records:
        bm25_score, vector_score, title_score, body_score = (
            oracle.raw_components_for_doc(
                record.doc,
                query,
                stats,
                'l2',
                lexical_enabled=lexical_enabled,
                vector_enabled=vector_enabled,
            )
        )
        hit = oracle.make_fixed_hit_from_raw_components(
            record.doc,
            query,
            bm25_score,
            vector_score,
            title_score,
            body_score,
            'l2',
            oracle.DEFAULT_BM25_FIXED_PIVOT,
        )
        row_scores.append(float(hit.score))
        bm25_upper_by_row.append(float(query.bm25_weight * hit.bm25_norm))
        ranked.append((float(hit.score), int(record.doc.doc_id)))
    return row_scores, bm25_upper_by_row, ranked


def tail_vector_upper_gather_order(
    records: list[Any],
    bm25_upper_by_row: list[float],
) -> list[int]:
    return [
        row
        for row, _score in sorted(
            enumerate(bm25_upper_by_row),
            key=lambda item: (
                -float(item[1]),
                int(records[int(item[0])].doc.doc_id),
            ),
        )
    ]


def source_rank_map(doc_ids: list[int]) -> dict[int, int]:
    return {doc_id: index + 1 for index, doc_id in enumerate(doc_ids)}


def rank_at_or_below(rank: Any, prefix: int) -> bool:
    return isinstance(rank, int) and rank <= prefix


def minimal_source_cover_prefixes(
    expected: list[dict[str, Any]],
) -> dict[str, Any] | None:
    vector_choices = {0}
    for item in expected:
        vector_rank = item.get('vector_rank')
        if isinstance(vector_rank, int):
            vector_choices.add(vector_rank)

    best: dict[str, Any] | None = None
    for vector_prefix in sorted(vector_choices):
        bm25_prefix = 0
        possible = True
        for item in expected:
            if rank_at_or_below(item.get('vector_rank'), vector_prefix):
                continue
            bm25_rank = item.get('bm25_rank')
            if not isinstance(bm25_rank, int):
                possible = False
                break
            bm25_prefix = max(bm25_prefix, bm25_rank)
        if not possible:
            continue
        candidate = {
            'vector_prefix': vector_prefix,
            'bm25_prefix': bm25_prefix,
            'prefix_sum': vector_prefix + bm25_prefix,
            'max_prefix': max(vector_prefix, bm25_prefix),
        }
        if best is None:
            best = candidate
            continue
        if (
            candidate['prefix_sum'],
            candidate['max_prefix'],
            candidate['vector_prefix'],
            candidate['bm25_prefix'],
        ) < (
            best['prefix_sum'],
            best['max_prefix'],
            best['vector_prefix'],
            best['bm25_prefix'],
        ):
            best = candidate
    return best


def source_policy_prefixes(
    k: int,
    vector_source_count: int,
    bm25_source_count: int,
) -> dict[str, tuple[int, int]]:
    half_k = max(1, (k + 1) // 2)
    policies = {
        'bm25_k': (0, k),
        'bm25_2k': (0, k * 2),
        'bm25_3k': (0, k * 3),
        'vector_k': (k, 0),
        'vector_2k': (k * 2, 0),
        'balanced_k': (k, k),
        'balanced_2k': (k * 2, k * 2),
        'lexical_2k_vector_half_k': (half_k, k * 2),
        'lexical_2k_vector_k': (k, k * 2),
        'vector_2k_bm25_k': (k * 2, k),
    }
    return {
        name: (
            min(vector_prefix, vector_source_count),
            min(bm25_prefix, bm25_source_count),
        )
        for name, (vector_prefix, bm25_prefix) in policies.items()
    }


def source_policy_coverages(
    expected: list[dict[str, Any]],
    vector_source_count: int,
    bm25_source_count: int,
) -> dict[str, dict[str, Any]]:
    policies = source_policy_prefixes(
        len(expected),
        vector_source_count,
        bm25_source_count,
    )
    results = {}
    for name, (vector_prefix, bm25_prefix) in policies.items():
        uncovered = []
        for item in expected:
            vector_covered = rank_at_or_below(
                item.get('vector_rank'),
                vector_prefix,
            )
            bm25_covered = rank_at_or_below(
                item.get('bm25_rank'),
                bm25_prefix,
            )
            if not (vector_covered or bm25_covered):
                uncovered.append(item['doc_id'])
        results[name] = {
            'vector_prefix': vector_prefix,
            'bm25_prefix': bm25_prefix,
            'prefix_sum': vector_prefix + bm25_prefix,
            'uncovered_expected_count': len(uncovered),
            'uncovered_doc_ids': uncovered,
        }
    return results


def source_coverage_for_query(
    records: list[oracle.QuantizedVectorRecord],
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    expected_doc_ids: tuple[int, ...],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.index_source_union_diagnostic:
        return None
    pq_index = pq.build_pq_index(
        [record.doc for record in records],
        subvector_count=args.index_source_union_pq_subvectors,
        centroid_count=args.index_source_union_pq_centroids,
        iterations=args.index_source_union_pq_iterations,
        seed=args.seed,
    )
    posting_index = pq.build_bm25_posting_index(pq_index)
    distances = pq.pq_adc_distances(pq_index, query.query_vector)
    vector_doc_ids = [
        int(pq_index.docs[row].doc_id)
        for row in sorted(
            range(len(pq_index.docs)),
            key=lambda row: (
                float(distances[row]),
                int(pq_index.docs[row].doc_id),
            ),
        )
    ]
    bm25_doc_ids = [
        int(pq_index.docs[row].doc_id)
        for _, row in pq.bm25_postings_ranked_candidates(
            pq_index,
            posting_index,
            query,
            stats,
        )
    ]
    vector_ranks = source_rank_map(vector_doc_ids)
    bm25_ranks = source_rank_map(bm25_doc_ids)
    expected = []
    vector_required = 0
    bm25_required = 0
    best_required = 0
    for doc_id in expected_doc_ids:
        vector_rank = vector_ranks.get(doc_id)
        bm25_rank = bm25_ranks.get(doc_id)
        source_ranks = [
            rank for rank in (vector_rank, bm25_rank)
            if rank is not None
        ]
        best_source_rank = min(source_ranks) if source_ranks else None

        if vector_rank is not None:
            vector_required = max(vector_required, vector_rank)
        if bm25_rank is not None:
            bm25_required = max(bm25_required, bm25_rank)
        if best_source_rank is not None:
            best_required = max(best_required, best_source_rank)
        expected.append({
            'doc_id': doc_id,
            'vector_rank': vector_rank,
            'bm25_rank': bm25_rank,
            'best_source_rank': best_source_rank,
        })
    return {
        'expected': expected,
        'vector_source_count': len(vector_doc_ids),
        'bm25_source_count': len(bm25_doc_ids),
        'required_vector_prefix_for_all_expected': vector_required,
        'required_bm25_prefix_for_all_expected': bm25_required,
        'required_best_source_prefix_for_all_expected': best_required,
        'minimal_source_cover': minimal_source_cover_prefixes(expected),
        'policy_source_covers': source_policy_coverages(
            expected,
            len(vector_doc_ids),
            len(bm25_doc_ids),
        ),
        'pq_build_ms': pq_index.build_ms,
        'bm25_posting_build_ms': posting_index.build_ms,
    }


def build_fused_diagnostic_payload(
    segment_path: Path,
    generation: oracle.QuantizedVectorGeneration,
    query: oracle.QuerySpec,
    record_order: list[int] | None,
    workload_queries: list[oracle.QuerySpec],
    args: argparse.Namespace,
) -> FusedDiagnosticPayload | None:
    records = ordered_generation_records(generation, record_order)
    if not records:
        return None

    stats = oracle.build_bm25_stats([record.doc for record in records])
    row_scores, bm25_upper_by_row, ranked = fused_row_scores_for_query(
        generation,
        query,
        record_order,
    )

    exact_node_upper = fused_node_bm25_upper_from_segment(
        segment_path,
        bm25_upper_by_row,
    )
    exact_terms_by_field = fused_exact_terms_by_field(
        args.index_fused_upper_mode,
        workload_queries,
    )
    metadata_items: list[NodeLexicalUpper] | None = None
    if args.index_fused_upper_mode == 'row-exact':
        node_bm25_upper = exact_node_upper
        term_centric_summary: dict[str, Any] = {}
    else:
        metadata_items = fused_node_lexical_upper_from_segment(
            segment_path,
            records,
            stats,
        )
        if args.index_fused_upper_mode == 'term-centric-exact':
            node_bm25_upper, term_centric_summary = (
                fused_term_centric_node_upper(metadata_items, query)
            )
        else:
            node_bm25_upper = fused_node_upper_from_lexical_metadata(
                metadata_items,
                query,
                args,
                exact_terms_by_field,
            )
            term_centric_summary = {}
    upper_model = fused_upper_model_summary(
        args.index_fused_upper_mode,
        node_bm25_upper,
        exact_node_upper,
        metadata_items,
        args,
        exact_terms_by_field,
    )
    upper_model.update(term_centric_summary)
    expected_doc_ids = tuple(
        doc_id
        for _, doc_id in sorted(ranked, key=lambda item: (-item[0], item[1]))[
            :query.k
        ]
    )
    source_coverage = source_coverage_for_query(
        records,
        query,
        stats,
        expected_doc_ids,
        args,
    )
    return FusedDiagnosticPayload(
        node_bm25_upper=node_bm25_upper,
        row_scores=tuple(row_scores),
        query_terms=tuple(query.query_tokens),
        field_names=tuple(
            name
            for name, weight in (
                ('title', query.title_weight),
                ('body', query.body_weight),
            )
            if weight > 0.0
        ),
        field_weights=tuple(
            float(weight)
            for _, weight in (
                ('title', query.title_weight),
                ('body', query.body_weight),
            )
            if weight > 0.0
        ),
        bm25_weight=float(query.bm25_weight),
        vector_weight=float(query.vector_weight),
        expected_doc_ids=expected_doc_ids,
        upper_model=upper_model,
        source_coverage=source_coverage,
    )


def write_synthetic_segment_and_query(
    root: Path,
    args: argparse.Namespace,
) -> tuple[
    Path,
    Path,
    tuple[float, ...],
    dict[str, Any],
    FusedDiagnosticPayload | None,
]:
    documents = partition_documents(
        make_documents(args.docs, args.dimensions, args.seed),
        args,
    )
    generation = oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=args.levels,
        generation_id=1,
    )
    query = make_query(args.dimensions, args.seed)
    segment_path = root / 'generation.bm25vseg'
    query_path = root / 'query.f32'
    fused_query = make_vector_only_query('synthetic', query, args.k)
    shard_forest = optional_shard_forest_metadata(
        generation,
        args,
        score_query=fused_query if needs_generation_fusion_metadata(args) else None,
    )

    segment_format.write_generation_segment(
        generation,
        segment_path,
        block_size=args.segment_block_size,
        record_order=shard_forest.record_order,
        shard_forest_metadata=shard_forest.metadata,
    )
    segment_format.write_query_vector(QueryVector(query), query_path)
    fused = (
        build_fused_diagnostic_payload(
            segment_path,
            generation,
            fused_query,
            shard_forest.record_order,
            [],
            args,
        )
        if needs_generation_fusion_metadata(args) and args.shard_forest_metadata
        else None
    )
    return segment_path, query_path, query, {
        'mode': 'synthetic',
        'documents': args.docs,
        'query_count': 1,
        'query_index': 0,
        'query_name': 'synthetic',
        'vector_dim': args.dimensions,
        'segment_partition_mode': args.segment_partition_mode,
        'shard_forest': shard_forest.summary,
    }, fused


def write_clustered_synthetic_segment_and_query(
    root: Path,
    args: argparse.Namespace,
) -> tuple[
    Path,
    Path,
    tuple[float, ...],
    dict[str, Any],
    FusedDiagnosticPayload | None,
]:
    documents = partition_documents(
        make_clustered_documents(
            args.docs,
            args.dimensions,
            args.segment_block_size,
        ),
        args,
    )
    generation = oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=args.levels,
        generation_id=1,
    )
    query = tuple(0.0 for _ in range(args.dimensions))
    segment_path = root / 'generation.bm25vseg'
    query_path = root / 'query.f32'
    fused_query = make_vector_only_query('near-origin-cluster', query, args.k)
    shard_forest = optional_shard_forest_metadata(
        generation,
        args,
        score_query=fused_query if needs_generation_fusion_metadata(args) else None,
    )

    segment_format.write_generation_segment(
        generation,
        segment_path,
        block_size=args.segment_block_size,
        record_order=shard_forest.record_order,
        shard_forest_metadata=shard_forest.metadata,
    )
    segment_format.write_query_vector(QueryVector(query), query_path)
    fused = (
        build_fused_diagnostic_payload(
            segment_path,
            generation,
            fused_query,
            shard_forest.record_order,
            [],
            args,
        )
        if needs_generation_fusion_metadata(args) and args.shard_forest_metadata
        else None
    )
    return segment_path, query_path, query, {
        'mode': 'clustered-synthetic',
        'documents': args.docs,
        'query_count': 1,
        'query_index': 0,
        'query_name': 'near-origin-cluster',
        'vector_dim': args.dimensions,
        'cluster_block_size': args.segment_block_size,
        'segment_partition_mode': args.segment_partition_mode,
        'shard_forest': shard_forest.summary,
    }, fused


def write_fixture_segment_and_query(
    root: Path,
    args: argparse.Namespace,
) -> tuple[
    Path,
    Path,
    tuple[float, ...],
    dict[str, Any],
    FusedDiagnosticPayload | None,
]:
    documents, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    if not documents:
        raise ValueError('fixture did not load any documents')
    if not queries:
        raise ValueError('fixture did not load any queries')
    if args.query_index < 0 or args.query_index >= len(queries):
        raise ValueError('--query-index is outside the loaded query range')
    query_spec = queries[args.query_index]
    if not query_spec.query_vector:
        raise ValueError('selected query does not contain a vector')
    if len(query_spec.query_vector) != len(documents[0].vector):
        raise ValueError('query and document vector dimensions do not match')

    generation = build_compacted_generation(
        partition_documents(documents, args),
        args,
    )
    segment_path = root / 'generation.bm25vseg'
    query_path = root / 'query.f32'
    shard_forest = optional_shard_forest_metadata(
        generation,
        args,
        queries,
        query_spec if needs_generation_fusion_metadata(args) else None,
    )
    segment_format.write_generation_segment(
        generation,
        segment_path,
        block_size=args.segment_block_size,
        record_order=shard_forest.record_order,
        shard_forest_metadata=shard_forest.metadata,
    )
    segment_format.write_query_vector(query_spec, query_path)
    fused = (
        build_fused_diagnostic_payload(
            segment_path,
            generation,
            query_spec,
            shard_forest.record_order,
            queries,
            args,
        )
        if needs_generation_fusion_metadata(args) and args.shard_forest_metadata
        else None
    )
    return segment_path, query_path, query_spec.query_vector, {
        'mode': 'fixture-jsonl',
        'name': dataset_name,
        'documents': len(documents),
        'query_count': len(queries),
        'query_index': args.query_index,
        'query_name': query_spec.name,
        'vector_dim': len(documents[0].vector),
        'segment_partition_mode': args.segment_partition_mode,
        'shard_forest': shard_forest.summary,
        'query_labels': field_term_query_labels(query_spec),
    }, fused


def write_segment_and_query(
    root: Path,
    args: argparse.Namespace,
) -> tuple[
    Path,
    Path,
    tuple[float, ...],
    dict[str, Any],
    FusedDiagnosticPayload | None,
]:
    if args.dataset_mode == 'fixture-jsonl':
        return write_fixture_segment_and_query(root, args)
    if args.dataset_mode == 'clustered-synthetic':
        return write_clustered_synthetic_segment_and_query(root, args)
    return write_synthetic_segment_and_query(root, args)


def block_pruning_summary(explain: tuple[Any, ...] | None) -> dict[str, Any] | None:
    if explain is None or len(explain) < 13:
        return None

    blocks_total = int(explain[9])
    blocks_scanned = int(explain[10])
    blocks_skipped = int(explain[11])
    block_size = int(explain[12])
    return {
        'blocks_total': blocks_total,
        'blocks_scanned': blocks_scanned,
        'blocks_skipped': blocks_skipped,
        'block_size': block_size,
        'skip_ratio': (
            blocks_skipped / blocks_total
            if blocks_total else 0.0
        ),
    }


def shard_layout_summary(explain: tuple[Any, ...] | None) -> dict[str, Any] | None:
    if explain is None or len(explain) < 17:
        return None

    shards_total = int(explain[13])
    shards_scanned = int(explain[14])
    shards_skipped = int(explain[15])
    metadata_bytes = int(explain[16])
    return {
        'shards_total': shards_total,
        'shards_scanned': shards_scanned,
        'shards_skipped': shards_skipped,
        'shard_layout_metadata_bytes': metadata_bytes,
        'skip_ratio': (
            shards_skipped / shards_total
            if shards_total else 0.0
        ),
    }


def explain_compressed_bytes(explain: list[Any] | tuple[Any, ...] | None) -> int:
    if explain is None or len(explain) < 4:
        return 0
    return int(explain[3])


def timing_stats(timings: list[float]) -> dict[str, Any]:
    if not timings:
        return {
            'repeat_count': 0,
            'mean_ms': 0.0,
            'median_ms': 0.0,
            'trimmed_mean_ms': 0.0,
            'min_ms': 0.0,
            'max_ms': 0.0,
        }

    ordered = sorted(timings)
    count = len(ordered)
    midpoint = count // 2
    if count % 2:
        median = ordered[midpoint]
    else:
        median = (ordered[midpoint - 1] + ordered[midpoint]) / 2.0
    trim = 1 if count >= 5 else 0
    trimmed = ordered[trim:count - trim] if trim else ordered
    return {
        'repeat_count': count,
        'mean_ms': sum(timings) / count,
        'median_ms': median,
        'trimmed_mean_ms': sum(trimmed) / len(trimmed),
        'min_ms': ordered[0],
        'max_ms': ordered[-1],
    }


def fused_source_summary(
    explain: list[Any] | tuple[Any, ...] | None,
) -> dict[str, Any] | None:
    if explain is None or len(explain) < 18:
        return None

    bm25_dominant = int(explain[15])
    vector_dominant = int(explain[16])
    total = bm25_dominant + vector_dominant
    summary = {
        'mean_popped_bm25_upper': float(explain[13]),
        'mean_popped_vector_upper': float(explain[14]),
        'bm25_upper_dominant_nodes': bm25_dominant,
        'vector_upper_dominant_nodes': vector_dominant,
        'hivf_shards_loaded': int(explain[17]),
        'bm25_upper_dominant_ratio': (
            bm25_dominant / total if total else 0.0
        ),
    }
    if len(explain) >= 24:
        matched_shards = int(explain[18])
        unmatched_shards = int(explain[19])
        matched_nodes = int(explain[20])
        unmatched_nodes = int(explain[21])
        matched_hivf = int(explain[22])
        unmatched_hivf = int(explain[23])
        shard_total = matched_shards + unmatched_shards
        node_total = matched_nodes + unmatched_nodes
        hivf_total = matched_hivf + unmatched_hivf
        summary.update({
            'query_label_matched_shards': matched_shards,
            'query_label_unmatched_shards': unmatched_shards,
            'query_label_matched_nodes_popped': matched_nodes,
            'query_label_unmatched_nodes_popped': unmatched_nodes,
            'query_label_matched_hivf_shards_loaded': matched_hivf,
            'query_label_unmatched_hivf_shards_loaded': unmatched_hivf,
            'query_label_matched_shard_ratio': (
                matched_shards / shard_total if shard_total else 0.0
            ),
            'query_label_matched_node_pop_ratio': (
                matched_nodes / node_total if node_total else 0.0
            ),
            'query_label_matched_hivf_load_ratio': (
                matched_hivf / hivf_total if hivf_total else 0.0
            ),
        })
    if len(explain) >= 31:
        summary.update({
            'phase_timing_ms': {
                'preload_shards': float(explain[24]),
                'upper_source': float(explain[25]),
                'score_source_setup': float(explain[26]),
                'scan_load_shards': float(explain[27]),
                'frontier': float(explain[28]),
                'hivf_load': float(explain[29]),
                'score_lookup': float(explain[30]),
            },
        })
    return summary


def bm25v_source_union_pressure_class(
    summary: dict[str, Any],
) -> str:
    stop_reason = str(summary.get('stop_reason') or '')
    exact_evaluations = int(summary.get('exact_score_evaluations') or 0)
    stream_refs = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_stream_decoded_refs',
        ) or 0
    )
    stream_bytes = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_stream_decoded_bytes',
        ) or 0
    )
    stream_labels = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_stream_matched_labels',
        ) or 0
    )

    if exact_evaluations >= 50 or 'ladder' in stop_reason:
        return 'exact_eval_heavy'
    if stream_refs >= 4000 or stream_bytes >= 20000 or stream_labels >= 32:
        return 'stream_pressure_heavy'
    return 'ordinary'


def annotate_bm25v_source_union_pressure_class(
    summary: dict[str, Any],
) -> dict[str, Any]:
    stream_refs = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_stream_decoded_refs',
        ) or 0
    )
    stream_bytes = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_stream_decoded_bytes',
        ) or 0
    )
    stream_labels = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_stream_matched_labels',
        ) or 0
    )
    summary['pressure_class'] = bm25v_source_union_pressure_class(summary)
    summary['stream_pressure_score'] = (
        float(stream_refs) +
        (float(stream_bytes) / 16.0) +
        (float(stream_labels) * 16.0)
    )
    return summary


def source_union_summary(
    explain: list[Any] | tuple[Any, ...] | None,
) -> dict[str, Any] | None:
    if explain is None or len(explain) < 18:
        return None
    if len(explain) >= 38:
        has_bound_diagnostics = len(explain) >= 40
        vector_candidate_offset = 17 if has_bound_diagnostics else 15
        setup_breakdown_offset = 28 if has_bound_diagnostics else 26
        decode_detail_offset = 33 if has_bound_diagnostics else 31
        summary = {
            'result_count': int(explain[1]),
            'exact_rerank_count': int(explain[2]),
            'exact_score_evaluations': int(explain[3]),
            'vector_probe_score_evaluations': int(explain[4]),
            'bm25_probe_score_evaluations': int(explain[5]),
            'bm25_bound_skippable_probes': int(explain[6])
            if has_bound_diagnostics else 0,
            'bm25_bound_skippable_score_evaluations': int(explain[7])
            if has_bound_diagnostics else 0,
            'expansions': int(explain[8] if has_bound_diagnostics else explain[6]),
            'vector_source_count': int(
                explain[9] if has_bound_diagnostics else explain[7]
            ),
            'bm25_source_count': int(
                explain[10] if has_bound_diagnostics else explain[8]
            ),
            'vector_order_count': int(
                explain[11] if has_bound_diagnostics else explain[9]
            ),
            'bm25_order_count': int(
                explain[12] if has_bound_diagnostics else explain[10]
            ),
            'vector_scanned_rows': int(
                explain[13] if has_bound_diagnostics else explain[11]
            ),
            'vector_scan_ranges': int(
                explain[14] if has_bound_diagnostics else explain[12]
            ),
            'vector_label_matched_ranges': int(
                explain[15] if has_bound_diagnostics else explain[13]
            ),
            'bm25_touched_rows': int(
                explain[16] if has_bound_diagnostics else explain[14]
            ),
            'vector_candidate_count': int(explain[vector_candidate_offset]),
            'bm25_candidate_count': int(explain[vector_candidate_offset + 1]),
            'union_candidate_count': int(explain[vector_candidate_offset + 2]),
            'final_vector_multiplier': float(
                explain[vector_candidate_offset + 3]
            ),
            'final_bm25_multiplier': float(
                explain[vector_candidate_offset + 4]
            ),
            'stop_reason': str(explain[vector_candidate_offset + 5]),
            'payload_pages': int(explain[vector_candidate_offset + 6]),
            'phase_timing_ms': {
                'vector_source': float(explain[vector_candidate_offset + 7]),
                'bm25_source': float(explain[vector_candidate_offset + 8]),
                'score_source_setup': float(
                    explain[vector_candidate_offset + 9]
                ),
                'adaptive': float(explain[vector_candidate_offset + 10]),
            },
            'score_source_setup_breakdown_ms': {
                'vector_setup': float(explain[setup_breakdown_offset]),
                'lexical_metadata': float(explain[setup_breakdown_offset + 1]),
                'lexical_lookup': float(explain[setup_breakdown_offset + 2]),
                'lexical_decode': float(explain[setup_breakdown_offset + 3]),
                'lexical_dense_build': float(
                    explain[setup_breakdown_offset + 4]
                ),
            },
            'score_source_lexical_decode_detail': {
                'alloc_ms': float(explain[decode_detail_offset]),
                'payload_copy_ms': float(explain[decode_detail_offset + 1]),
                'posting_lists': int(explain[decode_detail_offset + 2]),
                'postings': int(explain[decode_detail_offset + 3]),
                'payload_bytes': int(explain[decode_detail_offset + 4]),
                'payload_cache_hits': int(explain[decode_detail_offset + 5]),
                'payload_cache_misses': int(explain[decode_detail_offset + 6]),
            },
        }
        summary['vector_discarded_probe_score_evaluations'] = (
            int(explain[40]) if len(explain) >= 42 else 0
        )
        summary['bm25_discarded_probe_score_evaluations'] = (
            int(explain[41]) if len(explain) >= 42 else 0
        )
        if len(explain) >= 48:
            summary['bm25_bound_tail_rows'] = int(explain[42])
            summary['bm25_bound_cheap_safe_rows'] = int(explain[43])
            summary['bm25_bound_cheap_threat_rows'] = int(explain[44])
            summary['bm25_bound_vector_safe_rows'] = int(explain[45])
            summary['bm25_bound_exact_safe_rows'] = int(explain[46])
            summary['bm25_bound_exact_threat_rows'] = int(explain[47])
        if len(explain) >= 50:
            summary['bm25_bound_vector_upper_cache_hits'] = int(explain[48])
            summary['bm25_bound_vector_upper_cache_misses'] = int(explain[49])
        if len(explain) >= 51:
            summary['bm25_bound_vector_upper_contiguous_ranges'] = int(
                explain[50]
            )
        if len(explain) >= 61:
            summary['bm25_bound_vector_upper_prefetch_batches'] = int(
                explain[51]
            )
            summary['bm25_bound_vector_upper_prefetch_rows'] = int(explain[52])
            summary['bm25_bound_vector_upper_prefetch_unique_rows'] = int(
                explain[53]
            )
            summary['bm25_bound_vector_upper_prefetch_duplicate_rows'] = int(
                explain[54]
            )
            summary[
                'bm25_bound_vector_upper_prefetch_contiguous_ranges'
            ] = int(explain[55])
            summary['bm25_bound_vector_upper_prefetch_span_rows'] = int(
                explain[56]
            )
            summary['bm25_bound_vector_upper_prefetch_range_reads'] = int(
                explain[57]
            )
            summary['bm25_bound_vector_upper_prefetch_range_read_rows'] = int(
                explain[58]
            )
            summary[
                'bm25_bound_vector_upper_prefetch_range_overread_rows'
            ] = int(explain[59])
            summary['bm25_bound_vector_upper_prefetch_ms'] = float(explain[60])
        if len(explain) >= 67:
            summary[
                'bm25_bound_vector_upper_prefetch_field_term_rows'
            ] = int(explain[60])
            summary[
                'bm25_bound_vector_upper_prefetch_field_term_unknown_rows'
            ] = int(explain[61])
            summary[
                'bm25_bound_vector_upper_prefetch_field_term_unmatched_rows'
            ] = int(explain[62])
            summary[
                'bm25_bound_vector_upper_prefetch_field_term_multi_rows'
            ] = int(explain[63])
            summary[
                'bm25_bound_vector_upper_prefetch_field_term_label_hits'
            ] = int(explain[64])
            summary[
                'bm25_bound_vector_upper_prefetch_field_term_distinct_labels'
            ] = int(explain[65])
            if len(explain) >= 73:
                summary[
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_block_rows'
                ] = int(explain[66])
                summary[
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_payload_blocks'
                ] = int(explain[67])
                summary[
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_label_blocks'
                ] = int(explain[68])
                summary[
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_read_estimate'
                ] = int(explain[69])
                summary[
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_read_gain'
                ] = float(explain[70])
                summary[
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_storage_ratio'
                ] = float(explain[71])
                if len(explain) >= 80:
                    summary[
                        'bm25_bound_vector_upper_prefetch_field_term_'
                        'stream_query_labels'
                    ] = int(explain[72])
                    summary[
                        'bm25_bound_vector_upper_prefetch_field_term_'
                        'stream_section_labels'
                    ] = int(explain[73])
                    summary[
                        'bm25_bound_vector_upper_prefetch_field_term_'
                        'stream_matched_labels'
                    ] = int(explain[74])
                    summary[
                        'bm25_bound_vector_upper_prefetch_field_term_'
                        'stream_block_refs'
                    ] = int(explain[75])
                    summary[
                        'bm25_bound_vector_upper_prefetch_field_term_'
                        'stream_decoded_refs'
                    ] = int(explain[76])
                    summary[
                        'bm25_bound_vector_upper_prefetch_field_term_'
                        'stream_decoded_bytes'
                    ] = int(explain[77])
                    summary[
                        'bm25_bound_vector_upper_prefetch_field_term_'
                        'stream_decode_ms'
                    ] = float(explain[78])
                    summary['bm25_bound_vector_upper_prefetch_ms'] = float(
                        explain[79]
                    )
                    if len(explain) >= 81:
                        summary[
                            'bm25_bound_vector_upper_prefetch_field_term_'
                            'stream_prefetched'
                        ] = int(explain[80])
                    if len(explain) >= 84:
                        summary[
                            'bm25_bound_vector_upper_prefetch_field_term_'
                            'stream_row_cap'
                        ] = int(explain[81])
                        summary[
                            'bm25_bound_vector_upper_prefetch_field_term_'
                            'stream_rows'
                        ] = int(explain[82])
                        summary[
                            'bm25_bound_vector_upper_prefetch_field_term_'
                            'stream_over_cap'
                        ] = int(explain[83])
                    if len(explain) >= 86:
                        summary[
                            'bm25_bound_vector_upper_prefetch_gather_map_reads'
                        ] = int(explain[84])
                        summary[
                            'bm25_bound_vector_upper_prefetch_'
                            'gather_record_reads'
                        ] = int(explain[85])
                    if len(explain) >= 91:
                        summary[
                            'source_union_probe_bound_checked_rows'
                        ] = int(explain[86])
                        summary[
                            'source_union_probe_bound_skipped_rows'
                        ] = int(explain[87])
                        summary[
                            'source_union_probe_bound_'
                            'vector_upper_cache_hits'
                        ] = int(explain[88])
                        summary[
                            'source_union_probe_bound_'
                            'vector_upper_cache_misses'
                        ] = int(explain[89])
                        summary['source_union_probe_bound_ms'] = float(
                            explain[90]
                        )
                    if len(explain) >= 97:
                        summary[
                            'score_source_lexical_block_upper_enabled'
                        ] = int(explain[91])
                        summary[
                            'score_source_lexical_block_upper_block_rows'
                        ] = int(explain[92])
                        summary[
                            'score_source_lexical_block_upper_block_count'
                        ] = int(explain[93])
                        summary[
                            'score_source_lexical_block_upper_matched_labels'
                        ] = int(explain[94])
                        summary[
                            'score_source_lexical_block_upper_refs'
                        ] = int(explain[95])
                        summary[
                            'score_source_lexical_block_upper_distinct_blocks'
                        ] = int(explain[96])
                    if len(explain) >= 99:
                        summary[
                            'score_source_lexical_block_upper_'
                            'source_order_checked_rows'
                        ] = int(explain[97])
                        summary[
                            'score_source_lexical_block_upper_'
                            'source_order_pruned_rows'
                        ] = int(explain[98])
                else:
                    summary['bm25_bound_vector_upper_prefetch_ms'] = float(
                        explain[72]
                    )
            else:
                summary['bm25_bound_vector_upper_prefetch_ms'] = float(
                    explain[66]
                )
            rows = summary[
                'bm25_bound_vector_upper_prefetch_field_term_rows'
            ]
            label_hits = summary[
                'bm25_bound_vector_upper_prefetch_field_term_label_hits'
            ]
            distinct_labels = summary[
                'bm25_bound_vector_upper_prefetch_field_term_distinct_labels'
            ]
            range_reads = summary[
                'bm25_bound_vector_upper_prefetch_range_reads'
            ]
            summary[
                'bm25_bound_vector_upper_prefetch_field_term_label_fanout_ratio'
            ] = label_hits / rows if rows else None
            summary[
                'bm25_bound_vector_upper_prefetch_field_term_read_ratio'
            ] = distinct_labels / range_reads if range_reads else None
            summary.update(field_term_row_upper_layout_estimate(summary))
        return annotate_bm25v_source_union_pressure_class(summary)
    if len(explain) >= 24:
        vector_candidate_offset = 13
        summary = {
            'result_count': int(explain[1]),
            'exact_rerank_count': int(explain[2]),
            'exact_score_evaluations': int(explain[3]),
            'expansions': int(explain[4]),
            'vector_source_count': int(explain[5]),
            'bm25_source_count': int(explain[6]),
            'vector_order_count': int(explain[7]),
            'bm25_order_count': int(explain[8]),
            'vector_scanned_rows': int(explain[9]),
            'vector_scan_ranges': int(explain[10]),
            'vector_label_matched_ranges': int(explain[11]),
            'bm25_touched_rows': int(explain[12]),
            'vector_candidate_count': int(explain[vector_candidate_offset]),
            'bm25_candidate_count': int(explain[vector_candidate_offset + 1]),
            'union_candidate_count': int(explain[vector_candidate_offset + 2]),
            'final_vector_multiplier': float(
                explain[vector_candidate_offset + 3]
            ),
            'final_bm25_multiplier': float(
                explain[vector_candidate_offset + 4]
            ),
            'stop_reason': str(explain[vector_candidate_offset + 5]),
            'payload_pages': int(explain[vector_candidate_offset + 6]),
            'phase_timing_ms': {
                'vector_source': float(explain[vector_candidate_offset + 7]),
                'bm25_source': float(explain[vector_candidate_offset + 8]),
                'score_source_setup': float(
                    explain[vector_candidate_offset + 9]
                ),
                'adaptive': float(explain[vector_candidate_offset + 10]),
            },
        }
        if len(explain) >= 29:
            summary['score_source_setup_breakdown_ms'] = {
                'vector_setup': float(explain[24]),
                'lexical_metadata': float(explain[25]),
                'lexical_lookup': float(explain[26]),
                'lexical_decode': float(explain[27]),
                'lexical_dense_build': float(explain[28]),
            }
        if len(explain) >= 36:
            summary['score_source_lexical_decode_detail'] = {
                'alloc_ms': float(explain[29]),
                'payload_copy_ms': float(explain[30]),
                'posting_lists': int(explain[31]),
                'postings': int(explain[32]),
                'payload_bytes': int(explain[33]),
                'payload_cache_hits': int(explain[34]),
                'payload_cache_misses': int(explain[35]),
            }
        return annotate_bm25v_source_union_pressure_class(summary)
    if len(explain) >= 22:
        vector_candidate_offset = 11
        return annotate_bm25v_source_union_pressure_class({
            'result_count': int(explain[1]),
            'exact_rerank_count': int(explain[2]),
            'exact_score_evaluations': int(explain[3]),
            'expansions': int(explain[4]),
            'vector_source_count': int(explain[5]),
            'bm25_source_count': int(explain[6]),
            'vector_scanned_rows': int(explain[7]),
            'vector_scan_ranges': int(explain[8]),
            'vector_label_matched_ranges': int(explain[9]),
            'bm25_touched_rows': int(explain[10]),
            'vector_candidate_count': int(explain[vector_candidate_offset]),
            'bm25_candidate_count': int(explain[vector_candidate_offset + 1]),
            'union_candidate_count': int(explain[vector_candidate_offset + 2]),
            'final_vector_multiplier': float(
                explain[vector_candidate_offset + 3]
            ),
            'final_bm25_multiplier': float(
                explain[vector_candidate_offset + 4]
            ),
            'stop_reason': str(explain[vector_candidate_offset + 5]),
            'payload_pages': int(explain[vector_candidate_offset + 6]),
            'phase_timing_ms': {
                'vector_source': float(explain[vector_candidate_offset + 7]),
                'bm25_source': float(explain[vector_candidate_offset + 8]),
                'score_source_setup': float(
                    explain[vector_candidate_offset + 9]
                ),
                'adaptive': float(explain[vector_candidate_offset + 10]),
            },
        })
    return annotate_bm25v_source_union_pressure_class({
        'result_count': int(explain[1]),
        'exact_rerank_count': int(explain[2]),
        'exact_score_evaluations': int(explain[3]),
        'expansions': int(explain[4]),
        'vector_source_count': int(explain[5]),
        'bm25_source_count': int(explain[6]),
        'vector_candidate_count': int(explain[7]),
        'bm25_candidate_count': int(explain[8]),
        'union_candidate_count': int(explain[9]),
        'final_vector_multiplier': float(explain[10]),
        'final_bm25_multiplier': float(explain[11]),
        'stop_reason': str(explain[12]),
        'payload_pages': int(explain[13]),
        'phase_timing_ms': {
            'vector_source': float(explain[14]),
            'bm25_source': float(explain[15]),
            'score_source_setup': float(explain[16]),
            'adaptive': float(explain[17]),
        },
    })


def field_term_row_upper_layout_estimate(
    summary: dict[str, Any],
) -> dict[str, int | float | None]:
    rows = int(
        summary.get('bm25_bound_vector_upper_prefetch_field_term_rows') or 0
    )
    if rows <= 0:
        return {
            'field_term_compact_layout_block_rows': (
                FIELD_TERM_COMPACT_BLOCK_ROWS
            ),
            'field_term_compact_layout_coverage_ratio': None,
            'field_term_compact_layout_read_estimate': None,
            'field_term_compact_layout_read_gain': None,
            'field_term_compact_layout_storage_ratio': None,
            'field_term_naive_label_layout_read_estimate': None,
            'field_term_naive_label_layout_read_gain': None,
            'field_term_naive_label_layout_storage_ratio': None,
            'field_term_compact_layout_best_block_rows': None,
            'field_term_compact_layout_best_pointer_bytes': None,
            'field_term_compact_layout_best_read_estimate': None,
            'field_term_compact_layout_best_read_gain': None,
            'field_term_compact_layout_best_overread_ratio': None,
            'field_term_compact_layout_best_storage_ratio': None,
        }

    unknown_rows = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_unknown_rows'
        ) or 0
    )
    unmatched_rows = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_unmatched_rows'
        ) or 0
    )
    label_hits = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_label_hits'
        ) or 0
    )
    distinct_labels = int(
        summary.get(
            'bm25_bound_vector_upper_prefetch_field_term_distinct_labels'
        ) or 0
    )
    range_reads = int(
        summary.get('bm25_bound_vector_upper_prefetch_range_reads') or 0
    )
    covered_rows = max(0, rows - unknown_rows - unmatched_rows)
    payload_bytes = FIELD_TERM_ROW_UPPER_PAYLOAD_BYTES
    pointer_bytes = FIELD_TERM_ROW_POINTER_BYTES
    label_header_bytes = FIELD_TERM_LABEL_HEADER_BYTES
    base_storage_bytes = rows * payload_bytes
    naive_read_estimate = distinct_labels if distinct_labels > 0 else None
    naive_storage_bytes = label_hits * payload_bytes
    compact_payload_blocks = math.ceil(
        rows / FIELD_TERM_COMPACT_BLOCK_ROWS
    )
    compact_read_estimate = distinct_labels + compact_payload_blocks
    compact_storage_bytes = (
        base_storage_bytes
        + label_hits * pointer_bytes
        + distinct_labels * label_header_bytes
    )
    best_candidate = field_term_compact_best_candidate(
        rows=rows,
        label_hits=label_hits,
        distinct_labels=distinct_labels,
        range_reads=range_reads,
        base_storage_bytes=base_storage_bytes,
    )
    return {
        'field_term_compact_layout_block_rows': (
            FIELD_TERM_COMPACT_BLOCK_ROWS
        ),
        'field_term_compact_layout_coverage_ratio': covered_rows / rows,
        'field_term_compact_layout_read_estimate': compact_read_estimate,
        'field_term_compact_layout_read_gain': (
            range_reads / compact_read_estimate
            if compact_read_estimate and range_reads
            else None
        ),
        'field_term_compact_layout_storage_ratio': (
            compact_storage_bytes / base_storage_bytes
            if base_storage_bytes
            else None
        ),
        'field_term_naive_label_layout_read_estimate': naive_read_estimate,
        'field_term_naive_label_layout_read_gain': (
            range_reads / naive_read_estimate
            if naive_read_estimate and range_reads
            else None
        ),
        'field_term_naive_label_layout_storage_ratio': (
            naive_storage_bytes / base_storage_bytes
            if base_storage_bytes
            else None
        ),
        'field_term_compact_layout_best_block_rows': (
            best_candidate['block_rows'] if best_candidate else None
        ),
        'field_term_compact_layout_best_pointer_bytes': (
            best_candidate['pointer_bytes'] if best_candidate else None
        ),
        'field_term_compact_layout_best_read_estimate': (
            best_candidate['read_estimate'] if best_candidate else None
        ),
        'field_term_compact_layout_best_read_gain': (
            best_candidate['read_gain'] if best_candidate else None
        ),
        'field_term_compact_layout_best_overread_ratio': (
            best_candidate['overread_ratio'] if best_candidate else None
        ),
        'field_term_compact_layout_best_storage_ratio': (
            best_candidate['storage_ratio'] if best_candidate else None
        ),
    }


def field_term_compact_best_candidate(
    *,
    rows: int,
    label_hits: int,
    distinct_labels: int,
    range_reads: int,
    base_storage_bytes: int,
) -> dict[str, int | float] | None:
    best_candidate: dict[str, int | float] | None = None
    for block_rows in FIELD_TERM_COMPACT_BLOCK_ROW_OPTIONS:
        payload_blocks = math.ceil(rows / block_rows)
        read_estimate = distinct_labels + payload_blocks
        read_row_estimate = payload_blocks * block_rows
        overread_ratio = (read_row_estimate - rows) / rows
        for pointer_bytes in FIELD_TERM_COMPACT_POINTER_BYTE_OPTIONS:
            storage_bytes = (
                base_storage_bytes
                + label_hits * pointer_bytes
                + distinct_labels * FIELD_TERM_LABEL_HEADER_BYTES
            )
            storage_ratio = storage_bytes / base_storage_bytes
            if storage_ratio > FIELD_TERM_COMPACT_MAX_STORAGE_RATIO:
                continue
            if overread_ratio > FIELD_TERM_COMPACT_MAX_OVERREAD_RATIO:
                continue
            candidate = {
                'block_rows': block_rows,
                'pointer_bytes': pointer_bytes,
                'read_estimate': read_estimate,
                'read_gain': (
                    range_reads / read_estimate
                    if read_estimate and range_reads
                    else 0.0
                ),
                'overread_ratio': overread_ratio,
                'storage_ratio': storage_ratio,
            }
            if best_candidate is None:
                best_candidate = candidate
                continue
            if candidate['read_gain'] > best_candidate['read_gain']:
                best_candidate = candidate
    return best_candidate


def source_union_coverage_summary(
    coverage: dict[str, Any] | None,
    source_summary: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if coverage is None or not source_summary:
        return None
    vector_prefix = int(source_summary.get('vector_candidate_count') or 0)
    bm25_prefix = int(source_summary.get('bm25_candidate_count') or 0)
    expected = []
    uncovered = []
    actual_prefix_sum = vector_prefix + bm25_prefix
    minimal_cover = coverage.get('minimal_source_cover')
    for item in coverage.get('expected', []):
        doc_id = int(item['doc_id'])
        vector_rank = item.get('vector_rank')
        bm25_rank = item.get('bm25_rank')
        best_source_rank = item.get('best_source_rank')
        vector_covered = (
            isinstance(vector_rank, int) and vector_rank <= vector_prefix
        )
        bm25_covered = (
            isinstance(bm25_rank, int) and bm25_rank <= bm25_prefix
        )
        payload = {
            'doc_id': doc_id,
            'vector_rank': vector_rank,
            'bm25_rank': bm25_rank,
            'best_source_rank': best_source_rank,
            'vector_covered': vector_covered,
            'bm25_covered': bm25_covered,
            'covered_by_any_source': vector_covered or bm25_covered,
        }
        expected.append(payload)
        if not payload['covered_by_any_source']:
            uncovered.append(payload)
    return {
        'vector_prefix': vector_prefix,
        'bm25_prefix': bm25_prefix,
        'actual_source_prefix_sum': actual_prefix_sum,
        'expected': expected,
        'uncovered_expected': uncovered,
        'uncovered_expected_count': len(uncovered),
        'required_vector_prefix_for_all_expected': (
            coverage.get('required_vector_prefix_for_all_expected')
        ),
        'required_bm25_prefix_for_all_expected': (
            coverage.get('required_bm25_prefix_for_all_expected')
        ),
        'required_best_source_prefix_for_all_expected': (
            coverage.get('required_best_source_prefix_for_all_expected')
        ),
        'minimal_source_cover': minimal_cover,
        'policy_source_covers': coverage.get('policy_source_covers'),
        'oracle_min_cover_prefix_sum': (
            minimal_cover.get('prefix_sum')
            if isinstance(minimal_cover, dict) else None
        ),
        'source_prefix_overread': (
            actual_prefix_sum - minimal_cover['prefix_sum']
            if isinstance(minimal_cover, dict) else None
        ),
        'source_prefix_overread_ratio': (
            actual_prefix_sum / minimal_cover['prefix_sum']
            if (
                isinstance(minimal_cover, dict) and
                minimal_cover['prefix_sum'] > 0
            ) else None
        ),
        'vector_source_count': coverage.get('vector_source_count'),
        'bm25_source_count': coverage.get('bm25_source_count'),
    }


def selector_quality_summary(sql_result: dict[str, Any]) -> dict[str, Any]:
    file_explain = sql_result['file']['explain']
    bytea_explain = sql_result['bytea']['explain']
    index_explain = sql_result['index_relation']['explain']
    file_bytes = explain_compressed_bytes(file_explain)
    bytea_bytes = explain_compressed_bytes(bytea_explain)
    index_bytes = explain_compressed_bytes(index_explain)
    baseline_bytes = max(file_bytes, bytea_bytes)
    saved_vs_file = max(0, file_bytes - index_bytes)
    saved_vs_bytea = max(0, bytea_bytes - index_bytes)
    saved_vs_baseline = max(0, baseline_bytes - index_bytes)

    return {
        'compressed_bytes_file': file_bytes,
        'compressed_bytes_bytea': bytea_bytes,
        'compressed_bytes_index_relation': index_bytes,
        'compressed_bytes_saved_vs_file': saved_vs_file,
        'compressed_bytes_saved_vs_bytea': saved_vs_bytea,
        'compressed_bytes_saved_vs_baseline': saved_vs_baseline,
        'compressed_bytes_saved_ratio_vs_file': (
            saved_vs_file / file_bytes if file_bytes else 0.0
        ),
        'compressed_bytes_saved_ratio_vs_bytea': (
            saved_vs_bytea / bytea_bytes if bytea_bytes else 0.0
        ),
        'compressed_bytes_saved_ratio_vs_baseline': (
            saved_vs_baseline / baseline_bytes if baseline_bytes else 0.0
        ),
        'block_pruning': sql_result['index_relation']['block_pruning'],
        'shard_layout': sql_result['index_relation']['shard_layout'],
        'file_doc_ids_match_index': (
            sql_result['file']['doc_ids'] ==
            sql_result['index_relation']['doc_ids']
        ),
        'bytea_doc_ids_match_index': (
            sql_result['bytea']['doc_ids'] ==
            sql_result['index_relation']['doc_ids']
        ),
    }


def run_native(
    binary: Path,
    segment_path: Path,
    query_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    completed = run(
        [
            str(binary),
            str(segment_path),
            str(query_path),
            str(args.k),
            str(args.warmup),
            str(args.repeats),
        ]
    )
    return json.loads(completed.stdout)


def run_sql(
    target: str,
    segment_path: Path,
    query: tuple[float, ...],
    query_labels: list[str],
    fused_diagnostic: FusedDiagnosticPayload | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    timings: list[float] = []
    bytea_timings: list[float] = []
    index_timings: list[float] = []
    fused_timings: list[float] = []
    fused_lexical_timings: list[float] = []
    fused_owned_timings: list[float] = []
    fused_lexical_row_owned_timings: list[float] = []
    fused_vector_owned_timings: list[float] = []
    source_union_timings: list[float] = []
    source_union_public_wrapper_timings: list[float] = []
    last_rows: list[tuple[Any, ...]] = []
    last_bytea_rows: list[tuple[Any, ...]] = []
    last_index_rows: list[tuple[Any, ...]] = []
    last_fused_rows: list[tuple[Any, ...]] = []
    last_fused_lexical_rows: list[tuple[Any, ...]] = []
    last_fused_owned_rows: list[tuple[Any, ...]] = []
    last_fused_lexical_row_owned_rows: list[tuple[Any, ...]] = []
    last_fused_vector_owned_rows: list[tuple[Any, ...]] = []
    last_source_union_rows: list[tuple[Any, ...]] = []
    last_source_union_public_wrapper_rows: list[tuple[Any, ...]] = []
    segment_bytes = segment_path.read_bytes()
    fused_explain: tuple[Any, ...] | None = None
    fused_lexical_explain: tuple[Any, ...] | None = None
    fused_owned_explain: tuple[Any, ...] | None = None
    fused_lexical_row_owned_explain: tuple[Any, ...] | None = None
    fused_vector_owned_explain: tuple[Any, ...] | None = None
    source_union_explain: tuple[Any, ...] | None = None
    source_union_public_wrapper_explain: dict[str, Any] | None = None
    segment_summary = segment_format.segment_file_summary(segment_path)
    shard_forest_summary = segment_summary.get('shard_forest_metadata', {})
    field_term_block_summary = shard_forest_summary.get(
        'field_term_block_metadata'
    )
    field_term_block_stream_summary = shard_forest_summary.get(
        'field_term_block_stream_metadata'
    )
    tail_compact_summary = shard_forest_summary.get('tail_compact_metadata')
    tail_aware_proof_summary = shard_forest_summary.get(
        'tail_aware_proof_metadata'
    )
    tail_vector_upper_summary = shard_forest_summary.get(
        'tail_vector_upper_metadata'
    )
    tail_vector_upper_gather_summary = shard_forest_summary.get(
        'tail_vector_upper_gather_metadata'
    )
    tail_vector_upper_active_gather_summary = shard_forest_summary.get(
        'tail_vector_upper_active_gather_metadata'
    )
    tail_vector_upper_compact_proof_summary = shard_forest_summary.get(
        'tail_vector_upper_compact_proof_metadata'
    )
    field_term_block_query_summary = (
        (shard_forest_summary.get('layout_metadata') or {}).get(
            'field_term_block_query_metadata'
        )
    )
    field_term_block_stream_query_summary = (
        (shard_forest_summary.get('layout_metadata') or {}).get(
            'field_term_block_stream_query_metadata'
        )
    )
    has_owned_score_table = (
        fused_diagnostic is not None and
        shard_forest_summary.get('score_table_metadata') is not None
    )

    with psycopg.connect(target) as conn:
        with conn.cursor() as cur:
            cur.execute('CREATE EXTENSION IF NOT EXISTS psql_bm25s')
            cur.execute('DROP TABLE IF EXISTS bm25v_generations')
            cur.execute('DROP TABLE IF EXISTS bm25v_index_storage')
            cur.execute(
                """
                CREATE TABLE bm25v_generations (
                    generation_id bigint PRIMARY KEY,
                    active boolean NOT NULL,
                    segment bytea NOT NULL,
                    created_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                """
                INSERT INTO bm25v_generations
                    (generation_id, active, segment)
                VALUES (%s, true, %s)
                """,
                (1, segment_bytes),
            )
            cur.execute(
                """
                CREATE TABLE bm25v_index_storage (
                    segment bytea
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX bm25v_index_storage_idx
                ON bm25v_index_storage USING bm25v(segment)
                """
            )
            cur.execute(
                """
                SELECT psql_bm25s_bm25v_index_publish(
                    'bm25v_index_storage_idx'::regclass,
                    %s
                )
                """,
                (segment_bytes,),
            )
            conn.commit()

            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_segment_inspect(%s)
                """,
                (str(segment_path),),
            )
            inspect = cur.fetchone()
            cur.execute(
                """
                SELECT s.*
                FROM bm25v_generations AS g
                CROSS JOIN LATERAL
                    psql_bm25s_bm25v_segment_inspect_bytes(g.segment) AS s
                WHERE g.active
                """,
            )
            bytea_inspect = cur.fetchone()
            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_index_inspect(
                    'bm25v_index_storage_idx'::regclass
                )
                """
            )
            index_inspect = cur.fetchone()
            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_segment_layout_inspect(%s)
                """,
                (str(segment_path),),
            )
            layout_inspect = cur.fetchone()
            cur.execute(
                """
                SELECT s.*
                FROM bm25v_generations AS g
                CROSS JOIN LATERAL
                    psql_bm25s_bm25v_segment_layout_inspect_bytes(
                        g.segment
                    ) AS s
                WHERE g.active
                """,
            )
            bytea_layout_inspect = cur.fetchone()
            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_index_layout_inspect(
                    'bm25v_index_storage_idx'::regclass
                )
                """
            )
            index_layout_inspect = cur.fetchone()

            for _ in range(args.repeats):
                started = time.perf_counter()
                cur.execute(
                    """
                    SELECT doc_id, rank, lower_bound, gate, generation_id
                    FROM psql_bm25s_bm25v_segment_query_l2(
                        %s,
                        %s::real[],
                        %s
                    )
                    """,
                    (str(segment_path), list(query), args.k),
                )
                last_rows = cur.fetchall()
                timings.append((time.perf_counter() - started) * 1000.0)

            for _ in range(args.repeats):
                started = time.perf_counter()
                cur.execute(
                    """
                    SELECT
                        q.doc_id,
                        q.rank,
                        q.lower_bound,
                        q.gate,
                        q.generation_id
                    FROM bm25v_generations AS g
                    CROSS JOIN LATERAL
                        psql_bm25s_bm25v_segment_query_l2_bytes(
                            g.segment,
                            %s::real[],
                            %s
                        ) AS q
                    WHERE g.active
                    """,
                    (list(query), args.k),
                )
                last_bytea_rows = cur.fetchall()
                bytea_timings.append(
                    (time.perf_counter() - started) * 1000.0
                )

            for _ in range(args.repeats):
                started = time.perf_counter()
                if args.index_query_label_scheduler:
                    cur.execute(
                        """
                        SELECT doc_id, rank, lower_bound, gate, generation_id
                        FROM psql_bm25s_bm25v_index_query_l2_labels(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::text[],
                            %s
                        )
                        """,
                        (list(query), query_labels, args.k),
                    )
                else:
                    cur.execute(
                        """
                        SELECT doc_id, rank, lower_bound, gate, generation_id
                        FROM psql_bm25s_bm25v_index_query_l2(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s
                        )
                        """,
                        (list(query), args.k),
                    )
                last_index_rows = cur.fetchall()
                index_timings.append(
                    (time.perf_counter() - started) * 1000.0
                )

            if args.index_fused_diagnostic and fused_diagnostic is not None:
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    cur.execute(
                        """
                        SELECT doc_id, rank, score, generation_id
                        FROM psql_bm25s_bm25v_index_query_fused(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::real[],
                            %s::real[],
                            %s::real,
                            %s::int4
                        )
                        ORDER BY rank
                        """,
                        (
                            list(query),
                            list(fused_diagnostic.node_bm25_upper),
                            list(fused_diagnostic.row_scores),
                            fused_diagnostic.vector_weight,
                            args.k,
                        ),
                    )
                    last_fused_rows = cur.fetchall()
                    fused_timings.append(
                        (time.perf_counter() - started) * 1000.0
                    )

                for _ in range(args.repeats):
                    started = time.perf_counter()
                    cur.execute(
                        """
                        SELECT doc_id, rank, score, generation_id
                        FROM psql_bm25s_bm25v_index_query_fused_lexical(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::text[],
                            %s::text[],
                            %s::real[],
                            %s::real[],
                            %s::real,
                            %s::real,
                            %s::real,
                            %s::int4
                        )
                        ORDER BY rank
                        """,
                        (
                            list(query),
                            list(fused_diagnostic.query_terms),
                            list(fused_diagnostic.field_names),
                            list(fused_diagnostic.field_weights),
                            list(fused_diagnostic.row_scores),
                            fused_diagnostic.bm25_weight,
                            fused_diagnostic.vector_weight,
                            oracle.DEFAULT_BM25_FIXED_PIVOT,
                            args.k,
                        ),
                    )
                    last_fused_lexical_rows = cur.fetchall()
                    fused_lexical_timings.append(
                        (time.perf_counter() - started) * 1000.0
                    )

                if has_owned_score_table:
                    for _ in range(args.repeats):
                        started = time.perf_counter()
                        cur.execute(
                            """
                            SELECT doc_id, rank, score, generation_id
                            FROM psql_bm25s_bm25v_index_query_fused_lexical_owned(
                                'bm25v_index_storage_idx'::regclass,
                                %s::real[],
                                %s::text[],
                                %s::text[],
                                %s::real[],
                                %s::real,
                                %s::real,
                                %s::real,
                                %s::int4
                            )
                            ORDER BY rank
                            """,
                            (
                                list(query),
                                list(fused_diagnostic.query_terms),
                                list(fused_diagnostic.field_names),
                                list(fused_diagnostic.field_weights),
                                fused_diagnostic.bm25_weight,
                                fused_diagnostic.vector_weight,
                                oracle.DEFAULT_BM25_FIXED_PIVOT,
                                args.k,
                            ),
                        )
                        last_fused_owned_rows = cur.fetchall()
                        fused_owned_timings.append(
                            (time.perf_counter() - started) * 1000.0
                        )

                for _ in range(args.repeats):
                    started = time.perf_counter()
                    cur.execute(
                        """
                        SELECT doc_id, rank, score, generation_id
                        FROM psql_bm25s_bm25v_index_query_fused_lexical_row_owned(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::text[],
                            %s::text[],
                            %s::real[],
                            %s::real,
                            %s::real,
                            %s::real,
                            %s::int4
                        )
                        ORDER BY rank
                        """,
                        (
                            list(query),
                            list(fused_diagnostic.query_terms),
                            list(fused_diagnostic.field_names),
                            list(fused_diagnostic.field_weights),
                            fused_diagnostic.bm25_weight,
                            fused_diagnostic.vector_weight,
                            oracle.DEFAULT_BM25_FIXED_PIVOT,
                            args.k,
                        ),
                    )
                    last_fused_lexical_row_owned_rows = cur.fetchall()
                    fused_lexical_row_owned_timings.append(
                        (time.perf_counter() - started) * 1000.0
                    )

                for _ in range(args.repeats):
                    started = time.perf_counter()
                    cur.execute(
                        """
                        SELECT doc_id, rank, score, generation_id
                        FROM psql_bm25s_bm25v_index_query_fused_vector_owned(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::real,
                            %s::int4
                        )
                        ORDER BY rank
                        """,
                        (
                            list(query),
                            fused_diagnostic.vector_weight,
                            args.k,
                        ),
                    )
                    last_fused_vector_owned_rows = cur.fetchall()
                    fused_vector_owned_timings.append(
                        (time.perf_counter() - started) * 1000.0
                    )

                if args.index_source_union_diagnostic:
                    for _ in range(args.repeats):
                        started = time.perf_counter()
                        cur.execute(
                            """
                            SELECT doc_id, rank, score, generation_id
                            FROM psql_bm25s_bm25v_index_query_source_union(
                                'bm25v_index_storage_idx'::regclass,
                                %s::real[],
                                %s::text[],
                                %s::text[],
                                %s::real[],
                                %s::real,
                                %s::real,
                                %s::real,
                                %s::int4,
                                %s::real,
                                %s::real,
                                %s::real,
                                %s::text,
                                %s::int8
                            )
                            ORDER BY rank
                            """,
                            (
                                list(query),
                                list(fused_diagnostic.query_terms),
                                list(fused_diagnostic.field_names),
                                list(fused_diagnostic.field_weights),
                                fused_diagnostic.bm25_weight,
                                fused_diagnostic.vector_weight,
                                oracle.DEFAULT_BM25_FIXED_PIVOT,
                                args.k,
                                args.index_source_union_initial_multiplier,
                                args.index_source_union_max_multiplier,
                                args.index_source_union_growth,
                                args.index_source_union_scheduler,
                                args.index_source_union_stream_prefetch_row_cap,
                            ),
                        )
                        last_source_union_rows = cur.fetchall()
                        source_union_timings.append(
                            (time.perf_counter() - started) * 1000.0
                        )

            if (
                args.index_source_union_diagnostic and
                not args.index_fused_diagnostic and
                fused_diagnostic is not None
            ):
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    cur.execute(
                        """
                        SELECT doc_id, rank, score, generation_id
                        FROM psql_bm25s_bm25v_index_query_source_union(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::text[],
                            %s::text[],
                            %s::real[],
                            %s::real,
                            %s::real,
                            %s::real,
                            %s::int4,
                            %s::real,
                            %s::real,
                            %s::real,
                            %s::text,
                            %s::int8
                        )
                        ORDER BY rank
                        """,
                        (
                            list(query),
                            list(fused_diagnostic.query_terms),
                            list(fused_diagnostic.field_names),
                            list(fused_diagnostic.field_weights),
                            fused_diagnostic.bm25_weight,
                            fused_diagnostic.vector_weight,
                            oracle.DEFAULT_BM25_FIXED_PIVOT,
                            args.k,
                            args.index_source_union_initial_multiplier,
                            args.index_source_union_max_multiplier,
                            args.index_source_union_growth,
                            args.index_source_union_scheduler,
                            args.index_source_union_stream_prefetch_row_cap,
                        ),
                    )
                    last_source_union_rows = cur.fetchall()
                    source_union_timings.append(
                        (time.perf_counter() - started) * 1000.0
                    )

            if (
                args.index_source_union_public_wrapper and
                fused_diagnostic is not None
            ):
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    cur.execute(
                        """
                        SELECT doc_id, rank, score, generation_id
                        FROM psql_bm25s_bm25v_query(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::text[],
                            %s::text[],
                            %s::real[],
                            %s::real,
                            %s::real,
                            %s::int4
                        )
                        ORDER BY rank
                        """,
                        (
                            list(query),
                            list(fused_diagnostic.query_terms),
                            list(fused_diagnostic.field_names),
                            list(fused_diagnostic.field_weights),
                            fused_diagnostic.bm25_weight,
                            fused_diagnostic.vector_weight,
                            args.k,
                        ),
                    )
                    last_source_union_public_wrapper_rows = cur.fetchall()
                    source_union_public_wrapper_timings.append(
                        (time.perf_counter() - started) * 1000.0
                    )

            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_segment_query_l2_explain(
                    %s,
                    %s::real[],
                    %s
                )
                """,
                (str(segment_path), list(query), args.k),
            )
            explain = cur.fetchone()
            cur.execute(
                """
                SELECT e.*
                FROM bm25v_generations AS g
                CROSS JOIN LATERAL
                    psql_bm25s_bm25v_segment_query_l2_explain_bytes(
                        g.segment,
                        %s::real[],
                        %s
                    ) AS e
                WHERE g.active
                """,
                (list(query), args.k),
            )
            bytea_explain = cur.fetchone()
            if args.index_query_label_scheduler:
                cur.execute(
                    """
                    SELECT *
                    FROM psql_bm25s_bm25v_index_query_l2_explain_labels(
                        'bm25v_index_storage_idx'::regclass,
                        %s::real[],
                        %s::text[],
                        %s
                    )
                    """,
                    (list(query), query_labels, args.k),
                )
            else:
                cur.execute(
                    """
                    SELECT *
                    FROM psql_bm25s_bm25v_index_query_l2_explain(
                        'bm25v_index_storage_idx'::regclass,
                        %s::real[],
                        %s
                    )
                    """,
                    (list(query), args.k),
                )
            index_explain = cur.fetchone()
            if args.index_fused_diagnostic and fused_diagnostic is not None:
                cur.execute(
                    """
                    SELECT *
                    FROM psql_bm25s_bm25v_index_query_fused_explain(
                        'bm25v_index_storage_idx'::regclass,
                        %s::real[],
                        %s::real[],
                        %s::real[],
                        %s::real,
                        %s::int4
                    )
                    """,
                    (
                        list(query),
                        list(fused_diagnostic.node_bm25_upper),
                        list(fused_diagnostic.row_scores),
                        fused_diagnostic.vector_weight,
                        args.k,
                    ),
                )
                fused_explain = cur.fetchone()
                cur.execute(
                    """
                    SELECT *
                    FROM psql_bm25s_bm25v_index_query_fused_lexical_explain(
                        'bm25v_index_storage_idx'::regclass,
                        %s::real[],
                        %s::text[],
                        %s::text[],
                        %s::real[],
                        %s::real[],
                        %s::real,
                        %s::real,
                        %s::real,
                        %s::int4
                    )
                    """,
                    (
                        list(query),
                        list(fused_diagnostic.query_terms),
                        list(fused_diagnostic.field_names),
                        list(fused_diagnostic.field_weights),
                        list(fused_diagnostic.row_scores),
                        fused_diagnostic.bm25_weight,
                        fused_diagnostic.vector_weight,
                        oracle.DEFAULT_BM25_FIXED_PIVOT,
                        args.k,
                    ),
                )
                fused_lexical_explain = cur.fetchone()
                if has_owned_score_table:
                    cur.execute(
                        """
                        SELECT *
                        FROM psql_bm25s_bm25v_index_query_fused_lexical_owned_explain(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::text[],
                            %s::text[],
                            %s::real[],
                            %s::real,
                            %s::real,
                            %s::real,
                            %s::int4
                        )
                        """,
                        (
                            list(query),
                            list(fused_diagnostic.query_terms),
                            list(fused_diagnostic.field_names),
                            list(fused_diagnostic.field_weights),
                            fused_diagnostic.bm25_weight,
                            fused_diagnostic.vector_weight,
                            oracle.DEFAULT_BM25_FIXED_PIVOT,
                            args.k,
                        ),
                    )
                    fused_owned_explain = cur.fetchone()
                cur.execute(
                    """
                    SELECT *
                    FROM psql_bm25s_bm25v_index_query_fused_lexical_row_owned_explain(
                        'bm25v_index_storage_idx'::regclass,
                        %s::real[],
                        %s::text[],
                        %s::text[],
                        %s::real[],
                        %s::real,
                        %s::real,
                        %s::real,
                        %s::int4
                    )
                    """,
                    (
                        list(query),
                        list(fused_diagnostic.query_terms),
                        list(fused_diagnostic.field_names),
                        list(fused_diagnostic.field_weights),
                        fused_diagnostic.bm25_weight,
                        fused_diagnostic.vector_weight,
                        oracle.DEFAULT_BM25_FIXED_PIVOT,
                        args.k,
                    ),
                )
                fused_lexical_row_owned_explain = cur.fetchone()
                cur.execute(
                    """
                    SELECT *
                    FROM psql_bm25s_bm25v_index_query_fused_vector_owned_explain(
                        'bm25v_index_storage_idx'::regclass,
                        %s::real[],
                        %s::real,
                        %s::int4
                    )
                    """,
                    (
                        list(query),
                        fused_diagnostic.vector_weight,
                        args.k,
                    ),
                )
                fused_vector_owned_explain = cur.fetchone()
                if args.index_source_union_diagnostic:
                    cur.execute(
                        """
                        SELECT *
                        FROM psql_bm25s_bm25v_index_query_source_union_explain(
                            'bm25v_index_storage_idx'::regclass,
                            %s::real[],
                            %s::text[],
                            %s::text[],
                            %s::real[],
                            %s::real,
                            %s::real,
                            %s::real,
                            %s::int4,
                            %s::real,
                            %s::real,
                            %s::real,
                            %s::text,
                            %s::int8
                        )
                        """,
                        (
                            list(query),
                            list(fused_diagnostic.query_terms),
                            list(fused_diagnostic.field_names),
                            list(fused_diagnostic.field_weights),
                            fused_diagnostic.bm25_weight,
                            fused_diagnostic.vector_weight,
                            oracle.DEFAULT_BM25_FIXED_PIVOT,
                            args.k,
                            args.index_source_union_initial_multiplier,
                            args.index_source_union_max_multiplier,
                            args.index_source_union_growth,
                            args.index_source_union_scheduler,
                            args.index_source_union_stream_prefetch_row_cap,
                        ),
                    )
                    source_union_explain = cur.fetchone()
            if (
                args.index_source_union_diagnostic and
                not args.index_fused_diagnostic and
                fused_diagnostic is not None
            ):
                cur.execute(
                    """
                    SELECT *
                    FROM psql_bm25s_bm25v_index_query_source_union_explain(
                        'bm25v_index_storage_idx'::regclass,
                        %s::real[],
                        %s::text[],
                        %s::text[],
                        %s::real[],
                        %s::real,
                        %s::real,
                        %s::real,
                        %s::int4,
                        %s::real,
                        %s::real,
                        %s::real,
                        %s::text,
                        %s::int8
                    )
                    """,
                    (
                        list(query),
                        list(fused_diagnostic.query_terms),
                        list(fused_diagnostic.field_names),
                        list(fused_diagnostic.field_weights),
                        fused_diagnostic.bm25_weight,
                        fused_diagnostic.vector_weight,
                        oracle.DEFAULT_BM25_FIXED_PIVOT,
                        args.k,
                        args.index_source_union_initial_multiplier,
                        args.index_source_union_max_multiplier,
                        args.index_source_union_growth,
                        args.index_source_union_scheduler,
                        args.index_source_union_stream_prefetch_row_cap,
                    ),
                )
                source_union_explain = cur.fetchone()

            if (
                args.index_source_union_public_wrapper and
                fused_diagnostic is not None
            ):
                cur.execute(
                    """
                    SELECT psql_bm25s_bm25v_explain(
                        'bm25v_index_storage_idx'::regclass,
                        %s::real[],
                        %s::text[],
                        %s::text[],
                        %s::real[],
                        %s::real,
                        %s::real,
                        %s::int4
                    )
                    """,
                    (
                        list(query),
                        list(fused_diagnostic.query_terms),
                        list(fused_diagnostic.field_names),
                        list(fused_diagnostic.field_weights),
                        fused_diagnostic.bm25_weight,
                        fused_diagnostic.vector_weight,
                        args.k,
                    ),
                )
                source_union_public_wrapper_explain = cur.fetchone()[0]

    fused_result = None
    source_union_result = None
    source_union_public_wrapper_result = None
    if args.index_source_union_diagnostic and fused_diagnostic is not None:
        source_union_doc_ids = tuple(
            int(row[0]) for row in last_source_union_rows
        )
        source_summary = source_union_summary(source_union_explain)
        source_union_rows = [
            {
                'doc_id': int(row[0]),
                'rank': int(row[1]),
                'score': float(row[2]),
                'generation_id': int(row[3]),
            }
            for row in last_source_union_rows
        ]
        generation_owned_doc_ids = tuple(
            int(row[0]) for row in last_fused_lexical_row_owned_rows
        )
        source_union_result = {
            'candidate_count': len(last_source_union_rows),
            'rows': source_union_rows,
            'doc_ids': list(source_union_doc_ids),
            'expected_doc_ids': list(fused_diagnostic.expected_doc_ids),
            'exact_match': (
                source_union_doc_ids == fused_diagnostic.expected_doc_ids
            ),
            'full_oracle_doc_ids': list(fused_diagnostic.expected_doc_ids),
            'full_oracle_exact_match': (
                source_union_doc_ids == fused_diagnostic.expected_doc_ids
            ),
            'generation_owned_reference_doc_ids': (
                list(generation_owned_doc_ids)
                if generation_owned_doc_ids else None
            ),
            'generation_owned_exact_match': (
                source_union_doc_ids == generation_owned_doc_ids
                if generation_owned_doc_ids else None
            ),
            'explain': (
                list(source_union_explain)
                if source_union_explain else None
            ),
            'source_summary': source_summary,
            'field_term_block_metadata': field_term_block_summary,
            'field_term_block_query_metadata': field_term_block_query_summary,
            'field_term_block_stream_metadata': (
                field_term_block_stream_summary
            ),
            'tail_compact_metadata': tail_compact_summary,
            'tail_aware_proof_metadata': tail_aware_proof_summary,
            'tail_vector_upper_metadata': tail_vector_upper_summary,
            'tail_vector_upper_gather_metadata': (
                tail_vector_upper_gather_summary
            ),
            'tail_vector_upper_active_gather_metadata': (
                tail_vector_upper_active_gather_summary
            ),
            'tail_vector_upper_compact_proof_metadata': (
                tail_vector_upper_compact_proof_summary
            ),
            'field_term_block_stream_query_metadata': (
                field_term_block_stream_query_summary
            ),
            'source_coverage': source_union_coverage_summary(
                fused_diagnostic.source_coverage,
                source_summary,
            ),
            'mean_ms': (
                sum(source_union_timings) / len(source_union_timings)
                if source_union_timings else 0.0
            ),
            'timing_stats': timing_stats(source_union_timings),
            'timings_ms': source_union_timings,
        }
    if (
        args.index_source_union_public_wrapper and
        fused_diagnostic is not None
    ):
        wrapper_doc_ids = tuple(
            int(row[0]) for row in last_source_union_public_wrapper_rows
        )
        wrapper_rows = [
            {
                'doc_id': int(row[0]),
                'rank': int(row[1]),
                'score': float(row[2]),
                'generation_id': int(row[3]),
            }
            for row in last_source_union_public_wrapper_rows
        ]
        source_union_public_wrapper_result = {
            'candidate_count': len(last_source_union_public_wrapper_rows),
            'rows': wrapper_rows,
            'doc_ids': list(wrapper_doc_ids),
            'expected_doc_ids': list(fused_diagnostic.expected_doc_ids),
            'exact_match': wrapper_doc_ids == fused_diagnostic.expected_doc_ids,
            'full_oracle_doc_ids': list(fused_diagnostic.expected_doc_ids),
            'full_oracle_exact_match': (
                wrapper_doc_ids == fused_diagnostic.expected_doc_ids
            ),
            'explain': source_union_public_wrapper_explain,
            'source_summary': source_union_public_wrapper_explain,
            'mean_ms': (
                sum(source_union_public_wrapper_timings) /
                len(source_union_public_wrapper_timings)
                if source_union_public_wrapper_timings else 0.0
            ),
            'timing_stats': timing_stats(
                source_union_public_wrapper_timings
            ),
            'timings_ms': source_union_public_wrapper_timings,
        }
    if args.index_fused_diagnostic and fused_diagnostic is not None:
        fused_doc_ids = tuple(int(row[0]) for row in last_fused_rows)
        fused_lexical_doc_ids = tuple(
            int(row[0]) for row in last_fused_lexical_rows
        )
        fused_owned_doc_ids = tuple(
            int(row[0]) for row in last_fused_owned_rows
        )
        fused_lexical_row_owned_doc_ids = tuple(
            int(row[0]) for row in last_fused_lexical_row_owned_rows
        )
        fused_vector_owned_doc_ids = tuple(
            int(row[0]) for row in last_fused_vector_owned_rows
        )
        fused_result = {
            'candidate_count': len(last_fused_rows),
            'doc_ids': list(fused_doc_ids),
            'expected_doc_ids': list(fused_diagnostic.expected_doc_ids),
            'exact_match': fused_doc_ids == fused_diagnostic.expected_doc_ids,
            'lexical_candidate_count': len(last_fused_lexical_rows),
            'lexical_doc_ids': list(fused_lexical_doc_ids),
            'lexical_exact_match': (
                fused_lexical_doc_ids == fused_diagnostic.expected_doc_ids
            ),
            'lexical_matches_explicit_upper': (
                fused_lexical_doc_ids == fused_doc_ids
            ),
            'owned_candidate_count': len(last_fused_owned_rows),
            'owned_doc_ids': list(fused_owned_doc_ids),
            'owned_exact_match': (
                fused_owned_doc_ids == fused_diagnostic.expected_doc_ids
            ),
            'owned_matches_explicit_upper': fused_owned_doc_ids == fused_doc_ids,
            'owned_matches_lexical_array': (
                fused_owned_doc_ids == fused_lexical_doc_ids
            ),
            'lexical_row_owned_candidate_count': len(
                last_fused_lexical_row_owned_rows
            ),
            'lexical_row_owned_doc_ids': list(
                fused_lexical_row_owned_doc_ids
            ),
            'lexical_row_owned_matches_explicit_topk': (
                fused_lexical_row_owned_doc_ids ==
                fused_diagnostic.expected_doc_ids
            ),
            'lexical_row_owned_matches_lexical_array': (
                fused_lexical_row_owned_doc_ids == fused_lexical_doc_ids
            ),
            'vector_owned_candidate_count': len(last_fused_vector_owned_rows),
            'vector_owned_doc_ids': list(fused_vector_owned_doc_ids),
            'vector_owned_matches_l2_index_topk': (
                fused_vector_owned_doc_ids ==
                tuple(
                    int(row[0])
                    for row in last_index_rows[:len(fused_vector_owned_doc_ids)]
                )
            ),
            'upper_model': fused_diagnostic.upper_model,
            'explain': list(fused_explain) if fused_explain else None,
            'source_summary': fused_source_summary(fused_explain),
            'lexical_explain': (
                list(fused_lexical_explain)
                if fused_lexical_explain else None
            ),
            'lexical_source_summary': fused_source_summary(
                fused_lexical_explain
            ),
            'owned_explain': (
                list(fused_owned_explain)
                if fused_owned_explain else None
            ),
            'owned_source_summary': fused_source_summary(fused_owned_explain),
            'lexical_row_owned_explain': (
                list(fused_lexical_row_owned_explain)
                if fused_lexical_row_owned_explain else None
            ),
            'lexical_row_owned_source_summary': fused_source_summary(
                fused_lexical_row_owned_explain
            ),
            'vector_owned_explain': (
                list(fused_vector_owned_explain)
                if fused_vector_owned_explain else None
            ),
            'vector_owned_source_summary': fused_source_summary(
                fused_vector_owned_explain
            ),
            'mean_ms': (
                sum(fused_timings) / len(fused_timings)
                if fused_timings else 0.0
            ),
            'timing_stats': timing_stats(fused_timings),
            'lexical_mean_ms': (
                sum(fused_lexical_timings) / len(fused_lexical_timings)
                if fused_lexical_timings else 0.0
            ),
            'lexical_timing_stats': timing_stats(fused_lexical_timings),
            'owned_mean_ms': (
                sum(fused_owned_timings) / len(fused_owned_timings)
                if fused_owned_timings else 0.0
            ),
            'owned_timing_stats': timing_stats(fused_owned_timings),
            'lexical_row_owned_mean_ms': (
                sum(fused_lexical_row_owned_timings) /
                len(fused_lexical_row_owned_timings)
                if fused_lexical_row_owned_timings else 0.0
            ),
            'lexical_row_owned_timing_stats': timing_stats(
                fused_lexical_row_owned_timings
            ),
            'vector_owned_mean_ms': (
                sum(fused_vector_owned_timings) /
                len(fused_vector_owned_timings)
                if fused_vector_owned_timings else 0.0
            ),
            'vector_owned_timing_stats': timing_stats(
                fused_vector_owned_timings
            ),
            'timings_ms': fused_timings,
            'lexical_timings_ms': fused_lexical_timings,
            'owned_timings_ms': fused_owned_timings,
            'lexical_row_owned_timings_ms': (
                fused_lexical_row_owned_timings
            ),
            'vector_owned_timings_ms': fused_vector_owned_timings,
            'node_bm25_upper_count': len(fused_diagnostic.node_bm25_upper),
            'row_score_count': len(fused_diagnostic.row_scores),
            'query_terms': list(fused_diagnostic.query_terms),
            'field_names': list(fused_diagnostic.field_names),
            'field_weights': list(fused_diagnostic.field_weights),
        }

    return {
        'bytea': {
            'candidate_count': len(last_bytea_rows),
            'doc_ids': [row[0] for row in last_bytea_rows],
            'explain': list(bytea_explain) if bytea_explain else None,
            'inspect': list(bytea_inspect) if bytea_inspect else None,
            'layout_inspect': (
                list(bytea_layout_inspect)
                if bytea_layout_inspect else None
            ),
            'block_pruning': block_pruning_summary(bytea_explain),
            'mean_ms': (
                sum(bytea_timings) / len(bytea_timings)
                if bytea_timings else 0.0
            ),
            'timing_stats': timing_stats(bytea_timings),
            'timings_ms': bytea_timings,
        },
        'file': {
            'candidate_count': len(last_rows),
            'doc_ids': [row[0] for row in last_rows],
            'explain': list(explain) if explain else None,
            'inspect': list(inspect) if inspect else None,
            'layout_inspect': (
                list(layout_inspect) if layout_inspect else None
            ),
            'block_pruning': block_pruning_summary(explain),
            'mean_ms': sum(timings) / len(timings) if timings else 0.0,
            'timing_stats': timing_stats(timings),
            'timings_ms': timings,
        },
        'index_relation': {
            'candidate_count': len(last_index_rows),
            'doc_ids': [row[0] for row in last_index_rows],
            'explain': list(index_explain) if index_explain else None,
            'inspect': list(index_inspect) if index_inspect else None,
            'layout_inspect': (
                list(index_layout_inspect)
                if index_layout_inspect else None
            ),
            'block_pruning': block_pruning_summary(index_explain),
            'shard_layout': shard_layout_summary(index_explain),
            'mean_ms': (
                sum(index_timings) / len(index_timings)
                if index_timings else 0.0
            ),
            'timing_stats': timing_stats(index_timings),
            'timings_ms': index_timings,
        },
        'index_fused_diagnostic': fused_result,
        'index_source_union_diagnostic': source_union_result,
        'index_source_union_public_wrapper': (
            source_union_public_wrapper_result
        ),
        'segment_summary': segment_summary,
        'repeats': args.repeats,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    if args.segment_block_size <= 0:
        raise ValueError('--segment-block-size must be positive')
    if args.index_fused_family_buckets <= 0:
        raise ValueError('--index-fused-family-buckets must be positive')
    if args.index_fused_topn <= 0:
        raise ValueError('--index-fused-topn must be positive')
    if args.index_source_union_stream_prefetch_row_cap < 0:
        raise ValueError(
            '--index-source-union-stream-prefetch-row-cap must be '
            'non-negative'
        )
    if args.index_source_union_compact_proof_prefix_multiplier < 0.0:
        raise ValueError(
            '--index-source-union-compact-proof-prefix-multiplier must be '
            'non-negative'
        )
    if args.index_source_union_diagnostic and not args.shard_forest_metadata:
        raise ValueError(
            '--index-source-union-diagnostic requires '
            '--shard-forest-metadata'
        )
    if (
        args.index_source_union_full_vector_rerank and
        not args.index_source_union_diagnostic
    ):
        raise ValueError(
            '--index-source-union-full-vector-rerank requires '
            '--index-source-union-diagnostic'
        )
    if args.index_source_union_rq_affine and not args.index_source_union_diagnostic:
        raise ValueError(
            '--index-source-union-rq-affine requires '
            '--index-source-union-diagnostic'
        )
    if (
        args.index_source_union_affine_quant_bits and
        not args.index_source_union_diagnostic
    ):
        raise ValueError(
            '--index-source-union-affine-quant-bits requires '
            '--index-source-union-diagnostic'
        )
    if (
        args.index_source_union_public_wrapper and
        not args.index_source_union_diagnostic
    ):
        raise ValueError(
            '--index-source-union-public-wrapper requires '
            '--index-source-union-diagnostic'
        )
    if (
        args.index_source_union_diagnostic and
        args.shard_forest_source == 'diagnostic-halves'
    ):
        raise ValueError(
            '--index-source-union-diagnostic currently requires '
            '--shard-forest-source=vector-hivf or field-term-family-hivf'
        )
    target = pgdiag.target_dsn(args.admin_dsn, args.database)
    binary = compile_native(args, args.build_dir)
    if args.reuse_database:
        ensure_database(args.admin_dsn, args.database)
    else:
        pgdiag.create_database(args.admin_dsn, args.database)

    segment_artifacts = None
    temp_dir_context = None
    try:
        if args.keep_segment_dir is not None:
            segment_work_dir = args.keep_segment_dir
            segment_work_dir.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir_context = tempfile.TemporaryDirectory()
            segment_work_dir = Path(temp_dir_context.name)
        try:
            (
                segment_path,
                query_path,
                query,
                dataset,
                fused_diagnostic,
            ) = write_segment_and_query(segment_work_dir, args)
            if args.keep_segment_dir is not None:
                segment_artifacts = {
                    'work_dir': str(segment_work_dir),
                    'segment_path': str(segment_path),
                    'query_path': str(query_path),
                }
            expected, gate = pgdiag.expected_candidates(
                segment_path,
                query,
                args.k,
            )
            native = run_native(binary, segment_path, query_path, args)
            sql_result = run_sql(
                target,
                segment_path,
                query,
                dataset.get('query_labels', []),
                fused_diagnostic,
                args,
            )
        finally:
            if temp_dir_context is not None:
                temp_dir_context.cleanup()
    finally:
        if not args.keep_database:
            pgdiag.cleanup_database(args.admin_dsn, args.database)

    expected_doc_ids = [doc_id for doc_id, _ in expected]
    sql_file_doc_ids = sql_result['file']['doc_ids']
    sql_bytea_doc_ids = sql_result['bytea']['doc_ids']
    sql_index_doc_ids = sql_result['index_relation']['doc_ids']
    native_candidates = native['scalar']['mean_candidates']
    fused_result = sql_result.get('index_fused_diagnostic')
    source_union_result = sql_result.get('index_source_union_diagnostic')
    source_union_public_wrapper_result = sql_result.get(
        'index_source_union_public_wrapper'
    )
    owned_success = (
        fused_result is None or
        not fused_result.get('owned_explain') or (
            bool(fused_result.get('owned_exact_match')) and
            bool(fused_result.get('owned_matches_explicit_upper')) and
            bool(fused_result.get('owned_matches_lexical_array'))
        )
    )
    fused_success = (
        fused_result is None or (
            bool(fused_result.get('exact_match')) and
            bool(fused_result.get('lexical_exact_match')) and
            bool(fused_result.get('lexical_matches_explicit_upper')) and
            owned_success and
            int(
                fused_result.get('upper_model', {}).get(
                    'bound_violations',
                    0,
                )
            ) == 0
        )
    )
    source_union_success = (
        not args.index_source_union_diagnostic or (
            source_union_result is not None and
            int(source_union_result.get('candidate_count', 0)) > 0 and
            source_union_result.get('source_summary') is not None
        )
    )
    source_union_public_wrapper_success = (
        not args.index_source_union_public_wrapper or (
            source_union_public_wrapper_result is not None and
            int(
                source_union_public_wrapper_result.get(
                    'candidate_count',
                    0,
                )
            ) > 0 and
            source_union_public_wrapper_result.get('source_summary')
            is not None
        )
    )
    success = (
        sql_file_doc_ids == expected_doc_ids and
        sql_bytea_doc_ids == expected_doc_ids and
        sql_index_doc_ids == expected_doc_ids and
        abs(native_candidates - float(len(expected))) < 0.0001 and
        fused_success and
        source_union_success and
        source_union_public_wrapper_success
    )
    payload = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'git_branch': git_text(['branch', '--show-current']),
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'parameters': {
            'dataset_mode': args.dataset_mode,
            'dimensions': args.dimensions,
            'docs': args.docs,
            'generation_delta_docs': args.generation_delta_docs,
            'k': args.k,
            'levels': args.levels,
            'query_index': args.query_index,
            'query_limit': args.query_limit,
            'repeats': args.repeats,
            'seed': args.seed,
            'segment_block_size': args.segment_block_size,
            'segment_partition_mode': args.segment_partition_mode,
            'shard_forest_metadata': args.shard_forest_metadata,
            'shard_forest_source': args.shard_forest_source,
            'shard_selector_config': hivf.config_label(
                args.shard_selector_config,
            ),
            'shard_hivf_config': hivf.config_label(args.shard_hivf_config),
            'shard_forest_iterations': args.shard_forest_iterations,
            'shard_hivf_qbox': args.shard_hivf_qbox,
            'index_query_label_scheduler': args.index_query_label_scheduler,
            'index_fused_diagnostic': args.index_fused_diagnostic,
            'index_source_union_diagnostic': (
                args.index_source_union_diagnostic
            ),
            'index_source_union_public_wrapper': (
                args.index_source_union_public_wrapper
            ),
            'index_source_union_metadata_profile': (
                args.index_source_union_metadata_profile
            ),
            'index_source_union_pq_subvectors': (
                args.index_source_union_pq_subvectors
            ),
            'index_source_union_pq_centroids': (
                args.index_source_union_pq_centroids
            ),
            'index_source_union_pq_iterations': (
                args.index_source_union_pq_iterations
            ),
            'index_source_union_full_vector_rerank': (
                args.index_source_union_full_vector_rerank
            ),
            'index_source_union_rq_affine': args.index_source_union_rq_affine,
            'index_source_union_affine_quant_bits': (
                args.index_source_union_affine_quant_bits
            ),
            'index_source_union_initial_multiplier': (
                args.index_source_union_initial_multiplier
            ),
            'index_source_union_max_multiplier': (
                args.index_source_union_max_multiplier
            ),
            'index_source_union_growth': args.index_source_union_growth,
            'index_source_union_scheduler': (
                args.index_source_union_scheduler
            ),
            'index_source_union_stream_prefetch_row_cap': (
                args.index_source_union_stream_prefetch_row_cap
            ),
            'index_source_union_compact_proof_prefix_multiplier': (
                args.index_source_union_compact_proof_prefix_multiplier
            ),
            'index_fused_upper_mode': args.index_fused_upper_mode,
            'index_fused_family_buckets': args.index_fused_family_buckets,
            'index_fused_topn': args.index_fused_topn,
            'field_term_layout_mode': args.field_term_layout_mode,
            'term_shards': args.term_shards,
            'term_family_buckets': args.term_family_buckets,
            'query_label_boost': args.query_label_boost,
            'label_value_weight': args.label_value_weight,
            'label_query_weight': args.label_query_weight,
            'label_tightness_weight': args.label_tightness_weight,
            'warmup': args.warmup,
        },
        'dataset': dataset,
        'segment_artifacts': segment_artifacts,
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python': platform.python_version(),
            'release': platform.release(),
            'system': platform.system(),
        },
        'python_oracle': {
            'candidate_count': len(expected),
            'gate': gate,
        },
        'native': native,
        'sql': sql_result,
        'selector_quality': selector_quality_summary(sql_result),
        'success': success,
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
