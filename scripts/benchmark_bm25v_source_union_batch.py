#!/usr/bin/env python3
"""Run BM25v source-union queries with one in-process fixture build."""

from __future__ import annotations

import argparse
import copy
import heapq
import json
import math
import platform
import struct
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_postgres_segment as segment_bench
import benchmark_bm25v_postgres_source_union_sweep as sweep
import bm25v_segment_format as segment_format
import test_bm25v_postgres_diagnostic as pgdiag
import psycopg


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-source-union-batch-current.json'
)
OVERLAY_SECTION_MAGIC = b'BM25VO2\0'
OVERLAY_SECTION_VERSION = 1
OVERLAY_SECTION_HEADER_BYTES = 48
OVERLAY_SECTION_RECORD_BYTES = 32


class SourceUnionSqlBatchContext:
    def __init__(self, target: str) -> None:
        self.target = target
        self.conn: psycopg.Connection[Any] | None = None

    def __enter__(self) -> 'SourceUnionSqlBatchContext':
        self.conn = psycopg.connect(self.target)
        with self.conn.cursor() as cur:
            cur.execute('CREATE EXTENSION IF NOT EXISTS psql_bm25s')
            cur.execute('DROP TABLE IF EXISTS bm25v_index_storage')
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
        self.conn.commit()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        if self.conn is not None:
            self.conn.close()

    def run_source_union(
        self,
        segment_path: Path,
        query: tuple[float, ...],
        fused_diagnostic: segment_bench.FusedDiagnosticPayload,
        args: argparse.Namespace,
    ) -> dict[str, Any]:
        if self.conn is None:
            raise RuntimeError('SQL batch context is not open')
        segment_bytes = segment_path.read_bytes()
        segment_summary = segment_format.segment_file_summary(segment_path)

        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT psql_bm25s_bm25v_index_publish(
                    'bm25v_index_storage_idx'::regclass,
                    %s
                )
                """,
                (segment_bytes,),
            )
            self.conn.commit()

        return self.run_source_union_published(
            segment_summary,
            query,
            fused_diagnostic,
            args,
        )

    def run_source_union_published(
        self,
        segment_summary: dict[str, Any],
        query: tuple[float, ...],
        fused_diagnostic: segment_bench.FusedDiagnosticPayload,
        args: argparse.Namespace,
    ) -> dict[str, Any]:
        if self.conn is None:
            raise RuntimeError('SQL batch context is not open')
        shard_forest_summary = segment_summary.get('shard_forest_metadata', {})
        source_union_timings: list[float] = []
        last_source_union_rows: list[tuple[Any, ...]] = []
        source_union_explain: tuple[Any, ...] | None = None

        with self.conn.cursor() as cur:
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

        source_union_doc_ids = tuple(
            int(row[0]) for row in last_source_union_rows
        )
        source_summary = segment_bench.source_union_summary(
            source_union_explain
        )
        source_union_rows = [
            {
                'doc_id': int(row[0]),
                'rank': int(row[1]),
                'score': float(row[2]),
                'generation_id': int(row[3]),
            }
            for row in last_source_union_rows
        ]
        source_union_result = {
            'candidate_count': len(last_source_union_rows),
            'rows': source_union_rows,
            'doc_ids': list(source_union_doc_ids),
            **oracle_exactness_payload(
                source_union_doc_ids,
                fused_diagnostic.expected_doc_ids,
                args,
            ),
            'generation_owned_reference_doc_ids': None,
            'generation_owned_exact_match': None,
            'explain': (
                list(source_union_explain)
                if source_union_explain else None
            ),
            'source_summary': source_summary,
            'field_term_block_metadata': (
                shard_forest_summary.get('field_term_block_metadata')
            ),
            'field_term_block_query_metadata': (
                (shard_forest_summary.get('layout_metadata') or {}).get(
                    'field_term_block_query_metadata'
                )
            ),
            'field_term_block_stream_metadata': (
                shard_forest_summary.get('field_term_block_stream_metadata')
            ),
            'tail_compact_metadata': (
                shard_forest_summary.get('tail_compact_metadata')
            ),
            'tail_aware_proof_metadata': (
                shard_forest_summary.get('tail_aware_proof_metadata')
            ),
            'tail_vector_upper_metadata': (
                shard_forest_summary.get('tail_vector_upper_metadata')
            ),
            'tail_vector_upper_gather_metadata': (
                shard_forest_summary.get('tail_vector_upper_gather_metadata')
            ),
            'tail_vector_upper_active_gather_metadata': (
                shard_forest_summary.get(
                    'tail_vector_upper_active_gather_metadata'
                )
            ),
            'tail_vector_upper_compact_proof_metadata': (
                shard_forest_summary.get(
                    'tail_vector_upper_compact_proof_metadata'
                )
            ),
            'field_term_block_stream_query_metadata': (
                (shard_forest_summary.get('layout_metadata') or {}).get(
                    'field_term_block_stream_query_metadata'
                )
            ),
            'source_coverage': segment_bench.source_union_coverage_summary(
                fused_diagnostic.source_coverage,
                source_summary,
            ),
            'mean_ms': (
                sum(source_union_timings) / len(source_union_timings)
                if source_union_timings else 0.0
            ),
            'timing_stats': segment_bench.timing_stats(source_union_timings),
            'timings_ms': source_union_timings,
        }
        return {
            'index_source_union_diagnostic': source_union_result,
            'segment_summary': segment_summary,
            'repeats': args.repeats,
        }

    def publish_segment(self, segment_path: Path) -> None:
        if self.conn is None:
            raise RuntimeError('SQL batch context is not open')
        segment_bytes = segment_path.read_bytes()
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT psql_bm25s_bm25v_index_publish(
                    'bm25v_index_storage_idx'::regclass,
                    %s
                )
                """,
                (segment_bytes,),
            )
        self.conn.commit()

    def run_source_union_overlay(
        self,
        shard_forest_metadata: bytes,
        query: tuple[float, ...],
        fused_diagnostic: segment_bench.FusedDiagnosticPayload,
        args: argparse.Namespace,
    ) -> dict[str, Any]:
        if self.conn is None:
            raise RuntimeError('SQL batch context is not open')
        source_union_timings: list[float] = []
        last_source_union_rows: list[tuple[Any, ...]] = []

        with self.conn.cursor() as cur:
            for _ in range(args.repeats):
                started = time.perf_counter()
                cur.execute(
                    """
                    SELECT doc_id, rank, score, generation_id
                    FROM psql_bm25s_bm25v_index_query_source_union_overlay(
                        'bm25v_index_storage_idx'::regclass,
                        %s::bytea,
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
                        psycopg.Binary(shard_forest_metadata),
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

        source_union_doc_ids = tuple(
            int(row[0]) for row in last_source_union_rows
        )
        source_union_rows = [
            {
                'doc_id': int(row[0]),
                'rank': int(row[1]),
                'score': float(row[2]),
                'generation_id': int(row[3]),
            }
            for row in last_source_union_rows
        ]
        source_union_result = {
            'candidate_count': len(last_source_union_rows),
            'rows': source_union_rows,
            'doc_ids': list(source_union_doc_ids),
            **oracle_exactness_payload(
                source_union_doc_ids,
                fused_diagnostic.expected_doc_ids,
                args,
            ),
            'generation_owned_reference_doc_ids': None,
            'generation_owned_exact_match': None,
            'explain': None,
            'source_summary': {},
            'source_coverage': segment_bench.source_union_coverage_summary(
                fused_diagnostic.source_coverage,
                {},
            ),
            'mean_ms': (
                sum(source_union_timings) / len(source_union_timings)
                if source_union_timings else 0.0
            ),
            'timing_stats': segment_bench.timing_stats(source_union_timings),
            'timings_ms': source_union_timings,
            'overlay_shard_forest_metadata_bytes': len(shard_forest_metadata),
        }
        return {
            'index_source_union_diagnostic': source_union_result,
            'segment_summary': None,
            'repeats': args.repeats,
        }


@dataclass(frozen=True)
class SourceUnionQueryArtifacts:
    expected_doc_ids: tuple[int, ...] | None
    bm25_upper_by_row: list[float] | None = None
    active_bm25_order: tuple[int, ...] = ()


@dataclass(frozen=True)
class FixtureState:
    documents: list[oracle.Document]
    queries: list[oracle.QuerySpec]
    dataset_name: str
    generation: oracle.QuantizedVectorGeneration
    vector_hivf_cache: (
        segment_bench.VectorHivfShardForestCache | None
    )
    base_shard_forest: segment_bench.ShardForestPayload | None
    segment_static_body: bytes | None


def parse_segment_args(raw_args: list[str]) -> argparse.Namespace:
    old_argv = sys.argv
    sys.argv = [
        str(REPO_ROOT / 'scripts' / 'benchmark_bm25v_postgres_segment.py'),
        *raw_args,
    ]
    try:
        return segment_bench.parse_args()
    finally:
        sys.argv = old_argv


def parse_args() -> tuple[argparse.Namespace, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=(
            'Run source-union BM25v diagnostics across multiple query '
            'indices while reusing the loaded fixture and compacted '
            'generation in one Python process.'
        ),
    )
    parser.add_argument('--query-indices', default='0-4')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        '--keep-query-outputs',
        action='store_true',
        help='Keep per-query JSON payloads beside the aggregate output.',
    )
    parser.add_argument(
        '--compact-output',
        action='store_true',
        help=(
            'Write only gate-critical per-query fields to the aggregate JSON. '
            'This keeps q100/q300 matrix artifacts small enough to archive.'
        ),
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Print only the output path instead of the full JSON payload.',
    )
    parser.add_argument(
        '--keep-segment-dirs',
        action='store_true',
        help='Keep per-query serialized segment directories.',
    )
    parser.add_argument(
        '--fail-on-inexact',
        action='store_true',
        help='Exit with status 2 when any source-union exactness guard fails.',
    )
    parser.add_argument(
        '--skip-full-oracle',
        action='store_true',
        help=(
            'Skip full fused-oracle materialization. This keeps production-'
            'style performance sweeps from being dominated by validation work.'
        ),
    )
    parser.add_argument(
        '--skip-source-coverage',
        action='store_true',
        help='Skip expensive source-coverage diagnostics.',
    )
    parser.add_argument('--max-load1', type=float, default=0.0)
    parser.add_argument('--min-memory-free-percent', type=float, default=0.0)
    parser.add_argument('--resource-check-sleep-seconds', type=float, default=30.0)
    parser.add_argument('--resource-check-timeout-seconds', type=float, default=0.0)
    parser.add_argument(
        '--reuse-database',
        action='store_true',
        help=(
            'Accepted for CLI parity with the sweep runner. Batch mode always '
            'reuses one benchmark database for the whole case.'
        ),
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the benchmark database in place after the batch run.',
    )
    parser.add_argument(
        '--split-publish-overlay',
        action='store_true',
        help=(
            'Publish the query-independent base segment once, then run each '
            'query with shard-forest metadata supplied as an overlay bytea.'
        ),
    )
    parser.add_argument(
        '--base-generation-only',
        action='store_true',
        help=(
            'Publish the query-independent base segment once and run every '
            'query against generation-owned metadata only. This is the '
            'product-shaped Source-Union V0 gate path.'
        ),
    )
    args, segment_raw_args = parser.parse_known_args()
    segment_args = parse_segment_args(segment_raw_args)
    segment_args.index_source_union_diagnostic = True
    segment_args.reuse_database = True
    segment_args.keep_database = True
    segment_args.skip_full_oracle = args.skip_full_oracle
    segment_args.skip_source_coverage = args.skip_source_coverage
    return args, segment_args


def validate_segment_args(args: argparse.Namespace) -> None:
    if args.dataset_mode != 'fixture-jsonl':
        raise ValueError('batch source-union harness requires fixture-jsonl')
    if args.segment_block_size <= 0:
        raise ValueError('--segment-block-size must be positive')
    if args.index_source_union_stream_prefetch_row_cap < 0:
        raise ValueError(
            '--index-source-union-stream-prefetch-row-cap must be non-negative'
        )
    if not args.shard_forest_metadata:
        raise ValueError('batch source-union harness requires shard metadata')
    if args.shard_forest_source == 'diagnostic-halves':
        raise ValueError(
            'source-union diagnostics require vector-hivf or '
            'field-term-family-hivf shard metadata'
        )
    if not args.index_source_union_full_vector_rerank:
        raise ValueError(
            'batch source-union harness expects full-vector rerank metadata'
        )


def load_fixture_state(args: argparse.Namespace) -> FixtureState:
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
    queries = [replace(query, k=args.k) for query in queries]
    generation = segment_bench.build_compacted_generation(
        segment_bench.partition_documents(documents, args),
        args,
    )
    vector_hivf_cache = (
        segment_bench.build_vector_hivf_shard_forest_cache(generation, args)
        if (
            args.shard_forest_metadata and
            args.shard_forest_source == 'vector-hivf'
        )
        else None
    )
    segment_static_body = (
        segment_format.build_generation_segment_static_body(
            generation,
            args.segment_block_size,
            vector_hivf_cache.record_order,
        )
        if vector_hivf_cache is not None
        else None
    )
    base_shard_forest = (
        segment_bench.build_vector_hivf_shard_forest_from_cache(
            vector_hivf_cache,
            generation,
            args,
            None,
            None,
        )
        if vector_hivf_cache is not None
        else None
    )
    return FixtureState(
        documents=documents,
        queries=queries,
        dataset_name=dataset_name,
        generation=generation,
        vector_hivf_cache=vector_hivf_cache,
        base_shard_forest=base_shard_forest,
        segment_static_body=segment_static_body,
    )


def query_segment_args(
    base_args: argparse.Namespace,
    query_index: int,
) -> argparse.Namespace:
    args = argparse.Namespace(**copy.deepcopy(vars(base_args)))
    args.query_index = query_index
    return args


def source_coverage_from_cache(
    state: FixtureState,
    query: oracle.QuerySpec,
    expected_doc_ids: tuple[int, ...],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if args.skip_full_oracle or args.skip_source_coverage:
        return None
    cache = state.vector_hivf_cache
    if cache is None or cache.stats is None:
        return None
    return segment_bench.source_coverage_for_query(
        cache.ordered_records,
        query,
        cache.stats,
        expected_doc_ids,
        args,
    )


def fused_row_scores_from_cache(
    state: FixtureState,
    query: oracle.QuerySpec,
) -> tuple[list[float], list[float], list[tuple[float, int]]]:
    cache = state.vector_hivf_cache
    if cache is None or cache.stats is None:
        raise ValueError('source-union fused scores require cached BM25 stats')
    lexical_enabled = oracle.has_lexical_component(query)
    vector_enabled = (
        not math.isclose(query.vector_weight, 0.0, abs_tol=1e-12) and
        bool(query.query_vector)
    )
    row_scores: list[float] = []
    bm25_upper_by_row: list[float] = []
    ranked: list[tuple[float, int]] = []

    for record in cache.ordered_records:
        bm25_score, vector_score, title_score, body_score = (
            oracle.raw_components_for_doc(
                record.doc,
                query,
                cache.stats,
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


def active_bm25_scores_from_cache(
    cache: segment_bench.VectorHivfShardForestCache,
    query: oracle.QuerySpec,
) -> dict[int, float]:
    if (
        cache.field_term_postings is None or
        query.bm25_weight <= 0.0 or
        not oracle.has_lexical_component(query)
    ):
        return {}

    active_scores: dict[int, float] = {}
    field_weights = {
        'title': float(query.title_weight),
        'body': float(query.body_weight),
    }
    for token in query.query_tokens:
        for field_name, field_weight in field_weights.items():
            label = f'{field_name}:{token}'

            if field_weight <= 0.0:
                continue
            for row_id, contribution in cache.field_term_postings.get(label, ()):
                score = field_weight * float(contribution)

                if score > 0.0:
                    row = int(row_id)
                    active_scores[row] = active_scores.get(row, 0.0) + score
    return active_scores


def query_expected_doc_ids_from_cache(
    state: FixtureState,
    query: oracle.QuerySpec,
) -> tuple[int, ...]:
    cache = state.vector_hivf_cache
    if cache is None or cache.stats is None:
        raise ValueError('source-union oracle requires vector cache')
    lexical_enabled = oracle.has_lexical_component(query)
    vector_enabled = (
        not math.isclose(query.vector_weight, 0.0, abs_tol=1e-12) and
        bool(query.query_vector)
    )
    topk: list[tuple[tuple[float, int], int]] = []
    active_bm25_scores: dict[int, float] | None = None

    if cache.field_term_postings is not None:
        active_bm25_scores = active_bm25_scores_from_cache(cache, query)

    for row, record in enumerate(cache.ordered_records):
        if active_bm25_scores is None:
            bm25_score, vector_score, _title_score, _body_score = (
                oracle.raw_components_for_doc(
                    record.doc,
                    query,
                    cache.stats,
                    'l2',
                    lexical_enabled=lexical_enabled,
                    vector_enabled=vector_enabled,
                )
            )
        else:
            bm25_score = active_bm25_scores.get(row, 0.0)
            vector_score = (
                oracle.vector_raw_value(
                    record.doc.vector,
                    query.query_vector,
                    'l2',
                )
                if vector_enabled
                else 0.0
            )
        bm25_norm = oracle.fixed_bm25_norm(
            bm25_score,
            oracle.DEFAULT_BM25_FIXED_PIVOT,
        )
        vector_norm = oracle.fixed_vector_norm(vector_score, 'l2')
        score = (
            query.bm25_weight * bm25_norm +
            query.vector_weight * vector_norm
        )
        doc_id = int(record.doc.doc_id)
        item = ((float(score), -doc_id), doc_id)
        if len(topk) < query.k:
            heapq.heappush(topk, item)
        elif item[0] > topk[0][0]:
            heapq.heapreplace(topk, item)

    return tuple(
        doc_id
        for (_score_key, doc_id) in sorted(
            topk,
            key=lambda item: (-item[0][0], item[1]),
        )
    )


def query_artifacts_from_cache(
    state: FixtureState,
    query: oracle.QuerySpec,
    include_expected: bool,
) -> SourceUnionQueryArtifacts:
    cache = state.vector_hivf_cache
    if cache is None or cache.stats is None:
        raise ValueError('source-union query artifacts require vector cache')

    bm25_upper_by_row: list[float] = []
    expected_doc_ids = (
        query_expected_doc_ids_from_cache(state, query)
        if include_expected else None
    )
    active_bm25_scores = active_bm25_scores_from_cache(cache, query)

    for row in range(len(cache.ordered_records)):
        bm25_score = active_bm25_scores.get(row, 0.0)
        bm25_norm = oracle.fixed_bm25_norm(
            bm25_score,
            oracle.DEFAULT_BM25_FIXED_PIVOT,
        )
        bm25_upper_by_row.append(float(query.bm25_weight * bm25_norm))
    return SourceUnionQueryArtifacts(
        expected_doc_ids=expected_doc_ids,
        bm25_upper_by_row=bm25_upper_by_row,
    )


def active_bm25_artifacts_from_cache(
    state: FixtureState,
    query: oracle.QuerySpec,
) -> SourceUnionQueryArtifacts:
    cache = state.vector_hivf_cache
    if cache is None or cache.field_term_postings is None:
        raise ValueError('source-union active artifacts require postings')
    if query.bm25_weight <= 0.0:
        return SourceUnionQueryArtifacts(expected_doc_ids=None)

    active_scores = active_bm25_scores_from_cache(cache, query)

    active_order = tuple(
        row
        for row, _score in sorted(
            active_scores.items(),
            key=lambda item: (
                -float(item[1]),
                int(cache.ordered_records[int(item[0])].doc.doc_id),
            ),
        )
    )
    return SourceUnionQueryArtifacts(
        expected_doc_ids=None,
        active_bm25_order=active_order,
    )


def vector_upper_scores_for_rows(
    records: list[oracle.QuantizedVectorRecord],
    query: oracle.QuerySpec,
    rows: tuple[int, ...] | list[int],
) -> list[float]:
    scores: list[float] = []
    for row_id in rows:
        lower, _upper = oracle.quantized_l2_bounds(
            records[int(row_id)],
            query.query_vector,
        )
        scores.append(
            query.vector_weight * oracle.fixed_vector_norm(lower, 'l2')
        )
    return scores


def query_artifacts_from_fused_scores(
    query: oracle.QuerySpec,
    fused_scores: tuple[list[float], list[float], list[tuple[float, int]]],
    include_expected: bool,
) -> SourceUnionQueryArtifacts:
    _row_scores, bm25_upper_by_row, ranked = fused_scores
    expected_doc_ids = (
        tuple(
            doc_id
            for _score, doc_id in sorted(
                ranked,
                key=lambda item: (-item[0], item[1]),
            )[:query.k]
        )
        if include_expected else None
    )
    return SourceUnionQueryArtifacts(
        expected_doc_ids=expected_doc_ids,
        bm25_upper_by_row=bm25_upper_by_row,
    )


def source_union_fused_payload_from_cache(
    state: FixtureState,
    query: oracle.QuerySpec,
    artifacts: SourceUnionQueryArtifacts,
    args: argparse.Namespace,
) -> segment_bench.FusedDiagnosticPayload:
    if state.vector_hivf_cache is None:
        raise ValueError('source-union fused payload requires vector cache')
    expected_doc_ids = artifacts.expected_doc_ids

    if args.skip_full_oracle:
        expected_doc_ids = ()
    elif expected_doc_ids is None:
        expected_doc_ids = query_expected_doc_ids_from_cache(state, query)
    return segment_bench.FusedDiagnosticPayload(
        node_bm25_upper=(),
        row_scores=(),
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
            for _name, weight in (
                ('title', query.title_weight),
                ('body', query.body_weight),
            )
            if weight > 0.0
        ),
        bm25_weight=float(query.bm25_weight),
        vector_weight=float(query.vector_weight),
        expected_doc_ids=expected_doc_ids,
        upper_model={'mode': 'batch-source-union-cache'},
        source_coverage=source_coverage_from_cache(
            state,
            query,
            expected_doc_ids,
            args,
        ),
    )


def oracle_exactness_payload(
    doc_ids: tuple[int, ...],
    expected_doc_ids: tuple[int, ...],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if args.skip_full_oracle:
        return {
            'expected_doc_ids': None,
            'exact_match': None,
            'full_oracle_doc_ids': None,
            'full_oracle_exact_match': None,
        }
    exact_match = doc_ids == expected_doc_ids
    return {
        'expected_doc_ids': list(expected_doc_ids),
        'exact_match': exact_match,
        'full_oracle_doc_ids': list(expected_doc_ids),
        'full_oracle_exact_match': exact_match,
    }


def split_publish_estimate(
    state: FixtureState,
    shard_forest: segment_bench.ShardForestPayload,
    segment_path: Path,
    args: argparse.Namespace,
) -> dict[str, float]:
    if state.segment_static_body is None or state.base_shard_forest is None:
        return {}
    header = segment_format.build_generation_header(
        state.generation,
        args.segment_block_size,
        0,
        len(state.base_shard_forest.metadata),
    )
    base_segment_bytes = (
        len(header.pack()) +
        len(state.segment_static_body) +
        len(state.base_shard_forest.metadata)
    )
    full_segment_bytes = segment_path.stat().st_size
    query_metadata_delta_bytes = max(
        0,
        len(shard_forest.metadata) - len(state.base_shard_forest.metadata),
    )
    return {
        'split_full_segment_bytes': float(full_segment_bytes),
        'split_base_segment_bytes': float(base_segment_bytes),
        'split_static_body_bytes': float(len(state.segment_static_body)),
        'split_base_shard_metadata_bytes': float(
            len(state.base_shard_forest.metadata)
        ),
        'split_full_shard_metadata_bytes': float(len(shard_forest.metadata)),
        'split_query_metadata_delta_bytes': float(query_metadata_delta_bytes),
        'split_estimated_publish_savings_ratio': (
            1.0 - (query_metadata_delta_bytes / full_segment_bytes)
            if full_segment_bytes > 0 else 0.0
        ),
    }


def split_publish_overlay_estimate(
    state: FixtureState,
    overlay_payload_bytes: int,
    args: argparse.Namespace,
) -> dict[str, float]:
    if state.segment_static_body is None or state.base_shard_forest is None:
        return {}
    header = segment_format.build_generation_header(
        state.generation,
        args.segment_block_size,
        0,
        len(state.base_shard_forest.metadata),
    )
    base_segment_bytes = (
        len(header.pack()) +
        len(state.segment_static_body) +
        len(state.base_shard_forest.metadata)
    )
    logical_full_bytes = base_segment_bytes + overlay_payload_bytes
    return {
        'split_full_segment_bytes': float(logical_full_bytes),
        'split_base_segment_bytes': float(base_segment_bytes),
        'split_static_body_bytes': float(len(state.segment_static_body)),
        'split_base_shard_metadata_bytes': float(
            len(state.base_shard_forest.metadata)
        ),
        'split_full_shard_metadata_bytes': float(
            len(state.base_shard_forest.metadata) + overlay_payload_bytes
        ),
        'split_query_metadata_delta_bytes': float(overlay_payload_bytes),
        'split_estimated_publish_savings_ratio': (
            1.0 - (overlay_payload_bytes / logical_full_bytes)
            if logical_full_bytes > 0 else 0.0
        ),
    }


def write_base_segment(
    root: Path,
    state: FixtureState,
    args: argparse.Namespace,
) -> Path:
    if state.segment_static_body is None or state.base_shard_forest is None:
        raise ValueError('split-publish overlay requires cached base metadata')
    segment_path = root / 'base-generation.bm25vseg'
    segment_format.write_generation_segment_from_static_body(
        state.generation,
        segment_path,
        state.segment_static_body,
        block_size=args.segment_block_size,
        shard_forest_metadata=state.base_shard_forest.metadata,
    )
    return segment_path


def shard_forest_sections(metadata: bytes) -> dict[bytes, bytes]:
    header = segment_format.unpack_shard_forest_header(metadata, 0)
    if header.metadata_extension_offset == 0:
        return {}
    directory = segment_format.validate_section_directory_blob(
        metadata,
        header.metadata_extension_offset,
        len(metadata) - header.metadata_extension_offset,
        header.metadata_extension_offset,
    )
    sections: dict[bytes, bytes] = {}
    for index in range(directory.section_count):
        record = segment_format.unpack_section_directory_record(
            metadata,
            header.metadata_extension_offset +
            directory.section_records_offset +
            index * segment_format.SECTION_DIRECTORY_RECORD_BYTES,
        )
        sections[record.tag] = metadata[
            record.section_offset:record.section_offset + record.section_bytes
        ]
    return sections


def build_shard_forest_section_overlay(
    base_metadata: bytes,
    query_metadata: bytes,
) -> bytes:
    base_sections = shard_forest_sections(base_metadata)
    query_sections = shard_forest_sections(query_metadata)
    records: list[tuple[bytes, int, int, int]] = []
    chunks: list[bytes] = []
    virtual_offset = 0
    for tag in sorted(query_sections):
        payload = query_sections[tag]
        if base_sections.get(tag) == payload:
            continue
        chunks.append(payload)
        records.append((tag, virtual_offset, len(payload), 0))
        virtual_offset += len(payload)

    records_offset = OVERLAY_SECTION_HEADER_BYTES
    data_offset = records_offset + len(records) * OVERLAY_SECTION_RECORD_BYTES
    fixed_records: list[tuple[bytes, int, int, int]] = []
    running = data_offset
    for tag, section_offset, size, _old_data_offset in records:
        fixed_records.append((tag, section_offset, size, running))
        running += size
    header = struct.pack(
        '<8sIIIIQQQ',
        OVERLAY_SECTION_MAGIC,
        OVERLAY_SECTION_VERSION,
        OVERLAY_SECTION_HEADER_BYTES,
        OVERLAY_SECTION_RECORD_BYTES,
        len(fixed_records),
        records_offset,
        data_offset,
        running,
    )
    record_payload = b''.join(
        struct.pack('<8sQQQ', tag, offset, size, data_offset)
        for tag, offset, size, data_offset in fixed_records
    )
    return b''.join((header, record_payload, *chunks))


def build_shard_forest_section_overlay_from_sections(
    sections: dict[bytes, bytes],
) -> bytes:
    records: list[tuple[bytes, int, int, int]] = []
    chunks: list[bytes] = []
    virtual_offset = 0
    for tag in sorted(sections):
        payload = sections[tag]
        if not payload:
            continue
        chunks.append(payload)
        records.append((tag, virtual_offset, len(payload), 0))
        virtual_offset += len(payload)

    records_offset = OVERLAY_SECTION_HEADER_BYTES
    data_offset = records_offset + len(records) * OVERLAY_SECTION_RECORD_BYTES
    fixed_records: list[tuple[bytes, int, int, int]] = []
    running = data_offset
    for tag, section_offset, size, _old_data_offset in records:
        fixed_records.append((tag, section_offset, size, running))
        running += size
    header = struct.pack(
        '<8sIIIIQQQ',
        OVERLAY_SECTION_MAGIC,
        OVERLAY_SECTION_VERSION,
        OVERLAY_SECTION_HEADER_BYTES,
        OVERLAY_SECTION_RECORD_BYTES,
        len(fixed_records),
        records_offset,
        data_offset,
        running,
    )
    record_payload = b''.join(
        struct.pack('<8sQQQ', tag, offset, size, data_offset)
        for tag, offset, size, data_offset in fixed_records
    )
    return b''.join((header, record_payload, *chunks))


def pack_active_gather_metadata_from_cache(
    records: list[Any],
    active_order: tuple[int, ...],
    query_spec: oracle.QuerySpec,
) -> bytes:
    if not active_order:
        raise ValueError('active gather metadata requires active rows')
    row_count = len(records)
    first_code = bytes(records[0].code)
    dimensions = len(first_code)
    row_record_bytes = segment_format.TAIL_VECTOR_UPPER_ROW_HEADER_BYTES
    records_offset = (
        segment_format.TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES
    )
    total_bytes = records_offset + len(active_order) * row_record_bytes
    header = segment_format.TailVectorUpperHeader(
        magic=segment_format.TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC,
        version=segment_format.TAIL_VECTOR_UPPER_ACTIVE_GATHER_VERSION,
        header_bytes=(
            segment_format.TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES
        ),
        row_record_bytes=row_record_bytes,
        row_header_bytes=segment_format.TAIL_VECTOR_UPPER_ROW_HEADER_BYTES,
        code_bytes_per_record=0,
        dimensions=dimensions,
        reserved32=0,
        row_count=row_count,
        record_count=len(active_order),
        records_offset=records_offset,
        total_bytes=total_bytes,
    )
    row_payloads: list[bytes] = []
    for row_id in active_order:
        lower, _upper = oracle.quantized_l2_bounds(
            records[row_id],
            query_spec.query_vector,
        )
        vector_upper = (
            query_spec.vector_weight * oracle.fixed_vector_norm(lower, 'l2')
        )
        if not math.isfinite(vector_upper) or vector_upper < 0.0:
            raise ValueError(
                'tail vector-upper active gather vector upper is invalid'
            )
        row_payloads.append(segment_format.TailVectorUpperRow(
            row_id=row_id,
            error=vector_upper,
            flags=segment_format.TAIL_VECTOR_UPPER_ROW_VALID,
            code=b'',
        ).pack())

    payload = header.pack() + b''.join(row_payloads)
    segment_format.validate_tail_vector_upper_active_gather_metadata_blob(
        payload,
        0,
        len(payload),
        row_count,
        dimensions,
    )
    return payload


def build_query_section_overlay_from_cache(
    state: FixtureState,
    query_spec: oracle.QuerySpec,
    artifacts: SourceUnionQueryArtifacts,
    args: argparse.Namespace,
) -> tuple[bytes, dict[str, Any]]:
    cache = state.vector_hivf_cache
    if cache is None or cache.field_term_postings is None:
        raise ValueError('section overlay requires cached field-term postings')
    sections: dict[bytes, bytes] = {}
    if args.index_source_union_diagnostic:
        if not args.index_source_union_active_gather_only:
            if artifacts.bm25_upper_by_row is None:
                raise ValueError(
                    'ordinary section overlay requires BM25 upper rows'
                )
            tail_vector_order = segment_bench.tail_vector_upper_gather_order(
                cache.ordered_records,
                artifacts.bm25_upper_by_row,
            )
            sections[segment_format.TAIL_VECTOR_UPPER_GATHER_MAGIC] = (
                segment_format.pack_tail_vector_upper_gather_metadata(
                    cache.ordered_records,
                    tail_vector_order,
                )
            )
        active_order = (
            artifacts.active_bm25_order or
            active_bm25_artifacts_from_cache(state, query_spec).active_bm25_order
        )
        if active_order:
            compact_proof_multiplier = (
                args.index_source_union_compact_proof_prefix_multiplier
            )
            if compact_proof_multiplier > 0.0:
                compact_proof_count = min(
                    len(active_order),
                    max(
                        query_spec.k,
                        math.ceil(query_spec.k * compact_proof_multiplier),
                    ),
                )
                sections[
                    segment_format.TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC
                ] = (
                    segment_format
                    .pack_tail_vector_upper_compact_proof_metadata_for_rows(
                        cache.ordered_records,
                        active_order[:compact_proof_count],
                        vector_upper_scores_for_rows(
                            cache.ordered_records,
                            query_spec,
                            active_order[:compact_proof_count],
                        ),
                    )
                )
            else:
                sections[segment_format.TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC] = (
                    pack_active_gather_metadata_from_cache(
                        cache.ordered_records,
                        active_order,
                        query_spec,
                    )
                )
    overlay = build_shard_forest_section_overlay_from_sections(sections)
    summary: dict[str, Any] = {
        'format': 'bm25v_section_overlay_v2',
        'payload_bytes': len(overlay),
    }
    dimensions = len(bytes(cache.ordered_records[0].code))
    active_payload = sections.get(
        segment_format.TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC
    )
    if active_payload:
        summary['tail_vector_upper_active_gather_metadata'] = (
            segment_format
            .read_tail_vector_upper_active_gather_metadata_summary_from_blob(
                active_payload,
                0,
                len(active_payload),
                len(cache.ordered_records),
                dimensions,
            )
        )
    compact_payload = sections.get(
        segment_format.TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC
    )
    if compact_payload:
        summary['tail_vector_upper_compact_proof_metadata'] = (
            segment_format
            .read_tail_vector_upper_compact_proof_metadata_summary_from_blob(
                compact_payload,
                0,
                len(compact_payload),
                len(cache.ordered_records),
                dimensions,
            )
        )
    return overlay, summary


def write_query_segment(
    root: Path,
    state: FixtureState,
    query_index: int,
    args: argparse.Namespace,
    split_publish_overlay: bool,
) -> tuple[
    Path,
    oracle.QuerySpec,
    dict[str, Any],
    segment_bench.FusedDiagnosticPayload | None,
    bytes,
    dict[str, float],
]:
    if query_index < 0 or query_index >= len(state.queries):
        raise ValueError(f'query-index {query_index} is outside loaded range')
    if not state.documents:
        raise ValueError('fixture did not load any documents')

    query_spec = state.queries[query_index]
    if not query_spec.query_vector:
        raise ValueError(f'query-index {query_index} has no query vector')
    if len(query_spec.query_vector) != len(state.documents[0].vector):
        raise ValueError('query and document vector dimensions do not match')

    segment_path = root / 'generation.bm25vseg'
    phase_start = time.perf_counter()
    score_query = (
        query_spec
        if segment_bench.needs_generation_fusion_metadata(args)
        else None
    )
    query_artifacts: SourceUnionQueryArtifacts | None = None
    fused_scores: (
        tuple[list[float], list[float], list[tuple[float, int]]] | None
    ) = None
    if state.vector_hivf_cache is not None and score_query is not None:
        if split_publish_overlay:
            if args.index_source_union_active_gather_only:
                query_artifacts = active_bm25_artifacts_from_cache(
                    state,
                    query_spec,
                )
            else:
                query_artifacts = query_artifacts_from_cache(
                    state,
                    query_spec,
                    not args.skip_full_oracle,
                )
        else:
            fused_scores = fused_row_scores_from_cache(state, query_spec)
            query_artifacts = query_artifacts_from_fused_scores(
                query_spec,
                fused_scores,
                not args.skip_full_oracle,
            )
    overlay_only = False
    if (
        split_publish_overlay and
        state.vector_hivf_cache is not None and
        state.base_shard_forest is not None and
        query_artifacts is not None
    ):
        overlay_metadata, overlay_summary = build_query_section_overlay_from_cache(
            state,
            query_spec,
            query_artifacts,
            args,
        )
        metadata_ms = (time.perf_counter() - phase_start) * 1000.0
        segment_write_ms = 0.0
        split_estimate = split_publish_overlay_estimate(
            state,
            len(overlay_metadata),
            args,
        )
        shard_forest_summary = dict(state.base_shard_forest.summary)
        shard_forest_summary['overlay'] = overlay_summary
        if 'tail_vector_upper_active_gather_metadata' in overlay_summary:
            shard_forest_summary['tail_vector_upper_active_gather_metadata'] = (
                overlay_summary['tail_vector_upper_active_gather_metadata']
            )
        if 'tail_vector_upper_compact_proof_metadata' in overlay_summary:
            shard_forest_summary['tail_vector_upper_compact_proof_metadata'] = (
                overlay_summary['tail_vector_upper_compact_proof_metadata']
            )
        overlay_only = True
    elif state.vector_hivf_cache is not None:
        shard_forest = (
            segment_bench.build_vector_hivf_shard_forest_from_cache(
                state.vector_hivf_cache,
                state.generation,
                args,
                score_query,
                fused_scores,
            )
        )
    else:
        shard_forest = segment_bench.optional_shard_forest_metadata(
            state.generation,
            args,
            state.queries,
            score_query,
        )

    if not overlay_only:
        metadata_ms = (time.perf_counter() - phase_start) * 1000.0
        phase_start = time.perf_counter()
        if state.segment_static_body is not None:
            segment_format.write_generation_segment_from_static_body(
                state.generation,
                segment_path,
                state.segment_static_body,
                block_size=args.segment_block_size,
                shard_forest_metadata=shard_forest.metadata,
            )
        else:
            segment_format.write_generation_segment(
                state.generation,
                segment_path,
                block_size=args.segment_block_size,
                record_order=shard_forest.record_order,
                shard_forest_metadata=shard_forest.metadata,
            )
        split_estimate = split_publish_estimate(
            state,
            shard_forest,
            segment_path,
            args,
        )
        segment_write_ms = (time.perf_counter() - phase_start) * 1000.0
        overlay_metadata = (
            build_shard_forest_section_overlay(
                state.base_shard_forest.metadata,
                shard_forest.metadata,
            )
            if state.base_shard_forest is not None
            else shard_forest.metadata
        )
        shard_forest_summary = shard_forest.summary
    phase_start = time.perf_counter()
    if query_artifacts is not None:
        fused = source_union_fused_payload_from_cache(
            state,
            query_spec,
            query_artifacts,
            args,
        )
    else:
        fused = (
            segment_bench.build_fused_diagnostic_payload(
            segment_path,
            state.generation,
            query_spec,
            state.vector_hivf_cache.record_order
                if state.vector_hivf_cache is not None
                else shard_forest.record_order,
            state.queries,
            args,
            )
            if segment_bench.needs_generation_fusion_metadata(args)
            else None
        )
    fused_payload_ms = (time.perf_counter() - phase_start) * 1000.0
    dataset = {
        'mode': 'fixture-jsonl',
        'name': state.dataset_name,
        'documents': len(state.documents),
        'query_count': len(state.queries),
        'query_index': query_index,
        'query_name': query_spec.name,
        'vector_dim': len(state.documents[0].vector),
        'segment_partition_mode': args.segment_partition_mode,
        'shard_forest': shard_forest_summary,
        'query_labels': segment_bench.field_term_query_labels(query_spec),
    }
    return segment_path, query_spec, dataset, fused, overlay_metadata, {
        'metadata_ms': metadata_ms,
        'segment_write_ms': segment_write_ms,
        'fused_payload_ms': fused_payload_ms,
        'split_overlay_payload_bytes': float(len(overlay_metadata)),
        **split_estimate,
    }


def query_payload(
    query_index: int,
    dataset: dict[str, Any],
    sql_result: dict[str, Any],
    batch_timing_ms: dict[str, float],
    args: argparse.Namespace,
    started_at: float,
) -> dict[str, Any]:
    sql_payload = copy.deepcopy(sql_result)
    source_union = sql_payload.get('index_source_union_diagnostic')
    shard_forest = dataset.get('shard_forest') or {}
    if isinstance(source_union, dict):
        for key in (
            'tail_vector_upper_active_gather_metadata',
            'tail_vector_upper_compact_proof_metadata',
        ):
            if not source_union.get(key) and shard_forest.get(key):
                source_union[key] = shard_forest[key]
    source_union_success = (
        source_union is not None and
        int(source_union.get('candidate_count', 0)) > 0 and
        source_union.get('source_summary') is not None
    )
    return {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': started_at,
        'git_branch': segment_bench.git_text(['branch', '--show-current']),
        'git_commit': segment_bench.git_text(['rev-parse', 'HEAD']),
        'parameters': {
            'dataset_mode': args.dataset_mode,
            'docs': args.docs,
            'generation_delta_docs': args.generation_delta_docs,
            'k': args.k,
            'levels': args.levels,
            'query_index': query_index,
            'query_limit': args.query_limit,
            'repeats': args.repeats,
            'segment_block_size': args.segment_block_size,
            'segment_partition_mode': args.segment_partition_mode,
            'shard_forest_metadata': args.shard_forest_metadata,
            'shard_forest_source': args.shard_forest_source,
            'index_source_union_scheduler': (
                args.index_source_union_scheduler
            ),
            'index_source_union_stream_prefetch_row_cap': (
                args.index_source_union_stream_prefetch_row_cap
            ),
            'index_source_union_compact_proof_prefix_multiplier': (
                args.index_source_union_compact_proof_prefix_multiplier
            ),
        },
        'dataset': dataset,
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python': platform.python_version(),
            'release': platform.release(),
            'system': platform.system(),
        },
        'sql': sql_payload,
        'batch_timing_ms': batch_timing_ms,
        'success': source_union_success,
    }


def run_query(
    sql_context: SourceUnionSqlBatchContext,
    state: FixtureState,
    query_index: int,
    base_args: argparse.Namespace,
    output_dir: Path,
    keep_outputs: bool,
    keep_segment_dirs: bool,
    split_publish_overlay: bool,
) -> dict[str, Any]:
    args = query_segment_args(base_args, query_index)
    context = None
    if keep_segment_dirs:
        segment_dir = output_dir / f'segment-query-{query_index}'
        segment_dir.mkdir(parents=True, exist_ok=True)
    else:
        context = tempfile.TemporaryDirectory()
        segment_dir = Path(context.name)

    try:
        (
            segment_path,
            query_spec,
            dataset,
            fused,
            shard_forest_metadata,
            batch_timing_ms,
        ) = write_query_segment(
            segment_dir,
            state,
            query_index,
            args,
            split_publish_overlay,
        )
        started_at = time.time()
        phase_start = time.perf_counter()
        if fused is None:
            raise ValueError('source-union batch query requires fused payload')
        if split_publish_overlay:
            sql_result = sql_context.run_source_union_overlay(
                shard_forest_metadata,
                query_spec.query_vector,
                fused,
                args,
            )
        else:
            sql_result = sql_context.run_source_union(
                segment_path,
                query_spec.query_vector,
                fused,
                args,
            )
        batch_timing_ms['sql_ms'] = (
            time.perf_counter() - phase_start
        ) * 1000.0
        payload = query_payload(
            query_index,
            dataset,
            sql_result,
            batch_timing_ms,
            args,
            started_at,
        )
        query_output = output_dir / f'source-union-query-{query_index}.json'
        if keep_outputs:
            segment_bench.write_json(query_output, payload)
        else:
            query_output.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + '\n',
                encoding='utf-8',
            )
        result = sweep.load_source_union(query_output)
        result['batch_timing_ms'] = batch_timing_ms
        if not keep_outputs:
            query_output.unlink()
        return result
    finally:
        if context is not None:
            context.cleanup()


def run_base_generation_query(
    sql_context: SourceUnionSqlBatchContext,
    state: FixtureState,
    base_segment_summary: dict[str, Any],
    query_index: int,
    base_args: argparse.Namespace,
    output_dir: Path,
    keep_outputs: bool,
) -> dict[str, Any]:
    args = query_segment_args(base_args, query_index)
    if query_index < 0 or query_index >= len(state.queries):
        raise ValueError(f'query-index {query_index} is outside loaded range')
    query_spec = state.queries[query_index]
    if not query_spec.query_vector:
        raise ValueError(f'query-index {query_index} has no query vector')

    phase_start = time.perf_counter()
    artifacts = query_artifacts_from_cache(
        state,
        query_spec,
        not args.skip_full_oracle,
    )
    fused = source_union_fused_payload_from_cache(
        state,
        query_spec,
        artifacts,
        args,
    )
    fused_payload_ms = (time.perf_counter() - phase_start) * 1000.0
    dataset = {
        'mode': 'fixture-jsonl',
        'name': state.dataset_name,
        'documents': len(state.documents),
        'query_count': len(state.queries),
        'query_index': query_index,
        'query_name': query_spec.name,
        'vector_dim': len(state.documents[0].vector),
        'segment_partition_mode': args.segment_partition_mode,
        'shard_forest': (
            state.base_shard_forest.summary
            if state.base_shard_forest is not None else None
        ),
        'query_labels': segment_bench.field_term_query_labels(query_spec),
    }
    batch_timing_ms: dict[str, float] = {
        'metadata_ms': 0.0,
        'segment_write_ms': 0.0,
        'fused_payload_ms': fused_payload_ms,
        'split_overlay_payload_bytes': 0.0,
    }
    started_at = time.time()
    phase_start = time.perf_counter()
    sql_result = sql_context.run_source_union_published(
        base_segment_summary,
        query_spec.query_vector,
        fused,
        args,
    )
    batch_timing_ms['sql_ms'] = (
        time.perf_counter() - phase_start
    ) * 1000.0
    payload = query_payload(
        query_index,
        dataset,
        sql_result,
        batch_timing_ms,
        args,
        started_at,
    )
    query_output = output_dir / f'source-union-query-{query_index}.json'
    if keep_outputs:
        segment_bench.write_json(query_output, payload)
    else:
        query_output.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    result = sweep.load_source_union(query_output)
    result['batch_timing_ms'] = batch_timing_ms
    if not keep_outputs:
        query_output.unlink()
    return result


def mean_batch_timing(
    results: list[dict[str, Any]],
    key: str,
) -> float | None:
    values = [
        float((result.get('batch_timing_ms') or {}).get(key))
        for result in results
        if isinstance((result.get('batch_timing_ms') or {}).get(key), int | float)
    ]
    if not values:
        return None
    return sum(values) / len(values)


def compact_query_result(result: dict[str, Any]) -> dict[str, Any]:
    source_summary = result.get('source_summary') or {}
    batch_timing = result.get('batch_timing_ms') or {}
    return {
        'path': result.get('path'),
        'success': result.get('success'),
        'query_index': result.get('query_index'),
        'query_name': result.get('query_name'),
        'candidate_count': result.get('candidate_count'),
        'doc_ids': result.get('doc_ids'),
        'expected_doc_ids': result.get('expected_doc_ids'),
        'full_oracle_doc_ids': result.get('full_oracle_doc_ids'),
        'generation_owned_reference_doc_ids': (
            result.get('generation_owned_reference_doc_ids')
        ),
        'exact_match': result.get('exact_match'),
        'full_oracle_exact_match': result.get('full_oracle_exact_match'),
        'generation_owned_exact_match': (
            result.get('generation_owned_exact_match')
        ),
        'mean_ms': result.get('mean_ms'),
        'probe_score_overhead': result.get('probe_score_overhead'),
        'source_summary': {
            key: source_summary.get(key)
            for key in (
                'exact_rerank_count',
                'exact_score_evaluations',
                'union_candidate_count',
                'vector_candidate_count',
                'bm25_candidate_count',
                'final_vector_multiplier',
                'final_bm25_multiplier',
                'stop_reason',
                'source_union_probe_bound_checked_rows',
                'source_union_probe_bound_skipped_rows',
                'score_source_lexical_block_upper_enabled',
                'score_source_lexical_block_upper_block_rows',
                'score_source_lexical_block_upper_block_count',
                'score_source_lexical_block_upper_matched_labels',
                'score_source_lexical_block_upper_refs',
                'score_source_lexical_block_upper_distinct_blocks',
                'score_source_lexical_block_upper_source_order_checked_rows',
                'score_source_lexical_block_upper_source_order_pruned_rows',
                'vector_source_ms',
                'bm25_source_ms',
                'score_source_setup_ms',
                'adaptive_ms',
            )
        },
        'timing_stats': result.get('timing_stats') or {},
        'batch_timing_ms': {
            key: batch_timing.get(key)
            for key in (
                'metadata_ms',
                'segment_write_ms',
                'fused_payload_ms',
                'sql_ms',
                'split_full_segment_bytes',
                'split_base_segment_bytes',
                'split_query_metadata_delta_bytes',
                'split_overlay_payload_bytes',
                'split_estimated_publish_savings_ratio',
            )
        },
    }


def main() -> int:
    args, segment_args = parse_args()
    if args.base_generation_only and args.split_publish_overlay:
        raise ValueError(
            '--base-generation-only and --split-publish-overlay are mutually '
            'exclusive'
        )
    validate_segment_args(segment_args)
    query_indices = sweep.parse_query_indices(args.query_indices)
    state = load_fixture_state(segment_args)
    if max(query_indices) >= len(state.queries):
        raise ValueError('query-indices exceed loaded --query-limit')

    target = pgdiag.target_dsn(segment_args.admin_dsn, segment_args.database)
    segment_bench.ensure_database(segment_args.admin_dsn, segment_args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    query_output_dir = args.output.with_suffix('').parent / (
        args.output.stem + '-queries'
    )
    query_output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    base_context: tempfile.TemporaryDirectory[str] | None = None
    try:
        with SourceUnionSqlBatchContext(target) as sql_context:
            base_segment_summary: dict[str, Any] | None = None
            if args.split_publish_overlay or args.base_generation_only:
                base_context = tempfile.TemporaryDirectory()
                base_segment_path = write_base_segment(
                    Path(base_context.name),
                    state,
                    segment_args,
                )
                sql_context.publish_segment(base_segment_path)
                base_segment_summary = segment_format.segment_file_summary(
                    base_segment_path
                )
            for query_index in query_indices:
                sweep.wait_for_resource_gate(args, query_index)
                if args.base_generation_only:
                    if base_segment_summary is None:
                        raise RuntimeError('base segment was not published')
                    results.append(
                        run_base_generation_query(
                            sql_context,
                            state,
                            base_segment_summary,
                            query_index,
                            segment_args,
                            query_output_dir,
                            args.keep_query_outputs,
                        )
                    )
                else:
                    results.append(
                        run_query(
                            sql_context,
                            state,
                            query_index,
                            segment_args,
                            query_output_dir,
                            args.keep_query_outputs,
                            args.keep_segment_dirs,
                            args.split_publish_overlay,
                        )
                    )
    finally:
        if base_context is not None:
            base_context.cleanup()
        if not args.keep_database:
            pgdiag.cleanup_database(segment_args.admin_dsn, segment_args.database)

    summary = sweep.summarize(results)
    summary['mean_batch_metadata_ms'] = mean_batch_timing(
        results,
        'metadata_ms',
    )
    summary['mean_batch_segment_write_ms'] = mean_batch_timing(
        results,
        'segment_write_ms',
    )
    summary['mean_batch_fused_payload_ms'] = mean_batch_timing(
        results,
        'fused_payload_ms',
    )
    summary['mean_batch_sql_ms'] = mean_batch_timing(results, 'sql_ms')
    summary['mean_split_full_segment_bytes'] = mean_batch_timing(
        results,
        'split_full_segment_bytes',
    )
    summary['mean_split_base_segment_bytes'] = mean_batch_timing(
        results,
        'split_base_segment_bytes',
    )
    summary['mean_split_query_metadata_delta_bytes'] = mean_batch_timing(
        results,
        'split_query_metadata_delta_bytes',
    )
    summary['mean_split_overlay_payload_bytes'] = mean_batch_timing(
        results,
        'split_overlay_payload_bytes',
    )
    summary['mean_split_estimated_publish_savings_ratio'] = (
        mean_batch_timing(results, 'split_estimated_publish_savings_ratio')
    )
    payload = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'git_branch': segment_bench.git_text(['branch', '--show-current']),
        'git_commit': segment_bench.git_text(['rev-parse', 'HEAD']),
        'query_indices': query_indices,
        'query_output_dir': str(query_output_dir),
        'batch_harness': {
            'fixture_loaded_once': True,
            'generation_built_once': True,
            'vector_hivf_static_metadata_cached': (
                state.vector_hivf_cache is not None
            ),
            'segment_static_body_cached': state.segment_static_body is not None,
            'query_specific_segment_metadata': (
                not args.split_publish_overlay and
                not args.base_generation_only
            ),
            'base_generation_only': args.base_generation_only,
            'query_specific_section_overlay': args.split_publish_overlay,
            'split_publish_overlay': args.split_publish_overlay,
            'full_oracle_evaluated': not args.skip_full_oracle,
            'source_coverage_evaluated': (
                not args.skip_full_oracle and
                not args.skip_source_coverage
            ),
            'wall_seconds': time.perf_counter() - started,
        },
        'queries': results,
        'summary': summary,
    }
    if args.compact_output:
        payload['queries'] = [
            compact_query_result(result)
            for result in results
        ]
    segment_bench.write_json(args.output, payload)
    if args.quiet:
        print(args.output)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))
    if args.fail_on_inexact and (
        not summary.get('all_success') or
        summary.get('all_exact') is False or
        summary.get('all_full_oracle_exact') is False
    ):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
