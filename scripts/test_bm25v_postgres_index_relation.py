#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_postgres_segment as pgseg
import bm25v_build_index_from_table as table_builder
import bm25v_segment_format as segment_format
import numpy as np
import psycopg

import test_bm25v_postgres_diagnostic as pgdiag
import test_bm25v_postgres_generation_mvcc as mvcc


DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_index_relation'
DEFAULT_DOCS = 128
DEFAULT_K = 10
DEFAULT_SEED = 20260424


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Smoke-test BM25v index-relation generation storage.',
    )
    parser.add_argument(
        '--admin-dsn',
        default=DEFAULT_ADMIN_DSN,
        help='PostgreSQL DSN used to create the isolated test database.',
    )
    parser.add_argument(
        '--database',
        default=DEFAULT_DATABASE,
        help='Temporary database name. It is dropped and recreated.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=DEFAULT_DOCS,
        help='Synthetic document count.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=DEFAULT_K,
        help='Top-k gate target.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help='Synthetic fixture seed.',
    )
    parser.add_argument(
        '--keep-database',
        action='store_true',
        help='Leave the isolated database in place after the run.',
    )
    return parser.parse_args()


def create_index_storage(cur: psycopg.Cursor[Any]) -> None:
    cur.execute('CREATE EXTENSION psql_bm25s')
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


def assert_source_union_api_contract(cur: psycopg.Cursor[Any]) -> None:
    cur.execute(
        """
        SELECT
            proname,
            provolatile,
            proisstrict,
            proparallel,
            proretset,
            pronargs,
            pronargdefaults
        FROM pg_proc
        WHERE proname IN (
            'psql_bm25s_bm25v_index_query_source_union',
            'psql_bm25s_bm25v_index_query_source_union_explain',
            'psql_bm25s_bm25v_query',
            'psql_bm25s_bm25v_explain'
        )
        ORDER BY proname
        """
    )
    rows = cur.fetchall()
    expected = {
        'psql_bm25s_bm25v_index_query_source_union': (
            's',
            True,
            'u',
            True,
            14,
            9,
        ),
        'psql_bm25s_bm25v_index_query_source_union_explain': (
            's',
            True,
            'u',
            True,
            14,
            9,
        ),
        'psql_bm25s_bm25v_query': (
            's',
            True,
            'u',
            True,
            8,
            3,
        ),
        'psql_bm25s_bm25v_explain': (
            's',
            True,
            'u',
            False,
            8,
            3,
        ),
    }
    if len(rows) != len(expected):
        raise AssertionError(f'missing source-union API functions: {rows!r}')
    for row in rows:
        name = row[0]
        contract = tuple(row[1:])

        if expected.get(name) != contract:
            raise AssertionError(
                'unexpected source-union API planner contract: '
                f'{row!r}'
            )


def build_prunable_segment_bytes(root: Path) -> tuple[bytes, tuple[float, ...]]:
    documents: list[oracle.Document] = []
    dimensions = 4
    block_size = segment_format.DEFAULT_BLOCK_SIZE

    for index in range(block_size):
        value = float(index % 7) / 100.0
        documents.append(oracle.Document(
            index + 1,
            (),
            (),
            (value, value, value, value),
            2024,
            'near',
        ))
    for index in range(block_size):
        value = 1000.0 + float(index % 7)
        documents.append(oracle.Document(
            block_size + index + 1,
            (),
            (),
            (value, value, value, value),
            2024,
            'far',
        ))

    generation = oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        generation_id=99,
    )
    segment_path = root / 'prunable-generation.bm25vseg'
    segment_format.write_generation_segment(
        generation,
        segment_path,
        block_size=block_size,
    )
    return segment_path.read_bytes(), tuple(0.0 for _ in range(dimensions))


def build_shard_forest_segment_bytes(
    root: Path,
    generation_id: int,
    docs: int,
    seed: int,
) -> bytes:
    documents = oracle.make_fixture(docs, seed)
    generation = oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        generation_id=generation_id,
    )
    segment_path = root / f'shard-forest-generation-{generation_id}.bm25vseg'
    segment_format.write_generation_segment(
        generation,
        segment_path,
        record_order=list(range(docs)),
        shard_forest_metadata=pgdiag.build_shard_forest_metadata(generation),
    )
    return segment_path.read_bytes()


def build_q4_source_union_segment_bytes(
    root: Path,
    generation_id: int,
    docs: int,
    seed: int,
    k: int,
) -> tuple[bytes, oracle.QuerySpec]:
    documents = oracle.make_fixture(max(docs, 64), seed)
    generation = oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        generation_id=generation_id,
    )
    args = SimpleNamespace(
        vector_field='embedding',
        vector_source_precision='auto',
        vector_index_precision='q4',
        no_vector_exact=False,
        metric='l2',
        pq_subvectors=1,
        pq_centroids=min(8, len(documents)),
        pq_iterations=1,
        shard_selector_config='2x1x1',
        shard_hivf_config='2x1x1',
        shard_iterations=1,
        segment_profile='product',
        levels=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        seed=seed,
        segment_block_size=segment_format.DEFAULT_BLOCK_SIZE,
        generation_id=generation_id,
    )
    table_builder.prepare_vector_precision_policy(
        args,
        generation.base_index.dimensions,
        'double precision[]',
    )
    build_args = table_builder.product_builder_args(args)
    heap_tid_by_doc_id = {
        doc.doc_id: (doc.doc_id, 1)
        for doc in documents
    }
    shard_forest = pgseg.optional_shard_forest_metadata(
        generation,
        build_args,
        heap_tid_by_doc_id=heap_tid_by_doc_id,
    )
    segment_path = root / f'q4-source-union-generation-{generation_id}.bm25vseg'
    segment_format.write_generation_segment(
        generation,
        segment_path,
        record_order=shard_forest.record_order,
        shard_forest_metadata=shard_forest.metadata,
    )
    summary = segment_format.segment_file_summary(segment_path)
    forest = summary['shard_forest_metadata']
    tags = {section['tag'] for section in forest['section_directory']['sections']}
    if 'BM25VQ1' not in tags or 'BM25VX1' not in tags:
        raise AssertionError(f'q4 BM25v segment missed sections: {tags!r}')
    if 'BM25VP2' in tags:
        raise AssertionError(f'q4 BM25v segment should not emit BM25VP2: {tags!r}')
    if forest['vector_affine_quant_metadata']['code_bits'] != 4:
        raise AssertionError('q4 BM25v segment missed q4 code bits')
    query = oracle.make_queries(k)[0]
    return segment_path.read_bytes(), query


def build_prunable_shard_forest_segment_bytes(
    root: Path,
    generation_id: int,
    docs: int,
    k: int,
) -> tuple[bytes, tuple[float, ...], int]:
    dimensions = 4
    local_docs = max(docs, k * 2, 32)
    midpoint = local_docs // 2
    documents: list[oracle.Document] = []

    for index in range(midpoint):
        value = float(index % 7) / 100.0
        documents.append(oracle.Document(
            index + 1,
            (),
            (),
            (value, value, value, value),
            2024,
            'near',
        ))
    for index in range(local_docs - midpoint):
        value = 1000.0 + float(index % 7)
        documents.append(oracle.Document(
            midpoint + index + 1,
            (),
            (),
            (value, value, value, value),
            2024,
            'far',
        ))

    generation = oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        generation_id=generation_id,
    )
    config = hivf.HivfConfig(
        branch_factor=2,
        max_depth=1,
        leaf_size=max(1, local_docs),
    )
    left = hivf.build_hivf_index(documents[:midpoint], config, iterations=1)
    right = hivf.build_hivf_index(documents[midpoint:], config, iterations=1)
    left_blob = segment_format.pack_hivf_metadata(
        left,
        dimensions,
        local_docs,
        row_map={pos: pos for pos in range(midpoint)},
        leaf_contiguous=True,
    )
    right_blob = segment_format.pack_hivf_metadata(
        right,
        dimensions,
        local_docs,
        row_map={
            pos: midpoint + pos
            for pos in range(local_docs - midpoint)
        },
        leaf_contiguous=True,
    )
    lexical_upper_metadata = segment_format.pack_lexical_upper_metadata({
        'title:alpha': [(0, 1.0), (1, 0.5)],
    })
    lexical_row_metadata = segment_format.pack_lexical_row_metadata(
        {
            'title:alpha': (
                [(row, 1.0) for row in range(midpoint)] +
                [(midpoint + row, 0.5) for row in range(
                    local_docs - midpoint
                )]
            ),
        },
        local_docs,
    )
    lexical_row_block_metadata = (
        segment_format.pack_lexical_row_block_metadata(
            {
                'title:alpha': (
                    [(row, 1.0) for row in range(midpoint)] +
                    [(midpoint + row, 0.5) for row in range(
                        local_docs - midpoint
                    )]
                ),
            },
            local_docs,
            block_rows=8,
        )
    )
    score_table_metadata = segment_format.pack_score_table_metadata(
        prunable_shard_fused_scores(local_docs)
    )
    vector_pq_metadata = segment_format.pack_vector_pq_metadata(
        [np.zeros((1, dimensions), dtype=np.float32)],
        np.zeros((local_docs, 1), dtype=np.uint8),
    )
    tail_vector_upper_metadata = (
        segment_format.pack_tail_vector_upper_metadata(
            generation.base_index.records,
        )
    )
    heap_tid_map_metadata = segment_format.pack_heap_tid_map_metadata([
        (row + 1, 1)
        for row in range(local_docs)
    ])
    forest_metadata = segment_format.pack_shard_forest_metadata(
        [
            {
                'label': 'title:alpha',
                'row_start': 0,
                'row_count': midpoint,
                'hivf_metadata': left_blob,
                'node_count': left.root.subtree_node_count,
                'leaf_count': left.root.leaf_count,
                'dimensions': dimensions,
            },
            {
                'label': '__family_far',
                'row_start': midpoint,
                'row_count': local_docs - midpoint,
                'hivf_metadata': right_blob,
                'node_count': right.root.subtree_node_count,
                'leaf_count': right.root.leaf_count,
                'dimensions': dimensions,
            },
        ],
        local_docs,
        layout_metadata={
            'allocator_kind': 'sql_shard_selector_test',
            'selection_reason': 'sql_shard_selector_test',
            'active_documents': local_docs,
        },
        lexical_upper_metadata=lexical_upper_metadata,
        lexical_row_metadata=lexical_row_metadata,
        lexical_row_block_metadata=lexical_row_block_metadata,
        score_table_metadata=score_table_metadata,
        vector_pq_metadata=vector_pq_metadata,
        tail_vector_upper_metadata=tail_vector_upper_metadata,
        heap_tid_map_metadata=heap_tid_map_metadata,
    )
    segment_path = root / (
        f'prunable-shard-forest-generation-{generation_id}.bm25vseg'
    )
    segment_format.write_generation_segment(
        generation,
        segment_path,
        record_order=list(range(local_docs)),
        shard_forest_metadata=forest_metadata,
    )
    return (
        segment_path.read_bytes(),
        tuple(0.0 for _ in range(dimensions)),
        local_docs,
    )


def publish_generation(
    cur: psycopg.Cursor[Any],
    generation_id: int,
    segment: bytes,
) -> None:
    cur.execute(
        """
        SELECT psql_bm25s_bm25v_index_publish(
            'bm25v_index_storage_idx'::regclass,
            %s
        )
        """,
        (segment,),
    )
    message = cur.fetchone()
    if message is None or 'published BM25v generation' not in message[0]:
        raise AssertionError(f'unexpected publish message: {message!r}')

    cur.execute(
        """
        SELECT visible_generation_id
        FROM psql_bm25s_bm25v_index_inspect(
            'bm25v_index_storage_idx'::regclass
        )
        """
    )
    visible_generation_id = cur.fetchone()[0]
    if int(visible_generation_id) != generation_id:
        raise AssertionError(
            f'expected current transaction to see generation {generation_id}, '
            f'got {visible_generation_id}'
        )


def source_union_rows_for_scheduler(
    cur: psycopg.Cursor[Any],
    query: oracle.QuerySpec,
    k: int,
    scheduler: str,
) -> list[tuple[Any, ...]]:
    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_source_union(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s::text[],
            ARRAY['title', 'body']::text[],
            %s::real[],
            %s::real,
            %s::real,
            8.0::real,
            %s::int4,
            1.0::real,
            16.0::real,
            2.0::real,
            %s::text
        )
        ORDER BY rank
        """,
        (
            list(query.query_vector),
            list(query.query_tokens),
            [query.title_weight, query.body_weight],
            query.bm25_weight,
            query.vector_weight,
            k,
            scheduler,
        ),
    )
    return cur.fetchall()


def assert_q4_source_union_query(
    cur: psycopg.Cursor[Any],
    segment: bytes,
    query: oracle.QuerySpec,
    k: int,
) -> None:
    publish_generation(cur, 202, segment)
    q4_rows = source_union_rows_for_scheduler(
        cur,
        query,
        k,
        'source_aware_verify_rq_affine',
    )
    scalar_rows = source_union_rows_for_scheduler(
        cur,
        query,
        k,
        'source_aware_verify_scalar_bound',
    )
    if len(q4_rows) != k or q4_rows != scalar_rows:
        raise AssertionError(
            'q4 affine quant source-union changed top-k rows: '
            f'{q4_rows!r} != {scalar_rows!r}'
        )

    cur.execute(
        """
        SELECT
            result_count,
            exact_rerank_count,
            vector_source_count,
            vector_candidate_count,
            stop_reason
        FROM psql_bm25s_bm25v_index_query_source_union_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s::text[],
            ARRAY['title', 'body']::text[],
            %s::real[],
            %s::real,
            %s::real,
            8.0::real,
            %s::int4,
            1.0::real,
            16.0::real,
            2.0::real,
            'source_aware_verify_rq_affine'
        )
        """,
        (
            list(query.query_vector),
            list(query.query_tokens),
            [query.title_weight, query.body_weight],
            query.bm25_weight,
            query.vector_weight,
            k,
        ),
    )
    explain = cur.fetchone()
    if explain is None:
        raise AssertionError('q4 source-union explain returned no row')
    (
        result_count,
        exact_rerank_count,
        vector_source_count,
        vector_candidate_count,
        stop_reason,
    ) = explain
    if (
        result_count != k or
        exact_rerank_count <= 0 or
        vector_source_count <= 0 or
        vector_candidate_count <= 0 or
        stop_reason != 'adaptive_source_axis_stable'
    ):
        raise AssertionError(
            'unexpected q4 source-union explain: '
            f'{explain!r}'
        )


def index_generation(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
) -> tuple[int, int]:
    cur.execute(
        """
        SELECT generation_id, count(*)::int
        FROM psql_bm25s_bm25v_index_query_l2(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s
        )
        GROUP BY generation_id
        """,
        (list(query), k),
    )
    rows = cur.fetchall()
    if len(rows) != 1:
        raise AssertionError(f'expected one index generation, got {rows!r}')
    generation_id, candidates = rows[0]
    return int(generation_id), int(candidates)


def assert_index_generation(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
    expected_generation_id: int,
) -> None:
    generation_id, candidates = index_generation(cur, query, k)
    if generation_id != expected_generation_id:
        raise AssertionError(
            f'expected generation {expected_generation_id}, '
            f'got {generation_id}'
        )
    if candidates <= 0:
        raise AssertionError('BM25v index query returned no candidates')


def assert_index_matches_segment_bytes(
    cur: psycopg.Cursor[Any],
    segment: bytes,
    query: tuple[float, ...],
    k: int,
) -> None:
    cur.execute(
        """
        SELECT doc_id, rank, lower_bound, gate, generation_id
        FROM psql_bm25s_bm25v_index_query_l2(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    index_rows = cur.fetchall()
    cur.execute(
        """
        SELECT doc_id, rank, lower_bound, gate, generation_id
        FROM psql_bm25s_bm25v_segment_query_l2_bytes(
            %s,
            %s::real[],
            %s
        )
        ORDER BY rank
        """,
        (segment, list(query), k),
    )
    byte_rows = cur.fetchall()
    if index_rows != byte_rows:
        raise AssertionError('index-relation query differs from bytea query')


def assert_index_uses_block_pruning(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
) -> None:
    cur.execute(
        """
        SELECT stop_reason, blocks_total, blocks_scanned, blocks_skipped
        FROM psql_bm25s_bm25v_index_query_l2_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s
        )
        """,
        (list(query), k),
    )
    row = cur.fetchone()
    if row is None:
        raise AssertionError('index explain returned no row')
    stop_reason, blocks_total, blocks_scanned, blocks_skipped = row
    if stop_reason != 'page-range-block-metadata-scan':
        raise AssertionError(f'unexpected block stop reason: {row!r}')
    if blocks_total != 2 or blocks_scanned != 1 or blocks_skipped != 1:
        raise AssertionError(f'expected one pruned block, got {row!r}')


def assert_index_layout_metadata(
    cur: psycopg.Cursor[Any],
    expected_records: int,
    selection_reason: str = 'sql_diagnostic_test',
) -> None:
    cur.execute(
        """
        SELECT
            has_visible_generation,
            has_shard_forest_metadata,
            shard_count,
            base_records,
            layout_metadata::jsonb ->> 'selection_reason'
        FROM psql_bm25s_bm25v_index_layout_inspect(
            'bm25v_index_storage_idx'::regclass
        )
        """
    )
    row = cur.fetchone()
    expected = (
        True,
        True,
        2,
        expected_records,
        selection_reason,
    )
    if row != expected:
        raise AssertionError(f'unexpected index layout row: {row!r}')


def assert_index_explain_uses_shards(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
) -> None:
    cur.execute(
        """
        SELECT
            stop_reason,
            shards_total,
            shards_scanned,
            shard_layout_metadata_bytes
        FROM psql_bm25s_bm25v_index_query_l2_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s
        )
        """,
        (list(query), k),
    )
    row = cur.fetchone()
    if row is None:
        raise AssertionError('index explain returned no row')
    stop_reason, shards_total, shards_scanned, metadata_bytes = row
    if stop_reason != 'page-range-shard-layout-block-metadata-scan':
        raise AssertionError(f'unexpected shard stop reason: {row!r}')
    if shards_total != 2 or shards_scanned != 2 or metadata_bytes <= 0:
        raise AssertionError(f'expected shard-aware scan, got {row!r}')


def assert_index_explain_skips_shard(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
) -> None:
    cur.execute(
        """
        SELECT
            stop_reason,
            shards_total,
            shards_scanned,
            shards_skipped,
            shard_layout_metadata_bytes
        FROM psql_bm25s_bm25v_index_query_l2_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s
        )
        """,
        (list(query), k),
    )
    row = cur.fetchone()
    if row is None:
        raise AssertionError('index explain returned no row')
    (
        stop_reason,
        shards_total,
        shards_scanned,
        shards_skipped,
        metadata_bytes,
    ) = row
    if stop_reason != 'page-range-shard-layout-block-metadata-scan':
        raise AssertionError(f'unexpected shard selector stop reason: {row!r}')
    if (
        shards_total != 2 or
        shards_scanned != 1 or
        shards_skipped != 1 or
        metadata_bytes <= 0
    ):
        raise AssertionError(f'expected one skipped shard, got {row!r}')


def prunable_shard_fused_scores(local_docs: int) -> list[float]:
    midpoint = local_docs // 2
    scores: list[float] = []

    for index in range(midpoint):
        value = float(index % 7) / 100.0
        scores.append(1.0 / (1.0 + abs(value) * 2.0))
    for index in range(local_docs - midpoint):
        value = 1000.0 + float(index % 7)
        scores.append(1.0 / (1.0 + abs(value) * 2.0))
    return scores


def assert_index_fused_frontier_query(
    cur: psycopg.Cursor[Any],
    query: tuple[float, ...],
    k: int,
    local_docs: int,
) -> None:
    row_scores = prunable_shard_fused_scores(local_docs)
    node_upper = [1.0 / 9.0, 0.5 / 8.5]
    expected_doc_ids = [
        doc_id
        for doc_id, _ in sorted(
            enumerate(row_scores, start=1),
            key=lambda item: (-item[1], item[0]),
        )[:k]
    ]

    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_fused(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s::real[],
            %s::real[],
            1.0,
            %s
        )
        ORDER BY rank
        """,
        (list(query), node_upper, row_scores, k),
    )
    rows = cur.fetchall()
    actual_doc_ids = [int(row[0]) for row in rows]
    if actual_doc_ids != expected_doc_ids:
        raise AssertionError(
            f'fused frontier top-k mismatch: {actual_doc_ids!r} '
            f'!= {expected_doc_ids!r}'
        )

    cur.execute(
        """
        SELECT
            scored_records,
            score_lookups,
            nodes_popped,
            leaves_opened,
            stop_reason,
            shards_total,
            node_upper_count
        FROM psql_bm25s_bm25v_index_query_fused_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            %s::real[],
            %s::real[],
            1.0,
            %s
        )
        """,
        (list(query), node_upper, row_scores, k),
    )
    explain = cur.fetchone()
    if explain is None:
        raise AssertionError('fused frontier explain returned no row')
    (
        scored_records,
        score_lookups,
        nodes_popped,
        leaves_opened,
        stop_reason,
        shards_total,
        node_upper_count,
    ) = explain
    if stop_reason != 'fused-bound-certified':
        raise AssertionError(f'fused frontier did not certify: {explain!r}')
    if (
        scored_records >= local_docs or
        score_lookups >= local_docs or
        nodes_popped != 1 or
        leaves_opened != 1 or
        shards_total != 2 or
        node_upper_count != 2
    ):
        raise AssertionError(f'unexpected fused frontier explain: {explain!r}')

    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_fused_lexical(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            %s::real[],
            1.0,
            1.0,
            8.0,
            %s
        )
        ORDER BY rank
        """,
        (list(query), row_scores, k),
    )
    lexical_rows = cur.fetchall()
    if lexical_rows != rows:
        raise AssertionError(
            'lexical fused frontier differs from explicit upper array: '
            f'{lexical_rows!r} != {rows!r}'
        )

    cur.execute(
        """
        SELECT
            scored_records,
            score_lookups,
            nodes_popped,
            leaves_opened,
            stop_reason,
            shards_total,
            node_upper_count,
            query_label_matched_shards,
            query_label_unmatched_shards,
            query_label_matched_nodes_popped,
            query_label_unmatched_nodes_popped,
            query_label_matched_hivf_shards_loaded,
            query_label_unmatched_hivf_shards_loaded
        FROM psql_bm25s_bm25v_index_query_fused_lexical_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            %s::real[],
            1.0,
            1.0,
            8.0,
            %s
        )
        """,
        (list(query), row_scores, k),
    )
    lexical_explain = cur.fetchone()
    expected_lexical_explain = explain + (
        1,
        1,
        1,
        0,
        1,
        0,
    )
    if lexical_explain != expected_lexical_explain:
        raise AssertionError(
            'lexical fused explain differs from expected telemetry: '
            f'{lexical_explain!r} != {expected_lexical_explain!r}'
        )

    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_fused_lexical_owned(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    owned_rows = cur.fetchall()
    if owned_rows != rows:
        raise AssertionError(
            'owned-score lexical fused frontier differs from explicit array: '
            f'{owned_rows!r} != {rows!r}'
        )

    cur.execute(
        """
        SELECT
            scored_records,
            score_lookups,
            nodes_popped,
            leaves_opened,
            certificate_state,
            stop_reason,
            shards_total,
            node_upper_count
        FROM psql_bm25s_bm25v_index_query_fused_lexical_owned_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s
        )
        """,
        (list(query), k),
    )
    owned_explain = cur.fetchone()
    expected_owned_explain = (
        explain[0],
        explain[1],
        explain[2],
        explain[3],
        'fused-frontier-lexical-owned-score',
        explain[4],
        explain[5],
        explain[6],
    )
    if owned_explain != expected_owned_explain:
        raise AssertionError(
            'owned-score lexical fused explain differs from expected: '
            f'{owned_explain!r} != {expected_owned_explain!r}'
        )

    expected_vector_doc_ids = list(range(1, k + 1))
    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_fused_vector_owned(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            1.0,
            %s
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    vector_rows = cur.fetchall()
    vector_doc_ids = [int(row[0]) for row in vector_rows]
    if vector_doc_ids != expected_vector_doc_ids:
        raise AssertionError(
            'vector-owned fused top-k differs from expected near shard docs: '
            f'{vector_doc_ids!r} != {expected_vector_doc_ids!r}'
        )

    cur.execute(
        """
        SELECT
            scored_records,
            score_lookups,
            nodes_popped,
            leaves_opened,
            certificate_state,
            stop_reason,
            shards_total,
            node_upper_count
        FROM psql_bm25s_bm25v_index_query_fused_vector_owned_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            1.0,
            %s
        )
        """,
        (list(query), k),
    )
    vector_explain = cur.fetchone()
    if vector_explain is None:
        raise AssertionError('vector-owned fused explain returned no row')
    (
        vector_scored_records,
        vector_score_lookups,
        vector_nodes_popped,
        vector_leaves_opened,
        vector_certificate_state,
        vector_stop_reason,
        vector_shards_total,
        vector_node_upper_count,
    ) = vector_explain
    if (
        vector_scored_records >= local_docs or
        vector_score_lookups >= local_docs or
        vector_nodes_popped != 1 or
        vector_leaves_opened != 1 or
        vector_certificate_state != 'fused-frontier-vector-owned-score' or
        vector_stop_reason != 'fused-bound-certified' or
        vector_shards_total != 2 or
        vector_node_upper_count != 2
    ):
        raise AssertionError(
            'unexpected vector-owned fused explain: '
            f'{vector_explain!r}'
        )

    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_fused_lexical_row_owned(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            0.0,
            8.0,
            %s
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    lexical_row_rows = cur.fetchall()
    lexical_row_doc_ids = [int(row[0]) for row in lexical_row_rows]
    if lexical_row_doc_ids != expected_vector_doc_ids:
        raise AssertionError(
            'lexical-row-owned fused top-k differs from expected docs: '
            f'{lexical_row_doc_ids!r} != {expected_vector_doc_ids!r}'
        )

    cur.execute(
        """
        SELECT doc_id, rank
        FROM psql_bm25s_bm25v_index_query_fused_lexical_row_owned(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha', 'alpha']::text[],
            ARRAY['title', 'title']::text[],
            ARRAY[0.25, 0.75]::real[],
            1.0,
            0.0,
            8.0,
            %s
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    duplicate_lexical_row_ranks = [
        (int(row[0]), int(row[1])) for row in cur.fetchall()
    ]
    lexical_row_ranks = [
        (int(row[0]), int(row[1])) for row in lexical_row_rows
    ]
    if duplicate_lexical_row_ranks != lexical_row_ranks:
        raise AssertionError(
            'duplicate lexical-row query labels changed top-k ranks: '
            f'{duplicate_lexical_row_ranks!r} != {lexical_row_ranks!r}'
        )

    cur.execute(
        """
        SELECT
            scored_records,
            score_lookups,
            nodes_popped,
            leaves_opened,
            certificate_state,
            stop_reason,
            shards_total,
            node_upper_count
        FROM psql_bm25s_bm25v_index_query_fused_lexical_row_owned_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            0.0,
            8.0,
            %s
        )
        """,
        (list(query), k),
    )
    lexical_row_explain = cur.fetchone()
    if lexical_row_explain is None:
        raise AssertionError('lexical-row-owned fused explain returned no row')
    (
        lexical_row_scored_records,
        lexical_row_score_lookups,
        lexical_row_nodes_popped,
        lexical_row_leaves_opened,
        lexical_row_certificate_state,
        lexical_row_stop_reason,
        lexical_row_shards_total,
        lexical_row_node_upper_count,
    ) = lexical_row_explain
    if (
        lexical_row_scored_records >= local_docs or
        lexical_row_score_lookups >= local_docs or
        lexical_row_nodes_popped != 1 or
        lexical_row_leaves_opened != 1 or
        lexical_row_certificate_state !=
            'fused-frontier-lexical-row-owned-score' or
        lexical_row_stop_reason != 'fused-bound-certified' or
        lexical_row_shards_total != 2 or
        lexical_row_node_upper_count != 2
    ):
        raise AssertionError(
            'unexpected lexical-row-owned fused explain: '
            f'{lexical_row_explain!r}'
        )

    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_source_union(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    source_union_rows = cur.fetchall()
    source_union_doc_ids = [int(row[0]) for row in source_union_rows]
    if source_union_doc_ids != expected_vector_doc_ids:
        raise AssertionError(
            'source-union top-k differs from expected docs: '
            f'{source_union_doc_ids!r} != {expected_vector_doc_ids!r}'
        )

    cur.execute(
        """
        SELECT doc_id, ctid, rank, score, bm25_score, vector_score
        FROM psql_bm25s_bm25v_query(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            %s
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    public_query_rows = cur.fetchall()
    public_topk_rows = [(row[0], row[2], row[3]) for row in public_query_rows]
    if public_topk_rows != source_union_rows:
        raise AssertionError(
            'BM25v public-shaped query wrapper changed top-k rows: '
            f'{public_query_rows!r} != {source_union_rows!r}'
        )
    for row in public_query_rows:
        expected_ctid = f'({int(row[0])},1)'
        if str(row[1]) != expected_ctid:
            raise AssertionError(
                'BM25v public-shaped query returned unexpected ctid: '
                f'{row!r} != {expected_ctid}'
            )
        score = float(row[3])
        bm25_score = float(row[4])
        vector_score = float(row[5])

        if abs(score - (bm25_score + vector_score)) > 1e-5:
            raise AssertionError(
                'BM25v public-shaped query component scores do not sum: '
                f'{row!r}'
            )

    cur.execute(
        """
        SELECT psql_bm25s_bm25v_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            %s
        )
        """,
        (list(query), k),
    )
    public_explain = cur.fetchone()[0]
    if int(public_explain['result_count']) != k:
        raise AssertionError(
            'unexpected BM25v public-shaped explain: '
            f'{public_explain!r}'
        )

    cur.execute(
        """
        SELECT
            result_count,
            exact_rerank_count,
            exact_score_evaluations,
            vector_probe_score_evaluations,
            bm25_probe_score_evaluations,
            bm25_bound_skippable_probes,
            bm25_bound_skippable_score_evaluations,
            vector_discarded_probe_score_evaluations,
            bm25_discarded_probe_score_evaluations,
            expansions,
            vector_source_count,
            bm25_source_count,
            vector_candidate_count,
            bm25_candidate_count,
            union_candidate_count,
            final_vector_multiplier,
            final_bm25_multiplier,
            stop_reason,
            source_union_probe_bound_checked_rows,
            source_union_probe_bound_skipped_rows,
            source_union_probe_bound_vector_upper_cache_hits,
            source_union_probe_bound_vector_upper_cache_misses,
            source_union_probe_bound_ms,
            score_source_lexical_block_upper_enabled,
            score_source_lexical_block_upper_block_rows,
            score_source_lexical_block_upper_block_count,
            score_source_lexical_block_upper_matched_labels,
            score_source_lexical_block_upper_refs,
            score_source_lexical_block_upper_distinct_blocks,
            score_source_lexical_block_upper_source_order_checked_rows,
            score_source_lexical_block_upper_source_order_pruned_rows
        FROM psql_bm25s_bm25v_index_query_source_union_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s
        )
        """,
        (list(query), k),
    )
    source_union_explain = cur.fetchone()
    if source_union_explain is None:
        raise AssertionError('source-union explain returned no row')
    (
        result_count,
        exact_rerank_count,
        exact_score_evaluations,
        vector_probe_score_evaluations,
        bm25_probe_score_evaluations,
        bm25_bound_skippable_probes,
        bm25_bound_skippable_score_evaluations,
        vector_discarded_probe_score_evaluations,
        bm25_discarded_probe_score_evaluations,
        expansions,
        vector_source_count,
        bm25_source_count,
        vector_candidate_count,
        bm25_candidate_count,
        union_candidate_count,
        final_vector_multiplier,
        final_bm25_multiplier,
        stop_reason,
        source_union_probe_bound_checked_rows,
        source_union_probe_bound_skipped_rows,
        source_union_probe_bound_vector_upper_cache_hits,
        source_union_probe_bound_vector_upper_cache_misses,
        source_union_probe_bound_ms,
        score_source_lexical_block_upper_enabled,
        score_source_lexical_block_upper_block_rows,
        score_source_lexical_block_upper_block_count,
        score_source_lexical_block_upper_matched_labels,
        score_source_lexical_block_upper_refs,
        score_source_lexical_block_upper_distinct_blocks,
        score_source_lexical_block_upper_source_order_checked_rows,
        score_source_lexical_block_upper_source_order_pruned_rows,
    ) = source_union_explain
    stable_prefix = min(k * 2, local_docs)
    # Bound-aware probes can skip rows whose safe upper bound cannot enter the
    # top-k heap, so exact_score_evaluations may be lower than the final union.
    if (
        result_count != k or
        exact_rerank_count != stable_prefix or
        exact_score_evaluations <= 0 or
        expansions < 3 or
        vector_source_count != local_docs or
        bm25_source_count != local_docs or
        vector_candidate_count != stable_prefix or
        bm25_candidate_count != stable_prefix or
        union_candidate_count != stable_prefix or
        source_union_probe_bound_checked_rows <
            source_union_probe_bound_skipped_rows or
        source_union_probe_bound_vector_upper_cache_hits +
            source_union_probe_bound_vector_upper_cache_misses >
            source_union_probe_bound_checked_rows or
        float(source_union_probe_bound_ms) < 0.0 or
        score_source_lexical_block_upper_enabled != 1 or
        score_source_lexical_block_upper_block_rows != 8 or
        score_source_lexical_block_upper_block_count <= 0 or
        score_source_lexical_block_upper_matched_labels <= 0 or
        score_source_lexical_block_upper_refs <
            score_source_lexical_block_upper_matched_labels or
        score_source_lexical_block_upper_distinct_blocks >
            score_source_lexical_block_upper_block_count or
        score_source_lexical_block_upper_source_order_checked_rows <= 0 or
        score_source_lexical_block_upper_source_order_pruned_rows <= 0 or
        score_source_lexical_block_upper_source_order_pruned_rows >
            score_source_lexical_block_upper_source_order_checked_rows or
        float(final_vector_multiplier) < 2.0 or
        float(final_bm25_multiplier) < 2.0 or
        stop_reason != 'adaptive_source_axis_stable'
    ):
        raise AssertionError(
            'unexpected source-union explain: '
            f'{source_union_explain!r}'
        )
    if (
        bm25_bound_skippable_probes > expansions or
        bm25_bound_skippable_score_evaluations >
        bm25_probe_score_evaluations
    ):
        raise AssertionError(
            'unexpected BM25 bound diagnostics: '
            f'{source_union_explain!r}'
        )
    if (
        vector_discarded_probe_score_evaluations >
        vector_probe_score_evaluations or
        bm25_discarded_probe_score_evaluations >
        bm25_probe_score_evaluations
    ):
        raise AssertionError(
            'unexpected discarded probe diagnostics: '
            f'{source_union_explain!r}'
        )

    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_source_union(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s,
            1.0,
            16.0,
            2.0,
            'lexical_biased_verify'
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    lexical_biased_rows = cur.fetchall()
    if lexical_biased_rows != source_union_rows:
        raise AssertionError(
            'lexical-biased source-union changed top-k rows: '
            f'{lexical_biased_rows!r} != {source_union_rows!r}'
        )

    cur.execute(
        """
        SELECT
            result_count,
            exact_rerank_count,
            exact_score_evaluations,
            expansions,
            final_vector_multiplier,
            final_bm25_multiplier,
            stop_reason
        FROM psql_bm25s_bm25v_index_query_source_union_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s,
            1.0,
            16.0,
            2.0,
            'lexical_biased_verify'
        )
        """,
        (list(query), k),
    )
    lexical_biased_explain = cur.fetchone()
    if lexical_biased_explain is None:
        raise AssertionError('lexical-biased source-union explain returned no row')
    (
        result_count,
        exact_rerank_count,
        exact_score_evaluations,
        expansions,
        final_vector_multiplier,
        final_bm25_multiplier,
        stop_reason,
    ) = lexical_biased_explain
    if (
        result_count != k or
        exact_rerank_count <= 0 or
        exact_score_evaluations <= 0 or
        expansions < 2 or
        float(final_vector_multiplier) < 0.0 or
        float(final_bm25_multiplier) < 3.0 or
        stop_reason not in {
            'adaptive_source_axis_stable',
            'lexical_biased_vector_bm25_bound_verified',
        }
    ):
        raise AssertionError(
            'unexpected lexical-biased source-union explain: '
            f'{lexical_biased_explain!r}'
        )

    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_source_union(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s,
            1.0,
            16.0,
            2.0,
            'source_aware_verify'
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    source_aware_rows = cur.fetchall()
    if source_aware_rows != source_union_rows:
        raise AssertionError(
            'source-aware source-union changed top-k rows: '
            f'{source_aware_rows!r} != {source_union_rows!r}'
        )

    cur.execute(
        """
        SELECT
            result_count,
            exact_rerank_count,
            exact_score_evaluations,
            expansions,
            final_vector_multiplier,
            final_bm25_multiplier,
            stop_reason
        FROM psql_bm25s_bm25v_index_query_source_union_explain(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s,
            1.0,
            16.0,
            2.0,
            'source_aware_verify'
        )
        """,
        (list(query), k),
    )
    source_aware_explain = cur.fetchone()
    if source_aware_explain is None:
        raise AssertionError('source-aware source-union explain returned no row')
    (
        result_count,
        exact_rerank_count,
        exact_score_evaluations,
        expansions,
        final_vector_multiplier,
        final_bm25_multiplier,
        stop_reason,
    ) = source_aware_explain
    if (
        result_count != k or
        exact_rerank_count <= 0 or
        exact_score_evaluations <= 0 or
        expansions < 2 or
        float(final_vector_multiplier) < 0.0 or
        float(final_bm25_multiplier) < 2.0 or
        stop_reason not in {
            'adaptive_source_axis_stable',
            'source_aware_half_vector_bm25_bound_verified',
            'source_aware_ladder_vector_bm25_bound_verified',
            'source_aware_promoted_vector_bm25_bound_verified',
            'source_aware_vector_bm25_bound_verified',
        }
    ):
        raise AssertionError(
            'unexpected source-aware source-union explain: '
            f'{source_aware_explain!r}'
        )

    cur.execute(
        """
        SELECT doc_id, rank, score
        FROM psql_bm25s_bm25v_index_query_source_union(
            'bm25v_index_storage_idx'::regclass,
            %s::real[],
            ARRAY['alpha']::text[],
            ARRAY['title']::text[],
            ARRAY[1.0]::real[],
            1.0,
            1.0,
            8.0,
            %s,
            1.0,
            16.0,
            2.0,
            'source_aware_verify_tail_vector_upper'
        )
        ORDER BY rank
        """,
        (list(query), k),
    )
    tail_vector_upper_rows = cur.fetchall()
    if tail_vector_upper_rows != source_union_rows:
        raise AssertionError(
            'BM25VU2 source-union scheduler changed top-k rows: '
            f'{tail_vector_upper_rows!r} != {source_union_rows!r}'
        )


def inspect_pages(cur: psycopg.Cursor[Any]) -> int:
    cur.execute(
        """
        SELECT pages
        FROM psql_bm25s_bm25v_index_inspect(
            'bm25v_index_storage_idx'::regclass
        )
        """
    )
    return int(cur.fetchone()[0])


def run_index_relation_check(
    target: str,
    generation_segments: dict[int, bytes],
    prunable_segment: bytes,
    shard_segment: bytes,
    prunable_shard_segment: bytes,
    q4_source_union_segment: bytes,
    prunable_query: tuple[float, ...],
    prunable_shard_query: tuple[float, ...],
    q4_source_union_query: oracle.QuerySpec,
    query: tuple[float, ...],
    k: int,
    docs: int,
    prunable_shard_docs: int,
) -> None:
    with psycopg.connect(target) as setup:
        with setup.cursor() as cur:
            create_index_storage(cur)
            assert_source_union_api_contract(cur)
        setup.commit()

    with psycopg.connect(target) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT has_visible_generation
                FROM psql_bm25s_bm25v_index_inspect(
                    'bm25v_index_storage_idx'::regclass
                )
                """
            )
            if cur.fetchone() != (False,):
                raise AssertionError('empty BM25v index has a generation')
            publish_generation(cur, 1, generation_segments[1])
        conn.commit()

    with psycopg.connect(target) as observer:
        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 1)
            assert_index_matches_segment_bytes(
                cur,
                generation_segments[1],
                query,
                k,
            )

    writer = psycopg.connect(target)
    observer = psycopg.connect(target)
    pinned_reader = psycopg.connect(target)
    try:
        with writer.cursor() as cur:
            publish_generation(cur, 2, generation_segments[2])
            assert_index_generation(cur, query, k, 2)

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 1)

        writer.rollback()

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 1)

        with pinned_reader.cursor() as cur:
            cur.execute('BEGIN ISOLATION LEVEL REPEATABLE READ')
            assert_index_generation(cur, query, k, 1)

        with writer.cursor() as cur:
            publish_generation(cur, 2, generation_segments[2])
        writer.commit()

        with pinned_reader.cursor() as cur:
            assert_index_generation(cur, query, k, 1)

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 2)
            assert_index_matches_segment_bytes(
                cur,
                generation_segments[2],
                query,
                k,
            )
            pages_before_compact = inspect_pages(cur)

        dropped = psycopg.connect(target)
        with dropped.cursor() as cur:
            publish_generation(cur, 3, generation_segments[3])
        dropped.close()

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 2)
            pages_after_aborted_publish = inspect_pages(cur)
            if pages_after_aborted_publish < pages_before_compact:
                raise AssertionError(
                    'rolled-back publish unexpectedly reduced pages'
                )

        with writer.cursor() as cur:
            cur.execute(
                """
                SELECT psql_bm25s_bm25v_index_compact(
                    'bm25v_index_storage_idx'::regclass
                )
                """
            )
            reclaimed_in_tx = int(cur.fetchone()[0])
            if reclaimed_in_tx != 0:
                raise AssertionError(
                    'compaction reclaimed pages while old reader was pinned'
                )
            assert_index_generation(cur, query, k, 2)
        writer.rollback()

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 2)
            if inspect_pages(cur) != pages_after_aborted_publish:
                raise AssertionError('rolled-back compaction changed pages')

        with pinned_reader.cursor() as cur:
            assert_index_generation(cur, query, k, 1)
            cur.execute('COMMIT')

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 2)
        observer.commit()

        with writer.cursor() as cur:
            cur.execute(
                """
                SELECT psql_bm25s_bm25v_index_compact(
                    'bm25v_index_storage_idx'::regclass
                )
                """
            )
            reclaimed = int(cur.fetchone()[0])
            if reclaimed < 0:
                raise AssertionError(
                    f'committed compaction returned invalid count {reclaimed}'
                )
        writer.commit()

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 2)
            pages_after_compact = inspect_pages(cur)
            if pages_after_compact > pages_after_aborted_publish:
                raise AssertionError(
                    'committed compaction increased page count'
                )
            if reclaimed > 0 and pages_after_compact >= pages_after_aborted_publish:
                raise AssertionError(
                    'committed compaction did not reduce page count'
                )

        with observer.cursor() as cur:
            assert_index_generation(cur, query, k, 2)
    finally:
        writer.close()
        observer.close()
        pinned_reader.close()

    with psycopg.connect(target, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('VACUUM bm25v_index_storage')

    with psycopg.connect(target) as conn:
        with conn.cursor() as cur:
            assert_index_generation(cur, query, k, 2)

            publish_generation(cur, 99, prunable_segment)
            assert_index_matches_segment_bytes(
                cur,
                prunable_segment,
                prunable_query,
                k,
            )
            assert_index_uses_block_pruning(cur, prunable_query, k)

            publish_generation(cur, 100, shard_segment)
            assert_index_matches_segment_bytes(
                cur,
                shard_segment,
                query,
                k,
            )
            assert_index_layout_metadata(cur, docs)
            assert_index_explain_uses_shards(cur, query, k)

            publish_generation(cur, 101, prunable_shard_segment)
            assert_index_matches_segment_bytes(
                cur,
                prunable_shard_segment,
                prunable_shard_query,
                k,
            )
            assert_index_layout_metadata(
                cur,
                prunable_shard_docs,
                'sql_shard_selector_test',
            )
            assert_index_explain_skips_shard(cur, prunable_shard_query, k)
            assert_index_fused_frontier_query(
                cur,
                prunable_shard_query,
                k,
                prunable_shard_docs,
            )
            assert_q4_source_union_query(
                cur,
                q4_source_union_segment,
                q4_source_union_query,
                k,
            )
        conn.commit()


def main() -> int:
    args = parse_args()
    target = pgdiag.target_dsn(args.admin_dsn, args.database)
    pgdiag.create_database(args.admin_dsn, args.database)
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            generation_segments = {
                generation_id: mvcc.build_segment_bytes(
                    root,
                    generation_id,
                    args.docs,
                    args.seed,
                )
                for generation_id in (1, 2, 3)
            }
            prunable_segment, prunable_query = build_prunable_segment_bytes(root)
            shard_segment = build_shard_forest_segment_bytes(
                root,
                100,
                args.docs,
                args.seed + 1000,
            )
            (
                prunable_shard_segment,
                prunable_shard_query,
                prunable_shard_docs,
            ) = build_prunable_shard_forest_segment_bytes(
                root,
                101,
                args.docs,
                args.k,
            )
            q4_source_union_segment, q4_source_union_query = (
                build_q4_source_union_segment_bytes(
                    root,
                    202,
                    args.docs,
                    args.seed + 2000,
                    args.k,
                )
            )
            run_index_relation_check(
                target,
                generation_segments,
                prunable_segment,
                shard_segment,
                prunable_shard_segment,
                q4_source_union_segment,
                prunable_query,
                prunable_shard_query,
                q4_source_union_query,
                mvcc.make_query(args.k),
                args.k,
                args.docs,
                prunable_shard_docs,
            )
    finally:
        if not args.keep_database:
            pgdiag.cleanup_database(args.admin_dsn, args.database)

    print('BM25v PostgreSQL index-relation smoke passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
