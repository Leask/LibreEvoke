#!/usr/bin/env python3
"""Build and publish a BM25v Source-Union V0 generation from a table.

This is an experimental productization bridge.  It reads a PostgreSQL heap
table, builds the generation-owned Source-Union V0 sections used by the
q100/q300 gate, and publishes the segment into a PostgreSQL-owned bm25v index
relation.

The helper intentionally keeps the SQL extension surface small while the real
AM build path is being designed.  It does not expose scheduler knobs to users.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_postgres_segment as pgseg
import bm25v_segment_format as segment_format
import bm25v_vector_precision as vector_precision


DEFAULT_DSN = 'dbname=postgres'
DEFAULT_STORAGE_TABLE = 'bm25v_index_storage'
DEFAULT_LEVELS = 256
DEFAULT_SEGMENT_BLOCK_SIZE = 128
DEFAULT_SEED = 20260423
DEFAULT_PQ_SUBVECTORS = 16
DEFAULT_PQ_CENTROIDS = 64
DEFAULT_PQ_ITERATIONS = 2
DEFAULT_SHARD_SELECTOR_CONFIG = '8x1x1'
DEFAULT_SHARD_HIVF_CONFIG = '4x2x16'
DEFAULT_SHARD_ITERATIONS = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build and publish a BM25v Source-Union V0 generation from a '
            'PostgreSQL table.'
        ),
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--source-table', required=True)
    parser.add_argument('--index-name', required=True)
    parser.add_argument('--storage-table', default=DEFAULT_STORAGE_TABLE)
    parser.add_argument(
        '--text-field',
        action='append',
        required=True,
        help=(
            'Text field to index. Use once for title-only or twice for '
            'title/body-style BM25v V0 labels.'
        ),
    )
    parser.add_argument('--vector-field', required=True)
    parser.add_argument('--doc-id-column', default=None)
    parser.add_argument('--where', default=None)
    parser.add_argument('--order-by', default=None)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--dimensions', type=int, default=0)
    parser.add_argument('--metric', choices=('l2',), default='l2')
    parser.add_argument(
        '--vector-source-precision',
        choices=vector_precision.VALID_PRECISION_VALUES,
        default='auto',
        help=(
            'External vector column precision. auto infers common PostgreSQL, '
            'pgvector, and VectorChord types.'
        ),
    )
    parser.add_argument(
        '--vector-index-precision',
        choices=vector_precision.VALID_PRECISION_VALUES,
        default='auto',
        help=(
            'BM25v internal vector precision. auto preserves source precision '
            'up to f32; f64 sources default to f32.'
        ),
    )
    parser.add_argument(
        '--no-vector-exact',
        action='store_true',
        help=(
            'Do not store the exact full-vector rerank payload. This is not '
            'the default product-safe path.'
        ),
    )
    parser.add_argument(
        '--segment-profile',
        choices=('product', 'diagnostic'),
        default='product',
        help=(
            'product keeps only Source-Union V0 runtime sections; diagnostic '
            'also emits frontier/tail research metadata.'
        ),
    )
    parser.add_argument('--levels', type=int, default=DEFAULT_LEVELS)
    parser.add_argument(
        '--segment-block-size',
        type=int,
        default=DEFAULT_SEGMENT_BLOCK_SIZE,
    )
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument(
        '--generation-id',
        type=int,
        default=0,
        help='Generation id to write. Default picks the next visible id.',
    )
    parser.add_argument('--pq-subvectors', type=int, default=DEFAULT_PQ_SUBVECTORS)
    parser.add_argument('--pq-centroids', type=int, default=DEFAULT_PQ_CENTROIDS)
    parser.add_argument('--pq-iterations', type=int, default=DEFAULT_PQ_ITERATIONS)
    parser.add_argument(
        '--shard-selector-config',
        default=DEFAULT_SHARD_SELECTOR_CONFIG,
    )
    parser.add_argument('--shard-hivf-config', default=DEFAULT_SHARD_HIVF_CONFIG)
    parser.add_argument('--shard-iterations', type=int, default=DEFAULT_SHARD_ITERATIONS)
    parser.add_argument('--segment-output', type=Path, default=None)
    parser.add_argument('--summary-output', type=Path, default=None)
    parser.add_argument(
        '--no-create-storage',
        action='store_true',
        help='Require the storage table and bm25v index to exist already.',
    )
    parser.add_argument(
        '--no-create-extension',
        action='store_true',
        help='Require the psql_bm25s extension to exist already.',
    )
    parser.add_argument(
        '--no-publish',
        action='store_true',
        help='Build the segment but do not publish it to PostgreSQL.',
    )
    return parser.parse_args()


def parse_qualified_name(value: str) -> tuple[str, ...]:
    parts = tuple(part.strip() for part in value.split('.') if part.strip())
    if not parts:
        raise ValueError('empty SQL identifier')
    if len(parts) > 2:
        raise ValueError(f'expected unqualified or schema-qualified name: {value}')
    for part in parts:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', part):
            raise ValueError(
                'only simple SQL identifiers are supported by this helper: '
                f'{value}'
            )
    return parts


def parse_simple_identifier(value: str) -> str:
    parts = parse_qualified_name(value)
    if len(parts) != 1:
        raise ValueError(f'expected an unqualified column name: {value}')
    return parts[0]


def parse_ctid(value: str) -> tuple[int, int]:
    match = re.fullmatch(r'\((\d+),(\d+)\)', value.strip())
    if match is None:
        raise ValueError(f'could not parse ctid value: {value!r}')
    block = int(match.group(1))
    offset = int(match.group(2))
    if offset <= 0:
        raise ValueError(f'ctid offset must be positive: {value!r}')
    return block, offset


def ctid_doc_id(value: str) -> int:
    block, offset = parse_ctid(value)
    return (block << 16) | offset


def tokenize_text(text: str) -> tuple[str, ...]:
    return oracle.tokenize_text(text, allow_empty=True)


def validate_args(args: argparse.Namespace) -> None:
    if len(args.text_field) > 2:
        raise ValueError(
            'BM25v V0 table builder accepts at most two text fields: '
            'the first maps to title and the second maps to body'
        )
    if len(set(args.text_field)) != len(args.text_field):
        raise ValueError('--text-field values must be unique')
    if args.vector_field in set(args.text_field):
        raise ValueError('--vector-field must not also be a --text-field')
    if args.doc_id_column and args.doc_id_column in set(args.text_field):
        raise ValueError('--doc-id-column must not also be a --text-field')
    if args.doc_id_column and args.doc_id_column == args.vector_field:
        raise ValueError('--doc-id-column must not equal --vector-field')
    if args.limit < 0:
        raise ValueError('--limit must be non-negative')
    if args.dimensions < 0:
        raise ValueError('--dimensions must be non-negative')
    if args.segment_block_size <= 0:
        raise ValueError('--segment-block-size must be positive')
    if args.levels != 256:
        raise ValueError('BM25v Source-Union V0 currently requires 256 levels')
    if args.pq_subvectors <= 0:
        raise ValueError('--pq-subvectors must be positive')
    if args.pq_centroids <= 0:
        raise ValueError('--pq-centroids must be positive')
    if args.pq_iterations <= 0:
        raise ValueError('--pq-iterations must be positive')
    if args.shard_iterations <= 0:
        raise ValueError('--shard-iterations must be positive')
    if args.generation_id < 0:
        raise ValueError('--generation-id must be non-negative')
    parse_qualified_name(args.source_table)
    index_parts = parse_qualified_name(args.index_name)
    storage_parts = parse_qualified_name(args.storage_table)
    if (
        len(index_parts) == 2 and
        len(storage_parts) == 2 and
        index_parts[0] != storage_parts[0]
    ):
        raise ValueError(
            'schema-qualified --index-name must use the same schema as '
            '--storage-table'
        )
    for field in [*args.text_field, args.vector_field]:
        parse_simple_identifier(field)
    if args.doc_id_column:
        parse_simple_identifier(args.doc_id_column)


def validate_dimensions(
    documents: list[oracle.Document],
    dimensions: int,
    args: argparse.Namespace,
) -> None:
    if dimensions <= 0:
        raise ValueError('BM25v vectors must contain at least one dimension')
    if dimensions % args.pq_subvectors != 0:
        raise ValueError(
            'vector dimensions must be divisible by --pq-subvectors: '
            f'{dimensions} % {args.pq_subvectors} != 0'
        )
    if args.pq_centroids > len(documents):
        raise ValueError(
            '--pq-centroids must not exceed the document count for the '
            'experimental V0 builder: '
            f'{args.pq_centroids} > {len(documents)}'
        )


def storage_sections_for_policy(
    policy: vector_precision.VectorPrecisionPolicy,
) -> list[str]:
    sections = ['BM25VP1\0']
    if affine_quant_bits_for_policy(policy) > 0:
        sections.append('BM25VQ1\0')
    else:
        sections.append('BM25VP2\0')
    if policy.exact:
        sections.append('BM25VV1\0')
    return sections


def affine_quant_bits_for_policy(
    policy: vector_precision.VectorPrecisionPolicy,
) -> int:
    if policy.index_precision == 'q4':
        return 4
    if policy.index_precision == 'q8':
        return 8
    return 0


def prepare_vector_precision_policy(
    args: argparse.Namespace,
    dimensions: int,
    source_type: str,
) -> vector_precision.VectorPrecisionPolicy:
    policy = vector_precision.resolve_vector_precision_policy(
        source_type=source_type,
        source_precision=args.vector_source_precision,
        index_precision=args.vector_index_precision,
        exact=not args.no_vector_exact,
    )
    field_metadata = segment_format.pack_vector_field_metadata([
        {
            'field_name': args.vector_field,
            'source_type': policy.source_type,
            'source_precision': policy.source_precision,
            'source_precision_bits': policy.to_dict()[
                'source_precision_bits'
            ],
            'index_precision': policy.index_precision,
            'index_precision_bits': policy.to_dict()['index_precision_bits'],
            'optimizer_precision': (
                'q4' if policy.index_precision == 'q4' else 'q8'
            ),
            'default_max_index_precision': (
                policy.default_max_index_precision
            ),
            'exact': policy.exact,
            'dimensions': dimensions,
            'metric': args.metric,
            'storage_sections': storage_sections_for_policy(policy),
        },
    ])
    args.index_source_union_vector_field_metadata = field_metadata
    args.index_source_union_affine_quant_bits = affine_quant_bits_for_policy(
        policy
    )
    args.vector_precision_policy = policy
    return policy


def resolve_generation_id(args: argparse.Namespace) -> int:
    if args.generation_id > 0:
        return args.generation_id
    if args.no_publish:
        return 2
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError('bm25v table builder requires psycopg') from exc

    with psycopg.connect(args.dsn) as conn:
        with conn.cursor() as cur:
            if not args.no_create_extension:
                cur.execute('CREATE EXTENSION IF NOT EXISTS psql_bm25s')
            cur.execute('SELECT to_regclass(%s)', (args.index_name,))
            if cur.fetchone()[0] is None:
                conn.commit()
                return 2
            cur.execute(
                """
                SELECT
                    active_generation_id,
                    visible_generation_id,
                    newest_generation_id
                FROM psql_bm25s_bm25v_index_inspect(%s::regclass)
                """,
                (args.index_name,),
            )
            row = cur.fetchone()
            current = max(int(value or 0) for value in row)
        conn.commit()
    return max(current + 1, 2)


def read_source_documents(
    args: argparse.Namespace,
) -> tuple[list[oracle.Document], int, dict[int, tuple[int, int]], str]:
    try:
        import psycopg
        from psycopg import sql
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError('bm25v table builder requires psycopg') from exc

    source_table = sql.Identifier(*parse_qualified_name(args.source_table))
    select_items = [
        sql.SQL('ctid::text AS _bm25v_ctid'),
        sql.SQL('{} AS _bm25v_vector').format(sql.Identifier(args.vector_field)),
        sql.SQL('pg_typeof({})::text AS _bm25v_vector_type').format(
            sql.Identifier(args.vector_field)
        ),
    ]
    if args.doc_id_column:
        select_items.append(
            sql.SQL('{} AS _bm25v_doc_id').format(
                sql.Identifier(args.doc_id_column)
            )
        )
    for index, field in enumerate(args.text_field):
        select_items.append(
            sql.SQL('{} AS {}').format(
                sql.Identifier(field),
                sql.Identifier(f'_bm25v_text_{index}'),
            )
        )

    query = sql.SQL('SELECT {} FROM {}').format(
        sql.SQL(', ').join(select_items),
        source_table,
    )
    if args.where:
        query += sql.SQL(' WHERE ') + sql.SQL(args.where)
    if args.order_by:
        query += sql.SQL(' ORDER BY ') + sql.SQL(args.order_by)
    if args.limit > 0:
        query += sql.SQL(' LIMIT {}').format(sql.Literal(args.limit))

    documents: list[oracle.Document] = []
    ctid_by_doc_id: dict[int, tuple[int, int]] = {}
    dimensions = 0
    vector_source_type = 'unknown'
    with psycopg.connect(args.dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            for row_index, row in enumerate(cur, start=1):
                try:
                    vector = oracle.parse_vector_value(row['_bm25v_vector'])
                except ValueError as exc:
                    raise ValueError(
                        f'invalid vector value at source row {row_index} '
                        f'for field {args.vector_field!r}: {exc}'
                    ) from exc
                if any(not math.isfinite(value) for value in vector):
                    raise ValueError(
                        f'non-finite vector value at source row {row_index} '
                        f'for field {args.vector_field!r}'
                    )
                if args.dimensions and len(vector) != args.dimensions:
                    raise ValueError(
                        f'vector dimension mismatch at row {row_index}: '
                        f'{len(vector)} != {args.dimensions}'
                    )
                if dimensions == 0:
                    dimensions = len(vector)
                    vector_source_type = str(row['_bm25v_vector_type'])
                elif len(vector) != dimensions:
                    raise ValueError(
                        f'mixed vector dimensions at row {row_index}: '
                        f'{len(vector)} != {dimensions}'
                    )

                text_values = [
                    str(row.get(f'_bm25v_text_{index}') or '')
                    for index in range(len(args.text_field))
                ]
                title_text = text_values[0] if text_values else ''
                body_text = ' '.join(text_values[1:]) if len(text_values) > 1 else ''
                doc_id = (
                    int(row['_bm25v_doc_id'])
                    if args.doc_id_column else
                    ctid_doc_id(row['_bm25v_ctid'])
                )
                if doc_id < 0:
                    raise ValueError(
                        f'BM25v doc id must be non-negative: {doc_id}'
                    )
                if doc_id in ctid_by_doc_id:
                    raise ValueError(f'duplicate BM25v doc id: {doc_id}')
                ctid_by_doc_id[doc_id] = parse_ctid(row['_bm25v_ctid'])
                documents.append(
                    oracle.Document(
                        doc_id=doc_id,
                        title_tokens=tokenize_text(title_text),
                        body_tokens=tokenize_text(body_text),
                        vector=vector,
                        year=2020,
                        category='bm25v-table',
                        deleted=False,
                    )
                )
    if len(documents) < 2:
        raise ValueError('BM25v V0 builder requires at least two documents')
    return documents, dimensions, ctid_by_doc_id, vector_source_type


def product_builder_args(args: argparse.Namespace) -> argparse.Namespace:
    policy = args.vector_precision_policy
    return SimpleNamespace(
        segment_partition_mode='sequential',
        generation_delta_docs=0,
        levels=args.levels,
        shard_forest_metadata=True,
        shard_forest_source='vector-hivf',
        shard_selector_config=pgseg.hivf.parse_config(
            args.shard_selector_config
        ),
        shard_hivf_config=pgseg.hivf.parse_config(args.shard_hivf_config),
        shard_forest_iterations=args.shard_iterations,
        shard_hivf_qbox=False,
        index_fused_diagnostic=False,
        index_source_union_diagnostic=True,
        index_source_union_metadata_profile=args.segment_profile,
        index_source_union_pq_subvectors=args.pq_subvectors,
        index_source_union_pq_centroids=args.pq_centroids,
        index_source_union_pq_iterations=args.pq_iterations,
        index_source_union_full_vector_rerank=policy.exact,
        index_source_union_rq_affine=(
            affine_quant_bits_for_policy(policy) == 0
        ),
        index_source_union_affine_quant_bits=(
            affine_quant_bits_for_policy(policy)
        ),
        index_source_union_vector_field_metadata=(
            args.index_source_union_vector_field_metadata
        ),
        index_source_union_active_gather_only=False,
        index_source_union_compact_proof_prefix_multiplier=0.0,
        seed=args.seed,
        segment_block_size=args.segment_block_size,
    )


def build_segment(
    documents: list[oracle.Document],
    ctid_by_doc_id: dict[int, tuple[int, int]],
    args: argparse.Namespace,
    segment_path: Path,
) -> dict[str, Any]:
    build_args = product_builder_args(args)
    started = time.perf_counter()

    phase_started = time.perf_counter()
    ordered_documents = pgseg.partition_documents(documents, build_args)
    partition_ms = (time.perf_counter() - phase_started) * 1000.0

    phase_started = time.perf_counter()
    generation = pgseg.build_compacted_generation(ordered_documents, build_args)
    compacted_generation_ms = (time.perf_counter() - phase_started) * 1000.0

    if args.generation_id > 0:
        generation = replace(generation, generation_id=args.generation_id)

    phase_started = time.perf_counter()
    shard_forest = pgseg.optional_shard_forest_metadata(
        generation,
        build_args,
        workload_queries=None,
        score_query=None,
        heap_tid_by_doc_id=ctid_by_doc_id,
    )
    shard_forest_ms = (time.perf_counter() - phase_started) * 1000.0

    phase_started = time.perf_counter()
    segment_format.write_generation_segment(
        generation,
        segment_path,
        block_size=args.segment_block_size,
        record_order=shard_forest.record_order,
        shard_forest_metadata=shard_forest.metadata,
    )
    write_segment_ms = (time.perf_counter() - phase_started) * 1000.0

    build_ms = (time.perf_counter() - started) * 1000.0

    phase_started = time.perf_counter()
    summary = segment_format.segment_file_summary(segment_path)
    summary_ms = (time.perf_counter() - phase_started) * 1000.0

    return {
        'build_ms': build_ms,
        'build_phase_ms': {
            'partition': partition_ms,
            'compacted_generation': compacted_generation_ms,
            'shard_forest_metadata': shard_forest_ms,
            'write_segment': write_segment_ms,
            'segment_summary': summary_ms,
        },
        'segment_bytes': segment_path.stat().st_size,
        'segment_summary': summary,
        'shard_forest': shard_forest.summary,
    }


def ensure_storage_and_publish(
    args: argparse.Namespace,
    segment_bytes: bytes,
) -> dict[str, Any]:
    try:
        import psycopg
        from psycopg import sql
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError('bm25v table builder requires psycopg') from exc

    storage_table = sql.Identifier(*parse_qualified_name(args.storage_table))
    index_name_parts = parse_qualified_name(args.index_name)
    create_index_name = sql.Identifier(index_name_parts[-1])

    with psycopg.connect(args.dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            if not args.no_create_extension:
                cur.execute('CREATE EXTENSION IF NOT EXISTS psql_bm25s')
            if not args.no_create_storage:
                cur.execute(
                    sql.SQL(
                        'CREATE TABLE IF NOT EXISTS {} (segment bytea)'
                    ).format(storage_table)
                )
                cur.execute(
                    sql.SQL(
                        'CREATE INDEX IF NOT EXISTS {} ON {} '
                        'USING bm25v(segment)'
                    ).format(create_index_name, storage_table)
                )
            cur.execute(
                'SELECT psql_bm25s_bm25v_index_publish(%s::regclass, %s)',
                (args.index_name, segment_bytes),
            )
            message = str(cur.fetchone()['psql_bm25s_bm25v_index_publish'])
            cur.execute(
                """
                SELECT
                    has_visible_generation,
                    active_generation_id,
                    visible_generation_id,
                    base_records,
                    dimensions,
                    segment_total_bytes,
                    payload_page_count,
                    pages
                FROM psql_bm25s_bm25v_index_inspect(%s::regclass)
                """,
                (args.index_name,),
            )
            inspect_row = dict(cur.fetchone())
        conn.commit()
    return {
        'message': message,
        'inspect': inspect_row,
    }


def main() -> int:
    args = parse_args()
    validate_args(args)
    total_started = time.perf_counter()

    phase_started = time.perf_counter()
    args.generation_id = resolve_generation_id(args)
    resolve_generation_ms = (time.perf_counter() - phase_started) * 1000.0

    phase_started = time.perf_counter()
    documents, dimensions, ctid_by_doc_id, vector_source_type = (
        read_source_documents(args)
    )
    vector_policy = prepare_vector_precision_policy(
        args,
        dimensions,
        vector_source_type,
    )
    read_source_ms = (time.perf_counter() - phase_started) * 1000.0

    validate_dimensions(documents, dimensions, args)
    with tempfile.TemporaryDirectory() as temp_dir:
        segment_path = args.segment_output or (
            Path(temp_dir) / 'generation.bm25vseg'
        )
        segment_path.parent.mkdir(parents=True, exist_ok=True)
        build_summary = build_segment(
            documents,
            ctid_by_doc_id,
            args,
            segment_path,
        )
        segment_bytes = segment_path.read_bytes()
        publish = None
        publish_ms = 0.0
        if not args.no_publish:
            phase_started = time.perf_counter()
            publish = ensure_storage_and_publish(args, segment_bytes)
            publish_ms = (time.perf_counter() - phase_started) * 1000.0

    total_ms = (time.perf_counter() - total_started) * 1000.0

    summary = {
        'source_table': args.source_table,
        'index_name': args.index_name,
        'storage_table': args.storage_table,
        'doc_id_column': args.doc_id_column,
        'text_fields': args.text_field,
        'field_labels': ['title'] + (['body'] if len(args.text_field) > 1 else []),
        'vector_field': args.vector_field,
        'vector_source_type': vector_source_type,
        'vector_precision_policy': vector_policy.to_dict(),
        'metric': args.metric,
        'segment_profile': args.segment_profile,
        'dimensions': dimensions,
        'documents': len(documents),
        'generation_id': args.generation_id,
        'heap_tid_map_records': len(ctid_by_doc_id),
        'published': not args.no_publish,
        'publish_message': publish['message'] if publish else None,
        'publish_inspect': publish['inspect'] if publish else None,
        'total_ms': total_ms,
        'phase_ms': {
            'resolve_generation': resolve_generation_ms,
            'read_source': read_source_ms,
            'publish': publish_ms,
        },
        **build_summary,
    }
    payload = json.dumps(summary, indent=2, sort_keys=True)
    if args.summary_output:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(payload + '\n', encoding='utf-8')
    print(payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
