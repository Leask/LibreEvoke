#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_hivf_gate as hivf
import bm25v_segment_format as segment_format
import numpy as np


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def small_generation() -> oracle.QuantizedVectorGeneration:
    docs = [
        oracle.Document(1, (), (), (0.0, 1.0, 2.0), 2024, 'test'),
        oracle.Document(2, (), (), (1.0, 2.0, 3.0), 2024, 'test'),
        oracle.Document(3, (), (), (2.0, 3.0, 4.0), 2024, 'test'),
    ]
    return oracle.build_quantized_vector_generation(
        docs,
        [],
        levels=256,
        generation_id=7,
    )


def small_shard_forest_blob(
    generation: oracle.QuantizedVectorGeneration,
    layout_metadata: dict[str, object] | None = None,
    lexical_upper_metadata: bytes = b'',
    lexical_row_metadata: bytes = b'',
    lexical_row_block_metadata: bytes = b'',
    field_term_block_metadata: bytes = b'',
    field_term_block_stream_metadata: bytes = b'',
    tail_compact_metadata: bytes = b'',
    tail_aware_proof_metadata: bytes = b'',
    tail_vector_upper_metadata: bytes = b'',
    tail_vector_upper_gather_metadata: bytes = b'',
    tail_vector_upper_active_gather_metadata: bytes = b'',
    tail_vector_upper_compact_proof_metadata: bytes = b'',
    score_table_metadata: bytes = b'',
    vector_pq_metadata: bytes = b'',
    vector_rq_affine_metadata: bytes = b'',
    vector_affine_quant_metadata: bytes = b'',
    vector_field_metadata: bytes = b'',
    heap_tid_map_metadata: bytes = b'',
) -> bytes:
    config = hivf.HivfConfig(branch_factor=2, max_depth=2, leaf_size=1)
    docs = [record.doc for record in generation.base_index.records]
    first = hivf.build_hivf_index(docs[:2], config, iterations=1)
    second = hivf.build_hivf_index(docs[2:], config, iterations=1)
    first_blob = segment_format.pack_hivf_metadata(
        first,
        generation.base_index.dimensions,
        len(docs),
        row_map={0: 0, 1: 1},
        leaf_contiguous=True,
    )
    second_blob = segment_format.pack_hivf_metadata(
        second,
        generation.base_index.dimensions,
        len(docs),
        row_map={0: 2},
        leaf_contiguous=True,
    )
    return segment_format.pack_shard_forest_metadata(
        [
            {
                'label': 'title:test',
                'row_start': 0,
                'row_count': 2,
                'hivf_metadata': first_blob,
                'node_count': first.root.subtree_node_count,
                'leaf_count': first.root.leaf_count,
                'dimensions': generation.base_index.dimensions,
            },
            {
                'label': '__family_000',
                'row_start': 2,
                'row_count': 1,
                'hivf_metadata': second_blob,
                'node_count': second.root.subtree_node_count,
                'leaf_count': second.root.leaf_count,
                'dimensions': generation.base_index.dimensions,
            },
        ],
        len(docs),
        layout_metadata=layout_metadata,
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
        tail_vector_upper_compact_proof_metadata=(
            tail_vector_upper_compact_proof_metadata
        ),
        score_table_metadata=score_table_metadata,
        vector_pq_metadata=vector_pq_metadata,
        vector_rq_affine_metadata=vector_rq_affine_metadata,
        vector_affine_quant_metadata=vector_affine_quant_metadata,
        vector_field_metadata=vector_field_metadata,
        heap_tid_map_metadata=heap_tid_map_metadata,
    )


def small_lexical_upper_blob() -> bytes:
    return segment_format.pack_lexical_upper_metadata({
        'body:test': [(0, 2.0), (1, 1.0)],
        'title:test': [(0, 1.0), (2, 0.5)],
    })


def small_lexical_row_blob() -> bytes:
    return segment_format.pack_lexical_row_metadata(
        {
            'body:test': [(0, 2.0), (2, 1.25)],
            'title:test': [(0, 1.0), (1, 0.75)],
        },
        base_records=3,
    )


def small_field_term_block_blob() -> bytes:
    return segment_format.pack_field_term_block_metadata(
        {
            'body:test': [(0, 2.0), (2, 1.25)],
            'title:test': [(0, 1.0), (1, 0.75)],
        },
        base_records=3,
        block_rows_options=(4, 8),
    )


def small_lexical_row_block_blob() -> bytes:
    return segment_format.pack_lexical_row_block_metadata(
        {
            'body:test': [(0, 2.0), (2, 1.25)],
            'title:test': [(0, 1.0), (1, 0.75)],
        },
        base_records=3,
        block_rows=2,
    )


def small_field_term_block_stream_blob() -> bytes:
    return segment_format.pack_field_term_block_stream_metadata(
        {
            'body:test': [(0, 2.0), (2, 1.25)],
            'title:test': [(0, 1.0), (1, 0.75)],
        },
        base_records=3,
        block_rows=4,
    )


def small_tail_compact_blob() -> bytes:
    return segment_format.pack_tail_compact_metadata(
        {
            'body:test': [(0, 2.0), (2, 1.25)],
            'title:test': [(0, 1.0), (1, 0.75)],
        },
        base_records=3,
        block_rows=4,
    )


def small_tail_aware_proof_blob() -> bytes:
    return segment_format.pack_tail_aware_proof_metadata(
        base_records=3,
        lexical_upper_by_row={
            0: 2.0,
            1: 0.75,
            2: 1.25,
        },
        block_rows=2,
    )


def small_tail_vector_upper_blob() -> bytes:
    return segment_format.pack_tail_vector_upper_metadata(
        small_generation().base_index.records,
    )


def small_tail_vector_upper_gather_blob() -> bytes:
    return segment_format.pack_tail_vector_upper_gather_metadata(
        small_generation().base_index.records,
        row_order=[2, 0, 1],
    )


def small_tail_vector_upper_active_gather_blob() -> bytes:
    return segment_format.pack_tail_vector_upper_active_gather_metadata(
        small_generation().base_index.records,
        row_order=[2, 0, 1],
        active_rows={0, 2},
        vector_upper_by_row=[0.5, 0.25, 0.75],
    )


def small_tail_vector_upper_compact_proof_blob() -> bytes:
    return segment_format.pack_tail_vector_upper_compact_proof_metadata(
        small_generation().base_index.records,
        row_order_prefix=[2, 0],
        vector_upper_by_row=[0.5, 0.25, 0.75],
    )


def small_score_table_blob() -> bytes:
    return segment_format.pack_score_table_metadata([0.25, 0.5, 0.75])


def small_vector_pq_blob() -> bytes:
    centroids = [
        np.asarray(
            [
                [0.0, 1.0, 2.0],
                [2.0, 3.0, 4.0],
            ],
            dtype=np.float32,
        )
    ]
    codes = np.asarray([[0], [0], [1]], dtype=np.uint8)
    return segment_format.pack_vector_pq_metadata(centroids, codes)


def small_vector_rq_affine_blob() -> bytes:
    vectors = np.asarray(
        [
            [0.0, 1.0, 2.0],
            [1.0, 2.0, 3.0],
            [2.0, 3.0, 4.0],
        ],
        dtype=np.float32,
    )
    return segment_format.pack_vector_rq_affine_metadata(vectors)


def small_vector_affine_quant_blob(code_bits: int = 4) -> bytes:
    vectors = np.asarray(
        [
            [0.0, 1.0, 2.0],
            [1.0, 2.0, 3.0],
            [2.0, 3.0, 4.0],
        ],
        dtype=np.float32,
    )
    return segment_format.pack_vector_affine_quant_metadata(
        vectors,
        code_bits=code_bits,
    )


def small_vector_field_blob() -> bytes:
    return segment_format.pack_vector_field_metadata([
        {
            'field_name': 'embedding',
            'source_type': 'double precision[]',
            'source_precision': 'f64',
            'source_precision_bits': 64,
            'index_precision': 'f32',
            'index_precision_bits': 32,
            'default_max_index_precision': 'f32',
            'exact': True,
            'dimensions': 3,
            'metric': 'l2',
            'storage_sections': ['BM25VQ1\0', 'BM25VV1\0'],
        },
    ])


def small_heap_tid_map_blob() -> bytes:
    return segment_format.pack_heap_tid_map_metadata([
        (1, 1),
        (1, 2),
        (2, 1),
    ])


def test_segment_header_roundtrip() -> None:
    generation = small_generation()
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        written = segment_format.write_generation_segment(generation, path)
        read = segment_format.read_segment_header(path)

        assert_true(written == read, 'read header should match written header')
        assert_true(read.magic == segment_format.SEGMENT_MAGIC, 'magic')
        assert_true(read.version == segment_format.SEGMENT_VERSION, 'version')
        assert_true(read.header_bytes == 128, 'header bytes')
        assert_true(read.generation_id == 7, 'generation id')
        assert_true(read.base_records == 3, 'base record count')
        assert_true(read.dimensions == 3, 'dimension count')
        assert_true(read.code_bytes_per_record == 3, 'byte stride')
        assert_true(
            read.block_size == segment_format.DEFAULT_BLOCK_SIZE,
            'block size',
        )
        assert_true(read.block_count == 1, 'block count')
        assert_true(read.block_metadata_bytes > 0, 'block metadata bytes')
        assert_true(path.stat().st_size == read.total_bytes, 'file size')


def test_segment_summary_reports_storage_ratio() -> None:
    generation = small_generation()
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(generation, path)
        header = segment_format.read_segment_header(path)
        summary = segment_format.segment_summary(header)

        assert_true(summary['format'] == 'bm25v_segment_v1', 'format')
        assert_true(summary['base_records'] == 3, 'summary record count')
        assert_true(summary['code_payload_bytes'] == 9, 'code payload bytes')
        assert_true(summary['full_vector_bytes'] == 36, 'full vector bytes')
        assert_true(summary['block_count'] == 1, 'summary block count')
        assert_true(
            0.0 < summary['segment_to_full_vector_ratio'],
            'summary should include a positive storage ratio',
        )


def test_segment_header_validation_rejects_bad_magic() -> None:
    generation = small_generation()
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(generation, path)
        payload = bytearray(path.read_bytes())
        payload[0:4] = b'BAD!'
        path.write_bytes(payload)

        try:
            segment_format.read_segment_header(path)
        except ValueError as exc:
            assert_true('magic' in str(exc), 'bad magic should be rejected')
        else:
            raise AssertionError('bad magic should raise ValueError')


def test_segment_header_validation_rejects_noncanonical_layout() -> None:
    generation = small_generation()
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        header = segment_format.write_generation_segment(generation, path)
        bad_header = replace(header, steps_offset=header.steps_offset + 4)
        payload = bytearray(path.read_bytes())
        payload[:segment_format.SEGMENT_HEADER_BYTES] = bad_header.pack()
        path.write_bytes(payload)

        try:
            segment_format.read_segment_header(path)
        except ValueError as exc:
            assert_true(
                'canonical layout' in str(exc),
                'noncanonical layout should be rejected',
            )
        else:
            raise AssertionError('noncanonical layout should raise ValueError')


def test_segment_header_validation_rejects_oversized_block() -> None:
    generation = small_generation()
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        try:
            segment_format.write_generation_segment(
                generation,
                path,
                block_size=segment_format.STREAM_CHUNK_BYTES,
            )
        except ValueError as exc:
            assert_true(
                'block size exceeds stream buffer budget' in str(exc),
                'oversized block should be rejected',
            )
        else:
            raise AssertionError('oversized block should raise ValueError')


def test_segment_header_roundtrip_with_hivf_metadata() -> None:
    generation = small_generation()
    config = hivf.HivfConfig(branch_factor=2, max_depth=2, leaf_size=1)
    index = hivf.build_hivf_index(
        [record.doc for record in generation.base_index.records],
        config,
        iterations=1,
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        written = segment_format.write_generation_segment(
            generation,
            path,
            hivf_index=index,
        )
        read = segment_format.read_segment_header(path)
        summary = segment_format.segment_file_summary(path)

        assert_true(written == read, 'hIVF header should roundtrip')
        assert_true(read.has_hivf_metadata, 'hIVF flag')
        assert_true(read.hivf_metadata_bytes > 0, 'hIVF metadata bytes')
        assert_true(
            summary['hivf_metadata']['bytes'] == read.hivf_metadata_bytes,
            'hIVF summary bytes',
        )
        assert_true(
            summary['hivf_metadata']['node_count'] ==
            index.root.subtree_node_count,
            'hIVF summary node count',
        )
        assert_true(
            summary['hivf_metadata']['leaf_row_count'] == 3,
            'hIVF summary leaf row count',
        )


def test_segment_header_roundtrip_with_leaf_contiguous_hivf() -> None:
    generation = small_generation()
    config = hivf.HivfConfig(branch_factor=2, max_depth=2, leaf_size=1)
    index = hivf.build_hivf_index(
        [record.doc for record in generation.base_index.records],
        config,
        iterations=1,
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            hivf_index=index,
            leaf_contiguous=True,
        )
        summary = segment_format.segment_file_summary(path)

        assert_true(
            summary['hivf_metadata']['leaf_contiguous'] is True,
            'leaf-contiguous hIVF metadata flag',
        )
        assert_true(
            summary['hivf_metadata']['leaf_row_count'] == 0,
            'leaf-contiguous hIVF leaf row count',
        )
        assert_true(
            summary['payload_offsets']['hivf_metadata_bytes'] > 0,
            'leaf-contiguous hIVF metadata bytes',
        )


def test_segment_header_roundtrip_with_quantized_box_hivf() -> None:
    generation = small_generation()
    config = hivf.HivfConfig(branch_factor=2, max_depth=2, leaf_size=1)
    index = hivf.build_hivf_index(
        [record.doc for record in generation.base_index.records],
        config,
        iterations=1,
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            hivf_index=index,
            leaf_contiguous=True,
            hivf_quantized_boxes=True,
        )
        summary = segment_format.segment_file_summary(path)

        assert_true(
            summary['hivf_metadata']['has_quantized_boxes'] is True,
            'quantized-box hIVF metadata flag',
        )
        assert_true(
            summary['hivf_metadata']['quantized_boxes_bytes'] > 0,
            'quantized-box hIVF metadata bytes',
        )
        assert_true(
            summary['hivf_metadata']['total_bytes'] ==
            summary['payload_offsets']['hivf_metadata_bytes'],
            'quantized-box hIVF metadata total bytes',
        )


def test_segment_header_roundtrip_with_pivot_range_hivf() -> None:
    generation = small_generation()
    config = hivf.HivfConfig(branch_factor=2, max_depth=2, leaf_size=1)
    index = hivf.build_hivf_index(
        [record.doc for record in generation.base_index.records],
        config,
        iterations=1,
    )
    pivots = [
        [float(value) for value in record.doc.vector]
        for record in generation.base_index.records[:2]
    ]
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            hivf_index=index,
            leaf_contiguous=True,
            hivf_pivot_vectors=pivots,
        )
        summary = segment_format.segment_file_summary(path)

        assert_true(
            summary['hivf_metadata']['has_pivot_ranges'] is True,
            'pivot-range hIVF metadata flag',
        )
        assert_true(
            summary['hivf_metadata']['pivot_count'] == 2,
            'pivot-range hIVF pivot count',
        )
        assert_true(
            summary['hivf_metadata']['pivots_bytes'] > 0,
            'pivot-range hIVF pivot bytes',
        )
        assert_true(
            summary['hivf_metadata']['pivot_ranges_bytes'] > 0,
            'pivot-range hIVF distance range bytes',
        )
        assert_true(
            summary['hivf_metadata']['total_bytes'] ==
            summary['payload_offsets']['hivf_metadata_bytes'],
            'pivot-range hIVF metadata total bytes',
        )


def test_segment_header_roundtrip_with_shard_forest() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        layout_metadata={
            'allocator_kind': 'test_allocator',
            'selection_reason': 'unit_test',
            'explicit_label_count': 1,
        },
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        header = segment_format.read_segment_header(path)
        summary = segment_format.segment_file_summary(path)

        assert_true(
            header.has_shard_forest_metadata,
            'shard forest metadata flag',
        )
        assert_true(not header.has_hivf_metadata, 'single hIVF flag')
        assert_true(
            summary['shard_forest_metadata']['shard_count'] == 2,
            'shard forest shard count',
        )
        assert_true(
            summary['shard_forest_metadata']['total_shard_rows'] == 3,
            'shard forest row coverage',
        )
        assert_true(
            summary['shard_forest_metadata']['shards_sample'][0]['label'] ==
            'title:test',
            'shard forest label roundtrip',
        )
        assert_true(
            summary['shard_forest_metadata']['layout_metadata'][
                'allocator_kind'
            ] == 'test_allocator',
            'shard forest layout metadata roundtrip',
        )
        assert_true(
            summary['shard_forest_metadata']['layout_metadata_summary'][
                'selection_reason'
            ] == 'unit_test',
            'shard forest layout metadata summary',
        )
        assert_true(
            summary['shard_forest_metadata']['layout_metadata_summary'][
                'metadata_key_count'
            ] == 3,
            'shard forest layout metadata key count',
        )


def test_segment_header_roundtrip_with_lexical_upper_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        lexical = summary['shard_forest_metadata']['lexical_upper_metadata']

        assert_true(
            lexical['field_term_count'] == 2,
            'lexical upper field-term count',
        )
        assert_true(
            lexical['posting_count'] == 4,
            'lexical upper posting count',
        )
        assert_true(
            lexical['fixed_u32_f32_postings_bytes'] ==
            4 * segment_format.LEXICAL_UPPER_POSTING_BYTES,
            'lexical upper fixed posting bytes',
        )
        assert_true(
            lexical['field_terms_sample'][0]['label'] == 'body:test',
            'lexical upper labels should be sorted',
        )


def test_segment_header_roundtrip_with_lexical_row_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        lexical = summary['shard_forest_metadata']['lexical_row_metadata']

        assert_true(
            lexical['format'] == 'bm25v_lexical_row_metadata_v2',
            'lexical row format',
        )
        assert_true(
            lexical['posting_record_bytes'] == 0,
            'lexical row variable posting width',
        )
        assert_true(
            lexical['posting_count'] == 4,
            'lexical row posting count',
        )
        assert_true(
            lexical['compressed_postings_bytes'] <
            lexical['uncompressed_u32_f32_postings_bytes'],
            'lexical row postings should be compressed',
        )


def test_segment_header_roundtrip_with_field_term_block_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        field_term_block_metadata=small_field_term_block_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        block = forest_summary['field_term_block_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VB1', 'BM25VL1', 'BM25VR2'],
            'section directory should include field-term block metadata',
        )
        assert_true(
            block['format'] == 'bm25v_field_term_block_directory_v1',
            'field-term block format',
        )
        assert_true(block['layout_count'] == 2, 'block layout count')
        assert_true(block['label_record_count'] == 4, 'label record count')
        assert_true(block['block_ref_count'] == 4, 'block ref count')
        assert_true(
            [layout['block_rows'] for layout in block['layouts']] == [4, 8],
            'block row layouts',
        )


def test_segment_header_roundtrip_with_lexical_row_block_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        lexical_row_block_metadata=small_lexical_row_block_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        block = forest_summary['lexical_row_block_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25RW1', 'BM25VL1', 'BM25VR2'],
            'section directory should include lexical row block metadata',
        )
        assert_true(
            block['format'] == 'bm25v_lexical_row_block_upper_v1',
            'lexical row block format',
        )
        assert_true(block['block_rows'] == 2, 'lexical row block rows')
        assert_true(block['label_count'] == 2, 'lexical row block labels')
        assert_true(block['block_ref_count'] == 3, 'lexical row block refs')


def test_segment_header_roundtrip_with_field_term_block_stream() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        field_term_block_stream_metadata=small_field_term_block_stream_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        stream = forest_summary['field_term_block_stream_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VC1', 'BM25VL1', 'BM25VR2'],
            'section directory should include stream metadata',
        )
        assert_true(
            stream['format'] == 'bm25v_field_term_block_stream_v1',
            'field-term stream format',
        )
        assert_true(stream['block_rows'] == 4, 'stream block rows')
        assert_true(stream['label_count'] == 2, 'stream label count')
        assert_true(stream['block_ref_count'] == 2, 'stream ref count')
        assert_true(
            stream['streams_bytes'] < stream['fixed_block_ref_bytes_equivalent'],
            'stream refs should be smaller than fixed refs',
        )


def test_segment_header_roundtrip_with_tail_compact_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        tail_compact_metadata=small_tail_compact_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        tail = forest_summary['tail_compact_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VL1', 'BM25VR2', 'BM25VT1'],
            'section directory should include tail-compact metadata',
        )
        assert_true(
            tail['format'] == 'bm25v_tail_compact_source_v1',
            'tail-compact format',
        )
        assert_true(tail['block_rows'] == 4, 'tail-compact block rows')
        assert_true(tail['label_count'] == 2, 'tail-compact label count')
        assert_true(tail['block_ref_count'] == 2, 'tail block ref count')
        assert_true(tail['row_ref_count'] == 4, 'tail row ref count')
        assert_true(
            tail['row_refs_per_block_ref'] == 2.0,
            'tail row refs per block ref',
        )


def test_segment_header_roundtrip_with_tail_aware_proof_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        tail_aware_proof_metadata=small_tail_aware_proof_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        proof = forest_summary['tail_aware_proof_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VU1'],
            'section directory should include tail-aware proof metadata',
        )
        assert_true(
            proof['format'] == 'bm25v_tail_aware_proof_source_v1',
            'tail-aware proof format',
        )
        assert_true(proof['block_rows'] == 2, 'proof block rows')
        assert_true(proof['row_count'] == 3, 'proof row count')
        assert_true(proof['proof_row_count'] == 4, 'proof padded rows')
        assert_true(proof['block_count'] == 2, 'proof block count')
        assert_true(proof['padded_row_count'] == 1, 'proof padding')
        assert_true(
            proof['bytes_per_proof_block'] == 32,
            'proof bytes per block',
        )


def test_segment_header_roundtrip_with_tail_vector_upper_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        tail_vector_upper_metadata=small_tail_vector_upper_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        vector_upper = forest_summary['tail_vector_upper_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VU2'],
            'section directory should include tail vector-upper metadata',
        )
        assert_true(
            vector_upper['format'] == 'bm25v_tail_vector_upper_input_v1',
            'tail vector-upper format',
        )
        assert_true(vector_upper['row_count'] == 3, 'vector row count')
        assert_true(vector_upper['record_count'] == 3, 'vector record count')
        assert_true(
            vector_upper['code_bytes_per_record'] == 3,
            'vector code stride',
        )
        assert_true(
            vector_upper['row_record_bytes'] == 19,
            'vector row record bytes',
        )


def test_segment_header_roundtrip_with_tail_vector_upper_gather_metadata(
) -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        tail_vector_upper_gather_metadata=(
            small_tail_vector_upper_gather_blob()
        ),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        vector_upper = forest_summary['tail_vector_upper_gather_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VU3'],
            'section directory should include gather vector-upper metadata',
        )
        assert_true(
            vector_upper['format'] == 'bm25v_tail_vector_upper_gather_v2',
            'tail vector-upper gather format',
        )
        assert_true(vector_upper['map_slot_bytes'] == 2, 'gather slot width')
        assert_true(
            vector_upper['row_to_slot_bytes_total'] == 6,
            'compressed gather map bytes',
        )
        assert_true(
            vector_upper['row_to_slot_padding_bytes'] == 18,
            'record offset preserves dense-map placement',
        )
        assert_true(vector_upper['row_count'] == 3, 'gather row count')
        assert_true(vector_upper['record_count'] == 3, 'gather record count')
        assert_true(
            [row['row_id'] for row in vector_upper['rows_sample']] ==
            [2, 0, 1],
            'gather physical row order',
        )


def test_segment_header_roundtrip_with_active_gather_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        tail_vector_upper_active_gather_metadata=(
            small_tail_vector_upper_active_gather_blob()
        ),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        vector_upper = (
            forest_summary['tail_vector_upper_active_gather_metadata']
        )

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VU4'],
            'section directory should include active gather metadata',
        )
        assert_true(
            vector_upper['format'] ==
            'bm25v_tail_vector_upper_active_gather_v1',
            'tail vector-upper active gather format',
        )
        assert_true(vector_upper['row_count'] == 3, 'active base row count')
        assert_true(vector_upper['record_count'] == 2, 'active record count')
        assert_true(
            vector_upper['row_record_bytes'] == 16,
            'active compact row record bytes',
        )
        assert_true(
            0.66 < vector_upper['active_row_ratio'] < 0.67,
            'active row ratio',
        )
        assert_true(
            [row['row_id'] for row in vector_upper['rows_sample']] == [2, 0],
            'active gather physical row order',
        )
        assert_true(
            [row['vector_upper'] for row in vector_upper['rows_sample']] ==
            [0.75, 0.5],
            'active gather vector-upper values',
        )


def test_segment_header_roundtrip_with_compact_proof_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        tail_vector_upper_compact_proof_metadata=(
            small_tail_vector_upper_compact_proof_blob()
        ),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        vector_upper = (
            forest_summary['tail_vector_upper_compact_proof_metadata']
        )

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VU5'],
            'section directory should include compact proof metadata',
        )
        assert_true(
            vector_upper['format'] ==
            'bm25v_tail_vector_upper_compact_proof_v1',
            'tail vector-upper compact proof format',
        )
        assert_true(vector_upper['row_count'] == 3, 'compact base row count')
        assert_true(vector_upper['record_count'] == 2, 'compact record count')
        assert_true(
            vector_upper['row_record_bytes'] == 16,
            'compact row record bytes',
        )
        assert_true(
            0.66 < vector_upper['compact_row_ratio'] < 0.67,
            'compact row ratio',
        )
        assert_true(
            [row['row_id'] for row in vector_upper['rows_sample']] == [2, 0],
            'compact proof physical row order',
        )
        assert_true(
            [row['vector_upper'] for row in vector_upper['rows_sample']] ==
            [0.75, 0.5],
            'compact proof vector-upper values',
        )


def test_segment_header_roundtrip_with_section_directory() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        score_table_metadata=small_score_table_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        score_table = forest_summary['score_table_metadata']

        assert_true(
            directory['section_count'] == 2,
            'section directory section count',
        )
        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VL1', 'BM25VS1'],
            'section directory tags',
        )
        assert_true(score_table['score_count'] == 3, 'score table count')
        assert_true(
            score_table['fixed_f32_scores_bytes'] == 12,
            'score table fixed score bytes',
        )
        assert_true(
            forest_summary['lexical_upper_metadata']['posting_count'] == 4,
            'section directory lexical upper metadata',
        )


def test_segment_header_roundtrip_with_vector_pq_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        vector_pq_metadata=small_vector_pq_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        vector_pq = forest_summary['vector_pq_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VL1', 'BM25VP1', 'BM25VR2'],
            'section directory should include vector PQ metadata',
        )
        assert_true(
            vector_pq['format'] == 'bm25v_vector_pq_metadata_v1',
            'vector PQ format',
        )
        assert_true(vector_pq['row_count'] == 3, 'vector PQ row count')
        assert_true(vector_pq['dimensions'] == 3, 'vector PQ dimensions')
        assert_true(
            vector_pq['subvector_count'] == 1,
            'vector PQ subvector count',
        )
        assert_true(
            vector_pq['codes_bytes_per_row'] == 1,
            'vector PQ code bytes per row',
        )
        assert_true(
            vector_pq['codebook_float_count'] == 6,
            'vector PQ codebook float count',
        )


def test_segment_header_roundtrip_with_vector_rq_affine_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        vector_rq_affine_metadata=small_vector_rq_affine_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        vector_rq = forest_summary['vector_rq_affine_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VL1', 'BM25VP2', 'BM25VR2'],
            'section directory should include vector RQ-affine metadata',
        )
        assert_true(
            vector_rq['format'] == 'bm25v_vector_rq_affine_metadata_v1',
            'vector RQ-affine format',
        )
        assert_true(vector_rq['row_count'] == 3, 'vector RQ-affine row count')
        assert_true(
            vector_rq['total_bytes_per_row'] == 15,
            'vector RQ-affine bytes per row',
        )


def test_segment_header_roundtrip_with_vector_field_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        vector_affine_quant_metadata=small_vector_affine_quant_blob(),
        vector_field_metadata=small_vector_field_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        vector_field = forest_summary['vector_field_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VL1', 'BM25VQ1', 'BM25VR2', 'BM25VX1'],
            'section directory should include vector field metadata',
        )
        assert_true(
            vector_field['format'] == 'bm25v_vector_field_metadata_v1',
            'vector field format',
        )
        assert_true(vector_field['field_count'] == 1, 'vector field count')
        field = vector_field['fields'][0]
        assert_true(field['source_precision'] == 'f64', 'source precision')
        assert_true(field['index_precision'] == 'f32', 'index precision')
        assert_true(field['exact'] is True, 'exact vector policy')


def test_segment_header_roundtrip_with_heap_tid_map_metadata() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        heap_tid_map_metadata=small_heap_tid_map_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        summary = segment_format.segment_file_summary(path)
        forest_summary = summary['shard_forest_metadata']
        directory = forest_summary['section_directory']
        heap_tid_map = forest_summary['heap_tid_map_metadata']

        assert_true(
            [section['tag'] for section in directory['sections']] ==
            ['BM25VI1', 'BM25VL1', 'BM25VR2'],
            'section directory should include heap TID map metadata',
        )
        assert_true(
            heap_tid_map['format'] == 'bm25v_heap_tid_map_v1',
            'heap TID map format',
        )
        assert_true(heap_tid_map['record_count'] == 3, 'heap TID map rows')
        assert_true(heap_tid_map['valid_count'] == 3, 'heap TID map valid rows')
        assert_true(
            heap_tid_map['sample'][0]['ctid'] == '(1,1)',
            'heap TID map sample ctid',
        )


def test_lexical_row_metadata_postings_decode() -> None:
    payload = small_lexical_row_blob()
    postings = segment_format.read_lexical_row_metadata_postings_from_blob(
        payload,
        0,
        len(payload),
        base_records=3,
    )

    assert_true(
        sorted(postings) == ['body:test', 'title:test'],
        'lexical row decoded labels',
    )
    assert_true(
        postings['body:test'] == ((0, 2.0), (2, 1.25)),
        'lexical row body postings',
    )
    title = postings['title:test']
    assert_true([row for row, _ in title] == [0, 1], 'title row ids')
    assert_true(abs(title[1][1] - 0.75) < 1e-6, 'title contribution')


def test_field_term_block_metadata_rejects_bad_bitmap() -> None:
    payload = bytearray(small_field_term_block_blob())
    header = segment_format.unpack_field_term_block_header(payload, 0)
    ref = segment_format.FieldTermBlockRef(block_id=0, row_bitmap=1 << 3)
    offset = header.block_refs_offset
    payload[offset:offset + segment_format.FIELD_TERM_BLOCK_REF_BYTES] = (
        ref.pack()
    )

    try:
        segment_format.validate_field_term_block_metadata_blob(
            bytes(payload),
            0,
            len(payload),
            base_records=3,
        )
    except ValueError as exc:
        assert_true(
            'row bitmap' in str(exc),
            'bad field-term row bitmap should be rejected',
        )
    else:
        raise AssertionError('bad row bitmap should raise ValueError')


def test_field_term_block_stream_rejects_bad_bitmap() -> None:
    payload = bytearray(small_field_term_block_stream_blob())
    header = segment_format.unpack_field_term_block_stream_header(payload, 0)
    record = segment_format.unpack_field_term_block_stream_label_record(
        payload,
        header.label_records_offset,
    )
    stream_offset = header.streams_offset + record.stream_offset
    payload[stream_offset + 1] = 1 << 3

    try:
        segment_format.validate_field_term_block_stream_metadata_blob(
            bytes(payload),
            0,
            len(payload),
            base_records=3,
        )
    except ValueError as exc:
        assert_true(
            'bitmap' in str(exc),
            'bad field-term stream bitmap should be rejected',
        )
    else:
        raise AssertionError('bad stream bitmap should raise ValueError')


def test_tail_compact_metadata_rejects_bad_bitmap() -> None:
    payload = bytearray(small_tail_compact_blob())
    header = segment_format.unpack_tail_compact_header(payload, 0)
    ref = segment_format.TailCompactBlockRef(
        block_id=0,
        row_bitmap=1 << 3,
        lexical_upper_max=1.0,
    )
    offset = header.block_refs_offset
    payload[offset:offset + segment_format.TAIL_COMPACT_BLOCK_REF_BYTES] = (
        ref.pack()
    )

    try:
        segment_format.validate_tail_compact_metadata_blob(
            bytes(payload),
            0,
            len(payload),
            base_records=3,
        )
    except ValueError as exc:
        assert_true(
            'bitmap' in str(exc),
            'bad tail-compact bitmap should be rejected',
        )
    else:
        raise AssertionError('bad tail-compact bitmap should raise ValueError')


def test_tail_aware_proof_metadata_rejects_bad_row_id() -> None:
    payload = bytearray(small_tail_aware_proof_blob())
    header = segment_format.unpack_tail_aware_proof_header(payload, 0)
    bad_row = segment_format.TailAwareProofRow(
        row_id=99,
        lexical_upper=1.0,
        flags=segment_format.TAIL_AWARE_PROOF_ROW_VALID,
    )
    offset = header.proof_payload_offset
    payload[offset:offset + segment_format.TAIL_AWARE_PROOF_ROW_BYTES] = (
        bad_row.pack()
    )

    try:
        segment_format.validate_tail_aware_proof_metadata_blob(
            bytes(payload),
            0,
            len(payload),
            base_records=3,
        )
    except ValueError as exc:
        assert_true(
            'row id' in str(exc),
            'bad proof row id should be rejected',
        )
    else:
        raise AssertionError('bad proof row should raise ValueError')


def test_tail_aware_proof_rows_decode() -> None:
    payload = small_tail_aware_proof_blob()
    projection = segment_format.read_tail_aware_proof_rows_from_blob(
        payload,
        0,
        len(payload),
        base_records=3,
        row_ids=[0, 2],
    )

    assert_true(projection['requested_rows'] == [0, 2], 'requested rows')
    assert_true(projection['block_ids'] == [0, 1], 'proof block ids')
    assert_true(projection['proof_row_count'] == 2, 'decoded proof rows')
    assert_true(
        [row['row_id'] for row in projection['rows']] == [0, 2],
        'proof rows use direct row projection',
    )


def test_tail_vector_upper_rows_decode() -> None:
    payload = small_tail_vector_upper_blob()
    projection = segment_format.read_tail_vector_upper_rows_from_blob(
        payload,
        0,
        len(payload),
        base_records=3,
        dimensions=3,
        row_ids=[0, 2],
        include_code=True,
    )

    assert_true(projection['requested_rows'] == [0, 2], 'requested rows')
    assert_true(projection['record_count'] == 2, 'decoded vector rows')
    assert_true(
        projection['projection_payload_bytes'] == 38,
        'projection bytes',
    )
    assert_true(
        [row['row_id'] for row in projection['rows']] == [0, 2],
        'decoded row ids',
    )
    assert_true(
        all('code_hex' in row for row in projection['rows']),
        'decoded code payload',
    )


def test_tail_vector_upper_gather_rows_decode() -> None:
    payload = small_tail_vector_upper_gather_blob()
    projection = segment_format.read_tail_vector_upper_gather_rows_from_blob(
        payload,
        0,
        len(payload),
        base_records=3,
        dimensions=3,
        row_ids=[0, 2],
        include_code=True,
    )

    assert_true(projection['requested_rows'] == [0, 2], 'gather requested rows')
    assert_true(projection['record_count'] == 2, 'decoded gather vector rows')
    assert_true(
        projection['projection_payload_bytes'] == 38,
        'gather projection bytes',
    )
    assert_true(
        [row['row_id'] for row in projection['rows']] == [0, 2],
        'decoded gather row ids',
    )
    assert_true(
        [row['slot'] for row in projection['rows']] == [1, 0],
        'decoded gather slots',
    )
    assert_true(
        all('code_hex' in row for row in projection['rows']),
        'decoded gather code payload',
    )


def test_tail_vector_upper_active_gather_rows_decode() -> None:
    payload = small_tail_vector_upper_active_gather_blob()
    projection = (
        segment_format.read_tail_vector_upper_active_gather_rows_from_blob(
            payload,
            0,
            len(payload),
            base_records=3,
            dimensions=3,
            slots=[0, 1],
        )
    )

    assert_true(
        projection['format'] ==
        'bm25v_tail_vector_upper_active_gather_projection_v1',
        'active gather projection format',
    )
    assert_true(
        projection['projection_payload_bytes'] == 32,
        'active gather projection bytes',
    )
    assert_true(
        [row['row_id'] for row in projection['rows']] == [2, 0],
        'active gather projected row ids',
    )
    assert_true(
        [row['vector_upper'] for row in projection['rows']] == [0.75, 0.5],
        'active gather projected vector upper values',
    )


def test_tail_vector_upper_compact_proof_rows_decode() -> None:
    payload = small_tail_vector_upper_compact_proof_blob()
    projection = (
        segment_format.read_tail_vector_upper_compact_proof_rows_from_blob(
            payload,
            0,
            len(payload),
            base_records=3,
            dimensions=3,
            slots=[0, 1],
        )
    )

    assert_true(
        projection['format'] ==
        'bm25v_tail_vector_upper_compact_proof_projection_v1',
        'compact proof projection format',
    )
    assert_true(
        projection['projection_payload_bytes'] == 32,
        'compact proof projection bytes',
    )
    assert_true(
        [row['row_id'] for row in projection['rows']] == [2, 0],
        'compact proof projected row ids',
    )
    assert_true(
        [row['vector_upper'] for row in projection['rows']] == [0.75, 0.5],
        'compact proof projected vector upper values',
    )


def test_tail_vector_upper_compact_proof_prefix_values() -> None:
    payload = (
        segment_format.pack_tail_vector_upper_compact_proof_metadata_for_rows(
            small_generation().base_index.records,
            row_order_prefix=[2, 0],
            vector_upper_by_prefix=[0.75, 0.5],
        )
    )
    projection = (
        segment_format.read_tail_vector_upper_compact_proof_rows_from_blob(
            payload,
            0,
            len(payload),
            base_records=3,
            dimensions=3,
            slots=[0, 1],
        )
    )

    assert_true(
        [row['row_id'] for row in projection['rows']] == [2, 0],
        'compact proof prefix helper preserves row ids',
    )
    assert_true(
        [row['vector_upper'] for row in projection['rows']] == [0.75, 0.5],
        'compact proof prefix helper uses prefix values',
    )


def test_vector_pq_metadata_arrays_decode() -> None:
    payload = small_vector_pq_blob()
    header, centroids, codes = (
        segment_format.read_vector_pq_metadata_arrays_from_blob(
            payload,
            0,
            len(payload),
            base_records=3,
        )
    )

    assert_true(header.row_count == 3, 'decoded vector PQ row count')
    assert_true(len(centroids) == 1, 'decoded vector PQ subspaces')
    assert_true(
        np.allclose(
            centroids[0],
            np.asarray(
                [
                    [0.0, 1.0, 2.0],
                    [2.0, 3.0, 4.0],
                ],
                dtype=np.float32,
            ),
        ),
        'decoded vector PQ centroids',
    )
    assert_true(
        np.array_equal(codes, np.asarray([[0], [0], [1]], dtype=np.uint8)),
        'decoded vector PQ codes',
    )


def test_vector_pq_metadata_rejects_bad_row_count() -> None:
    payload = bytearray(small_vector_pq_blob())
    header = segment_format.unpack_vector_pq_header(payload, 0)
    bad_header = replace(header, row_count=header.row_count + 1)
    payload[:segment_format.VECTOR_PQ_HEADER_BYTES] = bad_header.pack()

    try:
        segment_format.validate_vector_pq_metadata_blob(
            bytes(payload),
            0,
            len(payload),
            base_records=3,
        )
    except ValueError as exc:
        assert_true(
            'row count' in str(exc),
            'bad vector PQ row count should be rejected',
        )
    else:
        raise AssertionError('bad vector PQ row count should raise ValueError')


def test_vector_rq_affine_metadata_decodes_arrays() -> None:
    payload = small_vector_rq_affine_blob()
    header, mins, scales, errors, codes = (
        segment_format.read_vector_rq_affine_metadata_arrays_from_blob(
            payload,
            0,
            len(payload),
            base_records=3,
        )
    )

    assert_true(header.row_count == 3, 'decoded vector RQ row count')
    assert_true(header.dimensions == 3, 'decoded vector RQ dimensions')
    assert_true(
        np.allclose(mins, np.asarray([0.0, 1.0, 2.0], dtype=np.float32)),
        'decoded vector RQ mins',
    )
    assert_true(
        np.all(scales > 0.0),
        'decoded vector RQ scales',
    )
    assert_true(
        np.all(errors >= 0.0),
        'decoded vector RQ errors',
    )
    assert_true(
        codes.shape == (3, 3),
        'decoded vector RQ code shape',
    )


def test_vector_rq_affine_metadata_rejects_bad_row_count() -> None:
    payload = bytearray(small_vector_rq_affine_blob())
    header = segment_format.unpack_vector_rq_affine_header(payload, 0)
    bad_header = replace(header, row_count=header.row_count + 1)
    payload[:segment_format.VECTOR_RQ_AFFINE_HEADER_BYTES] = bad_header.pack()

    try:
        segment_format.validate_vector_rq_affine_metadata_blob(
            bytes(payload),
            0,
            len(payload),
            base_records=3,
        )
    except ValueError as exc:
        assert_true(
            'row count' in str(exc),
            'bad vector RQ row count should be rejected',
        )
    else:
        raise AssertionError('bad vector RQ row count should raise ValueError')


def test_vector_affine_quant_metadata_decodes_q4_arrays() -> None:
    payload = small_vector_affine_quant_blob(code_bits=4)
    header, mins, scales, errors, codes = (
        segment_format.read_vector_affine_quant_metadata_arrays_from_blob(
            payload,
            0,
            len(payload),
            base_records=3,
        )
    )

    assert_true(header.row_count == 3, 'decoded vector quant row count')
    assert_true(header.dimensions == 3, 'decoded vector quant dimensions')
    assert_true(header.code_bits == 4, 'decoded vector quant code bits')
    assert_true(
        np.allclose(mins, np.asarray([0.0, 1.0, 2.0], dtype=np.float32)),
        'decoded vector quant mins',
    )
    assert_true(np.all(scales > 0.0), 'decoded vector quant scales')
    assert_true(np.all(errors >= 0.0), 'decoded vector quant errors')
    assert_true(codes.shape == (3, 3), 'decoded vector quant code shape')
    assert_true(np.max(codes) <= 15, 'decoded vector quant code range')


def test_segment_header_roundtrip_with_shard_forest_without_layout() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(generation)
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        header = segment_format.read_segment_header(path)
        summary = segment_format.segment_file_summary(path)

        assert_true(header.has_shard_forest_metadata, 'shard forest flag')
        assert_true(
            summary['shard_forest_metadata']['layout_metadata_bytes'] == 0,
            'empty layout metadata byte count',
        )
        assert_true(
            'layout_metadata' not in summary['shard_forest_metadata'],
            'empty layout metadata should not emit raw payload',
        )
        assert_true(
            'layout_metadata_summary' not in summary['shard_forest_metadata'],
            'empty layout metadata should not emit summary',
        )


def test_segment_inspector_layout_only() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        layout_metadata={
            'allocator_kind': 'test_allocator',
            'selection_reason': 'unit_test',
            'explicit_label_count': 1,
        },
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'generation.bm25vseg'
        segment_format.write_generation_segment(
            generation,
            path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        script = Path(__file__).with_name('inspect_bm25v_segment.py')
        completed = subprocess.run(
            [
                sys.executable,
                str(script),
                str(path),
                '--layout-only',
                '--no-raw-layout',
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)

        assert_true(
            payload['has_layout_metadata'] is True,
            'inspector should report layout metadata',
        )
        assert_true(
            'layout_metadata' not in payload,
            'inspector should hide raw layout metadata',
        )
        assert_true(
            payload['layout_metadata_summary']['selection_reason'] ==
            'unit_test',
            'inspector should report stable layout summary',
        )


def main() -> None:
    test_segment_header_roundtrip()
    test_segment_summary_reports_storage_ratio()
    test_segment_header_validation_rejects_bad_magic()
    test_segment_header_validation_rejects_noncanonical_layout()
    test_segment_header_validation_rejects_oversized_block()
    test_segment_header_roundtrip_with_hivf_metadata()
    test_segment_header_roundtrip_with_leaf_contiguous_hivf()
    test_segment_header_roundtrip_with_quantized_box_hivf()
    test_segment_header_roundtrip_with_pivot_range_hivf()
    test_segment_header_roundtrip_with_shard_forest()
    test_segment_header_roundtrip_with_lexical_upper_metadata()
    test_segment_header_roundtrip_with_lexical_row_metadata()
    test_segment_header_roundtrip_with_lexical_row_block_metadata()
    test_segment_header_roundtrip_with_field_term_block_metadata()
    test_segment_header_roundtrip_with_field_term_block_stream()
    test_segment_header_roundtrip_with_tail_compact_metadata()
    test_segment_header_roundtrip_with_tail_aware_proof_metadata()
    test_segment_header_roundtrip_with_tail_vector_upper_metadata()
    test_segment_header_roundtrip_with_tail_vector_upper_gather_metadata()
    test_segment_header_roundtrip_with_section_directory()
    test_segment_header_roundtrip_with_vector_pq_metadata()
    test_segment_header_roundtrip_with_heap_tid_map_metadata()
    test_lexical_row_metadata_postings_decode()
    test_field_term_block_metadata_rejects_bad_bitmap()
    test_field_term_block_stream_rejects_bad_bitmap()
    test_tail_compact_metadata_rejects_bad_bitmap()
    test_tail_aware_proof_metadata_rejects_bad_row_id()
    test_tail_aware_proof_rows_decode()
    test_tail_vector_upper_rows_decode()
    test_tail_vector_upper_gather_rows_decode()
    test_segment_header_roundtrip_with_active_gather_metadata()
    test_tail_vector_upper_active_gather_rows_decode()
    test_segment_header_roundtrip_with_compact_proof_metadata()
    test_tail_vector_upper_compact_proof_rows_decode()
    test_tail_vector_upper_compact_proof_prefix_values()
    test_vector_pq_metadata_arrays_decode()
    test_vector_pq_metadata_rejects_bad_row_count()
    test_segment_header_roundtrip_with_shard_forest_without_layout()
    test_segment_inspector_layout_only()
    print('bm25v segment format tests passed')


if __name__ == '__main__':
    main()
