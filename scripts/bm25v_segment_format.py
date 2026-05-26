#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SEGMENT_MAGIC = b'BM25VSG1'
SEGMENT_VERSION = 1
SEGMENT_HEADER_FORMAT = '<8sIIIIIIIIQQQQQQQQ24s'
SEGMENT_HEADER_BYTES = struct.calcsize(SEGMENT_HEADER_FORMAT)
SEGMENT_RESERVED_BYTES = b'\0' * 24
SEGMENT_FLAG_BLOCK_METADATA = 1
SEGMENT_FLAG_HIVF_METADATA = 2
SEGMENT_FLAG_SHARD_FOREST_METADATA = 4
SEGMENT_BLOCK_METADATA_FORMAT = '<QQQ'
STREAM_CHUNK_BYTES = 8 * 1024 * 1024
DEFAULT_BLOCK_SIZE = 256
HIVF_MAGIC = b'BM25VH1\0'
HIVF_VERSION = 1
HIVF_HEADER_FORMAT = '<8sIIIIIIIIQQQQQ24s'
HIVF_NODE_FORMAT = '<IIIIIIfI'
HIVF_HEADER_BYTES = struct.calcsize(HIVF_HEADER_FORMAT)
HIVF_NODE_BYTES = struct.calcsize(HIVF_NODE_FORMAT)
HIVF_METADATA_FLAG_LEAF_CONTIGUOUS = 1
HIVF_METADATA_FLAG_QUANTIZED_BOXES = 2
HIVF_METADATA_FLAG_PIVOT_RANGES = 4
HIVF_METADATA_FLAG_VECTOR_COVER_BALLS = 8
HIVF_METADATA_FLAG_VECTOR_SUBSPACE_COVER_BALLS = 16
HIVF_NODE_FLAG_LEAF = 1
HIVF_NODE_FLAG_LEAF_RANGE = 2
SHARD_FOREST_MAGIC = b'BM25VF1\0'
SHARD_FOREST_VERSION = 1
SHARD_FOREST_HEADER_FORMAT = '<8sIIIIQQQQQQ24s'
SHARD_FOREST_RECORD_FORMAT = '<QQQQQQII'
SHARD_FOREST_HEADER_BYTES = struct.calcsize(SHARD_FOREST_HEADER_FORMAT)
SHARD_FOREST_RECORD_BYTES = struct.calcsize(SHARD_FOREST_RECORD_FORMAT)
LEXICAL_UPPER_MAGIC = b'BM25VL1\0'
LEXICAL_UPPER_VERSION = 1
LEXICAL_UPPER_HEADER_FORMAT = '<8sIIIIQQQQQQQ24s'
LEXICAL_UPPER_FIELD_TERM_FORMAT = '<QQQQ'
LEXICAL_UPPER_POSTING_FORMAT = '<If'
LEXICAL_UPPER_HEADER_BYTES = struct.calcsize(LEXICAL_UPPER_HEADER_FORMAT)
LEXICAL_UPPER_FIELD_TERM_BYTES = struct.calcsize(
    LEXICAL_UPPER_FIELD_TERM_FORMAT
)
LEXICAL_UPPER_POSTING_BYTES = struct.calcsize(LEXICAL_UPPER_POSTING_FORMAT)
LEXICAL_ROW_MAGIC = b'BM25VR2\0'
LEXICAL_ROW_VERSION = 2
LEXICAL_ROW_HEADER_FORMAT = LEXICAL_UPPER_HEADER_FORMAT
LEXICAL_ROW_FIELD_TERM_FORMAT = LEXICAL_UPPER_FIELD_TERM_FORMAT
LEXICAL_ROW_HEADER_BYTES = LEXICAL_UPPER_HEADER_BYTES
LEXICAL_ROW_FIELD_TERM_BYTES = LEXICAL_UPPER_FIELD_TERM_BYTES
LEXICAL_ROW_POSTING_BYTES = 0
LEXICAL_ROW_BLOCK_MAGIC = b'BM25RW1\0'
LEXICAL_ROW_BLOCK_VERSION = 1
LEXICAL_ROW_BLOCK_HEADER_FORMAT = '<8sIIIIQQQQQQQQ24s'
LEXICAL_ROW_BLOCK_LABEL_FORMAT = '<QQQQ'
LEXICAL_ROW_BLOCK_REF_FORMAT = '<If'
LEXICAL_ROW_BLOCK_HEADER_BYTES = struct.calcsize(
    LEXICAL_ROW_BLOCK_HEADER_FORMAT
)
LEXICAL_ROW_BLOCK_LABEL_BYTES = struct.calcsize(
    LEXICAL_ROW_BLOCK_LABEL_FORMAT
)
LEXICAL_ROW_BLOCK_REF_BYTES = struct.calcsize(
    LEXICAL_ROW_BLOCK_REF_FORMAT
)
FIELD_TERM_BLOCK_MAGIC = b'BM25VB1\0'
FIELD_TERM_BLOCK_VERSION = 1
FIELD_TERM_BLOCK_HEADER_FORMAT = '<8sIIIIIQQQQQQQQQ24s'
FIELD_TERM_BLOCK_LAYOUT_FORMAT = '<QQQQ'
FIELD_TERM_BLOCK_LABEL_FORMAT = '<QQQQ'
FIELD_TERM_BLOCK_REF_FORMAT = '<IQ'
FIELD_TERM_BLOCK_HEADER_BYTES = struct.calcsize(
    FIELD_TERM_BLOCK_HEADER_FORMAT
)
FIELD_TERM_BLOCK_LAYOUT_BYTES = struct.calcsize(
    FIELD_TERM_BLOCK_LAYOUT_FORMAT
)
FIELD_TERM_BLOCK_LABEL_BYTES = struct.calcsize(
    FIELD_TERM_BLOCK_LABEL_FORMAT
)
FIELD_TERM_BLOCK_REF_BYTES = struct.calcsize(FIELD_TERM_BLOCK_REF_FORMAT)
FIELD_TERM_BLOCK_STREAM_MAGIC = b'BM25VC1\0'
FIELD_TERM_BLOCK_STREAM_VERSION = 1
FIELD_TERM_BLOCK_STREAM_HEADER_FORMAT = '<8sIIIIQQQQQQQQ24s'
FIELD_TERM_BLOCK_STREAM_LABEL_FORMAT = '<QQQQQ'
FIELD_TERM_BLOCK_STREAM_HEADER_BYTES = struct.calcsize(
    FIELD_TERM_BLOCK_STREAM_HEADER_FORMAT
)
FIELD_TERM_BLOCK_STREAM_LABEL_BYTES = struct.calcsize(
    FIELD_TERM_BLOCK_STREAM_LABEL_FORMAT
)
FIELD_TERM_BLOCK_STREAM_DEFAULT_ROWS = 32
TAIL_COMPACT_MAGIC = b'BM25VT1\0'
TAIL_COMPACT_VERSION = 1
TAIL_COMPACT_HEADER_FORMAT = '<8sIIIIIIQQQQQQQQ24s'
TAIL_COMPACT_LABEL_FORMAT = '<QQQQ'
TAIL_COMPACT_BLOCK_REF_FORMAT = '<QQfI'
TAIL_COMPACT_HEADER_BYTES = struct.calcsize(TAIL_COMPACT_HEADER_FORMAT)
TAIL_COMPACT_LABEL_BYTES = struct.calcsize(TAIL_COMPACT_LABEL_FORMAT)
TAIL_COMPACT_BLOCK_REF_BYTES = struct.calcsize(TAIL_COMPACT_BLOCK_REF_FORMAT)
TAIL_COMPACT_DEFAULT_ROWS = 32
TAIL_AWARE_PROOF_MAGIC = b'BM25VU1\0'
TAIL_AWARE_PROOF_VERSION = 1
TAIL_AWARE_PROOF_HEADER_FORMAT = '<8sIIIIIIQQQQQQ24s'
TAIL_AWARE_PROOF_BLOCK_FORMAT = '<QQQfI'
TAIL_AWARE_PROOF_ROW_FORMAT = '<QfI'
TAIL_AWARE_PROOF_HEADER_BYTES = struct.calcsize(
    TAIL_AWARE_PROOF_HEADER_FORMAT
)
TAIL_AWARE_PROOF_BLOCK_BYTES = struct.calcsize(
    TAIL_AWARE_PROOF_BLOCK_FORMAT
)
TAIL_AWARE_PROOF_ROW_BYTES = struct.calcsize(TAIL_AWARE_PROOF_ROW_FORMAT)
TAIL_AWARE_PROOF_DEFAULT_ROWS = 32
TAIL_AWARE_PROOF_ROW_VALID = 1
TAIL_AWARE_PROOF_PADDING_ROW = (1 << 64) - 1
TAIL_VECTOR_UPPER_MAGIC = b'BM25VU2\0'
TAIL_VECTOR_UPPER_VERSION = 1
TAIL_VECTOR_UPPER_ROW_HEADER_BYTES = 16
TAIL_VECTOR_UPPER_HEADER_FORMAT = '<8sIIIIIIIQQQQ24s'
TAIL_VECTOR_UPPER_HEADER_BYTES = struct.calcsize(
    TAIL_VECTOR_UPPER_HEADER_FORMAT
)
TAIL_VECTOR_UPPER_ROW_HEADER_FORMAT = '<QfI'
TAIL_VECTOR_UPPER_ROW_VALID = 1
TAIL_VECTOR_UPPER_GATHER_MAGIC = b'BM25VU3\0'
TAIL_VECTOR_UPPER_GATHER_VERSION = 2
TAIL_VECTOR_UPPER_GATHER_HEADER_FORMAT = '<8sIIIIIIIQQQQQ24s'
TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES = struct.calcsize(
    TAIL_VECTOR_UPPER_GATHER_HEADER_FORMAT
)
TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC = b'BM25VU4\0'
TAIL_VECTOR_UPPER_ACTIVE_GATHER_VERSION = 1
TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_FORMAT = (
    TAIL_VECTOR_UPPER_HEADER_FORMAT
)
TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES = struct.calcsize(
    TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_FORMAT
)
TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC = b'BM25VU5\0'
TAIL_VECTOR_UPPER_COMPACT_PROOF_VERSION = 1
TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_FORMAT = (
    TAIL_VECTOR_UPPER_HEADER_FORMAT
)
TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES = struct.calcsize(
    TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_FORMAT
)
VECTOR_PQ_MAGIC = b'BM25VP1\0'
VECTOR_PQ_VERSION = 1
VECTOR_PQ_METRIC_L2 = 1
VECTOR_PQ_METRIC_NAMES = {VECTOR_PQ_METRIC_L2: 'l2'}
VECTOR_PQ_METRIC_CODES = {'l2': VECTOR_PQ_METRIC_L2}
VECTOR_PQ_HEADER_FORMAT = '<8sIIIIIIIIQQQQQQ24s'
VECTOR_PQ_HEADER_BYTES = struct.calcsize(VECTOR_PQ_HEADER_FORMAT)
VECTOR_RQ_AFFINE_MAGIC = b'BM25VP2\0'
VECTOR_RQ_AFFINE_VERSION = 1
VECTOR_RQ_AFFINE_CODE_DTYPE_UINT8 = 1
VECTOR_RQ_AFFINE_SCALAR_DTYPE_FLOAT32 = 4
VECTOR_RQ_AFFINE_METRIC_L2 = 1
VECTOR_RQ_AFFINE_METRIC_NAMES = {VECTOR_RQ_AFFINE_METRIC_L2: 'l2'}
VECTOR_RQ_AFFINE_HEADER_FORMAT = '<8sIIIIIIIQQQQQQQQQQ24s'
VECTOR_RQ_AFFINE_HEADER_BYTES = struct.calcsize(
    VECTOR_RQ_AFFINE_HEADER_FORMAT
)
VECTOR_AFFINE_QUANT_MAGIC = b'BM25VQ1\0'
VECTOR_AFFINE_QUANT_VERSION = 1
VECTOR_AFFINE_QUANT_SCALAR_DTYPE_FLOAT32 = 4
VECTOR_AFFINE_QUANT_METRIC_L2 = 1
VECTOR_AFFINE_QUANT_METRIC_NAMES = {VECTOR_AFFINE_QUANT_METRIC_L2: 'l2'}
VECTOR_AFFINE_QUANT_HEADER_FORMAT = '<8sIIIIIIIQQQQQQQQQQ24s'
VECTOR_AFFINE_QUANT_HEADER_BYTES = struct.calcsize(
    VECTOR_AFFINE_QUANT_HEADER_FORMAT
)
VECTOR_FIELD_MAGIC = b'BM25VX1\0'
VECTOR_FIELD_VERSION = 1
VECTOR_FIELD_HEADER_FORMAT = '<8sIIIIQQ24s'
VECTOR_FIELD_HEADER_BYTES = struct.calcsize(VECTOR_FIELD_HEADER_FORMAT)
FULL_VECTOR_MAGIC = b'BM25VV1\0'
FULL_VECTOR_VERSION = 1
FULL_VECTOR_DTYPE_FLOAT32 = 4
FULL_VECTOR_METRIC_L2 = 1
FULL_VECTOR_METRIC_NAMES = {FULL_VECTOR_METRIC_L2: 'l2'}
FULL_VECTOR_HEADER_FORMAT = '<8sIIIIIIQQQQ24s'
FULL_VECTOR_HEADER_BYTES = struct.calcsize(FULL_VECTOR_HEADER_FORMAT)
HEAP_TID_MAP_MAGIC = b'BM25VI1\0'
HEAP_TID_MAP_VERSION = 1
HEAP_TID_MAP_HEADER_FORMAT = '<8sIIIIQQQ24s'
HEAP_TID_MAP_RECORD_FORMAT = '<IHH'
HEAP_TID_MAP_HEADER_BYTES = struct.calcsize(HEAP_TID_MAP_HEADER_FORMAT)
HEAP_TID_MAP_RECORD_BYTES = struct.calcsize(HEAP_TID_MAP_RECORD_FORMAT)
HEAP_TID_MAP_RECORD_VALID = 1
SECTION_DIRECTORY_MAGIC = b'BM25VD1\0'
SECTION_DIRECTORY_VERSION = 1
SECTION_DIRECTORY_HEADER_FORMAT = '<8sIIIIQQ24s'
SECTION_DIRECTORY_RECORD_FORMAT = '<8sQQQ'
SECTION_DIRECTORY_HEADER_BYTES = struct.calcsize(
    SECTION_DIRECTORY_HEADER_FORMAT
)
SECTION_DIRECTORY_RECORD_BYTES = struct.calcsize(
    SECTION_DIRECTORY_RECORD_FORMAT
)
SCORE_TABLE_MAGIC = b'BM25VS1\0'
SCORE_TABLE_VERSION = 1
SCORE_TABLE_HEADER_FORMAT = '<8sIIQQQ24s'
SCORE_TABLE_HEADER_BYTES = struct.calcsize(SCORE_TABLE_HEADER_FORMAT)


@dataclass(frozen=True)
class HivfMetadataHeader:
    magic: bytes
    version: int
    header_bytes: int
    node_bytes: int
    node_count: int
    child_count: int
    leaf_row_count: int
    dimensions: int
    root_node_id: int
    nodes_offset: int
    child_ids_offset: int
    leaf_rows_offset: int
    centroids_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            HIVF_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.node_bytes,
            self.node_count,
            self.child_count,
            self.leaf_row_count,
            self.dimensions,
            self.root_node_id,
            self.nodes_offset,
            self.child_ids_offset,
            self.leaf_rows_offset,
            self.centroids_offset,
            self.total_bytes,
            self.reserved,
        )

    @property
    def flags(self) -> int:
        if len(self.reserved) < 4:
            return 0
        return struct.unpack('<I', self.reserved[:4])[0]

    @property
    def pivot_count(self) -> int:
        if len(self.reserved) < 8:
            return 0
        return struct.unpack('<I', self.reserved[4:8])[0]

    @property
    def leaf_contiguous(self) -> bool:
        return (self.flags & HIVF_METADATA_FLAG_LEAF_CONTIGUOUS) != 0

    @property
    def has_quantized_boxes(self) -> bool:
        return (self.flags & HIVF_METADATA_FLAG_QUANTIZED_BOXES) != 0

    @property
    def has_pivot_ranges(self) -> bool:
        return (self.flags & HIVF_METADATA_FLAG_PIVOT_RANGES) != 0

    @property
    def has_vector_cover_balls(self) -> bool:
        return (self.flags & HIVF_METADATA_FLAG_VECTOR_COVER_BALLS) != 0

    @property
    def has_vector_subspace_cover_balls(self) -> bool:
        return (
            self.flags & HIVF_METADATA_FLAG_VECTOR_SUBSPACE_COVER_BALLS
        ) != 0

    @property
    def vector_cover_ball_count(self) -> int:
        if len(self.reserved) < 12:
            return 0
        return struct.unpack('<I', self.reserved[8:12])[0]

    @property
    def vector_cover_ball_bits(self) -> int:
        if len(self.reserved) < 16:
            return 0
        return struct.unpack('<I', self.reserved[12:16])[0]

    @property
    def vector_subspace_cover_ball_count(self) -> int:
        if len(self.reserved) < 20:
            return 0
        return struct.unpack('<I', self.reserved[16:20])[0]

    @property
    def vector_subspace_cover_count(self) -> int:
        if len(self.reserved) < 24:
            return 0
        return struct.unpack('<I', self.reserved[20:24])[0]

    def to_dict(self) -> dict[str, int | str | bool]:
        has_cover = (
            self.has_vector_cover_balls or
            self.has_vector_subspace_cover_balls
        )
        centroid_bytes = self.node_count * self.dimensions * 4
        qbox_bytes = (
            (self.node_count * self.dimensions * 2) +
            (self.node_count * 4)
            if self.has_quantized_boxes else 0
        )
        pivot_offset = self.centroids_offset + centroid_bytes + qbox_bytes
        pivot_bytes = self.pivot_count * self.dimensions * 4
        pivot_range_bytes = (
            self.node_count * self.pivot_count * 8
            if self.has_pivot_ranges else 0
        )
        cover_codebook_offset = pivot_offset + pivot_bytes + pivot_range_bytes
        cover_codebook_bytes = (
            self.dimensions * 8 if has_cover else 0
        )
        cover_code_width = (
            self.vector_cover_ball_bits // 8
            if has_cover else 0
        )
        cover_codes_offset = cover_codebook_offset + cover_codebook_bytes
        if self.has_vector_cover_balls:
            cover_codes_bytes = (
                self.node_count *
                self.vector_cover_ball_count *
                self.dimensions *
                cover_code_width
            )
        elif self.has_vector_subspace_cover_balls:
            cover_codes_bytes = (
                self.node_count *
                self.vector_subspace_cover_ball_count *
                self.dimensions *
                cover_code_width
            )
        else:
            cover_codes_bytes = 0
        cover_radii_offset = cover_codes_offset + cover_codes_bytes
        if self.has_vector_cover_balls:
            cover_radii_bytes = self.node_count * self.vector_cover_ball_count * 4
        elif self.has_vector_subspace_cover_balls:
            cover_radii_bytes = (
                self.node_count *
                self.vector_subspace_cover_count *
                self.vector_subspace_cover_ball_count *
                4
            )
        else:
            cover_radii_bytes = 0
        return {
            'format': 'bm25v_hivf_metadata_v1',
            'version': self.version,
            'flags': self.flags,
            'leaf_contiguous': self.leaf_contiguous,
            'has_quantized_boxes': self.has_quantized_boxes,
            'has_pivot_ranges': self.has_pivot_ranges,
            'has_vector_cover_balls': self.has_vector_cover_balls,
            'has_vector_subspace_cover_balls': (
                self.has_vector_subspace_cover_balls
            ),
            'pivot_count': self.pivot_count,
            'vector_cover_ball_count': self.vector_cover_ball_count,
            'vector_cover_ball_bits': self.vector_cover_ball_bits,
            'vector_subspace_cover_ball_count': (
                self.vector_subspace_cover_ball_count
            ),
            'vector_subspace_cover_count': self.vector_subspace_cover_count,
            'header_bytes': self.header_bytes,
            'node_bytes': self.node_bytes,
            'node_count': self.node_count,
            'child_count': self.child_count,
            'leaf_row_count': self.leaf_row_count,
            'dimensions': self.dimensions,
            'root_node_id': self.root_node_id,
            'nodes_offset': self.nodes_offset,
            'child_ids_offset': self.child_ids_offset,
            'leaf_rows_offset': self.leaf_rows_offset,
            'centroids_offset': self.centroids_offset,
            'centroids_bytes': centroid_bytes,
            'quantized_boxes_offset': self.centroids_offset + centroid_bytes,
            'quantized_boxes_bytes': qbox_bytes,
            'pivots_offset': pivot_offset,
            'pivots_bytes': pivot_bytes,
            'pivot_ranges_offset': pivot_offset + pivot_bytes,
            'pivot_ranges_bytes': pivot_range_bytes,
            'vector_cover_codebook_offset': cover_codebook_offset,
            'vector_cover_codebook_bytes': cover_codebook_bytes,
            'vector_cover_codes_offset': cover_codes_offset,
            'vector_cover_codes_bytes': cover_codes_bytes,
            'vector_cover_radii_offset': cover_radii_offset,
            'vector_cover_radii_bytes': cover_radii_bytes,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class HivfMetadataNode:
    node_id: int
    depth: int
    child_offset: int
    child_count: int
    leaf_row_offset: int
    leaf_row_count: int
    radius: float
    flags: int

    def pack(self) -> bytes:
        return struct.pack(
            HIVF_NODE_FORMAT,
            self.node_id,
            self.depth,
            self.child_offset,
            self.child_count,
            self.leaf_row_offset,
            self.leaf_row_count,
            self.radius,
            self.flags,
        )


@dataclass(frozen=True)
class ShardForestHeader:
    magic: bytes
    version: int
    header_bytes: int
    shard_record_bytes: int
    shard_count: int
    base_records: int
    shard_records_offset: int
    labels_offset: int
    labels_bytes: int
    hivf_blobs_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            SHARD_FOREST_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.shard_record_bytes,
            self.shard_count,
            self.base_records,
            self.shard_records_offset,
            self.labels_offset,
            self.labels_bytes,
            self.hivf_blobs_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_shard_forest_metadata_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'shard_record_bytes': self.shard_record_bytes,
            'shard_count': self.shard_count,
            'base_records': self.base_records,
            'shard_records_offset': self.shard_records_offset,
            'labels_offset': self.labels_offset,
            'labels_bytes': self.labels_bytes,
            'layout_metadata_offset': self.layout_metadata_offset,
            'layout_metadata_bytes': self.layout_metadata_bytes,
            'metadata_extension_offset': self.metadata_extension_offset,
            'lexical_upper_metadata_offset': (
                self.lexical_upper_metadata_offset
            ),
            'hivf_blobs_offset': self.hivf_blobs_offset,
            'total_bytes': self.total_bytes,
        }

    @property
    def layout_metadata_offset(self) -> int:
        if len(self.reserved) < 8:
            return 0
        return struct.unpack('<Q', self.reserved[:8])[0]

    @property
    def layout_metadata_bytes(self) -> int:
        if len(self.reserved) < 16:
            return 0
        return struct.unpack('<Q', self.reserved[8:16])[0]

    @property
    def has_layout_metadata(self) -> bool:
        return self.layout_metadata_bytes > 0

    @property
    def lexical_upper_metadata_offset(self) -> int:
        return self.metadata_extension_offset

    @property
    def metadata_extension_offset(self) -> int:
        if len(self.reserved) < 24:
            return 0
        return struct.unpack('<Q', self.reserved[16:24])[0]

    @property
    def has_lexical_upper_metadata(self) -> bool:
        return self.lexical_upper_metadata_offset > 0


@dataclass(frozen=True)
class SectionDirectoryHeader:
    magic: bytes
    version: int
    header_bytes: int
    section_record_bytes: int
    section_count: int
    section_records_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            SECTION_DIRECTORY_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.section_record_bytes,
            self.section_count,
            self.section_records_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_section_directory_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'section_record_bytes': self.section_record_bytes,
            'section_count': self.section_count,
            'section_records_offset': self.section_records_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class SectionDirectoryRecord:
    tag: bytes
    section_offset: int
    section_bytes: int
    flags: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            SECTION_DIRECTORY_RECORD_FORMAT,
            self.tag,
            self.section_offset,
            self.section_bytes,
            self.flags,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'tag': self.tag.rstrip(b'\0').decode('ascii'),
            'section_offset': self.section_offset,
            'section_bytes': self.section_bytes,
            'flags': self.flags,
        }


@dataclass(frozen=True)
class HeapTidMapHeader:
    magic: bytes
    version: int
    header_bytes: int
    record_bytes: int
    flags: int
    record_count: int
    records_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            HEAP_TID_MAP_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.record_bytes,
            self.flags,
            self.record_count,
            self.records_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_heap_tid_map_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'record_bytes': self.record_bytes,
            'flags': self.flags,
            'record_count': self.record_count,
            'records_offset': self.records_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class HeapTidMapRecord:
    block_number: int
    offset_number: int
    flags: int = HEAP_TID_MAP_RECORD_VALID

    def pack(self) -> bytes:
        return struct.pack(
            HEAP_TID_MAP_RECORD_FORMAT,
            self.block_number,
            self.offset_number,
            self.flags,
        )

    def to_dict(self) -> dict[str, int | bool | str]:
        valid = (self.flags & HEAP_TID_MAP_RECORD_VALID) != 0
        return {
            'block_number': self.block_number,
            'offset_number': self.offset_number,
            'flags': self.flags,
            'valid': valid,
            'ctid': f'({self.block_number},{self.offset_number})'
            if valid else '',
        }


@dataclass(frozen=True)
class ShardForestRecord:
    label_offset: int
    label_bytes: int
    row_start: int
    row_count: int
    hivf_offset: int
    hivf_bytes: int
    node_count: int
    leaf_count: int

    def pack(self) -> bytes:
        return struct.pack(
            SHARD_FOREST_RECORD_FORMAT,
            self.label_offset,
            self.label_bytes,
            self.row_start,
            self.row_count,
            self.hivf_offset,
            self.hivf_bytes,
            self.node_count,
            self.leaf_count,
        )

    def to_dict(self, label: str) -> dict[str, int | str]:
        return {
            'label': label,
            'row_start': self.row_start,
            'row_count': self.row_count,
            'hivf_bytes': self.hivf_bytes,
            'node_count': self.node_count,
            'leaf_count': self.leaf_count,
        }


@dataclass(frozen=True)
class LexicalUpperHeader:
    magic: bytes
    version: int
    header_bytes: int
    field_term_record_bytes: int
    posting_record_bytes: int
    field_term_count: int
    posting_count: int
    field_term_records_offset: int
    labels_offset: int
    labels_bytes: int
    postings_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            LEXICAL_UPPER_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.field_term_record_bytes,
            self.posting_record_bytes,
            self.field_term_count,
            self.posting_count,
            self.field_term_records_offset,
            self.labels_offset,
            self.labels_bytes,
            self.postings_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_lexical_upper_metadata_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'field_term_record_bytes': self.field_term_record_bytes,
            'posting_record_bytes': self.posting_record_bytes,
            'field_term_count': self.field_term_count,
            'posting_count': self.posting_count,
            'field_term_records_offset': self.field_term_records_offset,
            'labels_offset': self.labels_offset,
            'labels_bytes': self.labels_bytes,
            'postings_offset': self.postings_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class LexicalUpperFieldTermRecord:
    label_offset: int
    label_bytes: int
    posting_offset: int
    posting_count: int

    def pack(self) -> bytes:
        return struct.pack(
            LEXICAL_UPPER_FIELD_TERM_FORMAT,
            self.label_offset,
            self.label_bytes,
            self.posting_offset,
            self.posting_count,
        )

    def to_dict(self, label: str) -> dict[str, int | str]:
        return {
            'label': label,
            'posting_offset': self.posting_offset,
            'posting_count': self.posting_count,
        }


@dataclass(frozen=True)
class LexicalRowHeader:
    magic: bytes
    version: int
    header_bytes: int
    field_term_record_bytes: int
    posting_record_bytes: int
    field_term_count: int
    posting_count: int
    field_term_records_offset: int
    labels_offset: int
    labels_bytes: int
    postings_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            LEXICAL_ROW_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.field_term_record_bytes,
            self.posting_record_bytes,
            self.field_term_count,
            self.posting_count,
            self.field_term_records_offset,
            self.labels_offset,
            self.labels_bytes,
            self.postings_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_lexical_row_metadata_v2',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'field_term_record_bytes': self.field_term_record_bytes,
            'posting_record_bytes': self.posting_record_bytes,
            'field_term_count': self.field_term_count,
            'posting_count': self.posting_count,
            'field_term_records_offset': self.field_term_records_offset,
            'labels_offset': self.labels_offset,
            'labels_bytes': self.labels_bytes,
            'postings_offset': self.postings_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class LexicalRowBlockHeader:
    magic: bytes
    version: int
    header_bytes: int
    label_record_bytes: int
    block_ref_bytes: int
    block_rows: int
    label_count: int
    block_ref_count: int
    label_records_offset: int
    labels_offset: int
    labels_bytes: int
    block_refs_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            LEXICAL_ROW_BLOCK_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.label_record_bytes,
            self.block_ref_bytes,
            self.block_rows,
            self.label_count,
            self.block_ref_count,
            self.label_records_offset,
            self.labels_offset,
            self.labels_bytes,
            self.block_refs_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_lexical_row_block_upper_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'label_record_bytes': self.label_record_bytes,
            'block_ref_bytes': self.block_ref_bytes,
            'block_rows': self.block_rows,
            'label_count': self.label_count,
            'block_ref_count': self.block_ref_count,
            'label_records_offset': self.label_records_offset,
            'labels_offset': self.labels_offset,
            'labels_bytes': self.labels_bytes,
            'block_refs_offset': self.block_refs_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class LexicalRowBlockLabelRecord:
    label_offset: int
    label_bytes: int
    block_ref_offset: int
    block_ref_count: int

    def pack(self) -> bytes:
        return struct.pack(
            LEXICAL_ROW_BLOCK_LABEL_FORMAT,
            self.label_offset,
            self.label_bytes,
            self.block_ref_offset,
            self.block_ref_count,
        )


@dataclass(frozen=True)
class LexicalRowBlockRef:
    block_id: int
    upper: float

    def pack(self) -> bytes:
        return struct.pack(
            LEXICAL_ROW_BLOCK_REF_FORMAT,
            self.block_id,
            self.upper,
        )


@dataclass(frozen=True)
class FieldTermBlockHeader:
    magic: bytes
    version: int
    header_bytes: int
    layout_record_bytes: int
    label_record_bytes: int
    block_ref_bytes: int
    layout_count: int
    label_record_count: int
    block_ref_count: int
    layout_records_offset: int
    label_records_offset: int
    labels_offset: int
    labels_bytes: int
    block_refs_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            FIELD_TERM_BLOCK_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.layout_record_bytes,
            self.label_record_bytes,
            self.block_ref_bytes,
            self.layout_count,
            self.label_record_count,
            self.block_ref_count,
            self.layout_records_offset,
            self.label_records_offset,
            self.labels_offset,
            self.labels_bytes,
            self.block_refs_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_field_term_block_directory_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'layout_record_bytes': self.layout_record_bytes,
            'label_record_bytes': self.label_record_bytes,
            'block_ref_bytes': self.block_ref_bytes,
            'layout_count': self.layout_count,
            'label_record_count': self.label_record_count,
            'block_ref_count': self.block_ref_count,
            'layout_records_offset': self.layout_records_offset,
            'label_records_offset': self.label_records_offset,
            'labels_offset': self.labels_offset,
            'labels_bytes': self.labels_bytes,
            'block_refs_offset': self.block_refs_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class FieldTermBlockLayoutRecord:
    block_rows: int
    label_record_offset: int
    label_record_count: int
    block_ref_count: int

    def pack(self) -> bytes:
        return struct.pack(
            FIELD_TERM_BLOCK_LAYOUT_FORMAT,
            self.block_rows,
            self.label_record_offset,
            self.label_record_count,
            self.block_ref_count,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            'block_rows': self.block_rows,
            'label_record_offset': self.label_record_offset,
            'label_record_count': self.label_record_count,
            'block_ref_count': self.block_ref_count,
        }


@dataclass(frozen=True)
class FieldTermBlockLabelRecord:
    label_offset: int
    label_bytes: int
    block_ref_offset: int
    block_ref_count: int

    def pack(self) -> bytes:
        return struct.pack(
            FIELD_TERM_BLOCK_LABEL_FORMAT,
            self.label_offset,
            self.label_bytes,
            self.block_ref_offset,
            self.block_ref_count,
        )


@dataclass(frozen=True)
class FieldTermBlockRef:
    block_id: int
    row_bitmap: int

    def pack(self) -> bytes:
        return struct.pack(
            FIELD_TERM_BLOCK_REF_FORMAT,
            self.block_id,
            self.row_bitmap,
        )


@dataclass(frozen=True)
class FieldTermBlockStreamHeader:
    magic: bytes
    version: int
    header_bytes: int
    label_record_bytes: int
    block_rows: int
    label_count: int
    block_ref_count: int
    label_records_offset: int
    labels_offset: int
    labels_bytes: int
    streams_offset: int
    streams_bytes: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            FIELD_TERM_BLOCK_STREAM_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.label_record_bytes,
            self.block_rows,
            self.label_count,
            self.block_ref_count,
            self.label_records_offset,
            self.labels_offset,
            self.labels_bytes,
            self.streams_offset,
            self.streams_bytes,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_field_term_block_stream_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'label_record_bytes': self.label_record_bytes,
            'block_rows': self.block_rows,
            'label_count': self.label_count,
            'block_ref_count': self.block_ref_count,
            'label_records_offset': self.label_records_offset,
            'labels_offset': self.labels_offset,
            'labels_bytes': self.labels_bytes,
            'streams_offset': self.streams_offset,
            'streams_bytes': self.streams_bytes,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class FieldTermBlockStreamLabelRecord:
    label_offset: int
    label_bytes: int
    stream_offset: int
    stream_bytes: int
    block_ref_count: int

    def pack(self) -> bytes:
        return struct.pack(
            FIELD_TERM_BLOCK_STREAM_LABEL_FORMAT,
            self.label_offset,
            self.label_bytes,
            self.stream_offset,
            self.stream_bytes,
            self.block_ref_count,
        )

    def to_dict(self, label: str) -> dict[str, int | str]:
        return {
            'label': label,
            'label_offset': self.label_offset,
            'label_bytes': self.label_bytes,
            'stream_offset': self.stream_offset,
            'stream_bytes': self.stream_bytes,
            'block_ref_count': self.block_ref_count,
        }


@dataclass(frozen=True)
class TailCompactHeader:
    magic: bytes
    version: int
    header_bytes: int
    label_record_bytes: int
    block_ref_bytes: int
    block_rows: int
    reserved32: int
    label_count: int
    block_ref_count: int
    row_ref_count: int
    label_records_offset: int
    labels_offset: int
    labels_bytes: int
    block_refs_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_COMPACT_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.label_record_bytes,
            self.block_ref_bytes,
            self.block_rows,
            self.reserved32,
            self.label_count,
            self.block_ref_count,
            self.row_ref_count,
            self.label_records_offset,
            self.labels_offset,
            self.labels_bytes,
            self.block_refs_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_tail_compact_source_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'label_record_bytes': self.label_record_bytes,
            'block_ref_bytes': self.block_ref_bytes,
            'block_rows': self.block_rows,
            'reserved32': self.reserved32,
            'label_count': self.label_count,
            'block_ref_count': self.block_ref_count,
            'row_ref_count': self.row_ref_count,
            'label_records_offset': self.label_records_offset,
            'labels_offset': self.labels_offset,
            'labels_bytes': self.labels_bytes,
            'block_refs_offset': self.block_refs_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class TailCompactLabelRecord:
    label_offset: int
    label_bytes: int
    block_ref_offset: int
    block_ref_count: int

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_COMPACT_LABEL_FORMAT,
            self.label_offset,
            self.label_bytes,
            self.block_ref_offset,
            self.block_ref_count,
        )

    def to_dict(self, label: str) -> dict[str, int | str]:
        return {
            'label': label,
            'label_offset': self.label_offset,
            'label_bytes': self.label_bytes,
            'block_ref_offset': self.block_ref_offset,
            'block_ref_count': self.block_ref_count,
        }


@dataclass(frozen=True)
class TailCompactBlockRef:
    block_id: int
    row_bitmap: int
    lexical_upper_max: float
    reserved32: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_COMPACT_BLOCK_REF_FORMAT,
            self.block_id,
            self.row_bitmap,
            self.lexical_upper_max,
            self.reserved32,
        )


@dataclass(frozen=True)
class TailAwareProofHeader:
    magic: bytes
    version: int
    header_bytes: int
    block_record_bytes: int
    proof_payload_bytes: int
    block_rows: int
    reserved32: int
    row_count: int
    proof_row_count: int
    block_count: int
    block_records_offset: int
    proof_payload_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_AWARE_PROOF_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.block_record_bytes,
            self.proof_payload_bytes,
            self.block_rows,
            self.reserved32,
            self.row_count,
            self.proof_row_count,
            self.block_count,
            self.block_records_offset,
            self.proof_payload_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_tail_aware_proof_source_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'block_record_bytes': self.block_record_bytes,
            'proof_payload_bytes': self.proof_payload_bytes,
            'block_rows': self.block_rows,
            'reserved32': self.reserved32,
            'row_count': self.row_count,
            'proof_row_count': self.proof_row_count,
            'block_count': self.block_count,
            'block_records_offset': self.block_records_offset,
            'proof_payload_offset': self.proof_payload_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class TailAwareProofBlockRecord:
    block_id: int
    row_start: int
    row_count: int
    lexical_upper_max: float
    flags: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_AWARE_PROOF_BLOCK_FORMAT,
            self.block_id,
            self.row_start,
            self.row_count,
            self.lexical_upper_max,
            self.flags,
        )

    def to_dict(self) -> dict[str, int | float]:
        return {
            'block_id': self.block_id,
            'row_start': self.row_start,
            'row_count': self.row_count,
            'lexical_upper_max': self.lexical_upper_max,
            'flags': self.flags,
        }


@dataclass(frozen=True)
class TailAwareProofRow:
    row_id: int
    lexical_upper: float
    flags: int

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_AWARE_PROOF_ROW_FORMAT,
            self.row_id,
            self.lexical_upper,
            self.flags,
        )

    def to_dict(self) -> dict[str, int | float]:
        return {
            'row_id': self.row_id,
            'lexical_upper': self.lexical_upper,
            'flags': self.flags,
        }


@dataclass(frozen=True)
class TailVectorUpperHeader:
    magic: bytes
    version: int
    header_bytes: int
    row_record_bytes: int
    row_header_bytes: int
    code_bytes_per_record: int
    dimensions: int
    reserved32: int
    row_count: int
    record_count: int
    records_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_VECTOR_UPPER_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.row_record_bytes,
            self.row_header_bytes,
            self.code_bytes_per_record,
            self.dimensions,
            self.reserved32,
            self.row_count,
            self.record_count,
            self.records_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_tail_vector_upper_input_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'row_record_bytes': self.row_record_bytes,
            'row_header_bytes': self.row_header_bytes,
            'code_bytes_per_record': self.code_bytes_per_record,
            'dimensions': self.dimensions,
            'reserved32': self.reserved32,
            'row_count': self.row_count,
            'record_count': self.record_count,
            'records_offset': self.records_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class TailVectorUpperGatherHeader:
    magic: bytes
    version: int
    header_bytes: int
    row_record_bytes: int
    row_header_bytes: int
    code_bytes_per_record: int
    dimensions: int
    map_slot_bytes: int
    row_count: int
    record_count: int
    row_to_slot_offset: int
    records_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_VECTOR_UPPER_GATHER_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.row_record_bytes,
            self.row_header_bytes,
            self.code_bytes_per_record,
            self.dimensions,
            self.map_slot_bytes,
            self.row_count,
            self.record_count,
            self.row_to_slot_offset,
            self.records_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_tail_vector_upper_gather_v2',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'row_record_bytes': self.row_record_bytes,
            'row_header_bytes': self.row_header_bytes,
            'code_bytes_per_record': self.code_bytes_per_record,
            'dimensions': self.dimensions,
            'map_slot_bytes': self.map_slot_bytes,
            'row_count': self.row_count,
            'record_count': self.record_count,
            'row_to_slot_offset': self.row_to_slot_offset,
            'records_offset': self.records_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class TailVectorUpperActiveGatherHeader:
    magic: bytes
    version: int
    header_bytes: int
    row_record_bytes: int
    row_header_bytes: int
    code_bytes_per_record: int
    dimensions: int
    reserved32: int
    row_count: int
    record_count: int
    records_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.row_record_bytes,
            self.row_header_bytes,
            self.code_bytes_per_record,
            self.dimensions,
            self.reserved32,
            self.row_count,
            self.record_count,
            self.records_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str | float]:
        active_ratio = (
            self.record_count / self.row_count if self.row_count else 0.0
        )
        return {
            'format': 'bm25v_tail_vector_upper_active_gather_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'row_record_bytes': self.row_record_bytes,
            'row_header_bytes': self.row_header_bytes,
            'code_bytes_per_record': self.code_bytes_per_record,
            'dimensions': self.dimensions,
            'reserved32': self.reserved32,
            'row_count': self.row_count,
            'record_count': self.record_count,
            'active_row_ratio': active_ratio,
            'records_offset': self.records_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class TailVectorUpperCompactProofHeader:
    magic: bytes
    version: int
    header_bytes: int
    row_record_bytes: int
    row_header_bytes: int
    code_bytes_per_record: int
    dimensions: int
    reserved32: int
    row_count: int
    record_count: int
    records_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.row_record_bytes,
            self.row_header_bytes,
            self.code_bytes_per_record,
            self.dimensions,
            self.reserved32,
            self.row_count,
            self.record_count,
            self.records_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str | float]:
        active_ratio = (
            self.record_count / self.row_count if self.row_count else 0.0
        )
        return {
            'format': 'bm25v_tail_vector_upper_compact_proof_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'row_record_bytes': self.row_record_bytes,
            'row_header_bytes': self.row_header_bytes,
            'code_bytes_per_record': self.code_bytes_per_record,
            'dimensions': self.dimensions,
            'reserved32': self.reserved32,
            'row_count': self.row_count,
            'record_count': self.record_count,
            'compact_row_ratio': active_ratio,
            'records_offset': self.records_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class TailVectorUpperRow:
    row_id: int
    error: float
    flags: int
    code: bytes

    def pack(self) -> bytes:
        return (
            struct.pack(
                TAIL_VECTOR_UPPER_ROW_HEADER_FORMAT,
                self.row_id,
                self.error,
                self.flags,
            ) +
            self.code
        )

    def to_dict(self, include_code: bool = False) -> dict[str, int | float | str]:
        payload: dict[str, int | float | str] = {
            'row_id': self.row_id,
            'error': self.error,
            'flags': self.flags,
            'code_bytes': len(self.code),
        }
        if include_code:
            payload['code_hex'] = self.code.hex()
        return payload


@dataclass(frozen=True)
class VectorPqHeader:
    magic: bytes
    version: int
    header_bytes: int
    dimensions: int
    subvector_count: int
    centroid_count: int
    code_dtype_bytes: int
    metric: int
    reserved32: int
    row_count: int
    codebook_offset: int
    codebook_bytes: int
    codes_offset: int
    codes_bytes: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            VECTOR_PQ_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.dimensions,
            self.subvector_count,
            self.centroid_count,
            self.code_dtype_bytes,
            self.metric,
            self.reserved32,
            self.row_count,
            self.codebook_offset,
            self.codebook_bytes,
            self.codes_offset,
            self.codes_bytes,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_vector_pq_metadata_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'dimensions': self.dimensions,
            'subvector_count': self.subvector_count,
            'centroid_count': self.centroid_count,
            'code_dtype_bytes': self.code_dtype_bytes,
            'metric': VECTOR_PQ_METRIC_NAMES.get(self.metric, 'unknown'),
            'row_count': self.row_count,
            'codebook_offset': self.codebook_offset,
            'codebook_bytes': self.codebook_bytes,
            'codes_offset': self.codes_offset,
            'codes_bytes': self.codes_bytes,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class VectorRqAffineHeader:
    magic: bytes
    version: int
    header_bytes: int
    dimensions: int
    code_dtype_bytes: int
    scalar_dtype_bytes: int
    metric: int
    reserved32: int
    row_count: int
    mins_offset: int
    mins_bytes: int
    scales_offset: int
    scales_bytes: int
    errors_offset: int
    errors_bytes: int
    codes_offset: int
    codes_bytes: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            VECTOR_RQ_AFFINE_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.dimensions,
            self.code_dtype_bytes,
            self.scalar_dtype_bytes,
            self.metric,
            self.reserved32,
            self.row_count,
            self.mins_offset,
            self.mins_bytes,
            self.scales_offset,
            self.scales_bytes,
            self.errors_offset,
            self.errors_bytes,
            self.codes_offset,
            self.codes_bytes,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_vector_rq_affine_metadata_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'dimensions': self.dimensions,
            'code_dtype_bytes': self.code_dtype_bytes,
            'scalar_dtype_bytes': self.scalar_dtype_bytes,
            'metric': VECTOR_RQ_AFFINE_METRIC_NAMES.get(
                self.metric,
                'unknown',
            ),
            'row_count': self.row_count,
            'mins_offset': self.mins_offset,
            'mins_bytes': self.mins_bytes,
            'scales_offset': self.scales_offset,
            'scales_bytes': self.scales_bytes,
            'errors_offset': self.errors_offset,
            'errors_bytes': self.errors_bytes,
            'codes_offset': self.codes_offset,
            'codes_bytes': self.codes_bytes,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class VectorAffineQuantHeader:
    magic: bytes
    version: int
    header_bytes: int
    dimensions: int
    code_bits: int
    scalar_dtype_bytes: int
    metric: int
    reserved32: int
    row_count: int
    mins_offset: int
    mins_bytes: int
    scales_offset: int
    scales_bytes: int
    errors_offset: int
    errors_bytes: int
    codes_offset: int
    codes_bytes: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            VECTOR_AFFINE_QUANT_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.dimensions,
            self.code_bits,
            self.scalar_dtype_bytes,
            self.metric,
            self.reserved32,
            self.row_count,
            self.mins_offset,
            self.mins_bytes,
            self.scales_offset,
            self.scales_bytes,
            self.errors_offset,
            self.errors_bytes,
            self.codes_offset,
            self.codes_bytes,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_vector_affine_quant_metadata_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'dimensions': self.dimensions,
            'code_bits': self.code_bits,
            'scalar_dtype_bytes': self.scalar_dtype_bytes,
            'metric': VECTOR_AFFINE_QUANT_METRIC_NAMES.get(
                self.metric,
                'unknown',
            ),
            'row_count': self.row_count,
            'mins_offset': self.mins_offset,
            'mins_bytes': self.mins_bytes,
            'scales_offset': self.scales_offset,
            'scales_bytes': self.scales_bytes,
            'errors_offset': self.errors_offset,
            'errors_bytes': self.errors_bytes,
            'codes_offset': self.codes_offset,
            'codes_bytes': self.codes_bytes,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class VectorFieldHeader:
    magic: bytes
    version: int
    header_bytes: int
    field_count: int
    reserved32: int
    payload_offset: int
    payload_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            VECTOR_FIELD_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.field_count,
            self.reserved32,
            self.payload_offset,
            self.payload_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_vector_field_metadata_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'field_count': self.field_count,
            'payload_offset': self.payload_offset,
            'payload_bytes': self.payload_bytes,
        }


@dataclass(frozen=True)
class FullVectorHeader:
    magic: bytes
    version: int
    header_bytes: int
    dimensions: int
    dtype_bytes: int
    metric: int
    reserved32: int
    row_count: int
    vectors_offset: int
    vectors_bytes: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            FULL_VECTOR_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.dimensions,
            self.dtype_bytes,
            self.metric,
            self.reserved32,
            self.row_count,
            self.vectors_offset,
            self.vectors_bytes,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_full_vector_payload_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'dimensions': self.dimensions,
            'dtype_bytes': self.dtype_bytes,
            'metric': FULL_VECTOR_METRIC_NAMES.get(self.metric, 'unknown'),
            'row_count': self.row_count,
            'vectors_offset': self.vectors_offset,
            'vectors_bytes': self.vectors_bytes,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class ScoreTableHeader:
    magic: bytes
    version: int
    header_bytes: int
    score_count: int
    scores_offset: int
    total_bytes: int
    reserved: bytes = b'\0' * 24

    def pack(self) -> bytes:
        return struct.pack(
            SCORE_TABLE_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.score_count,
            self.scores_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'format': 'bm25v_score_table_v1',
            'version': self.version,
            'header_bytes': self.header_bytes,
            'score_count': self.score_count,
            'scores_offset': self.scores_offset,
            'total_bytes': self.total_bytes,
        }


@dataclass(frozen=True)
class SegmentHeader:
    magic: bytes
    version: int
    header_bytes: int
    flags: int
    levels: int
    dimensions: int
    code_bytes_per_record: int
    full_vector_bytes_per_record: int
    reserved32: int
    generation_id: int
    base_records: int
    mins_offset: int
    steps_offset: int
    errors_offset: int
    doc_ids_offset: int
    codes_offset: int
    total_bytes: int
    reserved: bytes = SEGMENT_RESERVED_BYTES

    @property
    def block_size(self) -> int:
        return self.reserved32

    @property
    def block_metadata_offset(self) -> int:
        return struct.unpack(SEGMENT_BLOCK_METADATA_FORMAT, self.reserved)[0]

    @property
    def block_count(self) -> int:
        return struct.unpack(SEGMENT_BLOCK_METADATA_FORMAT, self.reserved)[1]

    @property
    def block_metadata_bytes(self) -> int:
        return struct.unpack(SEGMENT_BLOCK_METADATA_FORMAT, self.reserved)[2]

    @property
    def has_block_metadata(self) -> bool:
        return (
            self.block_size > 0 or
            self.block_metadata_offset > 0 or
            self.block_count > 0 or
            self.block_metadata_bytes > 0
        )

    @property
    def has_hivf_metadata(self) -> bool:
        return (self.flags & SEGMENT_FLAG_HIVF_METADATA) != 0

    @property
    def has_shard_forest_metadata(self) -> bool:
        return (self.flags & SEGMENT_FLAG_SHARD_FOREST_METADATA) != 0

    @property
    def codes_end_offset(self) -> int:
        return (
            self.codes_offset +
            self.base_records * self.code_bytes_per_record
        )

    @property
    def segment_metadata_offset(self) -> int:
        if not (self.has_hivf_metadata or self.has_shard_forest_metadata):
            return 0
        if self.block_metadata_bytes > 0:
            return self.block_metadata_offset + self.block_metadata_bytes
        return self.codes_end_offset

    @property
    def segment_metadata_bytes(self) -> int:
        if not (self.has_hivf_metadata or self.has_shard_forest_metadata):
            return 0
        return self.total_bytes - self.segment_metadata_offset

    @property
    def hivf_metadata_offset(self) -> int:
        return self.segment_metadata_offset if self.has_hivf_metadata else 0

    @property
    def hivf_metadata_bytes(self) -> int:
        return self.segment_metadata_bytes if self.has_hivf_metadata else 0

    @property
    def shard_forest_metadata_offset(self) -> int:
        return (
            self.segment_metadata_offset
            if self.has_shard_forest_metadata else 0
        )

    @property
    def shard_forest_metadata_bytes(self) -> int:
        return (
            self.segment_metadata_bytes
            if self.has_shard_forest_metadata else 0
        )

    def pack(self) -> bytes:
        return struct.pack(
            SEGMENT_HEADER_FORMAT,
            self.magic,
            self.version,
            self.header_bytes,
            self.flags,
            self.levels,
            self.dimensions,
            self.code_bytes_per_record,
            self.full_vector_bytes_per_record,
            self.reserved32,
            self.generation_id,
            self.base_records,
            self.mins_offset,
            self.steps_offset,
            self.errors_offset,
            self.doc_ids_offset,
            self.codes_offset,
            self.total_bytes,
            self.reserved,
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            'header_bytes': self.header_bytes,
            'mins_offset': self.mins_offset,
            'steps_offset': self.steps_offset,
            'errors_offset': self.errors_offset,
            'doc_ids_offset': self.doc_ids_offset,
            'codes_offset': self.codes_offset,
            'block_size': self.block_size,
            'block_metadata_offset': self.block_metadata_offset,
            'block_count': self.block_count,
            'block_metadata_bytes': self.block_metadata_bytes,
            'hivf_metadata_offset': self.hivf_metadata_offset,
            'hivf_metadata_bytes': self.hivf_metadata_bytes,
            'shard_forest_metadata_offset': (
                self.shard_forest_metadata_offset
            ),
            'shard_forest_metadata_bytes': self.shard_forest_metadata_bytes,
            'total_bytes': self.total_bytes,
        }


def pack_float32(values: tuple[float, ...] | list[float]) -> bytes:
    return struct.pack(f'<{len(values)}f', *values)


def unpack_header(data: bytes) -> SegmentHeader:
    if len(data) < SEGMENT_HEADER_BYTES:
        raise ValueError('segment header is too small')
    return SegmentHeader(*struct.unpack(
        SEGMENT_HEADER_FORMAT,
        data[:SEGMENT_HEADER_BYTES],
    ))


def range_is_valid(file_size: int, offset: int, length: int) -> bool:
    if offset < 0 or length < 0:
        return False
    if offset > file_size:
        return False
    return length <= file_size - offset


def validate_header(
    header: SegmentHeader,
    file_size: int,
    data: bytes | None = None,
) -> None:
    if header.magic != SEGMENT_MAGIC:
        raise ValueError('invalid BM25v segment magic')
    if (
        header.version != SEGMENT_VERSION or
        header.header_bytes != SEGMENT_HEADER_BYTES
    ):
        raise ValueError('unsupported BM25v segment version/header')
    if header.levels < 2 or header.levels > 256:
        raise ValueError('unsupported scalar quantization level count')
    if header.dimensions <= 0:
        raise ValueError('segment dimensions must be positive')
    if header.base_records <= 0:
        raise ValueError('segment base_records must be positive')
    if header.code_bytes_per_record != header.dimensions:
        raise ValueError('V1 segment expects one byte per dimension')
    if header.total_bytes != file_size:
        raise ValueError('segment total size mismatch')
    if header.has_hivf_metadata and header.has_shard_forest_metadata:
        raise ValueError('segment cannot contain both hIVF and shard forest')

    dim = header.dimensions
    records = header.base_records
    expected = segment_payload_offsets(
        dim,
        records,
        header.code_bytes_per_record,
        header.block_size,
        header.segment_metadata_bytes,
    )
    observed = {
        'mins_offset': header.mins_offset,
        'steps_offset': header.steps_offset,
        'errors_offset': header.errors_offset,
        'doc_ids_offset': header.doc_ids_offset,
        'codes_offset': header.codes_offset,
        'block_size': header.block_size,
        'block_metadata_offset': header.block_metadata_offset,
        'block_count': header.block_count,
        'block_metadata_bytes': header.block_metadata_bytes,
        'hivf_metadata_offset': header.segment_metadata_offset,
        'hivf_metadata_bytes': header.segment_metadata_bytes,
        'total_bytes': header.total_bytes,
    }
    if observed != expected:
        raise ValueError('segment offsets do not match V1 canonical layout')
    if header.has_block_metadata:
        record_bytes = header.code_bytes_per_record + 4 + 8
        max_block_records = max(1, STREAM_CHUNK_BYTES // record_bytes)
        if header.block_size > max_block_records:
            raise ValueError('block size exceeds stream buffer budget')
    if header.has_hivf_metadata:
        if header.hivf_metadata_bytes <= 0:
            raise ValueError('hIVF metadata flag requires metadata bytes')
        if data is not None:
            validate_hivf_metadata_blob(
                data,
                header.hivf_metadata_offset,
                header.hivf_metadata_bytes,
                header.dimensions,
                header.base_records,
            )
    if header.has_shard_forest_metadata:
        if header.shard_forest_metadata_bytes <= 0:
            raise ValueError('shard forest flag requires metadata bytes')
        if data is not None:
            validate_shard_forest_metadata_blob(
                data,
                header.shard_forest_metadata_offset,
                header.shard_forest_metadata_bytes,
                header.dimensions,
                header.base_records,
            )

    code_bytes = records * header.code_bytes_per_record
    ranges = [
        (header.mins_offset, dim * 4),
        (header.steps_offset, dim * 4),
        (header.errors_offset, records * 4),
        (header.doc_ids_offset, records * 8),
        (header.codes_offset, code_bytes),
    ]
    if header.has_block_metadata:
        ranges.append((
            header.block_metadata_offset,
            header.block_metadata_bytes,
        ))
    if header.has_shard_forest_metadata:
        ranges.append((
            header.shard_forest_metadata_offset,
            header.shard_forest_metadata_bytes,
        ))
    if not all(range_is_valid(file_size, offset, length) for offset, length in ranges):
        raise ValueError('segment contains invalid offsets')


def read_segment_header(path: Path) -> SegmentHeader:
    file_size = path.stat().st_size
    with path.open('rb') as handle:
        header = unpack_header(handle.read(SEGMENT_HEADER_BYTES))
        data = None
        if header.has_hivf_metadata or header.has_shard_forest_metadata:
            handle.seek(0)
            data = handle.read()
    validate_header(header, file_size, data)
    return header


def segment_summary(
    header: SegmentHeader,
    hivf_summary: dict[str, int | str] | None = None,
) -> dict[str, Any]:
    code_payload_bytes = header.base_records * header.code_bytes_per_record
    full_vector_bytes = (
        header.base_records * header.full_vector_bytes_per_record
    )
    payload = {
        'format': 'bm25v_segment_v1',
        'magic': header.magic.decode('ascii'),
        'version': header.version,
        'header_bytes': header.header_bytes,
        'generation_id': header.generation_id,
        'base_records': header.base_records,
        'levels': header.levels,
        'dimensions': header.dimensions,
        'code_bytes_per_record': header.code_bytes_per_record,
        'full_vector_bytes_per_record': header.full_vector_bytes_per_record,
        'total_bytes': header.total_bytes,
        'code_payload_bytes': code_payload_bytes,
        'full_vector_bytes': full_vector_bytes,
        'block_size': header.block_size,
        'block_count': header.block_count,
        'block_metadata_bytes': header.block_metadata_bytes,
        'hivf_metadata_bytes': header.hivf_metadata_bytes,
        'shard_forest_metadata_bytes': header.shard_forest_metadata_bytes,
        'segment_to_full_vector_ratio': (
            header.total_bytes / full_vector_bytes
            if full_vector_bytes else 0.0
        ),
        'payload_offsets': header.to_dict(),
    }
    if header.has_hivf_metadata:
        payload['hivf_metadata'] = (
            hivf_summary if hivf_summary is not None
            else read_hivf_metadata_summary(header)
        )
    if header.has_shard_forest_metadata:
        payload['shard_forest_metadata'] = read_shard_forest_metadata_summary(
            header
        )
    return payload


def segment_payload_offsets(
    dimensions: int,
    records: int,
    code_bytes_per_record: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
    hivf_metadata_bytes: int = 0,
) -> dict[str, int]:
    mins_offset = SEGMENT_HEADER_BYTES
    steps_offset = mins_offset + dimensions * 4
    errors_offset = steps_offset + dimensions * 4
    doc_ids_offset = errors_offset + records * 4
    codes_offset = doc_ids_offset + records * 8
    codes_end = codes_offset + records * code_bytes_per_record
    block_count = 0
    block_metadata_offset = 0
    block_metadata_bytes = 0
    if block_size > 0:
        block_count = (records + block_size - 1) // block_size
        block_metadata_offset = codes_end
        block_metadata_bytes = block_count * block_metadata_stride(dimensions)
    hivf_metadata_offset = 0
    if hivf_metadata_bytes > 0:
        hivf_metadata_offset = codes_end + block_metadata_bytes
    total_bytes = codes_end + block_metadata_bytes + hivf_metadata_bytes
    return {
        'mins_offset': mins_offset,
        'steps_offset': steps_offset,
        'errors_offset': errors_offset,
        'doc_ids_offset': doc_ids_offset,
        'codes_offset': codes_offset,
        'block_size': block_size,
        'block_metadata_offset': block_metadata_offset,
        'block_count': block_count,
        'block_metadata_bytes': block_metadata_bytes,
        'hivf_metadata_offset': hivf_metadata_offset,
        'hivf_metadata_bytes': hivf_metadata_bytes,
        'total_bytes': total_bytes,
    }


def block_metadata_stride(dimensions: int) -> int:
    return (dimensions * 2) + 8


def pack_block_metadata(
    records: list[Any],
    dimensions: int,
    block_size: int,
) -> bytes:
    chunks: list[bytes] = []
    if block_size <= 0:
        return b''

    for block_start in range(0, len(records), block_size):
        block = records[block_start:block_start + block_size]
        min_codes = [255] * dimensions
        max_codes = [0] * dimensions
        min_error = float('inf')
        max_error = 0.0

        for record in block:
            if len(record.code) != dimensions:
                raise ValueError('record code length does not match dimensions')
            for index, token in enumerate(record.code):
                if token < min_codes[index]:
                    min_codes[index] = token
                if token > max_codes[index]:
                    max_codes[index] = token
            min_error = min(min_error, float(record.error))
            max_error = max(max_error, float(record.error))

        chunks.append(bytes(min_codes))
        chunks.append(bytes(max_codes))
        chunks.append(struct.pack('<ff', min_error, max_error))

    return b''.join(chunks)


def flatten_hivf_nodes(root: Any) -> list[Any]:
    nodes_by_id: dict[int, Any] = {}

    def visit(node: Any) -> None:
        node_id = int(node.node_id)
        if node_id in nodes_by_id:
            raise ValueError('duplicate hIVF node id')
        nodes_by_id[node_id] = node
        for child in node.children:
            visit(child)

    visit(root)
    if sorted(nodes_by_id) != list(range(len(nodes_by_id))):
        raise ValueError('hIVF node ids must be dense and zero-based')
    return [nodes_by_id[index] for index in range(len(nodes_by_id))]


def hivf_leaf_row_order(hivf_index: Any, base_records: int) -> list[int]:
    rows: list[int] = []

    for node in flatten_hivf_nodes(hivf_index.root):
        if tuple(node.children):
            continue
        rows.extend(int(index) for index in node.doc_indices)
    if len(rows) != base_records:
        raise ValueError('hIVF leaf rows must cover all base records')
    if sorted(rows) != list(range(base_records)):
        raise ValueError('hIVF leaf rows must be a permutation of records')
    return rows


def vector_cover_quantization_params(
    vectors: Any,
    bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    if bits not in (8, 16):
        raise ValueError('vector cover ball quantization bits must be 8 or 16')
    array = np.asarray(vectors, dtype=np.float32)
    levels = float((1 << bits) - 1)
    min_values = array.min(axis=0).astype(np.float32)
    max_values = array.max(axis=0).astype(np.float32)
    steps = (max_values - min_values) / levels
    steps = np.where(steps > 0.0, steps, 1.0).astype(np.float32)
    return min_values, steps


def vector_cover_balls_for_node(
    vectors: np.ndarray,
    ball_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    if ball_count <= 0:
        raise ValueError('vector cover ball count must be positive')
    target = min(ball_count, vectors.shape[0])
    center_indices = [0]
    deltas = vectors - vectors[0]
    min_distances = np.einsum('ij,ij->i', deltas, deltas)
    while len(center_indices) < target:
        next_index = int(np.argmax(min_distances))
        center_indices.append(next_index)
        deltas = vectors - vectors[next_index]
        min_distances = np.minimum(
            min_distances,
            np.einsum('ij,ij->i', deltas, deltas),
        )

    centers = vectors[center_indices].astype(np.float32)
    deltas = vectors[:, None, :] - centers[None, :, :]
    distances = np.sqrt(np.einsum('ijk,ijk->ij', deltas, deltas))
    assignments = np.argmin(distances, axis=1)
    radii = np.zeros(target, dtype=np.float32)
    for ball in range(target):
        mask = assignments == ball
        if bool(mask.any()):
            radii[ball] = float(distances[mask, ball].max())

    if target < ball_count:
        pad_count = ball_count - target
        centers = np.concatenate((
            centers,
            np.repeat(centers[-1:], pad_count, axis=0),
        ))
        radii = np.concatenate((
            radii,
            np.repeat(radii[-1:], pad_count),
        )).astype(np.float32)
    return centers, radii


def pack_vector_cover_balls(
    hivf_index: Any,
    nodes: list[Any],
    dimensions: int,
    ball_count: int,
    bits: int,
) -> tuple[bytes, bytes, bytes]:
    min_values, steps = vector_cover_quantization_params(
        hivf_index.vectors,
        bits,
    )
    codebook = pack_float32([float(value) for value in min_values])
    codebook += pack_float32([float(value) for value in steps])
    center_codes = bytearray()
    radii: list[float] = []
    levels = float((1 << bits) - 1)
    code_dtype = np.uint8 if bits == 8 else np.dtype('<u2')

    for node in nodes:
        node_vectors = np.asarray(
            hivf_index.vectors[node.doc_indices],
            dtype=np.float32,
        )
        if node_vectors.shape[1] != dimensions:
            raise ValueError('vector cover ball dimension mismatch')
        centers, raw_radii = vector_cover_balls_for_node(
            node_vectors,
            ball_count,
        )
        codes = np.rint((centers - min_values) / steps)
        codes = np.clip(codes, 0.0, levels).astype(code_dtype)
        decoded = (min_values + codes.astype(np.float32) * steps).astype(
            np.float32,
        )
        errors = decoded - centers
        center_errors = np.sqrt(np.einsum('ij,ij->i', errors, errors))
        inflated = raw_radii + center_errors.astype(np.float32)
        center_codes.extend(codes.tobytes())
        radii.extend(float(value) for value in inflated)
    return codebook, bytes(center_codes), pack_float32(radii)


def split_subspace_ranges(
    dimensions: int,
    subspace_count: int,
) -> list[tuple[int, int]]:
    if subspace_count <= 0:
        raise ValueError('vector subspace cover count must be positive')
    if subspace_count > dimensions:
        raise ValueError('vector subspace cover count exceeds dimensions')

    ranges: list[tuple[int, int]] = []
    base = dimensions // subspace_count
    extra = dimensions % subspace_count
    start = 0
    for index in range(subspace_count):
        width = base + (1 if index < extra else 0)
        end = start + width
        ranges.append((start, end))
        start = end
    return ranges


def pack_vector_subspace_cover_balls(
    hivf_index: Any,
    nodes: list[Any],
    dimensions: int,
    ball_count: int,
    subspace_count: int,
    bits: int,
) -> tuple[bytes, bytes, bytes]:
    min_values, steps = vector_cover_quantization_params(
        hivf_index.vectors,
        bits,
    )
    subspaces = split_subspace_ranges(dimensions, subspace_count)
    codebook = pack_float32([float(value) for value in min_values])
    codebook += pack_float32([float(value) for value in steps])
    center_codes = bytearray()
    radii: list[float] = []
    levels = float((1 << bits) - 1)
    code_dtype = np.uint8 if bits == 8 else np.dtype('<u2')

    for node in nodes:
        node_vectors = np.asarray(
            hivf_index.vectors[node.doc_indices],
            dtype=np.float32,
        )
        if node_vectors.shape[1] != dimensions:
            raise ValueError('vector subspace cover ball dimension mismatch')
        for start, end in subspaces:
            sub_vectors = node_vectors[:, start:end]
            centers, raw_radii = vector_cover_balls_for_node(
                sub_vectors,
                ball_count,
            )
            sub_min_values = min_values[start:end]
            sub_steps = steps[start:end]
            codes = np.rint((centers - sub_min_values) / sub_steps)
            codes = np.clip(codes, 0.0, levels).astype(code_dtype)
            decoded = (
                sub_min_values +
                codes.astype(np.float32) * sub_steps
            ).astype(np.float32)
            errors = decoded - centers
            center_errors = np.sqrt(np.einsum('ij,ij->i', errors, errors))
            inflated = raw_radii + center_errors.astype(np.float32)
            center_codes.extend(codes.tobytes())
            radii.extend(float(value) for value in inflated)
    return codebook, bytes(center_codes), pack_float32(radii)


def pack_hivf_metadata(
    hivf_index: Any,
    dimensions: int,
    base_records: int,
    row_map: dict[int, int] | None = None,
    leaf_contiguous: bool = False,
    quantized_index: Any | None = None,
    pivot_vectors: list[list[float]] | None = None,
    vector_cover_ball_count: int = 0,
    vector_cover_ball_bits: int = 8,
    vector_subspace_cover_ball_count: int = 0,
    vector_subspace_cover_count: int = 0,
    vector_subspace_cover_bits: int = 8,
) -> bytes:
    nodes = flatten_hivf_nodes(hivf_index.root)
    child_ids: list[int] = []
    leaf_rows: list[int] = []
    metadata_nodes: list[HivfMetadataNode] = []
    centroids: list[float] = []
    qbox_min_codes: bytearray = bytearray()
    qbox_max_codes: bytearray = bytearray()
    qbox_max_errors: list[float] = []
    pivot_payload: list[float] = []
    pivot_min_distances: list[float] = []
    pivot_max_distances: list[float] = []
    vector_cover_codebook = b''
    vector_cover_codes = b''
    vector_cover_radii = b''
    vector_subspace_cover_codebook = b''
    vector_subspace_cover_codes = b''
    vector_subspace_cover_radii = b''
    reserved = bytearray(24)
    include_qbox = quantized_index is not None
    pivots = pivot_vectors or []
    include_pivots = len(pivots) > 0
    include_vector_cover = vector_cover_ball_count > 0
    include_vector_subspace_cover = vector_subspace_cover_ball_count > 0

    if leaf_contiguous:
        struct.pack_into(
            '<I',
            reserved,
            0,
            HIVF_METADATA_FLAG_LEAF_CONTIGUOUS,
        )
    if include_qbox:
        flags = struct.unpack('<I', reserved[:4])[0]
        struct.pack_into(
            '<I',
            reserved,
            0,
            flags | HIVF_METADATA_FLAG_QUANTIZED_BOXES,
        )
    if include_pivots:
        for pivot in pivots:
            if len(pivot) != dimensions:
                raise ValueError('hIVF pivot dimension mismatch')
            pivot_payload.extend(float(value) for value in pivot)
        flags = struct.unpack('<I', reserved[:4])[0]
        struct.pack_into(
            '<I',
            reserved,
            0,
            flags | HIVF_METADATA_FLAG_PIVOT_RANGES,
        )
        struct.pack_into('<I', reserved, 4, len(pivots))
    if include_vector_cover:
        if vector_cover_ball_bits not in (8, 16):
            raise ValueError('vector cover ball bits must be 8 or 16')
        if include_vector_subspace_cover:
            raise ValueError(
                'vector cover balls and subspace cover balls are exclusive',
            )
        flags = struct.unpack('<I', reserved[:4])[0]
        struct.pack_into(
            '<I',
            reserved,
            0,
            flags | HIVF_METADATA_FLAG_VECTOR_COVER_BALLS,
        )
        struct.pack_into('<I', reserved, 8, vector_cover_ball_count)
        struct.pack_into('<I', reserved, 12, vector_cover_ball_bits)
    if include_vector_subspace_cover:
        if vector_subspace_cover_bits not in (8, 16):
            raise ValueError('vector subspace cover ball bits must be 8 or 16')
        split_subspace_ranges(dimensions, vector_subspace_cover_count)
        flags = struct.unpack('<I', reserved[:4])[0]
        struct.pack_into(
            '<I',
            reserved,
            0,
            flags | HIVF_METADATA_FLAG_VECTOR_SUBSPACE_COVER_BALLS,
        )
        struct.pack_into('<I', reserved, 12, vector_subspace_cover_bits)
        struct.pack_into('<I', reserved, 16, vector_subspace_cover_ball_count)
        struct.pack_into('<I', reserved, 20, vector_subspace_cover_count)

    for node in nodes:
        node_id = int(node.node_id)
        children = tuple(node.children)
        child_offset = len(child_ids)
        child_ids.extend(int(child.node_id) for child in children)
        leaf_row_offset = len(leaf_rows)
        if children:
            leaf_row_count = 0
            flags = 0
        else:
            rows = [
                row_map.get(int(index), int(index)) if row_map is not None
                else int(index)
                for index in node.doc_indices
            ]
            for row in rows:
                if row < 0 or row >= base_records:
                    raise ValueError('hIVF leaf row is outside base records')
            leaf_row_count = len(rows)
            flags = HIVF_NODE_FLAG_LEAF
            if leaf_contiguous:
                if rows:
                    leaf_row_offset = rows[0]
                    expected_rows = range(
                        leaf_row_offset,
                        leaf_row_offset + len(rows),
                    )
                    if rows != list(expected_rows):
                        raise ValueError('leaf-contiguous hIVF rows must be ranges')
                else:
                    leaf_row_offset = 0
                flags |= HIVF_NODE_FLAG_LEAF_RANGE
            else:
                leaf_rows.extend(rows)
        centroid = [float(value) for value in node.centroid]
        if len(centroid) != dimensions:
            raise ValueError('hIVF centroid dimension mismatch')
        centroids.extend(centroid)
        if include_qbox:
            node_records = [
                quantized_index.records[int(index)]
                for index in node.doc_indices
            ]
            if len(node_records) != node.doc_indices.size:
                raise ValueError('hIVF quantized box record mismatch')
            code_columns = list(zip(
                *(record.code for record in node_records),
                strict=True,
            ))
            if len(code_columns) != dimensions:
                raise ValueError('hIVF quantized box dimension mismatch')
            qbox_min_codes.extend(min(column) for column in code_columns)
            qbox_max_codes.extend(max(column) for column in code_columns)
            qbox_max_errors.append(max(record.error for record in node_records))
        if include_pivots:
            node_vectors = [
                [float(value) for value in hivf_index.vectors[int(index)]]
                for index in node.doc_indices
            ]
            for pivot in pivots:
                distances = [
                    sum(
                        (value - pivot_value) * (value - pivot_value)
                        for value, pivot_value in zip(
                            vector,
                            pivot,
                            strict=True,
                        )
                    ) ** 0.5
                    for vector in node_vectors
                ]
                pivot_min_distances.append(min(distances))
                pivot_max_distances.append(max(distances))
        metadata_nodes.append(HivfMetadataNode(
            node_id=node_id,
            depth=int(node.depth),
            child_offset=child_offset,
            child_count=len(children),
            leaf_row_offset=leaf_row_offset,
            leaf_row_count=leaf_row_count,
            radius=float(node.radius),
            flags=flags,
        ))

    if include_vector_cover:
        vector_cover_codebook, vector_cover_codes, vector_cover_radii = (
            pack_vector_cover_balls(
                hivf_index,
                nodes,
                dimensions,
                vector_cover_ball_count,
                vector_cover_ball_bits,
            )
        )
    if include_vector_subspace_cover:
        (
            vector_subspace_cover_codebook,
            vector_subspace_cover_codes,
            vector_subspace_cover_radii,
        ) = pack_vector_subspace_cover_balls(
            hivf_index,
            nodes,
            dimensions,
            vector_subspace_cover_ball_count,
            vector_subspace_cover_count,
            vector_subspace_cover_bits,
        )

    nodes_offset = HIVF_HEADER_BYTES
    child_ids_offset = nodes_offset + len(metadata_nodes) * HIVF_NODE_BYTES
    leaf_rows_offset = child_ids_offset + len(child_ids) * 4
    centroids_offset = leaf_rows_offset + len(leaf_rows) * 4
    quantized_boxes_offset = centroids_offset + len(centroids) * 4
    pivots_offset = (
        quantized_boxes_offset +
        len(qbox_min_codes) +
        len(qbox_max_codes) +
        len(qbox_max_errors) * 4
    )
    pivot_ranges_offset = pivots_offset + len(pivot_payload) * 4
    total_bytes = (
        pivot_ranges_offset +
        len(pivot_min_distances) * 4 +
        len(pivot_max_distances) * 4 +
        len(vector_cover_codebook) +
        len(vector_cover_codes) +
        len(vector_cover_radii) +
        len(vector_subspace_cover_codebook) +
        len(vector_subspace_cover_codes) +
        len(vector_subspace_cover_radii)
    )
    header = HivfMetadataHeader(
        magic=HIVF_MAGIC,
        version=HIVF_VERSION,
        header_bytes=HIVF_HEADER_BYTES,
        node_bytes=HIVF_NODE_BYTES,
        node_count=len(metadata_nodes),
        child_count=len(child_ids),
        leaf_row_count=len(leaf_rows),
        dimensions=dimensions,
        root_node_id=int(hivf_index.root.node_id),
        nodes_offset=nodes_offset,
        child_ids_offset=child_ids_offset,
        leaf_rows_offset=leaf_rows_offset,
        centroids_offset=centroids_offset,
        total_bytes=total_bytes,
        reserved=bytes(reserved),
    )
    return b''.join((
        header.pack(),
        b''.join(node.pack() for node in metadata_nodes),
        struct.pack(f'<{len(child_ids)}I', *child_ids) if child_ids else b'',
        struct.pack(f'<{len(leaf_rows)}I', *leaf_rows) if leaf_rows else b'',
        pack_float32(centroids),
        bytes(qbox_min_codes),
        bytes(qbox_max_codes),
        pack_float32(qbox_max_errors),
        pack_float32(pivot_payload),
        pack_float32(pivot_min_distances),
        pack_float32(pivot_max_distances),
        vector_cover_codebook,
        vector_cover_codes,
        vector_cover_radii,
        vector_subspace_cover_codebook,
        vector_subspace_cover_codes,
        vector_subspace_cover_radii,
    ))


def unpack_hivf_header(data: bytes, offset: int) -> HivfMetadataHeader:
    if not range_is_valid(len(data), offset, HIVF_HEADER_BYTES):
        raise ValueError('hIVF metadata header is outside segment')
    return HivfMetadataHeader(*struct.unpack(
        HIVF_HEADER_FORMAT,
        data[offset:offset + HIVF_HEADER_BYTES],
    ))


def validate_hivf_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    dimensions: int,
    base_records: int,
) -> HivfMetadataHeader:
    header = unpack_hivf_header(data, offset)
    if header.magic != HIVF_MAGIC:
        raise ValueError('invalid hIVF metadata magic')
    if (
        header.version != HIVF_VERSION or
        header.header_bytes != HIVF_HEADER_BYTES or
        header.node_bytes != HIVF_NODE_BYTES
    ):
        raise ValueError('unsupported hIVF metadata version/header')
    if header.dimensions != dimensions:
        raise ValueError('hIVF metadata dimension mismatch')
    if header.node_count <= 0:
        raise ValueError('hIVF metadata must contain nodes')
    if header.root_node_id >= header.node_count:
        raise ValueError('hIVF root node id is outside node table')
    if header.total_bytes != byte_size:
        raise ValueError('hIVF metadata size mismatch')
    if header.leaf_contiguous and header.leaf_row_count != 0:
        raise ValueError('leaf-contiguous hIVF must not store leaf row table')
    if header.has_pivot_ranges and header.pivot_count <= 0:
        raise ValueError('hIVF pivot-range metadata requires pivots')
    if not header.has_pivot_ranges and header.pivot_count != 0:
        raise ValueError('hIVF pivot count requires pivot-range metadata')
    if header.has_vector_cover_balls:
        if header.vector_cover_ball_count <= 0:
            raise ValueError('hIVF vector cover balls require ball count')
        if header.vector_cover_ball_bits not in (8, 16):
            raise ValueError('hIVF vector cover ball bits must be 8 or 16')
        if (
            header.vector_subspace_cover_ball_count != 0 or
            header.vector_subspace_cover_count != 0
        ):
            raise ValueError('hIVF vector cover metadata is ambiguous')
    elif header.has_vector_subspace_cover_balls:
        if header.vector_cover_ball_count != 0:
            raise ValueError('hIVF subspace cover metadata is ambiguous')
        if header.vector_cover_ball_bits not in (8, 16):
            raise ValueError(
                'hIVF vector subspace cover ball bits must be 8 or 16',
            )
        if header.vector_subspace_cover_ball_count <= 0:
            raise ValueError(
                'hIVF vector subspace cover balls require ball count',
            )
        split_subspace_ranges(
            dimensions,
            header.vector_subspace_cover_count,
        )
    elif (
        header.vector_cover_ball_count != 0 or
        header.vector_cover_ball_bits != 0 or
        header.vector_subspace_cover_ball_count != 0 or
        header.vector_subspace_cover_count != 0
    ):
        raise ValueError('hIVF vector cover ball settings require metadata')
    if (
        header.has_vector_cover_balls and
        header.has_vector_subspace_cover_balls
    ):
        raise ValueError('hIVF vector cover metadata modes are exclusive')

    expected_nodes_offset = HIVF_HEADER_BYTES
    expected_child_ids_offset = (
        expected_nodes_offset + header.node_count * HIVF_NODE_BYTES
    )
    expected_leaf_rows_offset = (
        expected_child_ids_offset + header.child_count * 4
    )
    expected_centroids_offset = (
        expected_leaf_rows_offset + header.leaf_row_count * 4
    )
    expected_qbox_offset = (
        expected_centroids_offset + header.node_count * dimensions * 4
    )
    expected_qbox_bytes = (
        (header.node_count * dimensions * 2) + (header.node_count * 4)
        if header.has_quantized_boxes else 0
    )
    expected_pivots_offset = expected_qbox_offset + expected_qbox_bytes
    expected_pivot_bytes = header.pivot_count * dimensions * 4
    expected_pivot_ranges_offset = expected_pivots_offset + expected_pivot_bytes
    expected_pivot_range_bytes = (
        header.node_count * header.pivot_count * 8
        if header.has_pivot_ranges else 0
    )
    expected_cover_codebook_offset = (
        expected_pivot_ranges_offset + expected_pivot_range_bytes
    )
    expected_cover_codebook_bytes = (
        dimensions * 8 if (
            header.has_vector_cover_balls or
            header.has_vector_subspace_cover_balls
        ) else 0
    )
    expected_cover_codes_offset = (
        expected_cover_codebook_offset + expected_cover_codebook_bytes
    )
    cover_code_width = (
        header.vector_cover_ball_bits // 8
        if (
            header.has_vector_cover_balls or
            header.has_vector_subspace_cover_balls
        ) else 0
    )
    if header.has_vector_cover_balls:
        expected_cover_codes_bytes = (
            header.node_count *
            header.vector_cover_ball_count *
            dimensions *
            cover_code_width
        )
    elif header.has_vector_subspace_cover_balls:
        expected_cover_codes_bytes = (
            header.node_count *
            header.vector_subspace_cover_ball_count *
            dimensions *
            cover_code_width
        )
    else:
        expected_cover_codes_bytes = 0
    expected_cover_radii_offset = (
        expected_cover_codes_offset + expected_cover_codes_bytes
    )
    if header.has_vector_cover_balls:
        expected_cover_radii_bytes = (
            header.node_count *
            header.vector_cover_ball_count *
            4
        )
    elif header.has_vector_subspace_cover_balls:
        expected_cover_radii_bytes = (
            header.node_count *
            header.vector_subspace_cover_count *
            header.vector_subspace_cover_ball_count *
            4
        )
    else:
        expected_cover_radii_bytes = 0
    expected_total = (
        expected_cover_radii_offset + expected_cover_radii_bytes
    )
    if (
        header.nodes_offset != expected_nodes_offset or
        header.child_ids_offset != expected_child_ids_offset or
        header.leaf_rows_offset != expected_leaf_rows_offset or
        header.centroids_offset != expected_centroids_offset or
        header.total_bytes != expected_total
    ):
        raise ValueError('hIVF metadata offsets do not match canonical layout')

    ranges = [
        (header.nodes_offset, header.node_count * HIVF_NODE_BYTES),
        (header.child_ids_offset, header.child_count * 4),
        (header.leaf_rows_offset, header.leaf_row_count * 4),
        (header.centroids_offset, header.node_count * dimensions * 4),
        (expected_qbox_offset, expected_qbox_bytes),
        (expected_pivots_offset, expected_pivot_bytes),
        (expected_pivot_ranges_offset, expected_pivot_range_bytes),
        (expected_cover_codebook_offset, expected_cover_codebook_bytes),
        (expected_cover_codes_offset, expected_cover_codes_bytes),
        (expected_cover_radii_offset, expected_cover_radii_bytes),
    ]
    for local_offset, length in ranges:
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError('hIVF metadata contains invalid offsets')

    node_start = offset + header.nodes_offset
    child_start = offset + header.child_ids_offset
    leaf_start = offset + header.leaf_rows_offset
    child_payload = data[child_start:child_start + header.child_count * 4]
    leaf_payload = data[leaf_start:leaf_start + header.leaf_row_count * 4]
    child_ids = (
        struct.unpack(f'<{header.child_count}I', child_payload)
        if header.child_count else ()
    )
    leaf_rows = (
        struct.unpack(f'<{header.leaf_row_count}I', leaf_payload)
        if header.leaf_row_count else ()
    )
    for index in range(header.node_count):
        node_offset = node_start + index * HIVF_NODE_BYTES
        node = HivfMetadataNode(*struct.unpack(
            HIVF_NODE_FORMAT,
            data[node_offset:node_offset + HIVF_NODE_BYTES],
        ))
        if node.node_id != index:
            raise ValueError('hIVF node table must be ordered by node id')
        if node.child_offset + node.child_count > header.child_count:
            raise ValueError('hIVF node child range is invalid')
        if header.leaf_contiguous:
            if node.leaf_row_offset + node.leaf_row_count > base_records:
                raise ValueError('hIVF node leaf row range is invalid')
        elif node.leaf_row_offset + node.leaf_row_count > header.leaf_row_count:
            raise ValueError('hIVF node leaf row range is invalid')
        for child_id in child_ids[
            node.child_offset:node.child_offset + node.child_count
        ]:
            if child_id >= header.node_count:
                raise ValueError('hIVF child id is outside node table')
        if not header.leaf_contiguous:
            for row in leaf_rows[
                node.leaf_row_offset:node.leaf_row_offset + node.leaf_row_count
            ]:
                if row >= base_records:
                    raise ValueError('hIVF leaf row is outside base records')
    return header


def pack_lexical_upper_metadata(
    field_term_postings: dict[str, list[tuple[int, float]]],
) -> bytes:
    labels = bytearray()
    postings_payload = bytearray()
    records: list[LexicalUpperFieldTermRecord] = []
    posting_count = 0
    field_term_records_offset = LEXICAL_UPPER_HEADER_BYTES
    labels_offset = (
        field_term_records_offset +
        len(field_term_postings) * LEXICAL_UPPER_FIELD_TERM_BYTES
    )

    for label in sorted(field_term_postings):
        label_bytes = label.encode('utf-8')
        postings = sorted(field_term_postings[label])
        record = LexicalUpperFieldTermRecord(
            label_offset=len(labels),
            label_bytes=len(label_bytes),
            posting_offset=posting_count,
            posting_count=len(postings),
        )
        records.append(record)
        labels.extend(label_bytes)
        for node_id, upper in postings:
            if node_id < 0:
                raise ValueError('lexical upper node id must be non-negative')
            postings_payload.extend(struct.pack(
                LEXICAL_UPPER_POSTING_FORMAT,
                int(node_id),
                float(upper),
            ))
        posting_count += len(postings)

    postings_offset = labels_offset + len(labels)
    total_bytes = postings_offset + len(postings_payload)
    header = LexicalUpperHeader(
        magic=LEXICAL_UPPER_MAGIC,
        version=LEXICAL_UPPER_VERSION,
        header_bytes=LEXICAL_UPPER_HEADER_BYTES,
        field_term_record_bytes=LEXICAL_UPPER_FIELD_TERM_BYTES,
        posting_record_bytes=LEXICAL_UPPER_POSTING_BYTES,
        field_term_count=len(records),
        posting_count=posting_count,
        field_term_records_offset=field_term_records_offset,
        labels_offset=labels_offset,
        labels_bytes=len(labels),
        postings_offset=postings_offset,
        total_bytes=total_bytes,
    )
    payload = b''.join((
        header.pack(),
        b''.join(record.pack() for record in records),
        bytes(labels),
        bytes(postings_payload),
    ))
    validate_lexical_upper_metadata_blob(payload, 0, len(payload))
    return payload


def unpack_lexical_upper_header(
    data: bytes,
    offset: int,
) -> LexicalUpperHeader:
    if not range_is_valid(len(data), offset, LEXICAL_UPPER_HEADER_BYTES):
        raise ValueError('lexical upper metadata header is outside segment')
    return LexicalUpperHeader(*struct.unpack(
        LEXICAL_UPPER_HEADER_FORMAT,
        data[offset:offset + LEXICAL_UPPER_HEADER_BYTES],
    ))


def unpack_lexical_upper_field_term_record(
    data: bytes,
    offset: int,
) -> LexicalUpperFieldTermRecord:
    if not range_is_valid(len(data), offset, LEXICAL_UPPER_FIELD_TERM_BYTES):
        raise ValueError('lexical upper field-term record is outside metadata')
    return LexicalUpperFieldTermRecord(*struct.unpack(
        LEXICAL_UPPER_FIELD_TERM_FORMAT,
        data[offset:offset + LEXICAL_UPPER_FIELD_TERM_BYTES],
    ))


def validate_lexical_upper_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
) -> LexicalUpperHeader:
    header = unpack_lexical_upper_header(data, offset)
    if header.magic != LEXICAL_UPPER_MAGIC:
        raise ValueError('invalid lexical upper metadata magic')
    if (
        header.version != LEXICAL_UPPER_VERSION or
        header.header_bytes != LEXICAL_UPPER_HEADER_BYTES or
        header.field_term_record_bytes != LEXICAL_UPPER_FIELD_TERM_BYTES or
        header.posting_record_bytes != LEXICAL_UPPER_POSTING_BYTES
    ):
        raise ValueError('unsupported lexical upper metadata version/header')
    if header.total_bytes != byte_size:
        raise ValueError('lexical upper metadata size mismatch')

    expected_records_offset = LEXICAL_UPPER_HEADER_BYTES
    expected_labels_offset = (
        expected_records_offset +
        header.field_term_count * LEXICAL_UPPER_FIELD_TERM_BYTES
    )
    expected_postings_offset = expected_labels_offset + header.labels_bytes
    if (
        header.field_term_records_offset != expected_records_offset or
        header.labels_offset != expected_labels_offset or
        header.postings_offset != expected_postings_offset
    ):
        raise ValueError('lexical upper metadata offsets are not canonical')

    ranges = [
        (
            header.field_term_records_offset,
            header.field_term_count * LEXICAL_UPPER_FIELD_TERM_BYTES,
        ),
        (header.labels_offset, header.labels_bytes),
        (
            header.postings_offset,
            header.posting_count * LEXICAL_UPPER_POSTING_BYTES,
        ),
    ]
    for local_offset, length in ranges:
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError('lexical upper metadata contains invalid offsets')

    previous_label: str | None = None
    previous_posting_end = 0
    labels_start = offset + header.labels_offset
    for index in range(header.field_term_count):
        record_offset = (
            offset + header.field_term_records_offset +
            index * LEXICAL_UPPER_FIELD_TERM_BYTES
        )
        record = unpack_lexical_upper_field_term_record(data, record_offset)
        if not range_is_valid(
            header.labels_bytes,
            record.label_offset,
            record.label_bytes,
        ):
            raise ValueError('lexical upper label range is invalid')
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        if previous_label is not None and label <= previous_label:
            raise ValueError('lexical upper labels must be sorted and unique')
        previous_label = label
        if record.posting_offset != previous_posting_end:
            raise ValueError('lexical upper postings must be contiguous')
        if record.posting_offset + record.posting_count > header.posting_count:
            raise ValueError('lexical upper posting range is invalid')
        previous_node_id = -1
        for posting_index in range(record.posting_count):
            posting_offset = (
                offset + header.postings_offset +
                (record.posting_offset + posting_index) *
                LEXICAL_UPPER_POSTING_BYTES
            )
            node_id, _ = struct.unpack(
                LEXICAL_UPPER_POSTING_FORMAT,
                data[posting_offset:posting_offset + LEXICAL_UPPER_POSTING_BYTES],
            )
            if int(node_id) <= previous_node_id:
                raise ValueError('lexical upper postings must sort by node id')
            previous_node_id = int(node_id)
        previous_posting_end += record.posting_count
    if previous_posting_end != header.posting_count:
        raise ValueError('lexical upper postings must be fully referenced')
    return header


def encode_uvarint(value: int) -> bytes:
    if value < 0:
        raise ValueError('varint value must be non-negative')
    chunks = bytearray()
    remaining = int(value)
    while remaining >= 0x80:
        chunks.append((remaining & 0x7f) | 0x80)
        remaining >>= 7
    chunks.append(remaining)
    return bytes(chunks)


def decode_uvarint(data: bytes, offset: int, limit: int) -> tuple[int, int]:
    shift = 0
    value = 0
    pos = offset
    while pos < limit:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7f) << shift
        if byte < 0x80:
            return value, pos
        shift += 7
        if shift >= 64:
            raise ValueError('varint is too large')
    raise ValueError('truncated varint')


def pack_lexical_row_metadata(
    field_term_postings: dict[str, list[tuple[int, float]]],
    base_records: int,
) -> bytes:
    labels = bytearray()
    postings_payload = bytearray()
    records: list[LexicalUpperFieldTermRecord] = []
    posting_count = 0
    field_term_records_offset = LEXICAL_ROW_HEADER_BYTES
    labels_offset = (
        field_term_records_offset +
        len(field_term_postings) * LEXICAL_ROW_FIELD_TERM_BYTES
    )

    if base_records < 0:
        raise ValueError('base_records must be non-negative')
    for label in sorted(field_term_postings):
        label_bytes = label.encode('utf-8')
        postings = sorted(field_term_postings[label])
        record = LexicalUpperFieldTermRecord(
            label_offset=len(labels),
            label_bytes=len(label_bytes),
            posting_offset=len(postings_payload),
            posting_count=len(postings),
        )
        records.append(record)
        labels.extend(label_bytes)
        previous_row_id = -1
        for row_id, contribution in postings:
            row = int(row_id)
            value = float(contribution)
            if row <= previous_row_id:
                raise ValueError('lexical row postings must sort by row id')
            if row < 0 or row >= base_records:
                raise ValueError('lexical row id is out of range')
            if not math.isfinite(value) or value < 0.0:
                raise ValueError('lexical row contribution must be finite')
            delta = row if previous_row_id < 0 else row - previous_row_id
            postings_payload.extend(encode_uvarint(delta))
            postings_payload.extend(struct.pack('<f', value))
            previous_row_id = row
        posting_count += len(postings)

    postings_offset = labels_offset + len(labels)
    total_bytes = postings_offset + len(postings_payload)
    header = LexicalRowHeader(
        magic=LEXICAL_ROW_MAGIC,
        version=LEXICAL_ROW_VERSION,
        header_bytes=LEXICAL_ROW_HEADER_BYTES,
        field_term_record_bytes=LEXICAL_ROW_FIELD_TERM_BYTES,
        posting_record_bytes=LEXICAL_ROW_POSTING_BYTES,
        field_term_count=len(records),
        posting_count=posting_count,
        field_term_records_offset=field_term_records_offset,
        labels_offset=labels_offset,
        labels_bytes=len(labels),
        postings_offset=postings_offset,
        total_bytes=total_bytes,
    )
    payload = b''.join((
        header.pack(),
        b''.join(record.pack() for record in records),
        bytes(labels),
        bytes(postings_payload),
    ))
    validate_lexical_row_metadata_blob(payload, 0, len(payload), base_records)
    return payload


def pack_lexical_row_block_metadata(
    field_term_postings: dict[str, list[tuple[int, float]]],
    base_records: int,
    block_rows: int = 8,
) -> bytes:
    if base_records < 0:
        raise ValueError('base_records must be non-negative')
    if block_rows <= 0:
        raise ValueError('block_rows must be positive')

    labels = bytearray()
    records: list[LexicalRowBlockLabelRecord] = []
    refs: list[LexicalRowBlockRef] = []
    label_records_offset = LEXICAL_ROW_BLOCK_HEADER_BYTES
    labels_offset = (
        label_records_offset +
        len(field_term_postings) * LEXICAL_ROW_BLOCK_LABEL_BYTES
    )

    for label in sorted(field_term_postings):
        label_bytes = label.encode('utf-8')
        block_uppers: dict[int, float] = {}
        for row_id, contribution in sorted(field_term_postings[label]):
            row = int(row_id)
            value = float(contribution)
            if row < 0 or row >= base_records:
                raise ValueError('lexical row block id is out of range')
            if not math.isfinite(value) or value < 0.0:
                raise ValueError('lexical row block upper must be finite')
            block_id = row // block_rows
            block_uppers[block_id] = max(
                block_uppers.get(block_id, 0.0),
                value,
            )
        records.append(LexicalRowBlockLabelRecord(
            label_offset=len(labels),
            label_bytes=len(label_bytes),
            block_ref_offset=len(refs) * LEXICAL_ROW_BLOCK_REF_BYTES,
            block_ref_count=len(block_uppers),
        ))
        labels.extend(label_bytes)
        for block_id, upper in sorted(block_uppers.items()):
            refs.append(LexicalRowBlockRef(block_id, upper))

    block_refs_offset = labels_offset + len(labels)
    total_bytes = block_refs_offset + len(refs) * LEXICAL_ROW_BLOCK_REF_BYTES
    header = LexicalRowBlockHeader(
        magic=LEXICAL_ROW_BLOCK_MAGIC,
        version=LEXICAL_ROW_BLOCK_VERSION,
        header_bytes=LEXICAL_ROW_BLOCK_HEADER_BYTES,
        label_record_bytes=LEXICAL_ROW_BLOCK_LABEL_BYTES,
        block_ref_bytes=LEXICAL_ROW_BLOCK_REF_BYTES,
        block_rows=block_rows,
        label_count=len(records),
        block_ref_count=len(refs),
        label_records_offset=label_records_offset,
        labels_offset=labels_offset,
        labels_bytes=len(labels),
        block_refs_offset=block_refs_offset,
        total_bytes=total_bytes,
    )
    payload = b''.join((
        header.pack(),
        b''.join(record.pack() for record in records),
        bytes(labels),
        b''.join(ref.pack() for ref in refs),
    ))
    validate_lexical_row_block_metadata_blob(
        payload,
        0,
        len(payload),
        base_records,
    )
    return payload


def pack_field_term_block_metadata(
    field_term_postings: dict[str, list[tuple[int, float]]],
    base_records: int,
    block_rows_options: tuple[int, ...] = (8, 16, 32, 64),
) -> bytes:
    if base_records < 0:
        raise ValueError('base_records must be non-negative')
    if not block_rows_options:
        raise ValueError('at least one block_rows option is required')
    canonical_block_rows_options = tuple(
        sorted({int(block_rows) for block_rows in block_rows_options})
    )
    if canonical_block_rows_options != tuple(block_rows_options):
        raise ValueError('block_rows options must be sorted and unique')

    labels = bytearray()
    label_offsets: dict[str, tuple[int, int]] = {}
    for label in sorted(field_term_postings):
        label_bytes = label.encode('utf-8')
        label_offsets[label] = (len(labels), len(label_bytes))
        labels.extend(label_bytes)

    layout_records: list[FieldTermBlockLayoutRecord] = []
    label_records: list[FieldTermBlockLabelRecord] = []
    block_refs = bytearray()
    total_block_ref_count = 0
    for block_rows in canonical_block_rows_options:
        if block_rows <= 0 or block_rows > 64:
            raise ValueError('block_rows options must be in [1, 64]')
        label_record_offset = len(label_records) * FIELD_TERM_BLOCK_LABEL_BYTES
        layout_block_ref_count = 0
        for label in sorted(field_term_postings):
            offset, byte_count = label_offsets[label]
            refs_by_block: dict[int, int] = {}
            previous_row = -1
            for row_id, _ in sorted(field_term_postings[label]):
                row = int(row_id)
                if row <= previous_row:
                    raise ValueError('field-term rows must sort by row id')
                if row < 0 or row >= base_records:
                    raise ValueError('field-term row id is out of range')
                block_id = row // block_rows
                bit = row % block_rows
                refs_by_block[block_id] = (
                    refs_by_block.get(block_id, 0) | (1 << bit)
                )
                previous_row = row
            block_ref_offset = len(block_refs)
            for block_id in sorted(refs_by_block):
                block_refs.extend(FieldTermBlockRef(
                    block_id=block_id,
                    row_bitmap=refs_by_block[block_id],
                ).pack())
            block_ref_count = len(refs_by_block)
            label_records.append(FieldTermBlockLabelRecord(
                label_offset=offset,
                label_bytes=byte_count,
                block_ref_offset=block_ref_offset,
                block_ref_count=block_ref_count,
            ))
            layout_block_ref_count += block_ref_count
        layout_records.append(FieldTermBlockLayoutRecord(
            block_rows=block_rows,
            label_record_offset=label_record_offset,
            label_record_count=len(field_term_postings),
            block_ref_count=layout_block_ref_count,
        ))
        total_block_ref_count += layout_block_ref_count

    layout_records_offset = FIELD_TERM_BLOCK_HEADER_BYTES
    label_records_offset = (
        layout_records_offset +
        len(layout_records) * FIELD_TERM_BLOCK_LAYOUT_BYTES
    )
    labels_offset = (
        label_records_offset +
        len(label_records) * FIELD_TERM_BLOCK_LABEL_BYTES
    )
    block_refs_offset = labels_offset + len(labels)
    total_bytes = block_refs_offset + len(block_refs)
    header = FieldTermBlockHeader(
        magic=FIELD_TERM_BLOCK_MAGIC,
        version=FIELD_TERM_BLOCK_VERSION,
        header_bytes=FIELD_TERM_BLOCK_HEADER_BYTES,
        layout_record_bytes=FIELD_TERM_BLOCK_LAYOUT_BYTES,
        label_record_bytes=FIELD_TERM_BLOCK_LABEL_BYTES,
        block_ref_bytes=FIELD_TERM_BLOCK_REF_BYTES,
        layout_count=len(layout_records),
        label_record_count=len(label_records),
        block_ref_count=total_block_ref_count,
        layout_records_offset=layout_records_offset,
        label_records_offset=label_records_offset,
        labels_offset=labels_offset,
        labels_bytes=len(labels),
        block_refs_offset=block_refs_offset,
        total_bytes=total_bytes,
    )
    payload = b''.join((
        header.pack(),
        b''.join(record.pack() for record in layout_records),
        b''.join(record.pack() for record in label_records),
        bytes(labels),
        bytes(block_refs),
    ))
    validate_field_term_block_metadata_blob(
        payload,
        0,
        len(payload),
        base_records,
    )
    return payload


def pack_field_term_block_stream_metadata(
    field_term_postings: dict[str, list[tuple[int, float]]],
    base_records: int,
    block_rows: int = FIELD_TERM_BLOCK_STREAM_DEFAULT_ROWS,
) -> bytes:
    if base_records < 0:
        raise ValueError('base_records must be non-negative')
    if block_rows <= 0 or block_rows > 64:
        raise ValueError('block_rows must be in [1, 64]')

    labels = bytearray()
    label_records: list[FieldTermBlockStreamLabelRecord] = []
    streams = bytearray()
    total_block_ref_count = 0

    for label in sorted(field_term_postings):
        label_bytes = label.encode('utf-8')
        label_offset = len(labels)
        labels.extend(label_bytes)

        refs_by_block: dict[int, int] = {}
        previous_row = -1
        for row_id, _ in sorted(field_term_postings[label]):
            row = int(row_id)
            if row <= previous_row:
                raise ValueError('field-term rows must sort by row id')
            if row < 0 or row >= base_records:
                raise ValueError('field-term row id is out of range')
            block_id = row // block_rows
            bit = row % block_rows
            refs_by_block[block_id] = (
                refs_by_block.get(block_id, 0) | (1 << bit)
            )
            previous_row = row

        stream_offset = len(streams)
        previous_block = -1
        for block_id in sorted(refs_by_block):
            delta = block_id - previous_block
            if delta <= 0:
                raise ValueError('field-term block ids must be increasing')
            streams.extend(encode_uvarint(delta))
            streams.extend(encode_uvarint(refs_by_block[block_id]))
            previous_block = block_id
        block_ref_count = len(refs_by_block)
        total_block_ref_count += block_ref_count
        label_records.append(FieldTermBlockStreamLabelRecord(
            label_offset=label_offset,
            label_bytes=len(label_bytes),
            stream_offset=stream_offset,
            stream_bytes=len(streams) - stream_offset,
            block_ref_count=block_ref_count,
        ))

    label_records_offset = FIELD_TERM_BLOCK_STREAM_HEADER_BYTES
    labels_offset = (
        label_records_offset +
        len(label_records) * FIELD_TERM_BLOCK_STREAM_LABEL_BYTES
    )
    streams_offset = labels_offset + len(labels)
    total_bytes = streams_offset + len(streams)
    header = FieldTermBlockStreamHeader(
        magic=FIELD_TERM_BLOCK_STREAM_MAGIC,
        version=FIELD_TERM_BLOCK_STREAM_VERSION,
        header_bytes=FIELD_TERM_BLOCK_STREAM_HEADER_BYTES,
        label_record_bytes=FIELD_TERM_BLOCK_STREAM_LABEL_BYTES,
        block_rows=block_rows,
        label_count=len(label_records),
        block_ref_count=total_block_ref_count,
        label_records_offset=label_records_offset,
        labels_offset=labels_offset,
        labels_bytes=len(labels),
        streams_offset=streams_offset,
        streams_bytes=len(streams),
        total_bytes=total_bytes,
    )
    payload = b''.join((
        header.pack(),
        b''.join(record.pack() for record in label_records),
        bytes(labels),
        bytes(streams),
    ))
    validate_field_term_block_stream_metadata_blob(
        payload,
        0,
        len(payload),
        base_records,
    )
    return payload


def pack_tail_compact_metadata(
    field_term_postings: dict[str, list[tuple[int, float]]],
    base_records: int,
    block_rows: int = TAIL_COMPACT_DEFAULT_ROWS,
) -> bytes:
    if base_records < 0:
        raise ValueError('base_records must be non-negative')
    if block_rows <= 0 or block_rows > 64:
        raise ValueError('block_rows must be in [1, 64]')

    labels = bytearray()
    label_records: list[TailCompactLabelRecord] = []
    block_refs = bytearray()
    total_block_ref_count = 0
    total_row_ref_count = 0

    for label in sorted(field_term_postings):
        label_bytes = label.encode('utf-8')
        label_offset = len(labels)
        labels.extend(label_bytes)

        refs_by_block: dict[int, tuple[int, float]] = {}
        previous_row = -1
        for row_id, score in sorted(field_term_postings[label]):
            row = int(row_id)
            lexical_upper = float(score)
            if row <= previous_row:
                raise ValueError('tail-compact rows must sort by row id')
            if row < 0 or row >= base_records:
                raise ValueError('tail-compact row id is out of range')
            if not math.isfinite(lexical_upper) or lexical_upper < 0.0:
                raise ValueError('tail-compact lexical upper must be finite')
            block_id = row // block_rows
            bit = row % block_rows
            bitmap, upper_max = refs_by_block.get(block_id, (0, 0.0))
            refs_by_block[block_id] = (
                bitmap | (1 << bit),
                max(upper_max, lexical_upper),
            )
            previous_row = row
            total_row_ref_count += 1

        block_ref_offset = len(block_refs)
        for block_id in sorted(refs_by_block):
            row_bitmap, lexical_upper_max = refs_by_block[block_id]
            block_refs.extend(TailCompactBlockRef(
                block_id=block_id,
                row_bitmap=row_bitmap,
                lexical_upper_max=lexical_upper_max,
            ).pack())
        block_ref_count = len(refs_by_block)
        total_block_ref_count += block_ref_count
        label_records.append(TailCompactLabelRecord(
            label_offset=label_offset,
            label_bytes=len(label_bytes),
            block_ref_offset=block_ref_offset,
            block_ref_count=block_ref_count,
        ))

    label_records_offset = TAIL_COMPACT_HEADER_BYTES
    labels_offset = (
        label_records_offset +
        len(label_records) * TAIL_COMPACT_LABEL_BYTES
    )
    block_refs_offset = labels_offset + len(labels)
    total_bytes = block_refs_offset + len(block_refs)
    header = TailCompactHeader(
        magic=TAIL_COMPACT_MAGIC,
        version=TAIL_COMPACT_VERSION,
        header_bytes=TAIL_COMPACT_HEADER_BYTES,
        label_record_bytes=TAIL_COMPACT_LABEL_BYTES,
        block_ref_bytes=TAIL_COMPACT_BLOCK_REF_BYTES,
        block_rows=block_rows,
        reserved32=0,
        label_count=len(label_records),
        block_ref_count=total_block_ref_count,
        row_ref_count=total_row_ref_count,
        label_records_offset=label_records_offset,
        labels_offset=labels_offset,
        labels_bytes=len(labels),
        block_refs_offset=block_refs_offset,
        total_bytes=total_bytes,
    )
    payload = b''.join((
        header.pack(),
        b''.join(record.pack() for record in label_records),
        bytes(labels),
        bytes(block_refs),
    ))
    validate_tail_compact_metadata_blob(payload, 0, len(payload), base_records)
    return payload


def normalize_tail_aware_upper_by_row(
    lexical_upper_by_row: (
        dict[int, float] |
        list[float] |
        tuple[float, ...] |
        None
    ),
    base_records: int,
) -> list[float]:
    if lexical_upper_by_row is None:
        return [0.0] * base_records
    if isinstance(lexical_upper_by_row, dict):
        values = [0.0] * base_records
        for row_id, lexical_upper in lexical_upper_by_row.items():
            row = int(row_id)
            value = float(lexical_upper)
            if row < 0 or row >= base_records:
                raise ValueError('tail-aware proof row id is out of range')
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    'tail-aware proof lexical upper must be finite',
                )
            values[row] = value
        return values
    values = [float(value) for value in lexical_upper_by_row]
    if len(values) != base_records:
        raise ValueError('tail-aware proof values must match base_records')
    for value in values:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError('tail-aware proof lexical upper must be finite')
    return values


def pack_tail_aware_proof_metadata(
    base_records: int,
    lexical_upper_by_row: (
        dict[int, float] |
        list[float] |
        tuple[float, ...] |
        None
    ) = None,
    block_rows: int = TAIL_AWARE_PROOF_DEFAULT_ROWS,
) -> bytes:
    if base_records < 0:
        raise ValueError('base_records must be non-negative')
    if block_rows <= 0 or block_rows > 4096:
        raise ValueError('tail-aware proof block rows must be in [1, 4096]')

    lexical_uppers = normalize_tail_aware_upper_by_row(
        lexical_upper_by_row,
        base_records,
    )
    block_count = (
        (base_records + block_rows - 1) // block_rows
        if base_records > 0 else 0
    )
    proof_row_count = block_count * block_rows
    block_records: list[TailAwareProofBlockRecord] = []
    proof_rows: list[TailAwareProofRow] = []

    for block_id in range(block_count):
        row_start = block_id * block_rows
        row_count = min(block_rows, base_records - row_start)
        block_uppers = lexical_uppers[row_start:row_start + row_count]
        lexical_upper_max = max(block_uppers) if block_uppers else 0.0
        block_records.append(TailAwareProofBlockRecord(
            block_id=block_id,
            row_start=row_start,
            row_count=row_count,
            lexical_upper_max=lexical_upper_max,
        ))
        for local_row in range(block_rows):
            row_id = row_start + local_row
            if local_row < row_count:
                proof_rows.append(TailAwareProofRow(
                    row_id=row_id,
                    lexical_upper=lexical_uppers[row_id],
                    flags=TAIL_AWARE_PROOF_ROW_VALID,
                ))
            else:
                proof_rows.append(TailAwareProofRow(
                    row_id=TAIL_AWARE_PROOF_PADDING_ROW,
                    lexical_upper=0.0,
                    flags=0,
                ))

    block_records_offset = TAIL_AWARE_PROOF_HEADER_BYTES
    proof_payload_offset = (
        block_records_offset +
        block_count * TAIL_AWARE_PROOF_BLOCK_BYTES
    )
    total_bytes = (
        proof_payload_offset +
        proof_row_count * TAIL_AWARE_PROOF_ROW_BYTES
    )
    header = TailAwareProofHeader(
        magic=TAIL_AWARE_PROOF_MAGIC,
        version=TAIL_AWARE_PROOF_VERSION,
        header_bytes=TAIL_AWARE_PROOF_HEADER_BYTES,
        block_record_bytes=TAIL_AWARE_PROOF_BLOCK_BYTES,
        proof_payload_bytes=TAIL_AWARE_PROOF_ROW_BYTES,
        block_rows=block_rows,
        reserved32=0,
        row_count=base_records,
        proof_row_count=proof_row_count,
        block_count=block_count,
        block_records_offset=block_records_offset,
        proof_payload_offset=proof_payload_offset,
        total_bytes=total_bytes,
    )
    payload = b''.join((
        header.pack(),
        b''.join(record.pack() for record in block_records),
        b''.join(row.pack() for row in proof_rows),
    ))
    validate_tail_aware_proof_metadata_blob(
        payload,
        0,
        len(payload),
        base_records,
    )
    return payload


def pack_tail_vector_upper_metadata(records: list[Any] | tuple[Any, ...]) -> bytes:
    row_count = len(records)
    if row_count == 0:
        raise ValueError('tail vector-upper metadata requires records')

    first_code = bytes(records[0].code)
    code_bytes_per_record = len(first_code)
    dimensions = code_bytes_per_record
    if dimensions <= 0:
        raise ValueError('tail vector-upper code bytes must be positive')

    row_record_bytes = (
        TAIL_VECTOR_UPPER_ROW_HEADER_BYTES + code_bytes_per_record
    )
    records_offset = TAIL_VECTOR_UPPER_HEADER_BYTES
    total_bytes = records_offset + row_count * row_record_bytes
    header = TailVectorUpperHeader(
        magic=TAIL_VECTOR_UPPER_MAGIC,
        version=TAIL_VECTOR_UPPER_VERSION,
        header_bytes=TAIL_VECTOR_UPPER_HEADER_BYTES,
        row_record_bytes=row_record_bytes,
        row_header_bytes=TAIL_VECTOR_UPPER_ROW_HEADER_BYTES,
        code_bytes_per_record=code_bytes_per_record,
        dimensions=dimensions,
        reserved32=0,
        row_count=row_count,
        record_count=row_count,
        records_offset=records_offset,
        total_bytes=total_bytes,
    )
    row_payloads: list[bytes] = []
    for row_id, record in enumerate(records):
        code = bytes(record.code)
        error = float(record.error)
        if len(code) != code_bytes_per_record:
            raise ValueError('tail vector-upper code stride mismatch')
        if not math.isfinite(error) or error < 0.0:
            raise ValueError('tail vector-upper error is invalid')
        row_payloads.append(TailVectorUpperRow(
            row_id=row_id,
            error=error,
            flags=TAIL_VECTOR_UPPER_ROW_VALID,
            code=code,
        ).pack())

    payload = header.pack() + b''.join(row_payloads)
    validate_tail_vector_upper_metadata_blob(
        payload,
        0,
        len(payload),
        row_count,
        dimensions,
    )
    return payload


def tail_vector_upper_gather_slot_bytes(row_count: int) -> int:
    if row_count <= 0:
        raise ValueError('tail vector-upper gather row count must be positive')
    if row_count <= (1 << 16):
        return 2
    if row_count <= (1 << 32):
        return 4
    return 8


def pack_tail_vector_upper_gather_slot(slot: int, slot_bytes: int) -> bytes:
    if slot < 0:
        raise ValueError('tail vector-upper gather slot must be non-negative')
    if slot_bytes == 2:
        if slot >= (1 << 16):
            raise ValueError('tail vector-upper gather u16 slot overflow')
        return struct.pack('<H', slot)
    if slot_bytes == 4:
        if slot >= (1 << 32):
            raise ValueError('tail vector-upper gather u32 slot overflow')
        return struct.pack('<I', slot)
    if slot_bytes == 8:
        return struct.pack('<Q', slot)
    raise ValueError('unsupported tail vector-upper gather slot width')


def unpack_tail_vector_upper_gather_slot(
    data: bytes,
    offset: int,
    slot_bytes: int,
) -> int:
    if not range_is_valid(len(data), offset, slot_bytes):
        raise ValueError('tail vector-upper gather slot is outside segment')
    if slot_bytes == 2:
        return int(struct.unpack('<H', data[offset:offset + 2])[0])
    if slot_bytes == 4:
        return int(struct.unpack('<I', data[offset:offset + 4])[0])
    if slot_bytes == 8:
        return int(struct.unpack('<Q', data[offset:offset + 8])[0])
    raise ValueError('unsupported tail vector-upper gather slot width')


def pack_tail_vector_upper_gather_metadata(
    records: list[Any] | tuple[Any, ...],
    row_order: list[int] | tuple[int, ...],
) -> bytes:
    row_count = len(records)
    if row_count == 0:
        raise ValueError('tail vector-upper gather metadata requires records')
    if len(row_order) != row_count:
        raise ValueError('tail vector-upper gather order length mismatch')
    if sorted(int(row_id) for row_id in row_order) != list(range(row_count)):
        raise ValueError('tail vector-upper gather order must be a permutation')

    first_code = bytes(records[0].code)
    code_bytes_per_record = len(first_code)
    dimensions = code_bytes_per_record
    if dimensions <= 0:
        raise ValueError('tail vector-upper gather code bytes must be positive')

    row_record_bytes = (
        TAIL_VECTOR_UPPER_ROW_HEADER_BYTES + code_bytes_per_record
    )
    map_slot_bytes = tail_vector_upper_gather_slot_bytes(row_count)
    row_to_slot_offset = TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES
    records_offset = row_to_slot_offset + row_count * 8
    total_bytes = records_offset + row_count * row_record_bytes
    header = TailVectorUpperGatherHeader(
        magic=TAIL_VECTOR_UPPER_GATHER_MAGIC,
        version=TAIL_VECTOR_UPPER_GATHER_VERSION,
        header_bytes=TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES,
        row_record_bytes=row_record_bytes,
        row_header_bytes=TAIL_VECTOR_UPPER_ROW_HEADER_BYTES,
        code_bytes_per_record=code_bytes_per_record,
        dimensions=dimensions,
        map_slot_bytes=map_slot_bytes,
        row_count=row_count,
        record_count=row_count,
        row_to_slot_offset=row_to_slot_offset,
        records_offset=records_offset,
        total_bytes=total_bytes,
    )

    row_to_slot = [0] * row_count
    for slot, row_id_raw in enumerate(row_order):
        row_to_slot[int(row_id_raw)] = slot

    map_payload = b''.join(
        pack_tail_vector_upper_gather_slot(slot, map_slot_bytes)
        for slot in row_to_slot
    )
    row_payloads: list[bytes] = []
    for row_id_raw in row_order:
        row_id = int(row_id_raw)
        record = records[row_id]
        code = bytes(record.code)
        error = float(record.error)
        if len(code) != code_bytes_per_record:
            raise ValueError('tail vector-upper gather code stride mismatch')
        if not math.isfinite(error) or error < 0.0:
            raise ValueError('tail vector-upper gather error is invalid')
        row_payloads.append(TailVectorUpperRow(
            row_id=row_id,
            error=error,
            flags=TAIL_VECTOR_UPPER_ROW_VALID,
            code=code,
        ).pack())

    map_padding = b'\0' * (records_offset - row_to_slot_offset -
                           len(map_payload))
    payload = header.pack() + map_payload + map_padding + b''.join(
        row_payloads
    )
    validate_tail_vector_upper_gather_metadata_blob(
        payload,
        0,
        len(payload),
        row_count,
        dimensions,
    )
    return payload


def pack_tail_vector_upper_active_gather_metadata(
    records: list[Any] | tuple[Any, ...],
    row_order: list[int] | tuple[int, ...],
    active_rows: set[int] | list[int] | tuple[int, ...],
    vector_upper_by_row: list[float] | tuple[float, ...],
) -> bytes:
    row_count = len(records)
    if row_count == 0:
        raise ValueError(
            'tail vector-upper active gather metadata requires records'
        )
    if len(row_order) != row_count:
        raise ValueError(
            'tail vector-upper active gather order length mismatch'
        )
    if sorted(int(row_id) for row_id in row_order) != list(range(row_count)):
        raise ValueError(
            'tail vector-upper active gather order must be a permutation'
        )
    active_row_set = {int(row_id) for row_id in active_rows}
    if any(row_id < 0 or row_id >= row_count for row_id in active_row_set):
        raise ValueError(
            'tail vector-upper active gather row is outside records'
        )
    if len(vector_upper_by_row) != row_count:
        raise ValueError(
            'tail vector-upper active gather vector upper length mismatch'
        )

    active_order = [
        int(row_id)
        for row_id in row_order
        if int(row_id) in active_row_set
    ]
    if not active_order:
        raise ValueError(
            'tail vector-upper active gather metadata requires active rows'
        )

    first_code = bytes(records[0].code)
    code_bytes_per_record = 0
    dimensions = len(first_code)
    if dimensions <= 0:
        raise ValueError(
            'tail vector-upper active gather dimensions must be positive'
        )

    row_record_bytes = TAIL_VECTOR_UPPER_ROW_HEADER_BYTES
    records_offset = TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES
    total_bytes = records_offset + len(active_order) * row_record_bytes
    header = TailVectorUpperActiveGatherHeader(
        magic=TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC,
        version=TAIL_VECTOR_UPPER_ACTIVE_GATHER_VERSION,
        header_bytes=TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES,
        row_record_bytes=row_record_bytes,
        row_header_bytes=TAIL_VECTOR_UPPER_ROW_HEADER_BYTES,
        code_bytes_per_record=code_bytes_per_record,
        dimensions=dimensions,
        reserved32=0,
        row_count=row_count,
        record_count=len(active_order),
        records_offset=records_offset,
        total_bytes=total_bytes,
    )
    row_payloads: list[bytes] = []
    for row_id in active_order:
        vector_upper = float(vector_upper_by_row[row_id])
        if not math.isfinite(vector_upper) or vector_upper < 0.0:
            raise ValueError(
                'tail vector-upper active gather vector upper is invalid'
            )
        row_payloads.append(TailVectorUpperRow(
            row_id=row_id,
            error=vector_upper,
            flags=TAIL_VECTOR_UPPER_ROW_VALID,
            code=b'',
        ).pack())

    payload = header.pack() + b''.join(row_payloads)
    validate_tail_vector_upper_active_gather_metadata_blob(
        payload,
        0,
        len(payload),
        row_count,
        dimensions,
    )
    return payload


def pack_tail_vector_upper_compact_proof_metadata(
    records: list[Any] | tuple[Any, ...],
    row_order_prefix: list[int] | tuple[int, ...],
    vector_upper_by_row: list[float] | tuple[float, ...],
) -> bytes:
    row_count = len(records)
    if len(vector_upper_by_row) != row_count:
        raise ValueError(
            'tail vector-upper compact proof vector upper length mismatch'
        )
    return pack_tail_vector_upper_compact_proof_metadata_for_rows(
        records,
        row_order_prefix,
        [float(vector_upper_by_row[int(row_id)])
         for row_id in row_order_prefix],
    )


def pack_tail_vector_upper_compact_proof_metadata_for_rows(
    records: list[Any] | tuple[Any, ...],
    row_order_prefix: list[int] | tuple[int, ...],
    vector_upper_by_prefix: list[float] | tuple[float, ...],
) -> bytes:
    row_count = len(records)
    if row_count == 0:
        raise ValueError(
            'tail vector-upper compact proof metadata requires records'
        )
    if not row_order_prefix:
        raise ValueError(
            'tail vector-upper compact proof metadata requires prefix rows'
        )
    prefix = [int(row_id) for row_id in row_order_prefix]
    if len(set(prefix)) != len(prefix):
        raise ValueError(
            'tail vector-upper compact proof prefix contains duplicate rows'
        )
    if any(row_id < 0 or row_id >= row_count for row_id in prefix):
        raise ValueError(
            'tail vector-upper compact proof row is outside records'
        )
    if len(vector_upper_by_prefix) != len(prefix):
        raise ValueError(
            'tail vector-upper compact proof prefix vector upper mismatch'
        )

    first_code = bytes(records[0].code)
    code_bytes_per_record = 0
    dimensions = len(first_code)
    if dimensions <= 0:
        raise ValueError(
            'tail vector-upper compact proof dimensions must be positive'
        )

    row_record_bytes = TAIL_VECTOR_UPPER_ROW_HEADER_BYTES
    records_offset = TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES
    total_bytes = records_offset + len(prefix) * row_record_bytes
    header = TailVectorUpperCompactProofHeader(
        magic=TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC,
        version=TAIL_VECTOR_UPPER_COMPACT_PROOF_VERSION,
        header_bytes=TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES,
        row_record_bytes=row_record_bytes,
        row_header_bytes=TAIL_VECTOR_UPPER_ROW_HEADER_BYTES,
        code_bytes_per_record=code_bytes_per_record,
        dimensions=dimensions,
        reserved32=0,
        row_count=row_count,
        record_count=len(prefix),
        records_offset=records_offset,
        total_bytes=total_bytes,
    )
    row_payloads: list[bytes] = []
    for row_id, vector_upper_value in zip(prefix, vector_upper_by_prefix):
        vector_upper = float(vector_upper_value)
        if not math.isfinite(vector_upper) or vector_upper < 0.0:
            raise ValueError(
                'tail vector-upper compact proof vector upper is invalid'
            )
        row_payloads.append(TailVectorUpperRow(
            row_id=row_id,
            error=vector_upper,
            flags=TAIL_VECTOR_UPPER_ROW_VALID,
            code=b'',
        ).pack())

    payload = header.pack() + b''.join(row_payloads)
    validate_tail_vector_upper_compact_proof_metadata_blob(
        payload,
        0,
        len(payload),
        row_count,
        dimensions,
    )
    return payload


def unpack_lexical_row_header(data: bytes, offset: int) -> LexicalRowHeader:
    if not range_is_valid(len(data), offset, LEXICAL_ROW_HEADER_BYTES):
        raise ValueError('lexical row metadata header is outside segment')
    return LexicalRowHeader(*struct.unpack(
        LEXICAL_ROW_HEADER_FORMAT,
        data[offset:offset + LEXICAL_ROW_HEADER_BYTES],
    ))


def validate_lexical_row_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> LexicalRowHeader:
    header = unpack_lexical_row_header(data, offset)
    if header.magic != LEXICAL_ROW_MAGIC:
        raise ValueError('invalid lexical row metadata magic')
    if (
        header.version != LEXICAL_ROW_VERSION or
        header.header_bytes != LEXICAL_ROW_HEADER_BYTES or
        header.field_term_record_bytes != LEXICAL_ROW_FIELD_TERM_BYTES or
        header.posting_record_bytes != LEXICAL_ROW_POSTING_BYTES
    ):
        raise ValueError('unsupported lexical row metadata version/header')
    if header.total_bytes != byte_size:
        raise ValueError('lexical row metadata size mismatch')

    expected_records_offset = LEXICAL_ROW_HEADER_BYTES
    expected_labels_offset = (
        expected_records_offset +
        header.field_term_count * LEXICAL_ROW_FIELD_TERM_BYTES
    )
    expected_postings_offset = expected_labels_offset + header.labels_bytes
    if (
        header.field_term_records_offset != expected_records_offset or
        header.labels_offset != expected_labels_offset or
        header.postings_offset != expected_postings_offset
    ):
        raise ValueError('lexical row metadata offsets are not canonical')

    ranges = [
        (
            header.field_term_records_offset,
            header.field_term_count * LEXICAL_ROW_FIELD_TERM_BYTES,
        ),
        (header.labels_offset, header.labels_bytes),
        (
            header.postings_offset,
            header.total_bytes - header.postings_offset,
        ),
    ]
    for local_offset, length in ranges:
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError('lexical row metadata contains invalid offsets')

    previous_label: str | None = None
    previous_posting_end = 0
    decoded_posting_count = 0
    labels_start = offset + header.labels_offset
    for index in range(header.field_term_count):
        record_offset = (
            offset + header.field_term_records_offset +
            index * LEXICAL_ROW_FIELD_TERM_BYTES
        )
        record = unpack_lexical_upper_field_term_record(data, record_offset)
        if not range_is_valid(
            header.labels_bytes,
            record.label_offset,
            record.label_bytes,
        ):
            raise ValueError('lexical row label range is invalid')
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        if previous_label is not None and label <= previous_label:
            raise ValueError('lexical row labels must be sorted and unique')
        previous_label = label
        if record.posting_offset != previous_posting_end:
            raise ValueError('lexical row postings must be contiguous')
        if record.posting_count > header.posting_count:
            raise ValueError('lexical row posting range is invalid')
        decoded_posting_count += record.posting_count
        if decoded_posting_count > header.posting_count:
            raise ValueError('lexical row posting range is invalid')
        payload_pos = offset + header.postings_offset + record.posting_offset
        payload_limit = offset + header.total_bytes
        previous_row_id = -1
        for posting_index in range(record.posting_count):
            delta, payload_pos = decode_uvarint(
                data,
                payload_pos,
                payload_limit,
            )
            if payload_pos + 4 > payload_limit:
                raise ValueError('lexical row contribution is truncated')
            contribution = struct.unpack('<f', data[payload_pos:payload_pos + 4])[
                0
            ]
            payload_pos += 4
            row_id = delta if previous_row_id < 0 else previous_row_id + delta
            if int(row_id) <= previous_row_id:
                raise ValueError('lexical row postings must sort by row id')
            if int(row_id) >= base_records:
                raise ValueError('lexical row id is out of range')
            if not math.isfinite(float(contribution)) or contribution < 0.0:
                raise ValueError('lexical row contribution is invalid')
            previous_row_id = int(row_id)
        previous_posting_end = payload_pos - offset - header.postings_offset
    if decoded_posting_count != header.posting_count:
        raise ValueError('lexical row posting count mismatch')
    if previous_posting_end != header.total_bytes - header.postings_offset:
        raise ValueError('lexical row postings must be fully referenced')
    return header


def unpack_field_term_block_header(
    data: bytes,
    offset: int,
) -> FieldTermBlockHeader:
    if not range_is_valid(len(data), offset, FIELD_TERM_BLOCK_HEADER_BYTES):
        raise ValueError('field-term block header is outside segment')
    return FieldTermBlockHeader(*struct.unpack(
        FIELD_TERM_BLOCK_HEADER_FORMAT,
        data[offset:offset + FIELD_TERM_BLOCK_HEADER_BYTES],
    ))


def unpack_lexical_row_block_header(
    data: bytes,
    offset: int,
) -> LexicalRowBlockHeader:
    if not range_is_valid(len(data), offset, LEXICAL_ROW_BLOCK_HEADER_BYTES):
        raise ValueError('lexical row block header is outside segment')
    return LexicalRowBlockHeader(*struct.unpack(
        LEXICAL_ROW_BLOCK_HEADER_FORMAT,
        data[offset:offset + LEXICAL_ROW_BLOCK_HEADER_BYTES],
    ))


def unpack_lexical_row_block_label_record(
    data: bytes,
    offset: int,
) -> LexicalRowBlockLabelRecord:
    if not range_is_valid(len(data), offset, LEXICAL_ROW_BLOCK_LABEL_BYTES):
        raise ValueError('lexical row block label is outside segment')
    return LexicalRowBlockLabelRecord(*struct.unpack(
        LEXICAL_ROW_BLOCK_LABEL_FORMAT,
        data[offset:offset + LEXICAL_ROW_BLOCK_LABEL_BYTES],
    ))


def unpack_lexical_row_block_ref(
    data: bytes,
    offset: int,
) -> LexicalRowBlockRef:
    if not range_is_valid(len(data), offset, LEXICAL_ROW_BLOCK_REF_BYTES):
        raise ValueError('lexical row block ref is outside segment')
    return LexicalRowBlockRef(*struct.unpack(
        LEXICAL_ROW_BLOCK_REF_FORMAT,
        data[offset:offset + LEXICAL_ROW_BLOCK_REF_BYTES],
    ))


def validate_lexical_row_block_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> LexicalRowBlockHeader:
    header = unpack_lexical_row_block_header(data, offset)
    if header.magic != LEXICAL_ROW_BLOCK_MAGIC:
        raise ValueError('invalid lexical row block metadata magic')
    if (
        header.version != LEXICAL_ROW_BLOCK_VERSION or
        header.header_bytes != LEXICAL_ROW_BLOCK_HEADER_BYTES or
        header.label_record_bytes != LEXICAL_ROW_BLOCK_LABEL_BYTES or
        header.block_ref_bytes != LEXICAL_ROW_BLOCK_REF_BYTES
    ):
        raise ValueError(
            'unsupported lexical row block metadata version/header'
        )
    if header.total_bytes != byte_size:
        raise ValueError('lexical row block metadata size mismatch')
    if header.block_rows <= 0:
        raise ValueError('lexical row block_rows must be positive')

    expected_label_records_offset = LEXICAL_ROW_BLOCK_HEADER_BYTES
    expected_labels_offset = (
        expected_label_records_offset +
        header.label_count * LEXICAL_ROW_BLOCK_LABEL_BYTES
    )
    expected_block_refs_offset = expected_labels_offset + header.labels_bytes
    expected_total_bytes = (
        expected_block_refs_offset +
        header.block_ref_count * LEXICAL_ROW_BLOCK_REF_BYTES
    )
    if (
        header.label_records_offset != expected_label_records_offset or
        header.labels_offset != expected_labels_offset or
        header.block_refs_offset != expected_block_refs_offset or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError('lexical row block offsets are not canonical')

    ranges = [
        (
            header.label_records_offset,
            header.label_count * LEXICAL_ROW_BLOCK_LABEL_BYTES,
        ),
        (header.labels_offset, header.labels_bytes),
        (
            header.block_refs_offset,
            header.block_ref_count * LEXICAL_ROW_BLOCK_REF_BYTES,
        ),
    ]
    for local_offset, length in ranges:
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError(
                'lexical row block metadata contains invalid offsets'
            )

    block_count = (
        (base_records + header.block_rows - 1) // header.block_rows
        if base_records > 0 else 0
    )
    labels_start = offset + header.labels_offset
    refs_start = offset + header.block_refs_offset
    previous_label: str | None = None
    expected_ref_offset = 0
    for label_index in range(header.label_count):
        record_offset = (
            offset + header.label_records_offset +
            label_index * LEXICAL_ROW_BLOCK_LABEL_BYTES
        )
        record = unpack_lexical_row_block_label_record(data, record_offset)
        if not range_is_valid(
            header.labels_bytes,
            record.label_offset,
            record.label_bytes,
        ):
            raise ValueError('lexical row block label range is invalid')
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        if previous_label is not None and label <= previous_label:
            raise ValueError(
                'lexical row block labels must be sorted and unique'
            )
        previous_label = label
        if record.block_ref_offset != expected_ref_offset:
            raise ValueError('lexical row block refs must be contiguous')
        if not range_is_valid(
            header.block_ref_count * LEXICAL_ROW_BLOCK_REF_BYTES,
            record.block_ref_offset,
            record.block_ref_count * LEXICAL_ROW_BLOCK_REF_BYTES,
        ):
            raise ValueError('lexical row block ref range is invalid')
        previous_block_id = -1
        for ref_index in range(record.block_ref_count):
            ref_offset = (
                refs_start +
                record.block_ref_offset +
                ref_index * LEXICAL_ROW_BLOCK_REF_BYTES
            )
            ref = unpack_lexical_row_block_ref(data, ref_offset)
            if ref.block_id <= previous_block_id:
                raise ValueError(
                    'lexical row block ids must be sorted and unique'
                )
            if ref.block_id >= block_count:
                raise ValueError('lexical row block id is out of range')
            if not math.isfinite(ref.upper) or ref.upper < 0.0:
                raise ValueError('lexical row block upper is invalid')
            previous_block_id = ref.block_id
        expected_ref_offset += (
            record.block_ref_count * LEXICAL_ROW_BLOCK_REF_BYTES
        )

    if expected_ref_offset != (
        header.block_ref_count * LEXICAL_ROW_BLOCK_REF_BYTES
    ):
        raise ValueError('lexical row block refs must be fully referenced')
    return header


def unpack_field_term_block_layout_record(
    data: bytes,
    offset: int,
) -> FieldTermBlockLayoutRecord:
    if not range_is_valid(
        len(data),
        offset,
        FIELD_TERM_BLOCK_LAYOUT_BYTES,
    ):
        raise ValueError('field-term block layout is outside segment')
    return FieldTermBlockLayoutRecord(*struct.unpack(
        FIELD_TERM_BLOCK_LAYOUT_FORMAT,
        data[offset:offset + FIELD_TERM_BLOCK_LAYOUT_BYTES],
    ))


def unpack_field_term_block_label_record(
    data: bytes,
    offset: int,
) -> FieldTermBlockLabelRecord:
    if not range_is_valid(
        len(data),
        offset,
        FIELD_TERM_BLOCK_LABEL_BYTES,
    ):
        raise ValueError('field-term block label is outside segment')
    return FieldTermBlockLabelRecord(*struct.unpack(
        FIELD_TERM_BLOCK_LABEL_FORMAT,
        data[offset:offset + FIELD_TERM_BLOCK_LABEL_BYTES],
    ))


def unpack_field_term_block_ref(
    data: bytes,
    offset: int,
) -> FieldTermBlockRef:
    if not range_is_valid(len(data), offset, FIELD_TERM_BLOCK_REF_BYTES):
        raise ValueError('field-term block ref is outside segment')
    return FieldTermBlockRef(*struct.unpack(
        FIELD_TERM_BLOCK_REF_FORMAT,
        data[offset:offset + FIELD_TERM_BLOCK_REF_BYTES],
    ))


def validate_field_term_block_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> FieldTermBlockHeader:
    header = unpack_field_term_block_header(data, offset)
    if header.magic != FIELD_TERM_BLOCK_MAGIC:
        raise ValueError('invalid field-term block metadata magic')
    if (
        header.version != FIELD_TERM_BLOCK_VERSION or
        header.header_bytes != FIELD_TERM_BLOCK_HEADER_BYTES or
        header.layout_record_bytes != FIELD_TERM_BLOCK_LAYOUT_BYTES or
        header.label_record_bytes != FIELD_TERM_BLOCK_LABEL_BYTES or
        header.block_ref_bytes != FIELD_TERM_BLOCK_REF_BYTES
    ):
        raise ValueError(
            'unsupported field-term block metadata version/header'
        )
    if header.total_bytes != byte_size:
        raise ValueError('field-term block metadata size mismatch')

    expected_layout_records_offset = FIELD_TERM_BLOCK_HEADER_BYTES
    expected_label_records_offset = (
        expected_layout_records_offset +
        header.layout_count * FIELD_TERM_BLOCK_LAYOUT_BYTES
    )
    expected_labels_offset = (
        expected_label_records_offset +
        header.label_record_count * FIELD_TERM_BLOCK_LABEL_BYTES
    )
    expected_block_refs_offset = (
        expected_labels_offset + header.labels_bytes
    )
    expected_total_bytes = (
        expected_block_refs_offset +
        header.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES
    )
    if (
        header.layout_records_offset != expected_layout_records_offset or
        header.label_records_offset != expected_label_records_offset or
        header.labels_offset != expected_labels_offset or
        header.block_refs_offset != expected_block_refs_offset or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError('field-term block offsets are not canonical')

    ranges = [
        (
            header.layout_records_offset,
            header.layout_count * FIELD_TERM_BLOCK_LAYOUT_BYTES,
        ),
        (
            header.label_records_offset,
            header.label_record_count * FIELD_TERM_BLOCK_LABEL_BYTES,
        ),
        (header.labels_offset, header.labels_bytes),
        (
            header.block_refs_offset,
            header.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES,
        ),
    ]
    for local_offset, length in ranges:
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError(
                'field-term block metadata contains invalid offsets'
            )

    labels_start = offset + header.labels_offset
    label_records_start = offset + header.label_records_offset
    block_refs_start = offset + header.block_refs_offset
    expected_label_record_offset = 0
    expected_block_ref_offset = 0
    previous_layout_block_rows = 0
    expected_labels: tuple[str, ...] | None = None

    for layout_index in range(header.layout_count):
        layout_offset = (
            offset + header.layout_records_offset +
            layout_index * FIELD_TERM_BLOCK_LAYOUT_BYTES
        )
        layout = unpack_field_term_block_layout_record(data, layout_offset)
        if layout.block_rows <= 0 or layout.block_rows > 64:
            raise ValueError('field-term block_rows must be in [1, 64]')
        if layout.block_rows <= previous_layout_block_rows:
            raise ValueError('field-term block layouts must be sorted')
        previous_layout_block_rows = layout.block_rows
        if layout.label_record_offset != expected_label_record_offset:
            raise ValueError('field-term block label records must be contiguous')
        if not range_is_valid(
            header.label_record_count * FIELD_TERM_BLOCK_LABEL_BYTES,
            layout.label_record_offset,
            layout.label_record_count * FIELD_TERM_BLOCK_LABEL_BYTES,
        ):
            raise ValueError('field-term block label record range is invalid')

        previous_label: str | None = None
        layout_labels: list[str] = []
        layout_block_ref_count = 0
        for label_index in range(layout.label_record_count):
            record_offset = (
                label_records_start +
                layout.label_record_offset +
                label_index * FIELD_TERM_BLOCK_LABEL_BYTES
            )
            record = unpack_field_term_block_label_record(data, record_offset)
            if not range_is_valid(
                header.labels_bytes,
                record.label_offset,
                record.label_bytes,
            ):
                raise ValueError('field-term block label range is invalid')
            label_start = labels_start + record.label_offset
            label = data[label_start:label_start + record.label_bytes].decode(
                'utf-8'
            )
            if previous_label is not None and label <= previous_label:
                raise ValueError(
                    'field-term block labels must be sorted and unique'
                )
            previous_label = label
            layout_labels.append(label)
            if record.block_ref_offset != expected_block_ref_offset:
                raise ValueError(
                    'field-term block refs must be contiguous'
                )
            if not range_is_valid(
                header.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES,
                record.block_ref_offset,
                record.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES,
            ):
                raise ValueError('field-term block ref range is invalid')
            previous_block_id = -1
            for ref_index in range(record.block_ref_count):
                ref_offset = (
                    block_refs_start +
                    record.block_ref_offset +
                    ref_index * FIELD_TERM_BLOCK_REF_BYTES
                )
                ref = unpack_field_term_block_ref(data, ref_offset)
                if ref.block_id <= previous_block_id:
                    raise ValueError(
                        'field-term block ids must be sorted and unique'
                    )
                if ref.row_bitmap == 0:
                    raise ValueError('field-term row bitmap must be non-zero')
                block_start = ref.block_id * layout.block_rows
                if block_start >= base_records:
                    raise ValueError('field-term block id is out of range')
                valid_bits = min(layout.block_rows, base_records - block_start)
                if valid_bits < 64 and ref.row_bitmap >> valid_bits:
                    raise ValueError('field-term row bitmap is out of range')
                previous_block_id = ref.block_id
            expected_block_ref_offset += (
                record.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES
            )
            layout_block_ref_count += record.block_ref_count

        if layout.block_ref_count != layout_block_ref_count:
            raise ValueError('field-term layout block ref count mismatch')
        if expected_labels is None:
            expected_labels = tuple(layout_labels)
        elif expected_labels != tuple(layout_labels):
            raise ValueError('field-term layouts must share the same labels')
        expected_label_record_offset += (
            layout.label_record_count * FIELD_TERM_BLOCK_LABEL_BYTES
        )

    if expected_label_record_offset != (
        header.label_record_count * FIELD_TERM_BLOCK_LABEL_BYTES
    ):
        raise ValueError('field-term label records must be fully referenced')
    if expected_block_ref_offset != (
            header.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES
    ):
        raise ValueError('field-term block refs must be fully referenced')
    return header


def unpack_field_term_block_stream_header(
    data: bytes,
    offset: int,
) -> FieldTermBlockStreamHeader:
    if not range_is_valid(
        len(data),
        offset,
        FIELD_TERM_BLOCK_STREAM_HEADER_BYTES,
    ):
        raise ValueError('field-term block stream header is outside segment')
    return FieldTermBlockStreamHeader(*struct.unpack(
        FIELD_TERM_BLOCK_STREAM_HEADER_FORMAT,
        data[offset:offset + FIELD_TERM_BLOCK_STREAM_HEADER_BYTES],
    ))


def unpack_field_term_block_stream_label_record(
    data: bytes,
    offset: int,
) -> FieldTermBlockStreamLabelRecord:
    if not range_is_valid(
        len(data),
        offset,
        FIELD_TERM_BLOCK_STREAM_LABEL_BYTES,
    ):
        raise ValueError('field-term block stream label is outside segment')
    return FieldTermBlockStreamLabelRecord(*struct.unpack(
        FIELD_TERM_BLOCK_STREAM_LABEL_FORMAT,
        data[offset:offset + FIELD_TERM_BLOCK_STREAM_LABEL_BYTES],
    ))


def validate_field_term_block_stream_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> FieldTermBlockStreamHeader:
    header = unpack_field_term_block_stream_header(data, offset)
    if header.magic != FIELD_TERM_BLOCK_STREAM_MAGIC:
        raise ValueError('invalid field-term block stream metadata magic')
    if (
        header.version != FIELD_TERM_BLOCK_STREAM_VERSION or
        header.header_bytes != FIELD_TERM_BLOCK_STREAM_HEADER_BYTES or
        header.label_record_bytes != FIELD_TERM_BLOCK_STREAM_LABEL_BYTES
    ):
        raise ValueError(
            'unsupported field-term block stream metadata version/header'
        )
    if header.block_rows <= 0 or header.block_rows > 64:
        raise ValueError('field-term block stream rows must be in [1, 64]')
    if header.total_bytes != byte_size:
        raise ValueError('field-term block stream metadata size mismatch')

    expected_label_records_offset = FIELD_TERM_BLOCK_STREAM_HEADER_BYTES
    expected_labels_offset = (
        expected_label_records_offset +
        header.label_count * FIELD_TERM_BLOCK_STREAM_LABEL_BYTES
    )
    expected_streams_offset = expected_labels_offset + header.labels_bytes
    expected_total_bytes = expected_streams_offset + header.streams_bytes
    if (
        header.label_records_offset != expected_label_records_offset or
        header.labels_offset != expected_labels_offset or
        header.streams_offset != expected_streams_offset or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError('field-term block stream offsets are not canonical')

    ranges = [
        (
            header.label_records_offset,
            header.label_count * FIELD_TERM_BLOCK_STREAM_LABEL_BYTES,
        ),
        (header.labels_offset, header.labels_bytes),
        (header.streams_offset, header.streams_bytes),
    ]
    for local_offset, length in ranges:
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError(
                'field-term block stream metadata contains invalid offsets'
            )

    labels_start = offset + header.labels_offset
    label_records_start = offset + header.label_records_offset
    streams_start = offset + header.streams_offset
    previous_label: str | None = None
    expected_stream_offset = 0
    decoded_block_ref_count = 0

    for label_index in range(header.label_count):
        record_offset = (
            label_records_start +
            label_index * FIELD_TERM_BLOCK_STREAM_LABEL_BYTES
        )
        record = unpack_field_term_block_stream_label_record(
            data,
            record_offset,
        )
        if not range_is_valid(
            header.labels_bytes,
            record.label_offset,
            record.label_bytes,
        ):
            raise ValueError('field-term block stream label range is invalid')
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        if previous_label is not None and label <= previous_label:
            raise ValueError(
                'field-term block stream labels must be sorted and unique'
            )
        previous_label = label
        if record.stream_offset != expected_stream_offset:
            raise ValueError(
                'field-term block stream payloads must be contiguous'
            )
        if not range_is_valid(
            header.streams_bytes,
            record.stream_offset,
            record.stream_bytes,
        ):
            raise ValueError('field-term block stream range is invalid')

        pos = streams_start + record.stream_offset
        limit = pos + record.stream_bytes
        previous_block = -1
        for _ in range(record.block_ref_count):
            delta, pos = decode_uvarint(data, pos, limit)
            if delta <= 0:
                raise ValueError(
                    'field-term block stream deltas must be positive'
                )
            row_bitmap, pos = decode_uvarint(data, pos, limit)
            block_id = previous_block + delta
            block_start = block_id * header.block_rows
            if block_start >= base_records:
                raise ValueError(
                    'field-term block stream id is out of range'
                )
            if row_bitmap == 0:
                raise ValueError(
                    'field-term block stream bitmap must be non-zero'
                )
            valid_bits = min(header.block_rows, base_records - block_start)
            if valid_bits < 64 and row_bitmap >> valid_bits:
                raise ValueError(
                    'field-term block stream bitmap is out of range'
                )
            previous_block = block_id
        if pos != limit:
            raise ValueError('field-term block stream has trailing bytes')
        expected_stream_offset += record.stream_bytes
        decoded_block_ref_count += record.block_ref_count

    if expected_stream_offset != header.streams_bytes:
        raise ValueError('field-term block streams must be fully referenced')
    if decoded_block_ref_count != header.block_ref_count:
        raise ValueError('field-term block stream ref count mismatch')
    return header


def unpack_tail_compact_header(
    data: bytes,
    offset: int,
) -> TailCompactHeader:
    if not range_is_valid(len(data), offset, TAIL_COMPACT_HEADER_BYTES):
        raise ValueError('tail-compact header is outside segment')
    return TailCompactHeader(*struct.unpack(
        TAIL_COMPACT_HEADER_FORMAT,
        data[offset:offset + TAIL_COMPACT_HEADER_BYTES],
    ))


def unpack_tail_compact_label_record(
    data: bytes,
    offset: int,
) -> TailCompactLabelRecord:
    if not range_is_valid(len(data), offset, TAIL_COMPACT_LABEL_BYTES):
        raise ValueError('tail-compact label is outside segment')
    return TailCompactLabelRecord(*struct.unpack(
        TAIL_COMPACT_LABEL_FORMAT,
        data[offset:offset + TAIL_COMPACT_LABEL_BYTES],
    ))


def unpack_tail_compact_block_ref(
    data: bytes,
    offset: int,
) -> TailCompactBlockRef:
    if not range_is_valid(len(data), offset, TAIL_COMPACT_BLOCK_REF_BYTES):
        raise ValueError('tail-compact block ref is outside segment')
    return TailCompactBlockRef(*struct.unpack(
        TAIL_COMPACT_BLOCK_REF_FORMAT,
        data[offset:offset + TAIL_COMPACT_BLOCK_REF_BYTES],
    ))


def validate_tail_compact_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> TailCompactHeader:
    header = unpack_tail_compact_header(data, offset)
    if header.magic != TAIL_COMPACT_MAGIC:
        raise ValueError('invalid tail-compact metadata magic')
    if (
        header.version != TAIL_COMPACT_VERSION or
        header.header_bytes != TAIL_COMPACT_HEADER_BYTES or
        header.label_record_bytes != TAIL_COMPACT_LABEL_BYTES or
        header.block_ref_bytes != TAIL_COMPACT_BLOCK_REF_BYTES
    ):
        raise ValueError('unsupported tail-compact metadata version/header')
    if header.block_rows <= 0 or header.block_rows > 64:
        raise ValueError('tail-compact block rows must be in [1, 64]')
    if header.reserved32 != 0:
        raise ValueError('tail-compact reserved field must be zero')
    if header.total_bytes != byte_size:
        raise ValueError('tail-compact metadata size mismatch')

    expected_label_records_offset = TAIL_COMPACT_HEADER_BYTES
    expected_labels_offset = (
        expected_label_records_offset +
        header.label_count * TAIL_COMPACT_LABEL_BYTES
    )
    expected_block_refs_offset = expected_labels_offset + header.labels_bytes
    expected_total_bytes = (
        expected_block_refs_offset +
        header.block_ref_count * TAIL_COMPACT_BLOCK_REF_BYTES
    )
    if (
        header.label_records_offset != expected_label_records_offset or
        header.labels_offset != expected_labels_offset or
        header.block_refs_offset != expected_block_refs_offset or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError('tail-compact offsets are not canonical')

    ranges = [
        (
            header.label_records_offset,
            header.label_count * TAIL_COMPACT_LABEL_BYTES,
        ),
        (header.labels_offset, header.labels_bytes),
        (
            header.block_refs_offset,
            header.block_ref_count * TAIL_COMPACT_BLOCK_REF_BYTES,
        ),
    ]
    for local_offset, length in ranges:
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError(
                'tail-compact metadata contains invalid offsets'
            )

    labels_start = offset + header.labels_offset
    label_records_start = offset + header.label_records_offset
    block_refs_start = offset + header.block_refs_offset
    previous_label: str | None = None
    expected_block_ref_offset = 0
    decoded_block_ref_count = 0
    decoded_row_ref_count = 0

    for label_index in range(header.label_count):
        record_offset = (
            label_records_start +
            label_index * TAIL_COMPACT_LABEL_BYTES
        )
        record = unpack_tail_compact_label_record(data, record_offset)
        if not range_is_valid(
            header.labels_bytes,
            record.label_offset,
            record.label_bytes,
        ):
            raise ValueError('tail-compact label range is invalid')
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        if previous_label is not None and label <= previous_label:
            raise ValueError('tail-compact labels must be sorted and unique')
        previous_label = label
        if record.block_ref_offset != expected_block_ref_offset:
            raise ValueError('tail-compact block refs must be contiguous')
        if not range_is_valid(
            header.block_ref_count * TAIL_COMPACT_BLOCK_REF_BYTES,
            record.block_ref_offset,
            record.block_ref_count * TAIL_COMPACT_BLOCK_REF_BYTES,
        ):
            raise ValueError('tail-compact block ref range is invalid')

        previous_block = -1
        for ref_index in range(record.block_ref_count):
            ref_offset = (
                block_refs_start +
                record.block_ref_offset +
                ref_index * TAIL_COMPACT_BLOCK_REF_BYTES
            )
            ref = unpack_tail_compact_block_ref(data, ref_offset)
            if ref.block_id <= previous_block:
                raise ValueError(
                    'tail-compact block ids must be strictly increasing'
                )
            block_start = ref.block_id * header.block_rows
            if block_start >= base_records:
                raise ValueError('tail-compact block id is out of range')
            if ref.row_bitmap == 0:
                raise ValueError('tail-compact bitmap must be non-zero')
            valid_bits = min(header.block_rows, base_records - block_start)
            if valid_bits < 64 and ref.row_bitmap >> valid_bits:
                raise ValueError('tail-compact bitmap is out of range')
            if (
                not math.isfinite(ref.lexical_upper_max) or
                ref.lexical_upper_max < 0.0
            ):
                raise ValueError('tail-compact lexical upper is invalid')
            if ref.reserved32 != 0:
                raise ValueError('tail-compact block ref reserved is invalid')
            previous_block = ref.block_id
            decoded_row_ref_count += int(ref.row_bitmap).bit_count()
        expected_block_ref_offset += (
            record.block_ref_count * TAIL_COMPACT_BLOCK_REF_BYTES
        )
        decoded_block_ref_count += record.block_ref_count

    if expected_block_ref_offset != (
        header.block_ref_count * TAIL_COMPACT_BLOCK_REF_BYTES
    ):
        raise ValueError('tail-compact block refs must be fully referenced')
    if decoded_block_ref_count != header.block_ref_count:
        raise ValueError('tail-compact block ref count mismatch')
    if decoded_row_ref_count != header.row_ref_count:
        raise ValueError('tail-compact row ref count mismatch')
    return header


def unpack_tail_aware_proof_header(
    data: bytes,
    offset: int,
) -> TailAwareProofHeader:
    if not range_is_valid(len(data), offset, TAIL_AWARE_PROOF_HEADER_BYTES):
        raise ValueError('tail-aware proof header is outside segment')
    return TailAwareProofHeader(*struct.unpack(
        TAIL_AWARE_PROOF_HEADER_FORMAT,
        data[offset:offset + TAIL_AWARE_PROOF_HEADER_BYTES],
    ))


def unpack_tail_aware_proof_block_record(
    data: bytes,
    offset: int,
) -> TailAwareProofBlockRecord:
    if not range_is_valid(len(data), offset, TAIL_AWARE_PROOF_BLOCK_BYTES):
        raise ValueError('tail-aware proof block is outside segment')
    return TailAwareProofBlockRecord(*struct.unpack(
        TAIL_AWARE_PROOF_BLOCK_FORMAT,
        data[offset:offset + TAIL_AWARE_PROOF_BLOCK_BYTES],
    ))


def unpack_tail_aware_proof_row(
    data: bytes,
    offset: int,
) -> TailAwareProofRow:
    if not range_is_valid(len(data), offset, TAIL_AWARE_PROOF_ROW_BYTES):
        raise ValueError('tail-aware proof row is outside segment')
    return TailAwareProofRow(*struct.unpack(
        TAIL_AWARE_PROOF_ROW_FORMAT,
        data[offset:offset + TAIL_AWARE_PROOF_ROW_BYTES],
    ))


def validate_tail_aware_proof_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> TailAwareProofHeader:
    header = unpack_tail_aware_proof_header(data, offset)
    if header.magic != TAIL_AWARE_PROOF_MAGIC:
        raise ValueError('invalid tail-aware proof metadata magic')
    if (
        header.version != TAIL_AWARE_PROOF_VERSION or
        header.header_bytes != TAIL_AWARE_PROOF_HEADER_BYTES or
        header.block_record_bytes != TAIL_AWARE_PROOF_BLOCK_BYTES or
        header.proof_payload_bytes != TAIL_AWARE_PROOF_ROW_BYTES
    ):
        raise ValueError(
            'unsupported tail-aware proof metadata version/header',
        )
    if header.block_rows <= 0 or header.block_rows > 4096:
        raise ValueError('tail-aware proof block rows must be in [1, 4096]')
    if header.reserved32 != 0:
        raise ValueError('tail-aware proof reserved field must be zero')
    if header.row_count != base_records:
        raise ValueError('tail-aware proof row count must match base records')
    expected_block_count = (
        (base_records + header.block_rows - 1) // header.block_rows
        if base_records > 0 else 0
    )
    expected_proof_row_count = expected_block_count * header.block_rows
    if header.block_count != expected_block_count:
        raise ValueError('tail-aware proof block count mismatch')
    if header.proof_row_count != expected_proof_row_count:
        raise ValueError('tail-aware proof row count mismatch')
    if header.total_bytes != byte_size:
        raise ValueError('tail-aware proof metadata size mismatch')

    expected_block_records_offset = TAIL_AWARE_PROOF_HEADER_BYTES
    expected_payload_offset = (
        expected_block_records_offset +
        header.block_count * TAIL_AWARE_PROOF_BLOCK_BYTES
    )
    expected_total_bytes = (
        expected_payload_offset +
        header.proof_row_count * TAIL_AWARE_PROOF_ROW_BYTES
    )
    if (
        header.block_records_offset != expected_block_records_offset or
        header.proof_payload_offset != expected_payload_offset or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError('tail-aware proof offsets are not canonical')
    for local_offset, length in (
        (
            header.block_records_offset,
            header.block_count * TAIL_AWARE_PROOF_BLOCK_BYTES,
        ),
        (
            header.proof_payload_offset,
            header.proof_row_count * TAIL_AWARE_PROOF_ROW_BYTES,
        ),
    ):
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError(
                'tail-aware proof metadata contains invalid offsets',
            )

    block_records_start = offset + header.block_records_offset
    proof_rows_start = offset + header.proof_payload_offset
    decoded_rows = 0
    for block_index in range(header.block_count):
        block_offset = (
            block_records_start +
            block_index * TAIL_AWARE_PROOF_BLOCK_BYTES
        )
        block = unpack_tail_aware_proof_block_record(data, block_offset)
        expected_row_start = block_index * header.block_rows
        expected_row_count = min(
            header.block_rows,
            max(base_records - expected_row_start, 0),
        )
        if block.block_id != block_index:
            raise ValueError('tail-aware proof block ids must be canonical')
        if block.row_start != expected_row_start:
            raise ValueError('tail-aware proof block row start mismatch')
        if block.row_count != expected_row_count:
            raise ValueError('tail-aware proof block row count mismatch')
        if block.flags != 0:
            raise ValueError('tail-aware proof block flags must be zero')
        if (
            not math.isfinite(block.lexical_upper_max) or
            block.lexical_upper_max < 0.0
        ):
            raise ValueError('tail-aware proof block upper is invalid')

        max_seen = 0.0
        for local_row in range(header.block_rows):
            proof_index = block_index * header.block_rows + local_row
            row_offset = (
                proof_rows_start +
                proof_index * TAIL_AWARE_PROOF_ROW_BYTES
            )
            row = unpack_tail_aware_proof_row(data, row_offset)
            expected_row = expected_row_start + local_row
            if local_row < expected_row_count:
                if row.row_id != expected_row:
                    raise ValueError('tail-aware proof row id mismatch')
                if row.flags != TAIL_AWARE_PROOF_ROW_VALID:
                    raise ValueError('tail-aware proof row flags are invalid')
                if (
                    not math.isfinite(row.lexical_upper) or
                    row.lexical_upper < 0.0
                ):
                    raise ValueError('tail-aware proof row upper is invalid')
                max_seen = max(max_seen, row.lexical_upper)
                decoded_rows += 1
            else:
                if row.row_id != TAIL_AWARE_PROOF_PADDING_ROW:
                    raise ValueError('tail-aware proof padding row mismatch')
                if row.flags != 0 or row.lexical_upper != 0.0:
                    raise ValueError('tail-aware proof padding is invalid')
        if max_seen > block.lexical_upper_max + 1e-6:
            raise ValueError('tail-aware proof block upper is too small')
    if decoded_rows != base_records:
        raise ValueError('tail-aware proof decoded row count mismatch')
    return header


def unpack_tail_vector_upper_header(
    data: bytes,
    offset: int,
) -> TailVectorUpperHeader:
    if not range_is_valid(len(data), offset, TAIL_VECTOR_UPPER_HEADER_BYTES):
        raise ValueError('tail vector-upper header is outside segment')
    return TailVectorUpperHeader(*struct.unpack(
        TAIL_VECTOR_UPPER_HEADER_FORMAT,
        data[offset:offset + TAIL_VECTOR_UPPER_HEADER_BYTES],
    ))


def unpack_tail_vector_upper_gather_header(
    data: bytes,
    offset: int,
) -> TailVectorUpperGatherHeader:
    if not range_is_valid(
        len(data),
        offset,
        TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES,
    ):
        raise ValueError('tail vector-upper gather header is outside segment')
    return TailVectorUpperGatherHeader(*struct.unpack(
        TAIL_VECTOR_UPPER_GATHER_HEADER_FORMAT,
        data[offset:offset + TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES],
    ))


def unpack_tail_vector_upper_active_gather_header(
    data: bytes,
    offset: int,
) -> TailVectorUpperActiveGatherHeader:
    if not range_is_valid(
        len(data),
        offset,
        TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES,
    ):
        raise ValueError(
            'tail vector-upper active gather header is outside segment'
        )
    return TailVectorUpperActiveGatherHeader(*struct.unpack(
        TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_FORMAT,
        data[offset:offset + TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES],
    ))


def unpack_tail_vector_upper_compact_proof_header(
    data: bytes,
    offset: int,
) -> TailVectorUpperCompactProofHeader:
    if not range_is_valid(
        len(data),
        offset,
        TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES,
    ):
        raise ValueError(
            'tail vector-upper compact proof metadata header is outside '
            'segment'
        )
    return TailVectorUpperCompactProofHeader(*struct.unpack(
        TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_FORMAT,
        data[offset:offset + TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES],
    ))


def unpack_tail_vector_upper_row(
    data: bytes,
    offset: int,
    code_bytes_per_record: int,
) -> TailVectorUpperRow:
    row_header_end = offset + TAIL_VECTOR_UPPER_ROW_HEADER_BYTES
    row_end = row_header_end + code_bytes_per_record
    if not range_is_valid(
        len(data),
        offset,
        TAIL_VECTOR_UPPER_ROW_HEADER_BYTES + code_bytes_per_record,
    ):
        raise ValueError('tail vector-upper row is outside segment')
    row_id, error, flags = struct.unpack(
        TAIL_VECTOR_UPPER_ROW_HEADER_FORMAT,
        data[offset:row_header_end],
    )
    return TailVectorUpperRow(
        row_id=row_id,
        error=error,
        flags=flags,
        code=data[row_header_end:row_end],
    )


def validate_tail_vector_upper_gather_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
) -> TailVectorUpperGatherHeader:
    header = unpack_tail_vector_upper_gather_header(data, offset)
    expected_row_record_bytes = (
        TAIL_VECTOR_UPPER_ROW_HEADER_BYTES + header.code_bytes_per_record
    )
    if header.magic != TAIL_VECTOR_UPPER_GATHER_MAGIC:
        raise ValueError('invalid tail vector-upper gather metadata magic')
    if (
        header.version != TAIL_VECTOR_UPPER_GATHER_VERSION or
        header.header_bytes != TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES or
        header.row_header_bytes != TAIL_VECTOR_UPPER_ROW_HEADER_BYTES or
        header.row_record_bytes != expected_row_record_bytes
    ):
        raise ValueError(
            'unsupported tail vector-upper gather metadata version/header'
        )
    if header.map_slot_bytes not in (2, 4, 8):
        raise ValueError('tail vector-upper gather slot width is unsupported')
    if header.map_slot_bytes != tail_vector_upper_gather_slot_bytes(
        header.row_count
    ):
        raise ValueError('tail vector-upper gather slot width is non-canonical')
    if header.row_count != base_records or header.record_count != base_records:
        raise ValueError(
            'tail vector-upper gather row count must match base records'
        )
    if header.dimensions != dimensions:
        raise ValueError(
            'tail vector-upper gather dimensions must match segment'
        )
    if header.code_bytes_per_record != dimensions:
        raise ValueError(
            'tail vector-upper gather code stride must match dimensions'
        )
    if header.row_to_slot_offset != TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES:
        raise ValueError(
            'tail vector-upper gather map offset is not canonical'
        )
    map_end = (
        header.row_to_slot_offset + header.row_count * header.map_slot_bytes
    )
    if header.records_offset < map_end:
        raise ValueError(
            'tail vector-upper gather records overlap compressed map'
        )
    expected_records_offset = header.row_to_slot_offset + header.row_count * 8
    if header.records_offset != expected_records_offset:
        raise ValueError(
            'tail vector-upper gather records offset is not canonical'
        )
    expected_total_bytes = (
        header.records_offset +
        header.record_count * header.row_record_bytes
    )
    if (
        header.total_bytes != byte_size or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError('tail vector-upper gather metadata size mismatch')
    if not range_is_valid(byte_size, header.row_to_slot_offset,
                          header.row_count * header.map_slot_bytes):
        raise ValueError('tail vector-upper gather map range is invalid')
    if not range_is_valid(
        byte_size,
        header.records_offset,
        header.record_count * header.row_record_bytes,
    ):
        raise ValueError('tail vector-upper gather records range is invalid')

    map_start = offset + header.row_to_slot_offset
    records_start = offset + header.records_offset
    seen_slots: set[int] = set()
    seen_rows: set[int] = set()
    for row_id in range(header.row_count):
        slot = unpack_tail_vector_upper_gather_slot(
            data,
            map_start + row_id * header.map_slot_bytes,
            header.map_slot_bytes,
        )
        if slot >= header.record_count:
            raise ValueError('tail vector-upper gather slot is out of range')
        if slot in seen_slots:
            raise ValueError('tail vector-upper gather slot is duplicated')
        seen_slots.add(int(slot))
    for slot in range(header.record_count):
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        if row.row_id >= header.row_count:
            raise ValueError('tail vector-upper gather row id is out of range')
        if row.row_id in seen_rows:
            raise ValueError('tail vector-upper gather row id is duplicated')
        seen_rows.add(int(row.row_id))
        if row.flags != TAIL_VECTOR_UPPER_ROW_VALID:
            raise ValueError('tail vector-upper gather row flags are invalid')
        if not math.isfinite(row.error) or row.error < 0.0:
            raise ValueError('tail vector-upper gather row error is invalid')
        if len(row.code) != header.code_bytes_per_record:
            raise ValueError(
                'tail vector-upper gather row code stride mismatch'
            )
    if seen_rows != set(range(header.row_count)):
        raise ValueError('tail vector-upper gather rows are incomplete')
    return header


def validate_tail_vector_upper_active_gather_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
) -> TailVectorUpperActiveGatherHeader:
    header = unpack_tail_vector_upper_active_gather_header(data, offset)
    expected_row_record_bytes = (
        TAIL_VECTOR_UPPER_ROW_HEADER_BYTES + header.code_bytes_per_record
    )
    if header.magic != TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC:
        raise ValueError(
            'invalid tail vector-upper active gather metadata magic'
        )
    if (
        header.version != TAIL_VECTOR_UPPER_ACTIVE_GATHER_VERSION or
        header.header_bytes != TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES or
        header.row_header_bytes != TAIL_VECTOR_UPPER_ROW_HEADER_BYTES or
        header.row_record_bytes != expected_row_record_bytes
    ):
        raise ValueError(
            'unsupported tail vector-upper active gather metadata '
            'version/header'
        )
    if header.reserved32 != 0:
        raise ValueError(
            'tail vector-upper active gather reserved field must be zero'
        )
    if header.row_count != base_records:
        raise ValueError(
            'tail vector-upper active gather row count must match base records'
        )
    if header.record_count > base_records:
        raise ValueError(
            'tail vector-upper active gather record count is too large'
        )
    if header.record_count == 0:
        raise ValueError(
            'tail vector-upper active gather requires at least one record'
        )
    if header.dimensions != dimensions:
        raise ValueError(
            'tail vector-upper active gather dimensions must match segment'
        )
    if header.code_bytes_per_record != 0:
        raise ValueError(
            'tail vector-upper active gather code stride must be zero'
        )
    if header.records_offset != TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES:
        raise ValueError(
            'tail vector-upper active gather records offset is not canonical'
        )
    expected_total_bytes = (
        header.records_offset +
        header.record_count * header.row_record_bytes
    )
    if (
        header.total_bytes != byte_size or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError(
            'tail vector-upper active gather metadata size mismatch'
        )
    if not range_is_valid(
        byte_size,
        header.records_offset,
        header.record_count * header.row_record_bytes,
    ):
        raise ValueError(
            'tail vector-upper active gather records range is invalid'
        )

    records_start = offset + header.records_offset
    seen_rows: set[int] = set()
    for slot in range(header.record_count):
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        if row.row_id >= header.row_count:
            raise ValueError(
                'tail vector-upper active gather row id is out of range'
            )
        if row.row_id in seen_rows:
            raise ValueError(
                'tail vector-upper active gather row id is duplicated'
            )
        seen_rows.add(int(row.row_id))
        if row.flags != TAIL_VECTOR_UPPER_ROW_VALID:
            raise ValueError(
                'tail vector-upper active gather row flags are invalid'
            )
        if not math.isfinite(row.error) or row.error < 0.0:
            raise ValueError(
                'tail vector-upper active gather row vector upper is invalid'
            )
        if len(row.code) != 0:
            raise ValueError(
                'tail vector-upper active gather row code must be empty'
            )
    return header


def validate_tail_vector_upper_compact_proof_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
) -> TailVectorUpperCompactProofHeader:
    header = unpack_tail_vector_upper_compact_proof_header(data, offset)
    expected_row_record_bytes = (
        TAIL_VECTOR_UPPER_ROW_HEADER_BYTES + header.code_bytes_per_record
    )
    if header.magic != TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC:
        raise ValueError(
            'invalid tail vector-upper compact proof metadata magic'
        )
    if (
        header.version != TAIL_VECTOR_UPPER_COMPACT_PROOF_VERSION or
        header.header_bytes != TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES or
        header.row_header_bytes != TAIL_VECTOR_UPPER_ROW_HEADER_BYTES or
        header.row_record_bytes != expected_row_record_bytes
    ):
        raise ValueError(
            'unsupported tail vector-upper compact proof metadata '
            'version/header'
        )
    if header.reserved32 != 0:
        raise ValueError(
            'tail vector-upper compact proof reserved field must be zero'
        )
    if header.row_count != base_records:
        raise ValueError(
            'tail vector-upper compact proof row count must match base records'
        )
    if header.record_count > base_records:
        raise ValueError(
            'tail vector-upper compact proof record count is too large'
        )
    if header.record_count == 0:
        raise ValueError(
            'tail vector-upper compact proof requires at least one record'
        )
    if header.dimensions != dimensions:
        raise ValueError(
            'tail vector-upper compact proof dimensions must match segment'
        )
    if header.code_bytes_per_record != 0:
        raise ValueError(
            'tail vector-upper compact proof code stride must be zero'
        )
    if header.records_offset != TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES:
        raise ValueError(
            'tail vector-upper compact proof records offset is not canonical'
        )
    expected_total_bytes = (
        header.records_offset +
        header.record_count * header.row_record_bytes
    )
    if (
        header.total_bytes != byte_size or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError(
            'tail vector-upper compact proof metadata size mismatch'
        )
    if not range_is_valid(
        byte_size,
        header.records_offset,
        header.record_count * header.row_record_bytes,
    ):
        raise ValueError(
            'tail vector-upper compact proof records range is invalid'
        )

    records_start = offset + header.records_offset
    seen_rows: set[int] = set()
    for slot in range(header.record_count):
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        if row.row_id >= header.row_count:
            raise ValueError(
                'tail vector-upper compact proof row id is out of range'
            )
        if row.row_id in seen_rows:
            raise ValueError(
                'tail vector-upper compact proof row id is duplicated'
            )
        seen_rows.add(int(row.row_id))
        if row.flags != TAIL_VECTOR_UPPER_ROW_VALID:
            raise ValueError(
                'tail vector-upper compact proof row flags are invalid'
            )
        if not math.isfinite(row.error) or row.error < 0.0:
            raise ValueError(
                'tail vector-upper compact proof row vector upper is invalid'
            )
        if len(row.code) != 0:
            raise ValueError(
                'tail vector-upper compact proof row code must be empty'
            )
    return header


def validate_tail_vector_upper_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
) -> TailVectorUpperHeader:
    header = unpack_tail_vector_upper_header(data, offset)
    expected_row_record_bytes = (
        TAIL_VECTOR_UPPER_ROW_HEADER_BYTES + header.code_bytes_per_record
    )
    if header.magic != TAIL_VECTOR_UPPER_MAGIC:
        raise ValueError('invalid tail vector-upper metadata magic')
    if (
        header.version != TAIL_VECTOR_UPPER_VERSION or
        header.header_bytes != TAIL_VECTOR_UPPER_HEADER_BYTES or
        header.row_header_bytes != TAIL_VECTOR_UPPER_ROW_HEADER_BYTES or
        header.row_record_bytes != expected_row_record_bytes
    ):
        raise ValueError(
            'unsupported tail vector-upper metadata version/header'
        )
    if header.reserved32 != 0:
        raise ValueError('tail vector-upper reserved field must be zero')
    if header.row_count != base_records or header.record_count != base_records:
        raise ValueError('tail vector-upper row count must match base records')
    if header.dimensions != dimensions:
        raise ValueError('tail vector-upper dimensions must match segment')
    if header.code_bytes_per_record != dimensions:
        raise ValueError('tail vector-upper code stride must match dimensions')
    if header.records_offset != TAIL_VECTOR_UPPER_HEADER_BYTES:
        raise ValueError('tail vector-upper records offset is not canonical')
    expected_total_bytes = (
        header.records_offset +
        header.record_count * header.row_record_bytes
    )
    if (
        header.total_bytes != byte_size or
        header.total_bytes != expected_total_bytes
    ):
        raise ValueError('tail vector-upper metadata size mismatch')
    if not range_is_valid(
        byte_size,
        header.records_offset,
        header.record_count * header.row_record_bytes,
    ):
        raise ValueError('tail vector-upper records range is invalid')

    rows_start = offset + header.records_offset
    for row_index in range(header.record_count):
        row = unpack_tail_vector_upper_row(
            data,
            rows_start + row_index * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        if row.row_id != row_index:
            raise ValueError('tail vector-upper row id mismatch')
        if row.flags != TAIL_VECTOR_UPPER_ROW_VALID:
            raise ValueError('tail vector-upper row flags are invalid')
        if not math.isfinite(row.error) or row.error < 0.0:
            raise ValueError('tail vector-upper row error is invalid')
        if len(row.code) != header.code_bytes_per_record:
            raise ValueError('tail vector-upper row code stride mismatch')
    return header


def vector_pq_code_dtype(code_dtype_bytes: int) -> np.dtype[Any]:
    if code_dtype_bytes == 1:
        return np.dtype(np.uint8)
    if code_dtype_bytes == 2:
        return np.dtype('<u2')
    if code_dtype_bytes == 4:
        return np.dtype('<u4')
    raise ValueError('vector PQ code dtype width must be 1, 2, or 4')


def pack_vector_pq_metadata(
    centroids: list[np.ndarray] | tuple[np.ndarray, ...],
    codes: np.ndarray,
    metric: str = 'l2',
) -> bytes:
    if metric not in VECTOR_PQ_METRIC_CODES:
        raise ValueError('unsupported vector PQ metric')
    if not centroids:
        raise ValueError('vector PQ metadata requires centroids')
    if codes.ndim != 2:
        raise ValueError('vector PQ codes must be a two-dimensional array')

    subvector_count = len(centroids)
    row_count = int(codes.shape[0])
    if int(codes.shape[1]) != subvector_count:
        raise ValueError('vector PQ code width must match subvector count')
    dtype = vector_pq_code_dtype(codes.dtype.itemsize)
    canonical_codes = np.ascontiguousarray(codes.astype(dtype, copy=False))

    first = np.asarray(centroids[0], dtype=np.float32)
    if first.ndim != 2:
        raise ValueError('vector PQ centroids must be two-dimensional')
    centroid_count = int(first.shape[0])
    subvector_width = int(first.shape[1])
    if centroid_count <= 0 or subvector_width <= 0:
        raise ValueError('vector PQ centroid dimensions must be positive')

    codebook_parts: list[np.ndarray] = []
    for subspace in centroids:
        values = np.asarray(subspace, dtype=np.float32)
        if values.shape != (centroid_count, subvector_width):
            raise ValueError('vector PQ centroids must share one shape')
        codebook_parts.append(np.ascontiguousarray(values))
    dimensions = subvector_count * subvector_width

    codebook_offset = VECTOR_PQ_HEADER_BYTES
    codebook_payload = b''.join(part.tobytes() for part in codebook_parts)
    codes_offset = codebook_offset + len(codebook_payload)
    codes_payload = canonical_codes.tobytes()
    total_bytes = codes_offset + len(codes_payload)
    header = VectorPqHeader(
        magic=VECTOR_PQ_MAGIC,
        version=VECTOR_PQ_VERSION,
        header_bytes=VECTOR_PQ_HEADER_BYTES,
        dimensions=dimensions,
        subvector_count=subvector_count,
        centroid_count=centroid_count,
        code_dtype_bytes=dtype.itemsize,
        metric=VECTOR_PQ_METRIC_CODES[metric],
        reserved32=0,
        row_count=row_count,
        codebook_offset=codebook_offset,
        codebook_bytes=len(codebook_payload),
        codes_offset=codes_offset,
        codes_bytes=len(codes_payload),
        total_bytes=total_bytes,
    )
    payload = header.pack() + codebook_payload + codes_payload
    validate_vector_pq_metadata_blob(payload, 0, len(payload), row_count)
    return payload


def unpack_vector_pq_header(data: bytes, offset: int) -> VectorPqHeader:
    if not range_is_valid(len(data), offset, VECTOR_PQ_HEADER_BYTES):
        raise ValueError('vector PQ metadata header is outside segment')
    return VectorPqHeader(*struct.unpack(
        VECTOR_PQ_HEADER_FORMAT,
        data[offset:offset + VECTOR_PQ_HEADER_BYTES],
    ))


def validate_vector_pq_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> VectorPqHeader:
    header = unpack_vector_pq_header(data, offset)
    if header.magic != VECTOR_PQ_MAGIC:
        raise ValueError('invalid vector PQ metadata magic')
    if (
        header.version != VECTOR_PQ_VERSION or
        header.header_bytes != VECTOR_PQ_HEADER_BYTES
    ):
        raise ValueError('unsupported vector PQ metadata version/header')
    if header.metric not in VECTOR_PQ_METRIC_NAMES:
        raise ValueError('unsupported vector PQ metric')
    if header.row_count != base_records:
        raise ValueError('vector PQ row count must match base records')
    if header.total_bytes != byte_size:
        raise ValueError('vector PQ metadata size mismatch')
    if header.dimensions <= 0 or header.subvector_count <= 0:
        raise ValueError('vector PQ dimensions must be positive')
    if header.dimensions % header.subvector_count != 0:
        raise ValueError('vector PQ dimensions must divide into subvectors')
    if header.centroid_count <= 0:
        raise ValueError('vector PQ centroid count must be positive')
    vector_pq_code_dtype(header.code_dtype_bytes)

    expected_codebook_offset = VECTOR_PQ_HEADER_BYTES
    subvector_width = header.dimensions // header.subvector_count
    expected_codebook_bytes = (
        header.subvector_count *
        header.centroid_count *
        subvector_width *
        4
    )
    expected_codes_offset = (
        expected_codebook_offset + expected_codebook_bytes
    )
    expected_codes_bytes = (
        header.row_count *
        header.subvector_count *
        header.code_dtype_bytes
    )
    if (
        header.codebook_offset != expected_codebook_offset or
        header.codebook_bytes != expected_codebook_bytes or
        header.codes_offset != expected_codes_offset or
        header.codes_bytes != expected_codes_bytes
    ):
        raise ValueError('vector PQ metadata offsets are not canonical')
    if header.total_bytes != header.codes_offset + header.codes_bytes:
        raise ValueError('vector PQ metadata payload size mismatch')
    for local_offset, length in (
        (header.codebook_offset, header.codebook_bytes),
        (header.codes_offset, header.codes_bytes),
    ):
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError('vector PQ metadata contains invalid offsets')
    return header


def pack_vector_rq_affine_metadata(
    vectors: Any,
    metric: str = 'l2',
) -> bytes:
    if metric != 'l2':
        raise ValueError('unsupported vector RQ-affine metric')
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError('vector RQ-affine payload must be two-dimensional')
    if not np.all(np.isfinite(array)):
        raise ValueError('vector RQ-affine payload must be finite')

    row_count = int(array.shape[0])
    dimensions = int(array.shape[1])
    if row_count <= 0 or dimensions <= 0:
        raise ValueError('vector RQ-affine shape must be positive')

    row_min = np.min(array, axis=1).astype(np.float32)
    row_max = np.max(array, axis=1).astype(np.float32)
    span = row_max - row_min
    row_scale = np.where(span > 0.0, span / 255.0, 1.0).astype(np.float32)
    codes = np.rint(
        (array - row_min.reshape(-1, 1)) / row_scale.reshape(-1, 1)
    )
    codes = np.clip(codes, 0.0, 255.0).astype(np.uint8)
    reconstructed = (
        row_min.reshape(-1, 1) +
        codes.astype(np.float32) * row_scale.reshape(-1, 1)
    )
    reconstructed[span <= 0.0, :] = row_min[span <= 0.0].reshape(-1, 1)
    errors = np.linalg.norm(array - reconstructed, axis=1).astype(np.float32)

    mins_payload = np.ascontiguousarray(row_min).tobytes()
    scales_payload = np.ascontiguousarray(row_scale).tobytes()
    errors_payload = np.ascontiguousarray(errors).tobytes()
    codes_payload = np.ascontiguousarray(codes).tobytes()

    mins_offset = VECTOR_RQ_AFFINE_HEADER_BYTES
    scales_offset = mins_offset + len(mins_payload)
    errors_offset = scales_offset + len(scales_payload)
    codes_offset = errors_offset + len(errors_payload)
    total_bytes = codes_offset + len(codes_payload)
    header = VectorRqAffineHeader(
        magic=VECTOR_RQ_AFFINE_MAGIC,
        version=VECTOR_RQ_AFFINE_VERSION,
        header_bytes=VECTOR_RQ_AFFINE_HEADER_BYTES,
        dimensions=dimensions,
        code_dtype_bytes=VECTOR_RQ_AFFINE_CODE_DTYPE_UINT8,
        scalar_dtype_bytes=VECTOR_RQ_AFFINE_SCALAR_DTYPE_FLOAT32,
        metric=VECTOR_RQ_AFFINE_METRIC_L2,
        reserved32=0,
        row_count=row_count,
        mins_offset=mins_offset,
        mins_bytes=len(mins_payload),
        scales_offset=scales_offset,
        scales_bytes=len(scales_payload),
        errors_offset=errors_offset,
        errors_bytes=len(errors_payload),
        codes_offset=codes_offset,
        codes_bytes=len(codes_payload),
        total_bytes=total_bytes,
    )
    payload = (
        header.pack() +
        mins_payload +
        scales_payload +
        errors_payload +
        codes_payload
    )
    validate_vector_rq_affine_metadata_blob(
        payload,
        0,
        len(payload),
        row_count,
    )
    return payload


def unpack_vector_rq_affine_header(
    data: bytes,
    offset: int,
) -> VectorRqAffineHeader:
    if not range_is_valid(len(data), offset, VECTOR_RQ_AFFINE_HEADER_BYTES):
        raise ValueError('vector RQ-affine metadata header is outside segment')
    return VectorRqAffineHeader(*struct.unpack(
        VECTOR_RQ_AFFINE_HEADER_FORMAT,
        data[offset:offset + VECTOR_RQ_AFFINE_HEADER_BYTES],
    ))


def validate_vector_rq_affine_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> VectorRqAffineHeader:
    header = unpack_vector_rq_affine_header(data, offset)
    if header.magic != VECTOR_RQ_AFFINE_MAGIC:
        raise ValueError('invalid vector RQ-affine metadata magic')
    if (
        header.version != VECTOR_RQ_AFFINE_VERSION or
        header.header_bytes != VECTOR_RQ_AFFINE_HEADER_BYTES
    ):
        raise ValueError('unsupported vector RQ-affine metadata header')
    if header.code_dtype_bytes != VECTOR_RQ_AFFINE_CODE_DTYPE_UINT8:
        raise ValueError('vector RQ-affine codes must be uint8')
    if header.scalar_dtype_bytes != VECTOR_RQ_AFFINE_SCALAR_DTYPE_FLOAT32:
        raise ValueError('vector RQ-affine scalars must be float32')
    if header.metric not in VECTOR_RQ_AFFINE_METRIC_NAMES:
        raise ValueError('unsupported vector RQ-affine metric')
    if header.row_count != base_records:
        raise ValueError('vector RQ-affine row count must match base records')
    if header.dimensions <= 0:
        raise ValueError('vector RQ-affine dimensions must be positive')
    if header.total_bytes != byte_size:
        raise ValueError('vector RQ-affine metadata size mismatch')

    scalar_bytes = header.row_count * header.scalar_dtype_bytes
    code_bytes = (
        header.row_count *
        header.dimensions *
        header.code_dtype_bytes
    )
    if (
        header.mins_offset != VECTOR_RQ_AFFINE_HEADER_BYTES or
        header.mins_bytes != scalar_bytes or
        header.scales_offset != header.mins_offset + header.mins_bytes or
        header.scales_bytes != scalar_bytes or
        header.errors_offset != (
            header.scales_offset + header.scales_bytes
        ) or
        header.errors_bytes != scalar_bytes or
        header.codes_offset != header.errors_offset + header.errors_bytes or
        header.codes_bytes != code_bytes or
        header.total_bytes != header.codes_offset + header.codes_bytes
    ):
        raise ValueError('vector RQ-affine offsets are not canonical')
    for local_offset, length in (
        (header.mins_offset, header.mins_bytes),
        (header.scales_offset, header.scales_bytes),
        (header.errors_offset, header.errors_bytes),
        (header.codes_offset, header.codes_bytes),
    ):
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError('vector RQ-affine contains invalid offsets')

    mins = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.mins_offset,
    )
    scales = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.scales_offset,
    )
    errors = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.errors_offset,
    )
    if (
        not np.all(np.isfinite(mins)) or
        not np.all(np.isfinite(scales)) or
        not np.all(np.isfinite(errors)) or
        np.any(scales < 0.0) or
        np.any(errors < 0.0)
    ):
        raise ValueError('vector RQ-affine scalars must be finite and valid')
    return header


def vector_affine_quant_code_bytes(dimensions: int, code_bits: int) -> int:
    if dimensions <= 0:
        raise ValueError('vector affine quant dimensions must be positive')
    if code_bits not in (4, 8):
        raise ValueError('vector affine quant code bits must be 4 or 8')
    return (dimensions * code_bits + 7) // 8


def pack_vector_affine_quant_codes(codes: np.ndarray, code_bits: int) -> bytes:
    if code_bits == 8:
        return np.ascontiguousarray(codes.astype(np.uint8)).tobytes()
    if code_bits != 4:
        raise ValueError('vector affine quant code bits must be 4 or 8')
    row_count, dimensions = codes.shape
    bytes_per_row = vector_affine_quant_code_bytes(dimensions, code_bits)
    packed = np.zeros((row_count, bytes_per_row), dtype=np.uint8)
    clipped = np.clip(codes, 0, 15).astype(np.uint8)
    for dim in range(dimensions):
        byte_index = dim // 2
        shift = 4 if dim % 2 else 0
        packed[:, byte_index] |= clipped[:, dim] << shift
    return np.ascontiguousarray(packed).tobytes()


def unpack_vector_affine_quant_codes(
    packed: np.ndarray,
    dimensions: int,
    code_bits: int,
) -> np.ndarray:
    if code_bits == 8:
        return np.ascontiguousarray(packed.reshape((-1, dimensions)).copy())
    if code_bits != 4:
        raise ValueError('vector affine quant code bits must be 4 or 8')
    row_count = int(packed.shape[0])
    codes = np.zeros((row_count, dimensions), dtype=np.uint8)
    for dim in range(dimensions):
        byte_index = dim // 2
        shift = 4 if dim % 2 else 0
        codes[:, dim] = (packed[:, byte_index] >> shift) & 0x0F
    return np.ascontiguousarray(codes)


def pack_vector_affine_quant_metadata(
    vectors: Any,
    code_bits: int,
    metric: str = 'l2',
) -> bytes:
    if metric != 'l2':
        raise ValueError('unsupported vector affine quant metric')
    if code_bits not in (4, 8):
        raise ValueError('vector affine quant code bits must be 4 or 8')
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError('vector affine quant payload must be two-dimensional')
    if not np.all(np.isfinite(array)):
        raise ValueError('vector affine quant payload must be finite')

    row_count = int(array.shape[0])
    dimensions = int(array.shape[1])
    if row_count <= 0 or dimensions <= 0:
        raise ValueError('vector affine quant shape must be positive')

    levels = 1 << code_bits
    row_min = np.min(array, axis=1).astype(np.float32)
    row_max = np.max(array, axis=1).astype(np.float32)
    span = row_max - row_min
    row_scale = np.where(span > 0.0, span / (levels - 1), 1.0)
    row_scale = row_scale.astype(np.float32)
    codes = np.rint(
        (array - row_min.reshape(-1, 1)) / row_scale.reshape(-1, 1)
    )
    codes = np.clip(codes, 0.0, float(levels - 1)).astype(np.uint8)
    reconstructed = (
        row_min.reshape(-1, 1) +
        codes.astype(np.float32) * row_scale.reshape(-1, 1)
    )
    reconstructed[span <= 0.0, :] = row_min[span <= 0.0].reshape(-1, 1)
    errors = np.linalg.norm(array - reconstructed, axis=1).astype(np.float32)

    mins_payload = np.ascontiguousarray(row_min).tobytes()
    scales_payload = np.ascontiguousarray(row_scale).tobytes()
    errors_payload = np.ascontiguousarray(errors).tobytes()
    codes_payload = pack_vector_affine_quant_codes(codes, code_bits)

    mins_offset = VECTOR_AFFINE_QUANT_HEADER_BYTES
    scales_offset = mins_offset + len(mins_payload)
    errors_offset = scales_offset + len(scales_payload)
    codes_offset = errors_offset + len(errors_payload)
    total_bytes = codes_offset + len(codes_payload)
    header = VectorAffineQuantHeader(
        magic=VECTOR_AFFINE_QUANT_MAGIC,
        version=VECTOR_AFFINE_QUANT_VERSION,
        header_bytes=VECTOR_AFFINE_QUANT_HEADER_BYTES,
        dimensions=dimensions,
        code_bits=code_bits,
        scalar_dtype_bytes=VECTOR_AFFINE_QUANT_SCALAR_DTYPE_FLOAT32,
        metric=VECTOR_AFFINE_QUANT_METRIC_L2,
        reserved32=0,
        row_count=row_count,
        mins_offset=mins_offset,
        mins_bytes=len(mins_payload),
        scales_offset=scales_offset,
        scales_bytes=len(scales_payload),
        errors_offset=errors_offset,
        errors_bytes=len(errors_payload),
        codes_offset=codes_offset,
        codes_bytes=len(codes_payload),
        total_bytes=total_bytes,
    )
    payload = (
        header.pack() +
        mins_payload +
        scales_payload +
        errors_payload +
        codes_payload
    )
    validate_vector_affine_quant_metadata_blob(
        payload,
        0,
        len(payload),
        row_count,
    )
    return payload


def unpack_vector_affine_quant_header(
    data: bytes,
    offset: int,
) -> VectorAffineQuantHeader:
    if not range_is_valid(
        len(data),
        offset,
        VECTOR_AFFINE_QUANT_HEADER_BYTES,
    ):
        raise ValueError('vector affine quant header is outside segment')
    return VectorAffineQuantHeader(*struct.unpack(
        VECTOR_AFFINE_QUANT_HEADER_FORMAT,
        data[offset:offset + VECTOR_AFFINE_QUANT_HEADER_BYTES],
    ))


def validate_vector_affine_quant_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> VectorAffineQuantHeader:
    header = unpack_vector_affine_quant_header(data, offset)
    if header.magic != VECTOR_AFFINE_QUANT_MAGIC:
        raise ValueError('invalid vector affine quant metadata magic')
    if (
        header.version != VECTOR_AFFINE_QUANT_VERSION or
        header.header_bytes != VECTOR_AFFINE_QUANT_HEADER_BYTES
    ):
        raise ValueError('unsupported vector affine quant metadata header')
    if header.code_bits not in (4, 8):
        raise ValueError('vector affine quant code bits must be 4 or 8')
    if header.scalar_dtype_bytes != VECTOR_AFFINE_QUANT_SCALAR_DTYPE_FLOAT32:
        raise ValueError('vector affine quant scalars must be float32')
    if header.metric not in VECTOR_AFFINE_QUANT_METRIC_NAMES:
        raise ValueError('unsupported vector affine quant metric')
    if header.row_count != base_records:
        raise ValueError('vector affine quant row count must match records')
    if header.dimensions <= 0:
        raise ValueError('vector affine quant dimensions must be positive')
    if header.total_bytes != byte_size:
        raise ValueError('vector affine quant metadata size mismatch')

    scalar_bytes = header.row_count * header.scalar_dtype_bytes
    code_bytes = (
        header.row_count *
        vector_affine_quant_code_bytes(header.dimensions, header.code_bits)
    )
    if (
        header.mins_offset != VECTOR_AFFINE_QUANT_HEADER_BYTES or
        header.mins_bytes != scalar_bytes or
        header.scales_offset != header.mins_offset + header.mins_bytes or
        header.scales_bytes != scalar_bytes or
        header.errors_offset != (
            header.scales_offset + header.scales_bytes
        ) or
        header.errors_bytes != scalar_bytes or
        header.codes_offset != header.errors_offset + header.errors_bytes or
        header.codes_bytes != code_bytes or
        header.total_bytes != header.codes_offset + header.codes_bytes
    ):
        raise ValueError('vector affine quant offsets are not canonical')
    for local_offset, length in (
        (header.mins_offset, header.mins_bytes),
        (header.scales_offset, header.scales_bytes),
        (header.errors_offset, header.errors_bytes),
        (header.codes_offset, header.codes_bytes),
    ):
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError('vector affine quant contains invalid offsets')

    mins = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.mins_offset,
    )
    scales = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.scales_offset,
    )
    errors = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.errors_offset,
    )
    if (
        not np.all(np.isfinite(mins)) or
        not np.all(np.isfinite(scales)) or
        not np.all(np.isfinite(errors)) or
        np.any(scales < 0.0) or
        np.any(errors < 0.0)
    ):
        raise ValueError('vector affine quant scalars must be finite and valid')
    return header


def pack_full_vector_metadata(
    vectors: Any,
    metric: str = 'l2',
) -> bytes:
    if metric != 'l2':
        raise ValueError('unsupported full-vector metric')
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError('full-vector payload must be two-dimensional')
    row_count = int(array.shape[0])
    dimensions = int(array.shape[1])
    if row_count <= 0 or dimensions <= 0:
        raise ValueError('full-vector payload shape must be positive')

    canonical = np.ascontiguousarray(array)
    vectors_payload = canonical.tobytes()
    vectors_offset = FULL_VECTOR_HEADER_BYTES
    total_bytes = vectors_offset + len(vectors_payload)
    header = FullVectorHeader(
        magic=FULL_VECTOR_MAGIC,
        version=FULL_VECTOR_VERSION,
        header_bytes=FULL_VECTOR_HEADER_BYTES,
        dimensions=dimensions,
        dtype_bytes=FULL_VECTOR_DTYPE_FLOAT32,
        metric=FULL_VECTOR_METRIC_L2,
        reserved32=0,
        row_count=row_count,
        vectors_offset=vectors_offset,
        vectors_bytes=len(vectors_payload),
        total_bytes=total_bytes,
    )
    payload = header.pack() + vectors_payload
    validate_full_vector_metadata_blob(payload, 0, len(payload), row_count)
    return payload


def unpack_full_vector_header(data: bytes, offset: int) -> FullVectorHeader:
    if not range_is_valid(len(data), offset, FULL_VECTOR_HEADER_BYTES):
        raise ValueError('full-vector metadata header is outside segment')
    return FullVectorHeader(*struct.unpack(
        FULL_VECTOR_HEADER_FORMAT,
        data[offset:offset + FULL_VECTOR_HEADER_BYTES],
    ))


def validate_full_vector_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> FullVectorHeader:
    header = unpack_full_vector_header(data, offset)
    if header.magic != FULL_VECTOR_MAGIC:
        raise ValueError('invalid full-vector metadata magic')
    if (
        header.version != FULL_VECTOR_VERSION or
        header.header_bytes != FULL_VECTOR_HEADER_BYTES
    ):
        raise ValueError('unsupported full-vector metadata version/header')
    if header.dtype_bytes != FULL_VECTOR_DTYPE_FLOAT32:
        raise ValueError('full-vector metadata must use float32 payloads')
    if header.metric not in FULL_VECTOR_METRIC_NAMES:
        raise ValueError('unsupported full-vector metric')
    if header.row_count != base_records:
        raise ValueError('full-vector row count must match base records')
    if header.dimensions <= 0:
        raise ValueError('full-vector dimensions must be positive')
    if header.vectors_offset != FULL_VECTOR_HEADER_BYTES:
        raise ValueError('full-vector offsets are not canonical')
    if header.total_bytes != byte_size:
        raise ValueError('full-vector metadata size mismatch')
    if header.vectors_bytes != (
        header.row_count * header.dimensions * FULL_VECTOR_DTYPE_FLOAT32
    ):
        raise ValueError('full-vector payload size mismatch')
    if header.vectors_offset + header.vectors_bytes != header.total_bytes:
        raise ValueError('full-vector payload is not contiguous')
    if not range_is_valid(
        byte_size,
        header.vectors_offset,
        header.vectors_bytes,
    ):
        raise ValueError('full-vector metadata contains invalid offsets')
    return header


def read_full_vector_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_full_vector_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['bytes_per_record'] = (
        header.dimensions * header.dtype_bytes
    )
    return payload


def read_full_vector_metadata_arrays_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> tuple[FullVectorHeader, np.ndarray]:
    header = validate_full_vector_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    vectors_start = offset + header.vectors_offset
    vectors_end = vectors_start + header.vectors_bytes
    vectors = np.frombuffer(
        data[vectors_start:vectors_end],
        dtype='<f4',
    ).reshape((header.row_count, header.dimensions))
    return header, vectors


def pack_heap_tid_map_metadata(
    ctids: list[tuple[int, int] | None] | tuple[tuple[int, int] | None, ...],
) -> bytes:
    records = bytearray()
    for item in ctids:
        if item is None:
            record = HeapTidMapRecord(0, 0, 0)
        else:
            block_number, offset_number = item
            if not 0 <= int(block_number) <= 0xffffffff:
                raise ValueError('ctid block number is out of uint32 range')
            if not 0 < int(offset_number) <= 0xffff:
                raise ValueError('ctid offset number is out of uint16 range')
            record = HeapTidMapRecord(
                int(block_number),
                int(offset_number),
            )
        records.extend(record.pack())

    records_offset = HEAP_TID_MAP_HEADER_BYTES
    total_bytes = records_offset + len(records)
    header = HeapTidMapHeader(
        magic=HEAP_TID_MAP_MAGIC,
        version=HEAP_TID_MAP_VERSION,
        header_bytes=HEAP_TID_MAP_HEADER_BYTES,
        record_bytes=HEAP_TID_MAP_RECORD_BYTES,
        flags=0,
        record_count=len(ctids),
        records_offset=records_offset,
        total_bytes=total_bytes,
    )
    blob = header.pack() + bytes(records)
    validate_heap_tid_map_metadata_blob(blob, 0, len(blob), len(ctids))
    return blob


def unpack_heap_tid_map_header(data: bytes, offset: int) -> HeapTidMapHeader:
    if not range_is_valid(len(data), offset, HEAP_TID_MAP_HEADER_BYTES):
        raise ValueError('heap TID map header is outside segment')
    return HeapTidMapHeader(*struct.unpack(
        HEAP_TID_MAP_HEADER_FORMAT,
        data[offset:offset + HEAP_TID_MAP_HEADER_BYTES],
    ))


def unpack_heap_tid_map_record(data: bytes, offset: int) -> HeapTidMapRecord:
    if not range_is_valid(len(data), offset, HEAP_TID_MAP_RECORD_BYTES):
        raise ValueError('heap TID map record is outside segment')
    return HeapTidMapRecord(*struct.unpack(
        HEAP_TID_MAP_RECORD_FORMAT,
        data[offset:offset + HEAP_TID_MAP_RECORD_BYTES],
    ))


def validate_heap_tid_map_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> HeapTidMapHeader:
    header = unpack_heap_tid_map_header(data, offset)
    if header.magic != HEAP_TID_MAP_MAGIC:
        raise ValueError('invalid heap TID map metadata magic')
    if (
        header.version != HEAP_TID_MAP_VERSION or
        header.header_bytes != HEAP_TID_MAP_HEADER_BYTES or
        header.record_bytes != HEAP_TID_MAP_RECORD_BYTES
    ):
        raise ValueError('unsupported heap TID map metadata version/header')
    if header.record_count != base_records:
        raise ValueError('heap TID map count must match base records')
    if header.records_offset != HEAP_TID_MAP_HEADER_BYTES:
        raise ValueError('heap TID map offsets are not canonical')
    if header.total_bytes != byte_size:
        raise ValueError('heap TID map metadata size mismatch')
    if header.total_bytes != (
        header.records_offset + header.record_count * header.record_bytes
    ):
        raise ValueError('heap TID map payload size mismatch')
    for index in range(header.record_count):
        record = unpack_heap_tid_map_record(
            data,
            offset + header.records_offset + index * header.record_bytes,
        )
        valid = (record.flags & HEAP_TID_MAP_RECORD_VALID) != 0
        if valid and record.offset_number == 0:
            raise ValueError('heap TID map contains invalid offset number')
    return header


def read_heap_tid_map_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_heap_tid_map_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    valid_count = 0
    sample: list[dict[str, int | bool | str]] = []
    for index in range(header.record_count):
        record = unpack_heap_tid_map_record(
            data,
            offset + header.records_offset + index * header.record_bytes,
        )
        if record.flags & HEAP_TID_MAP_RECORD_VALID:
            valid_count += 1
        if index < 16:
            sample.append(record.to_dict())
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['valid_count'] = valid_count
    payload['sample'] = sample
    return payload


def pack_score_table_metadata(
    row_scores: tuple[float, ...] | list[float],
) -> bytes:
    payload = bytearray()
    for score in row_scores:
        if not math.isfinite(float(score)):
            raise ValueError('score table values must be finite')
        payload.extend(struct.pack('<f', float(score)))

    scores_offset = SCORE_TABLE_HEADER_BYTES
    total_bytes = scores_offset + len(payload)
    header = ScoreTableHeader(
        magic=SCORE_TABLE_MAGIC,
        version=SCORE_TABLE_VERSION,
        header_bytes=SCORE_TABLE_HEADER_BYTES,
        score_count=len(row_scores),
        scores_offset=scores_offset,
        total_bytes=total_bytes,
    )
    blob = header.pack() + bytes(payload)
    validate_score_table_metadata_blob(blob, 0, len(blob))
    return blob


def unpack_score_table_header(data: bytes, offset: int) -> ScoreTableHeader:
    if not range_is_valid(len(data), offset, SCORE_TABLE_HEADER_BYTES):
        raise ValueError('score table metadata header is outside segment')
    return ScoreTableHeader(*struct.unpack(
        SCORE_TABLE_HEADER_FORMAT,
        data[offset:offset + SCORE_TABLE_HEADER_BYTES],
    ))


def validate_score_table_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
) -> ScoreTableHeader:
    header = unpack_score_table_header(data, offset)
    if header.magic != SCORE_TABLE_MAGIC:
        raise ValueError('invalid score table metadata magic')
    if (
        header.version != SCORE_TABLE_VERSION or
        header.header_bytes != SCORE_TABLE_HEADER_BYTES
    ):
        raise ValueError('unsupported score table metadata version/header')
    if header.scores_offset != SCORE_TABLE_HEADER_BYTES:
        raise ValueError('score table metadata offsets are not canonical')
    if header.total_bytes != byte_size:
        raise ValueError('score table metadata size mismatch')
    if not range_is_valid(byte_size, header.scores_offset, header.score_count * 4):
        raise ValueError('score table metadata contains invalid offsets')
    if header.scores_offset + header.score_count * 4 != header.total_bytes:
        raise ValueError('score table metadata payload size mismatch')

    scores_start = offset + header.scores_offset
    for index in range(header.score_count):
        score = struct.unpack(
            '<f',
            data[scores_start + index * 4:scores_start + index * 4 + 4],
        )[0]
        if not math.isfinite(float(score)):
            raise ValueError('score table values must be finite')
    return header


def read_score_table_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
) -> dict[str, Any]:
    header = validate_score_table_metadata_blob(data, offset, byte_size)
    scores_start = offset + header.scores_offset
    sample_count = min(int(header.score_count), 16)
    scores_sample = [
        struct.unpack(
            '<f',
            data[scores_start + index * 4:scores_start + index * 4 + 4],
        )[0]
        for index in range(sample_count)
    ]
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['fixed_f32_scores_bytes'] = header.score_count * 4
    payload['scores_sample'] = scores_sample
    return payload


def read_lexical_row_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_lexical_row_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['compressed_postings_bytes'] = (
        header.total_bytes - header.postings_offset
    )
    payload['uncompressed_u32_f32_postings_bytes'] = header.posting_count * 8
    return payload


def read_lexical_row_metadata_postings_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, tuple[tuple[int, float], ...]]:
    header = validate_lexical_row_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    labels_start = offset + header.labels_offset
    postings_start = offset + header.postings_offset
    postings_limit = offset + header.total_bytes
    postings_by_label: dict[str, tuple[tuple[int, float], ...]] = {}

    for index in range(header.field_term_count):
        record_offset = (
            offset + header.field_term_records_offset +
            index * LEXICAL_ROW_FIELD_TERM_BYTES
        )
        record = unpack_lexical_upper_field_term_record(data, record_offset)
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        payload_pos = postings_start + record.posting_offset
        previous_row_id = -1
        decoded: list[tuple[int, float]] = []
        for _ in range(record.posting_count):
            delta, payload_pos = decode_uvarint(
                data,
                payload_pos,
                postings_limit,
            )
            contribution = struct.unpack(
                '<f',
                data[payload_pos:payload_pos + 4],
            )[0]
            payload_pos += 4
            row_id = (
                int(delta)
                if previous_row_id < 0
                else previous_row_id + int(delta)
            )
            decoded.append((row_id, float(contribution)))
            previous_row_id = row_id
        postings_by_label[label] = tuple(decoded)

    return postings_by_label


def read_field_term_block_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_field_term_block_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    layout_summaries: list[dict[str, int | float]] = []
    for index in range(header.layout_count):
        layout_offset = (
            offset + header.layout_records_offset +
            index * FIELD_TERM_BLOCK_LAYOUT_BYTES
        )
        layout = unpack_field_term_block_layout_record(data, layout_offset)
        label_record_bytes = (
            layout.label_record_count * FIELD_TERM_BLOCK_LABEL_BYTES
        )
        block_ref_bytes = layout.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES
        single_layout_total_bytes = (
            FIELD_TERM_BLOCK_HEADER_BYTES +
            FIELD_TERM_BLOCK_LAYOUT_BYTES +
            label_record_bytes +
            header.labels_bytes +
            block_ref_bytes
        )
        layout_summaries.append({
            'block_rows': layout.block_rows,
            'label_record_count': layout.label_record_count,
            'label_record_bytes': label_record_bytes,
            'block_ref_count': layout.block_ref_count,
            'block_ref_bytes': block_ref_bytes,
            'single_layout_total_bytes': single_layout_total_bytes,
            'mean_block_refs_per_label': (
                layout.block_ref_count / layout.label_record_count
                if layout.label_record_count else 0.0
            ),
        })

    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['layout_records_bytes'] = (
        header.layout_count * FIELD_TERM_BLOCK_LAYOUT_BYTES
    )
    payload['label_records_bytes'] = (
        header.label_record_count * FIELD_TERM_BLOCK_LABEL_BYTES
    )
    payload['block_refs_bytes'] = (
        header.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES
    )
    payload['layouts'] = layout_summaries
    if layout_summaries:
        best = min(
            layout_summaries,
            key=lambda item: item['single_layout_total_bytes'],
        )
        payload['best_single_layout_block_rows'] = best['block_rows']
        payload['best_single_layout_bytes'] = best[
            'single_layout_total_bytes'
        ]
        payload['best_single_layout_block_refs'] = best['block_ref_count']
        payload['best_single_layout_block_ref_bytes'] = best['block_ref_bytes']
    return payload


def read_lexical_row_block_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_lexical_row_block_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['label_records_bytes'] = (
        header.label_count * LEXICAL_ROW_BLOCK_LABEL_BYTES
    )
    payload['block_refs_bytes'] = (
        header.block_ref_count * LEXICAL_ROW_BLOCK_REF_BYTES
    )
    payload['block_count'] = (
        (base_records + header.block_rows - 1) // header.block_rows
        if base_records > 0 else 0
    )
    payload['mean_block_refs_per_label'] = (
        header.block_ref_count / header.label_count
        if header.label_count else 0.0
    )
    return payload


def read_field_term_block_stream_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_field_term_block_stream_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['label_records_bytes'] = (
        header.label_count * FIELD_TERM_BLOCK_STREAM_LABEL_BYTES
    )
    payload['fixed_block_ref_bytes_equivalent'] = (
        header.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES
    )
    payload['stream_to_fixed_ref_ratio'] = (
        header.streams_bytes /
        (header.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES)
        if header.block_ref_count else 0.0
    )
    payload['bytes_per_block_ref'] = (
        byte_size / header.block_ref_count
        if header.block_ref_count else 0.0
    )
    payload['mean_stream_bytes_per_label'] = (
        header.streams_bytes / header.label_count
        if header.label_count else 0.0
    )
    payload['mean_block_refs_per_label'] = (
        header.block_ref_count / header.label_count
        if header.label_count else 0.0
    )
    return payload


def read_tail_compact_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_tail_compact_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    labels_start = offset + header.labels_offset
    label_records_start = offset + header.label_records_offset
    label_summaries: list[dict[str, int | str]] = []
    for label_index in range(min(header.label_count, 16)):
        record_offset = (
            label_records_start +
            label_index * TAIL_COMPACT_LABEL_BYTES
        )
        record = unpack_tail_compact_label_record(data, record_offset)
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        label_summaries.append(record.to_dict(label))

    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['label_records_bytes'] = (
        header.label_count * TAIL_COMPACT_LABEL_BYTES
    )
    payload['block_refs_bytes'] = (
        header.block_ref_count * TAIL_COMPACT_BLOCK_REF_BYTES
    )
    payload['fixed_block_ref_bytes_equivalent'] = (
        header.block_ref_count * FIELD_TERM_BLOCK_REF_BYTES
    )
    payload['bytes_per_block_ref'] = (
        byte_size / header.block_ref_count
        if header.block_ref_count else 0.0
    )
    payload['mean_block_refs_per_label'] = (
        header.block_ref_count / header.label_count
        if header.label_count else 0.0
    )
    payload['row_refs_per_block_ref'] = (
        header.row_ref_count / header.block_ref_count
        if header.block_ref_count else 0.0
    )
    payload['labels_sample'] = label_summaries
    return payload


def read_tail_aware_proof_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_tail_aware_proof_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    block_records_start = offset + header.block_records_offset
    blocks_sample: list[dict[str, int | float]] = []
    for block_index in range(min(header.block_count, 16)):
        block_offset = (
            block_records_start +
            block_index * TAIL_AWARE_PROOF_BLOCK_BYTES
        )
        block = unpack_tail_aware_proof_block_record(data, block_offset)
        blocks_sample.append(block.to_dict())

    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['block_records_bytes'] = (
        header.block_count * TAIL_AWARE_PROOF_BLOCK_BYTES
    )
    payload['proof_payload_bytes_total'] = (
        header.proof_row_count * TAIL_AWARE_PROOF_ROW_BYTES
    )
    payload['padded_row_count'] = header.proof_row_count - header.row_count
    payload['overread_ratio'] = (
        (header.proof_row_count - header.row_count) / header.row_count
        if header.row_count else 0.0
    )
    payload['bytes_per_real_row'] = (
        byte_size / header.row_count if header.row_count else 0.0
    )
    payload['bytes_per_proof_block'] = (
        header.block_rows * TAIL_AWARE_PROOF_ROW_BYTES
    )
    payload['blocks_sample'] = blocks_sample
    return payload


def read_tail_aware_proof_rows_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    row_ids: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    header = validate_tail_aware_proof_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    requested_rows = sorted({int(row_id) for row_id in row_ids})
    for row_id in requested_rows:
        if row_id < 0 or row_id >= base_records:
            raise ValueError('tail-aware proof requested row is out of range')

    block_ids = sorted({row_id // header.block_rows for row_id in requested_rows})
    proof_rows_start = offset + header.proof_payload_offset
    proof_rows: list[dict[str, int | float]] = []
    for row_id in requested_rows:
        row_offset = proof_rows_start + row_id * TAIL_AWARE_PROOF_ROW_BYTES
        row = unpack_tail_aware_proof_row(data, row_offset)
        if (
            row.row_id != row_id or
            not row.flags & TAIL_AWARE_PROOF_ROW_VALID
        ):
            raise ValueError('requested tail-aware proof row is invalid')
        proof_rows.append(row.to_dict())

    return {
        'format': 'bm25v_tail_aware_proof_projection_v1',
        'requested_rows': requested_rows,
        'requested_row_count': len(requested_rows),
        'block_ids': block_ids,
        'block_count': len(block_ids),
        'block_rows': header.block_rows,
        'proof_row_count': len(proof_rows),
        'proof_payload_bytes': (
            len(proof_rows) * TAIL_AWARE_PROOF_ROW_BYTES
        ),
        'rows': proof_rows,
    }


def read_tail_vector_upper_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
) -> dict[str, Any]:
    header = validate_tail_vector_upper_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
        dimensions,
    )
    rows_start = offset + header.records_offset
    rows_sample: list[dict[str, int | float | str]] = []
    min_error = float('inf')
    max_error = 0.0
    for row_index in range(header.record_count):
        row = unpack_tail_vector_upper_row(
            data,
            rows_start + row_index * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        min_error = min(min_error, row.error)
        max_error = max(max_error, row.error)
        if len(rows_sample) < 8:
            rows_sample.append(row.to_dict())

    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['row_payload_bytes_total'] = (
        header.record_count * header.row_record_bytes
    )
    payload['code_payload_bytes_total'] = (
        header.record_count * header.code_bytes_per_record
    )
    payload['bytes_per_row'] = (
        byte_size / header.row_count if header.row_count else 0.0
    )
    payload['record_bytes_per_row'] = header.row_record_bytes
    payload['min_error'] = 0.0 if min_error == float('inf') else min_error
    payload['max_error'] = max_error
    payload['rows_sample'] = rows_sample
    return payload


def read_tail_vector_upper_rows_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
    row_ids: list[int] | tuple[int, ...],
    include_code: bool = False,
) -> dict[str, Any]:
    header = validate_tail_vector_upper_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
        dimensions,
    )
    requested_rows = sorted({int(row_id) for row_id in row_ids})
    for row_id in requested_rows:
        if row_id < 0 or row_id >= base_records:
            raise ValueError('tail vector-upper requested row is out of range')

    rows_start = offset + header.records_offset
    rows: list[dict[str, int | float | str]] = []
    for row_id in requested_rows:
        row = unpack_tail_vector_upper_row(
            data,
            rows_start + row_id * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        if (
            row.row_id != row_id or
            not row.flags & TAIL_VECTOR_UPPER_ROW_VALID
        ):
            raise ValueError('requested tail vector-upper row is invalid')
        rows.append(row.to_dict(include_code=include_code))

    return {
        'format': 'bm25v_tail_vector_upper_projection_v1',
        'requested_rows': requested_rows,
        'requested_row_count': len(requested_rows),
        'record_count': len(rows),
        'row_record_bytes': header.row_record_bytes,
        'code_bytes_per_record': header.code_bytes_per_record,
        'projection_payload_bytes': len(rows) * header.row_record_bytes,
        'rows': rows,
    }


def read_tail_vector_upper_gather_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
) -> dict[str, Any]:
    header = validate_tail_vector_upper_gather_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
        dimensions,
    )
    map_start = offset + header.row_to_slot_offset
    records_start = offset + header.records_offset
    rows_sample: list[dict[str, int | float | str]] = []
    slot_sample: list[dict[str, int]] = []
    min_error = float('inf')
    max_error = 0.0
    for row_index in range(min(header.row_count, 8)):
        slot = unpack_tail_vector_upper_gather_slot(
            data,
            map_start + row_index * header.map_slot_bytes,
            header.map_slot_bytes,
        )
        slot_sample.append({'row_id': row_index, 'slot': int(slot)})
    for slot in range(header.record_count):
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        min_error = min(min_error, row.error)
        max_error = max(max_error, row.error)
        if len(rows_sample) < 8:
            item = row.to_dict()
            item['vector_upper'] = item.pop('error')
            item['slot'] = slot
            rows_sample.append(item)

    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['row_to_slot_bytes_total'] = (
        header.row_count * header.map_slot_bytes
    )
    payload['row_to_slot_padding_bytes'] = (
        header.records_offset -
        header.row_to_slot_offset -
        payload['row_to_slot_bytes_total']
    )
    payload['row_payload_bytes_total'] = (
        header.record_count * header.row_record_bytes
    )
    payload['code_payload_bytes_total'] = 0
    payload['bytes_per_row'] = (
        byte_size / header.row_count if header.row_count else 0.0
    )
    payload['record_bytes_per_row'] = header.row_record_bytes
    payload['min_vector_upper'] = (
        0.0 if min_error == float('inf') else min_error
    )
    payload['max_vector_upper'] = max_error
    payload['row_to_slot_sample'] = slot_sample
    payload['rows_sample'] = rows_sample
    return payload


def read_tail_vector_upper_active_gather_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
) -> dict[str, Any]:
    header = validate_tail_vector_upper_active_gather_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
        dimensions,
    )
    records_start = offset + header.records_offset
    rows_sample: list[dict[str, int | float | str]] = []
    min_error = float('inf')
    max_error = 0.0
    for slot in range(header.record_count):
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        min_error = min(min_error, row.error)
        max_error = max(max_error, row.error)
        if len(rows_sample) < 8:
            item = row.to_dict()
            item['vector_upper'] = row.error
            item['slot'] = slot
            rows_sample.append(item)

    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['row_payload_bytes_total'] = (
        header.record_count * header.row_record_bytes
    )
    payload['code_payload_bytes_total'] = (
        header.record_count * header.code_bytes_per_record
    )
    payload['bytes_per_active_row'] = (
        byte_size / header.record_count if header.record_count else 0.0
    )
    payload['record_bytes_per_row'] = header.row_record_bytes
    payload['min_error'] = 0.0 if min_error == float('inf') else min_error
    payload['max_error'] = max_error
    payload['rows_sample'] = rows_sample
    return payload


def read_tail_vector_upper_active_gather_rows_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
    slots: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    header = validate_tail_vector_upper_active_gather_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
        dimensions,
    )
    requested_slots = [int(slot) for slot in slots]
    rows: list[dict[str, int | float | str]] = []
    records_start = offset + header.records_offset
    for slot in requested_slots:
        if slot < 0 or slot >= header.record_count:
            raise ValueError(
                'tail vector-upper active gather slot is out of range'
            )
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        item = row.to_dict()
        item['slot'] = slot
        item['vector_upper'] = row.error
        rows.append(item)
    return {
        'format': 'bm25v_tail_vector_upper_active_gather_projection_v1',
        'requested_slots': requested_slots,
        'record_count': len(rows),
        'projection_payload_bytes': len(rows) * header.row_record_bytes,
        'rows': rows,
    }


def read_tail_vector_upper_compact_proof_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
) -> dict[str, Any]:
    header = validate_tail_vector_upper_compact_proof_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
        dimensions,
    )
    records_start = offset + header.records_offset
    rows_sample: list[dict[str, int | float | str]] = []
    min_error = float('inf')
    max_error = 0.0
    for slot in range(header.record_count):
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        min_error = min(min_error, row.error)
        max_error = max(max_error, row.error)
        if len(rows_sample) < 8:
            item = row.to_dict()
            item['vector_upper'] = row.error
            item['slot'] = slot
            rows_sample.append(item)

    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['row_payload_bytes_total'] = (
        header.record_count * header.row_record_bytes
    )
    payload['code_payload_bytes_total'] = (
        header.record_count * header.code_bytes_per_record
    )
    payload['bytes_per_compact_row'] = (
        byte_size / header.record_count if header.record_count else 0.0
    )
    payload['record_bytes_per_row'] = header.row_record_bytes
    payload['min_error'] = 0.0 if min_error == float('inf') else min_error
    payload['max_error'] = max_error
    payload['rows_sample'] = rows_sample
    return payload


def read_tail_vector_upper_compact_proof_rows_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
    slots: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    header = validate_tail_vector_upper_compact_proof_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
        dimensions,
    )
    requested_slots = [int(slot) for slot in slots]
    rows: list[dict[str, int | float | str]] = []
    records_start = offset + header.records_offset
    for slot in requested_slots:
        if slot < 0 or slot >= header.record_count:
            raise ValueError(
                'tail vector-upper compact proof slot is out of range'
            )
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        item = row.to_dict()
        item['slot'] = slot
        item['vector_upper'] = row.error
        rows.append(item)
    return {
        'format': 'bm25v_tail_vector_upper_compact_proof_projection_v1',
        'requested_slots': requested_slots,
        'record_count': len(rows),
        'projection_payload_bytes': len(rows) * header.row_record_bytes,
        'rows': rows,
    }


def read_tail_vector_upper_gather_rows_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
    dimensions: int,
    row_ids: list[int] | tuple[int, ...],
    include_code: bool = False,
) -> dict[str, Any]:
    header = validate_tail_vector_upper_gather_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
        dimensions,
    )
    requested_rows = sorted({int(row_id) for row_id in row_ids})
    for row_id in requested_rows:
        if row_id < 0 or row_id >= base_records:
            raise ValueError(
                'tail vector-upper gather requested row is out of range'
            )

    map_start = offset + header.row_to_slot_offset
    records_start = offset + header.records_offset
    rows: list[dict[str, int | float | str]] = []
    for row_id in requested_rows:
        slot = unpack_tail_vector_upper_gather_slot(
            data,
            map_start + row_id * header.map_slot_bytes,
            header.map_slot_bytes,
        )
        row = unpack_tail_vector_upper_row(
            data,
            records_start + slot * header.row_record_bytes,
            header.code_bytes_per_record,
        )
        if (
            row.row_id != row_id or
            not row.flags & TAIL_VECTOR_UPPER_ROW_VALID
        ):
            raise ValueError(
                'requested tail vector-upper gather row is invalid'
            )
        item = row.to_dict(include_code=include_code)
        item['slot'] = int(slot)
        rows.append(item)

    return {
        'format': 'bm25v_tail_vector_upper_gather_projection_v1',
        'requested_rows': requested_rows,
        'requested_row_count': len(requested_rows),
        'record_count': len(rows),
        'row_record_bytes': header.row_record_bytes,
        'code_bytes_per_record': header.code_bytes_per_record,
        'projection_payload_bytes': len(rows) * header.row_record_bytes,
        'rows': rows,
    }


def read_vector_pq_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_vector_pq_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['subvector_width'] = header.dimensions // header.subvector_count
    payload['codebook_float_count'] = header.codebook_bytes // 4
    payload['codes_per_row'] = header.subvector_count
    payload['codes_bytes_per_row'] = (
        header.subvector_count * header.code_dtype_bytes
    )
    return payload


def read_vector_pq_metadata_arrays_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> tuple[VectorPqHeader, tuple[np.ndarray, ...], np.ndarray]:
    header = validate_vector_pq_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    subvector_width = header.dimensions // header.subvector_count
    codebook_start = offset + header.codebook_offset
    codebook_end = codebook_start + header.codebook_bytes
    codebook = np.frombuffer(
        data[codebook_start:codebook_end],
        dtype=np.dtype('<f4'),
    ).reshape((
        header.subvector_count,
        header.centroid_count,
        subvector_width,
    ))
    centroids = tuple(
        np.ascontiguousarray(codebook[index].copy())
        for index in range(header.subvector_count)
    )

    codes_start = offset + header.codes_offset
    codes_end = codes_start + header.codes_bytes
    codes = np.frombuffer(
        data[codes_start:codes_end],
        dtype=vector_pq_code_dtype(header.code_dtype_bytes),
    ).reshape((header.row_count, header.subvector_count))
    return header, centroids, np.ascontiguousarray(codes.copy())


def read_vector_rq_affine_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_vector_rq_affine_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['codes_bytes_per_row'] = header.dimensions
    payload['scalar_bytes_per_row'] = 3 * header.scalar_dtype_bytes
    payload['total_bytes_per_row'] = (
        header.dimensions + payload['scalar_bytes_per_row']
    )
    return payload


def read_vector_rq_affine_metadata_arrays_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> tuple[VectorRqAffineHeader, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    header = validate_vector_rq_affine_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    mins = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.mins_offset,
    ).copy()
    scales = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.scales_offset,
    ).copy()
    errors = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.errors_offset,
    ).copy()
    codes = np.frombuffer(
        data,
        dtype=np.uint8,
        count=header.row_count * header.dimensions,
        offset=offset + header.codes_offset,
    ).reshape((header.row_count, header.dimensions)).copy()
    return header, mins, scales, errors, codes


def read_vector_affine_quant_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> dict[str, Any]:
    header = validate_vector_affine_quant_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['codes_bytes_per_row'] = vector_affine_quant_code_bytes(
        header.dimensions,
        header.code_bits,
    )
    payload['scalar_bytes_per_row'] = 3 * header.scalar_dtype_bytes
    payload['total_bytes_per_row'] = (
        payload['codes_bytes_per_row'] +
        payload['scalar_bytes_per_row']
    )
    return payload


def read_vector_affine_quant_metadata_arrays_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    base_records: int,
) -> tuple[
    VectorAffineQuantHeader,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    header = validate_vector_affine_quant_metadata_blob(
        data,
        offset,
        byte_size,
        base_records,
    )
    mins = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.mins_offset,
    ).copy()
    scales = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.scales_offset,
    ).copy()
    errors = np.frombuffer(
        data,
        dtype='<f4',
        count=header.row_count,
        offset=offset + header.errors_offset,
    ).copy()
    packed = np.frombuffer(
        data,
        dtype=np.uint8,
        count=header.codes_bytes,
        offset=offset + header.codes_offset,
    ).reshape((
        header.row_count,
        vector_affine_quant_code_bytes(header.dimensions, header.code_bits),
    )).copy()
    codes = unpack_vector_affine_quant_codes(
        packed,
        header.dimensions,
        header.code_bits,
    )
    return header, mins, scales, errors, codes


def pack_vector_field_metadata(
    fields: list[dict[str, Any]],
) -> bytes:
    if not fields:
        raise ValueError('vector field metadata requires at least one field')
    payload = {
        'format': 'bm25v_vector_field_metadata_v1',
        'fields': fields,
    }
    payload_bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    header = VectorFieldHeader(
        magic=VECTOR_FIELD_MAGIC,
        version=VECTOR_FIELD_VERSION,
        header_bytes=VECTOR_FIELD_HEADER_BYTES,
        field_count=len(fields),
        reserved32=0,
        payload_offset=VECTOR_FIELD_HEADER_BYTES,
        payload_bytes=len(payload_bytes),
    )
    blob = header.pack() + payload_bytes
    validate_vector_field_metadata_blob(blob, 0, len(blob))
    return blob


def unpack_vector_field_header(data: bytes, offset: int) -> VectorFieldHeader:
    if not range_is_valid(len(data), offset, VECTOR_FIELD_HEADER_BYTES):
        raise ValueError('vector field metadata header is outside segment')
    return VectorFieldHeader(*struct.unpack(
        VECTOR_FIELD_HEADER_FORMAT,
        data[offset:offset + VECTOR_FIELD_HEADER_BYTES],
    ))


def validate_vector_field_payload(payload: dict[str, Any]) -> None:
    if payload.get('format') != 'bm25v_vector_field_metadata_v1':
        raise ValueError('unsupported vector field metadata format')
    fields = payload.get('fields')
    if not isinstance(fields, list) or not fields:
        raise ValueError('vector field metadata requires fields')
    seen_names: set[str] = set()
    for field in fields:
        if not isinstance(field, dict):
            raise ValueError('vector field metadata field must be an object')
        name = field.get('field_name')
        if not isinstance(name, str) or not name:
            raise ValueError('vector field metadata requires field_name')
        if name in seen_names:
            raise ValueError('vector field metadata field names must be unique')
        seen_names.add(name)
        for key in ('source_precision', 'index_precision'):
            value = field.get(key)
            if value not in ('f64', 'f32', 'f16', 'q8', 'q4'):
                raise ValueError(
                    f'vector field metadata has unsupported {key}'
                )
        if not isinstance(field.get('exact'), bool):
            raise ValueError('vector field metadata exact must be boolean')
        dimensions = field.get('dimensions')
        if not isinstance(dimensions, int) or dimensions <= 0:
            raise ValueError('vector field metadata dimensions must be positive')
        sections = field.get('storage_sections')
        if not isinstance(sections, list) or not sections:
            raise ValueError('vector field metadata requires storage_sections')
        for section in sections:
            if not isinstance(section, str) or len(section) != 8:
                raise ValueError('vector field section tags must be strings')


def validate_vector_field_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
) -> VectorFieldHeader:
    header = unpack_vector_field_header(data, offset)
    if header.magic != VECTOR_FIELD_MAGIC:
        raise ValueError('invalid vector field metadata magic')
    if (
        header.version != VECTOR_FIELD_VERSION or
        header.header_bytes != VECTOR_FIELD_HEADER_BYTES
    ):
        raise ValueError('unsupported vector field metadata header')
    if header.field_count <= 0:
        raise ValueError('vector field metadata field count must be positive')
    if header.payload_offset != VECTOR_FIELD_HEADER_BYTES:
        raise ValueError('vector field metadata offset is not canonical')
    if header.payload_bytes == 0:
        raise ValueError('vector field metadata payload must not be empty')
    if header.payload_offset + header.payload_bytes != byte_size:
        raise ValueError('vector field metadata size mismatch')
    if not range_is_valid(byte_size, header.payload_offset, header.payload_bytes):
        raise ValueError('vector field metadata payload range is invalid')
    payload_start = offset + header.payload_offset
    payload_end = payload_start + header.payload_bytes
    try:
        payload = json.loads(data[payload_start:payload_end].decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('vector field metadata payload is not valid JSON') from exc
    validate_vector_field_payload(payload)
    if len(payload['fields']) != header.field_count:
        raise ValueError('vector field metadata field count mismatch')
    return header


def read_vector_field_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
) -> dict[str, Any]:
    header = validate_vector_field_metadata_blob(data, offset, byte_size)
    payload_start = offset + header.payload_offset
    payload_end = payload_start + header.payload_bytes
    payload = json.loads(data[payload_start:payload_end].decode('utf-8'))
    summary = header.to_dict()
    summary['offset'] = offset
    summary['bytes'] = byte_size
    summary['fields'] = payload['fields']
    return summary


def read_section_directory_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    directory_offset: int,
) -> dict[str, Any]:
    header = validate_section_directory_blob(
        data,
        offset,
        byte_size,
        directory_offset,
    )
    records: list[dict[str, int | str]] = []
    for index in range(header.section_count):
        record = unpack_section_directory_record(
            data,
            offset + header.section_records_offset +
            index * SECTION_DIRECTORY_RECORD_BYTES,
        )
        records.append(record.to_dict())
    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['sections'] = records
    return payload


def pack_section_directory(
    sections: list[tuple[bytes, bytes]],
    directory_offset: int,
) -> bytes:
    if not sections:
        raise ValueError('section directory requires at least one section')

    normalized: list[tuple[bytes, bytes]] = []
    seen: set[bytes] = set()
    for tag, payload in sections:
        if len(tag) != 8:
            raise ValueError('section tag must be exactly 8 bytes')
        if tag in seen:
            raise ValueError('section tags must be unique')
        seen.add(tag)
        normalized.append((tag, bytes(payload)))
    normalized.sort(key=lambda item: item[0])

    records_offset = SECTION_DIRECTORY_HEADER_BYTES
    payload_offset = (
        directory_offset +
        SECTION_DIRECTORY_HEADER_BYTES +
        len(normalized) * SECTION_DIRECTORY_RECORD_BYTES
    )
    records: list[SectionDirectoryRecord] = []
    payloads = bytearray()
    running_offset = payload_offset
    for tag, payload in normalized:
        records.append(SectionDirectoryRecord(
            tag=tag,
            section_offset=running_offset,
            section_bytes=len(payload),
        ))
        payloads.extend(payload)
        running_offset += len(payload)

    total_bytes = running_offset - directory_offset
    header = SectionDirectoryHeader(
        magic=SECTION_DIRECTORY_MAGIC,
        version=SECTION_DIRECTORY_VERSION,
        header_bytes=SECTION_DIRECTORY_HEADER_BYTES,
        section_record_bytes=SECTION_DIRECTORY_RECORD_BYTES,
        section_count=len(records),
        section_records_offset=records_offset,
        total_bytes=total_bytes,
    )
    blob = b''.join((
        header.pack(),
        b''.join(record.pack() for record in records),
        bytes(payloads),
    ))
    validate_section_directory_blob(blob, 0, len(blob), directory_offset)
    return blob


def unpack_section_directory_header(
    data: bytes,
    offset: int,
) -> SectionDirectoryHeader:
    if not range_is_valid(len(data), offset, SECTION_DIRECTORY_HEADER_BYTES):
        raise ValueError('section directory header is outside segment')
    return SectionDirectoryHeader(*struct.unpack(
        SECTION_DIRECTORY_HEADER_FORMAT,
        data[offset:offset + SECTION_DIRECTORY_HEADER_BYTES],
    ))


def unpack_section_directory_record(
    data: bytes,
    offset: int,
) -> SectionDirectoryRecord:
    if not range_is_valid(len(data), offset, SECTION_DIRECTORY_RECORD_BYTES):
        raise ValueError('section directory record is outside segment')
    return SectionDirectoryRecord(*struct.unpack(
        SECTION_DIRECTORY_RECORD_FORMAT,
        data[offset:offset + SECTION_DIRECTORY_RECORD_BYTES],
    ))


def validate_section_directory_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    directory_offset: int,
) -> SectionDirectoryHeader:
    header = unpack_section_directory_header(data, offset)
    if header.magic != SECTION_DIRECTORY_MAGIC:
        raise ValueError('invalid section directory magic')
    if (
        header.version != SECTION_DIRECTORY_VERSION or
        header.header_bytes != SECTION_DIRECTORY_HEADER_BYTES or
        header.section_record_bytes != SECTION_DIRECTORY_RECORD_BYTES
    ):
        raise ValueError('unsupported section directory version/header')
    if header.total_bytes != byte_size:
        raise ValueError('section directory size mismatch')
    expected_records_offset = SECTION_DIRECTORY_HEADER_BYTES
    expected_payload_offset = (
        directory_offset +
        SECTION_DIRECTORY_HEADER_BYTES +
        header.section_count * SECTION_DIRECTORY_RECORD_BYTES
    )
    if header.section_records_offset != expected_records_offset:
        raise ValueError('section directory records offset is not canonical')
    if not range_is_valid(
        byte_size,
        header.section_records_offset,
        header.section_count * SECTION_DIRECTORY_RECORD_BYTES,
    ):
        raise ValueError('section directory records range is invalid')

    previous_tag: bytes | None = None
    running_offset = expected_payload_offset
    for index in range(header.section_count):
        record = unpack_section_directory_record(
            data,
            offset + header.section_records_offset +
            index * SECTION_DIRECTORY_RECORD_BYTES,
        )
        if previous_tag is not None and record.tag <= previous_tag:
            raise ValueError('section directory tags must be sorted and unique')
        previous_tag = record.tag
        if record.section_offset != running_offset:
            raise ValueError('section directory sections must be contiguous')
        if not range_is_valid(
            byte_size,
            record.section_offset - directory_offset,
            record.section_bytes,
        ):
            raise ValueError('section directory section range is invalid')
        running_offset += record.section_bytes
    if running_offset - directory_offset != header.total_bytes:
        raise ValueError('section directory payload size mismatch')
    return header


def find_shard_forest_section(
    data: bytes,
    offset: int,
    byte_size: int,
    tag: bytes,
) -> tuple[int, int] | None:
    if len(tag) != 8:
        raise ValueError('section tag must be exactly 8 bytes')
    header = unpack_shard_forest_header(data, offset)
    extension_offset = header.metadata_extension_offset
    if extension_offset == 0:
        return None
    if not range_is_valid(byte_size, extension_offset, 8):
        raise ValueError('shard forest metadata extension range is invalid')

    magic = data[offset + extension_offset:offset + extension_offset + 8]
    if magic == tag:
        return offset + extension_offset, byte_size - extension_offset
    if magic != SECTION_DIRECTORY_MAGIC:
        return None

    directory_header = validate_section_directory_blob(
        data,
        offset + extension_offset,
        byte_size - extension_offset,
        extension_offset,
    )
    for index in range(directory_header.section_count):
        record = unpack_section_directory_record(
            data,
            offset + extension_offset +
            directory_header.section_records_offset +
            index * SECTION_DIRECTORY_RECORD_BYTES,
        )
        if record.tag == tag:
            return offset + record.section_offset, record.section_bytes
    return None


def unpack_shard_forest_header(data: bytes, offset: int) -> ShardForestHeader:
    if not range_is_valid(len(data), offset, SHARD_FOREST_HEADER_BYTES):
        raise ValueError('shard forest metadata header is outside segment')
    return ShardForestHeader(*struct.unpack(
        SHARD_FOREST_HEADER_FORMAT,
        data[offset:offset + SHARD_FOREST_HEADER_BYTES],
    ))


def unpack_shard_forest_record(data: bytes, offset: int) -> ShardForestRecord:
    if not range_is_valid(len(data), offset, SHARD_FOREST_RECORD_BYTES):
        raise ValueError('shard forest record is outside metadata')
    return ShardForestRecord(*struct.unpack(
        SHARD_FOREST_RECORD_FORMAT,
        data[offset:offset + SHARD_FOREST_RECORD_BYTES],
    ))


def validate_shard_forest_metadata_extension(
    data: bytes,
    offset: int,
    header: ShardForestHeader,
    byte_size: int,
    dimensions: int,
    base_records: int,
) -> tuple[int, int]:
    extension_offset = header.metadata_extension_offset
    if extension_offset == 0:
        return 0, 0
    if not range_is_valid(byte_size, extension_offset, 8):
        raise ValueError('shard forest metadata extension range is invalid')

    magic = data[offset + extension_offset:offset + extension_offset + 8]
    if magic == LEXICAL_UPPER_MAGIC:
        lexical_header = validate_lexical_upper_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
        )
        return lexical_header.field_term_count, lexical_header.posting_count
    if magic == VECTOR_PQ_MAGIC:
        validate_vector_pq_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
        )
        return 0, 0
    if magic == VECTOR_RQ_AFFINE_MAGIC:
        rq_header = validate_vector_rq_affine_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
        )
        if rq_header.dimensions != dimensions:
            raise ValueError(
                'vector RQ-affine dimensions must match segment dimensions'
            )
        return 0, 0
    if magic == VECTOR_AFFINE_QUANT_MAGIC:
        quant_header = validate_vector_affine_quant_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
        )
        if quant_header.dimensions != dimensions:
            raise ValueError(
                'vector affine quant dimensions must match segment dimensions'
            )
        return 0, 0
    if magic == VECTOR_FIELD_MAGIC:
        validate_vector_field_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
        )
        return 0, 0
    if magic == FULL_VECTOR_MAGIC:
        full_vector_header = validate_full_vector_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
        )
        if full_vector_header.dimensions != dimensions:
            raise ValueError(
                'full-vector dimensions must match segment dimensions'
            )
        return 0, 0
    if magic == HEAP_TID_MAP_MAGIC:
        validate_heap_tid_map_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
        )
        return 0, 0
    if magic == TAIL_AWARE_PROOF_MAGIC:
        validate_tail_aware_proof_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
        )
        return 0, 0
    if magic == TAIL_VECTOR_UPPER_MAGIC:
        validate_tail_vector_upper_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
            dimensions,
        )
        return 0, 0
    if magic == TAIL_VECTOR_UPPER_GATHER_MAGIC:
        validate_tail_vector_upper_gather_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
            dimensions,
        )
        return 0, 0
    if magic == TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC:
        validate_tail_vector_upper_active_gather_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
            dimensions,
        )
        return 0, 0
    if magic == TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC:
        validate_tail_vector_upper_compact_proof_metadata_blob(
            data,
            offset + extension_offset,
            header.total_bytes - extension_offset,
            base_records,
            dimensions,
        )
        return 0, 0

    if magic != SECTION_DIRECTORY_MAGIC:
        raise ValueError('unsupported shard forest metadata extension magic')

    directory_header = validate_section_directory_blob(
        data,
        offset + extension_offset,
        header.total_bytes - extension_offset,
        extension_offset,
    )
    lexical_field_term_count = 0
    lexical_posting_count = 0
    seen_tags: set[bytes] = set()
    for index in range(directory_header.section_count):
        record = unpack_section_directory_record(
            data,
            offset + extension_offset +
            directory_header.section_records_offset +
            index * SECTION_DIRECTORY_RECORD_BYTES,
        )
        seen_tags.add(record.tag)
        section_offset = offset + record.section_offset
        if record.tag == LEXICAL_UPPER_MAGIC:
            lexical_header = validate_lexical_upper_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
            )
            lexical_field_term_count = lexical_header.field_term_count
            lexical_posting_count = lexical_header.posting_count
        elif record.tag == SCORE_TABLE_MAGIC:
            score_header = validate_score_table_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
            )
            if score_header.score_count != base_records:
                raise ValueError('score table count must match base records')
        elif record.tag == LEXICAL_ROW_MAGIC:
            validate_lexical_row_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
        elif record.tag == LEXICAL_ROW_BLOCK_MAGIC:
            validate_lexical_row_block_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
        elif record.tag == FIELD_TERM_BLOCK_MAGIC:
            validate_field_term_block_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
        elif record.tag == FIELD_TERM_BLOCK_STREAM_MAGIC:
            validate_field_term_block_stream_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
        elif record.tag == TAIL_COMPACT_MAGIC:
            validate_tail_compact_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
        elif record.tag == TAIL_AWARE_PROOF_MAGIC:
            validate_tail_aware_proof_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
        elif record.tag == TAIL_VECTOR_UPPER_MAGIC:
            validate_tail_vector_upper_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
                dimensions,
            )
        elif record.tag == TAIL_VECTOR_UPPER_GATHER_MAGIC:
            validate_tail_vector_upper_gather_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
                dimensions,
            )
        elif record.tag == TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC:
            validate_tail_vector_upper_active_gather_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
                dimensions,
            )
        elif record.tag == TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC:
            validate_tail_vector_upper_compact_proof_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
                dimensions,
            )
        elif record.tag == VECTOR_PQ_MAGIC:
            validate_vector_pq_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
        elif record.tag == VECTOR_RQ_AFFINE_MAGIC:
            rq_header = validate_vector_rq_affine_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
            if rq_header.dimensions != dimensions:
                raise ValueError(
                    'vector RQ-affine dimensions must match segment dimensions'
                )
        elif record.tag == VECTOR_AFFINE_QUANT_MAGIC:
            quant_header = validate_vector_affine_quant_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
            if quant_header.dimensions != dimensions:
                raise ValueError(
                    'vector affine quant dimensions must match segment '
                    'dimensions'
                )
        elif record.tag == VECTOR_FIELD_MAGIC:
            validate_vector_field_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
            )
        elif record.tag == FULL_VECTOR_MAGIC:
            full_vector_header = validate_full_vector_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
            if full_vector_header.dimensions != dimensions:
                raise ValueError(
                    'full-vector dimensions must match segment dimensions'
                )
        elif record.tag == HEAP_TID_MAP_MAGIC:
            validate_heap_tid_map_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
            )
        else:
            raise ValueError('unsupported shard forest section tag')

    if SCORE_TABLE_MAGIC in seen_tags and LEXICAL_UPPER_MAGIC not in seen_tags:
        raise ValueError('score table extension requires lexical upper metadata')
    if (
        LEXICAL_ROW_BLOCK_MAGIC in seen_tags and
        LEXICAL_ROW_MAGIC not in seen_tags
    ):
        raise ValueError(
            'lexical row block extension requires lexical row metadata'
        )
    if (
        FIELD_TERM_BLOCK_MAGIC in seen_tags and
        LEXICAL_ROW_MAGIC not in seen_tags
    ):
        raise ValueError(
            'field-term block extension requires lexical row metadata'
        )
    if (
        FIELD_TERM_BLOCK_STREAM_MAGIC in seen_tags and
        LEXICAL_ROW_MAGIC not in seen_tags
    ):
        raise ValueError(
            'field-term block stream extension requires lexical row metadata'
        )
    if TAIL_COMPACT_MAGIC in seen_tags and LEXICAL_ROW_MAGIC not in seen_tags:
        raise ValueError(
            'tail-compact extension requires lexical row metadata'
        )
    return lexical_field_term_count, lexical_posting_count


def validate_shard_forest_metadata_blob(
    data: bytes,
    offset: int,
    byte_size: int,
    dimensions: int,
    base_records: int,
) -> ShardForestHeader:
    header = unpack_shard_forest_header(data, offset)
    if header.magic != SHARD_FOREST_MAGIC:
        raise ValueError('invalid shard forest metadata magic')
    if (
        header.version != SHARD_FOREST_VERSION or
        header.header_bytes != SHARD_FOREST_HEADER_BYTES or
        header.shard_record_bytes != SHARD_FOREST_RECORD_BYTES
    ):
        raise ValueError('unsupported shard forest metadata version/header')
    if header.base_records != base_records:
        raise ValueError('shard forest base record count mismatch')
    if header.shard_count <= 0:
        raise ValueError('shard forest must contain at least one shard')
    if header.total_bytes != byte_size:
        raise ValueError('shard forest metadata size mismatch')

    expected_records_offset = SHARD_FOREST_HEADER_BYTES
    expected_labels_offset = (
        expected_records_offset +
        header.shard_count * SHARD_FOREST_RECORD_BYTES
    )
    expected_layout_metadata_offset = expected_labels_offset + (
        header.labels_bytes
    )
    expected_hivf_blobs_offset = (
        expected_layout_metadata_offset + header.layout_metadata_bytes
    )
    metadata_extension_offset = header.metadata_extension_offset
    if (
        header.shard_records_offset != expected_records_offset or
        header.labels_offset != expected_labels_offset or
        header.hivf_blobs_offset != expected_hivf_blobs_offset
    ):
        raise ValueError('shard forest metadata offsets are not canonical')
    if header.has_layout_metadata:
        if header.layout_metadata_offset != expected_layout_metadata_offset:
            raise ValueError(
                'shard forest layout metadata offset is not canonical'
            )
    elif header.layout_metadata_offset != 0:
        raise ValueError('empty shard forest layout metadata must use offset 0')
    if (
        metadata_extension_offset != 0 and
        metadata_extension_offset < header.hivf_blobs_offset
    ):
        raise ValueError('metadata extension overlaps shard forest directory')
    ranges = [
        (
            header.shard_records_offset,
            header.shard_count * SHARD_FOREST_RECORD_BYTES,
        ),
        (header.labels_offset, header.labels_bytes),
        (header.layout_metadata_offset, header.layout_metadata_bytes),
    ]
    if metadata_extension_offset > 0:
        ranges.append((
            header.hivf_blobs_offset,
            metadata_extension_offset - header.hivf_blobs_offset,
        ))
        ranges.append((
            metadata_extension_offset,
            header.total_bytes - metadata_extension_offset,
        ))
    else:
        ranges.append((
            header.hivf_blobs_offset,
            header.total_bytes - header.hivf_blobs_offset,
        ))
    for local_offset, length in ranges:
        if not range_is_valid(byte_size, local_offset, length):
            raise ValueError('shard forest metadata contains invalid offsets')

    expected_row_start = 0
    hivf_end = header.hivf_blobs_offset
    for index in range(header.shard_count):
        record_offset = (
            offset + header.shard_records_offset +
            index * SHARD_FOREST_RECORD_BYTES
        )
        record = unpack_shard_forest_record(data, record_offset)
        if record.row_start != expected_row_start:
            raise ValueError('shard forest rows must be contiguous')
        if record.row_count <= 0:
            raise ValueError('shard forest contains empty shard')
        expected_row_start += record.row_count
        if expected_row_start > base_records:
            raise ValueError('shard forest row range exceeds base records')
        if not range_is_valid(
            header.labels_bytes,
            record.label_offset,
            record.label_bytes,
        ):
            raise ValueError('shard forest label range is invalid')
        if not range_is_valid(
            byte_size,
            record.hivf_offset,
            record.hivf_bytes,
        ):
            raise ValueError('shard forest hIVF range is invalid')
        if record.hivf_offset < header.hivf_blobs_offset:
            raise ValueError('shard forest hIVF range overlaps directory')
        hivf_end = max(hivf_end, record.hivf_offset + record.hivf_bytes)
        hivf_header = validate_hivf_metadata_blob(
            data,
            offset + record.hivf_offset,
            record.hivf_bytes,
            dimensions,
            base_records,
        )
        if hivf_header.node_count != record.node_count:
            raise ValueError('shard forest hIVF node count mismatch')
        if not hivf_header.leaf_contiguous:
            raise ValueError('shard forest hIVF must use contiguous leaves')
        nodes_offset = offset + record.hivf_offset + hivf_header.nodes_offset
        row_end = record.row_start + record.row_count
        for node_index in range(hivf_header.node_count):
            node_offset = nodes_offset + node_index * HIVF_NODE_BYTES
            node = HivfMetadataNode(*struct.unpack(
                HIVF_NODE_FORMAT,
                data[node_offset:node_offset + HIVF_NODE_BYTES],
            ))
            if (node.flags & HIVF_NODE_FLAG_LEAF) == 0:
                continue
            node_row_end = node.leaf_row_offset + node.leaf_row_count
            if node.leaf_row_offset < record.row_start or node_row_end > row_end:
                raise ValueError('shard forest hIVF leaf range escapes shard')
    if expected_row_start != base_records:
        raise ValueError('shard forest rows must cover all base records')
    if metadata_extension_offset > 0:
        if metadata_extension_offset != hivf_end:
            raise ValueError('metadata extension offset is not canonical')
        validate_shard_forest_metadata_extension(
            data,
            offset,
            header,
            byte_size,
            dimensions,
            base_records,
        )
    elif hivf_end != header.total_bytes:
        raise ValueError('shard forest hIVF blobs must be fully referenced')
    return header


def pack_shard_forest_metadata(
    shards: list[dict[str, Any]],
    base_records: int,
    layout_metadata: dict[str, Any] | None = None,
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
    full_vector_metadata: bytes = b'',
    heap_tid_map_metadata: bytes = b'',
) -> bytes:
    labels = bytearray()
    dimensions = int(shards[0]['dimensions']) if shards else 0
    layout_metadata_payload = (
        json.dumps(
            layout_metadata,
            sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8')
        if layout_metadata else b''
    )
    hivf_blobs = bytearray()
    records: list[ShardForestRecord] = []
    shard_records_offset = SHARD_FOREST_HEADER_BYTES
    labels_offset = (
        shard_records_offset + len(shards) * SHARD_FOREST_RECORD_BYTES
    )

    for shard in shards:
        if int(shard['dimensions']) != dimensions:
            raise ValueError('shard forest shard dimensions must match')
        label_bytes = str(shard['label']).encode('utf-8')
        hivf_blob = bytes(shard['hivf_metadata'])
        record = ShardForestRecord(
            label_offset=len(labels),
            label_bytes=len(label_bytes),
            row_start=int(shard['row_start']),
            row_count=int(shard['row_count']),
            hivf_offset=0,
            hivf_bytes=len(hivf_blob),
            node_count=int(shard['node_count']),
            leaf_count=int(shard['leaf_count']),
        )
        records.append(record)
        labels.extend(label_bytes)
        hivf_blobs.extend(hivf_blob)

    layout_metadata_offset = (
        labels_offset + len(labels)
        if layout_metadata_payload else 0
    )
    hivf_blobs_offset = (
        labels_offset + len(labels) + len(layout_metadata_payload)
    )
    extension_payload = b''
    metadata_extension_offset = 0
    if score_table_metadata and not lexical_upper_metadata:
        raise ValueError('score table metadata requires lexical upper metadata')
    if lexical_row_block_metadata and not lexical_row_metadata:
        raise ValueError(
            'lexical row block metadata requires lexical row metadata'
        )
    if field_term_block_metadata and not lexical_row_metadata:
        raise ValueError(
            'field-term block metadata requires lexical row metadata'
        )
    if field_term_block_stream_metadata and not lexical_row_metadata:
        raise ValueError(
            'field-term block stream metadata requires lexical row metadata'
        )
    if tail_compact_metadata and not lexical_row_metadata:
        raise ValueError(
            'tail-compact metadata requires lexical row metadata'
        )
    if tail_aware_proof_metadata:
        validate_tail_aware_proof_metadata_blob(
            tail_aware_proof_metadata,
            0,
            len(tail_aware_proof_metadata),
            base_records,
        )
    if tail_vector_upper_metadata:
        if dimensions <= 0:
            raise ValueError(
                'tail vector-upper metadata requires shard dimensions',
            )
        validate_tail_vector_upper_metadata_blob(
            tail_vector_upper_metadata,
            0,
            len(tail_vector_upper_metadata),
            base_records,
            dimensions,
        )
    if tail_vector_upper_gather_metadata:
        if dimensions <= 0:
            raise ValueError(
                'tail vector-upper gather metadata requires shard dimensions',
            )
        validate_tail_vector_upper_gather_metadata_blob(
            tail_vector_upper_gather_metadata,
            0,
            len(tail_vector_upper_gather_metadata),
            base_records,
            dimensions,
        )
    if tail_vector_upper_active_gather_metadata:
        if dimensions <= 0:
            raise ValueError(
                'tail vector-upper active gather metadata requires shard '
                'dimensions',
            )
        validate_tail_vector_upper_active_gather_metadata_blob(
            tail_vector_upper_active_gather_metadata,
            0,
            len(tail_vector_upper_active_gather_metadata),
            base_records,
            dimensions,
        )
    if tail_vector_upper_compact_proof_metadata:
        if dimensions <= 0:
            raise ValueError(
                'tail vector-upper compact proof metadata requires shard '
                'dimensions',
            )
        validate_tail_vector_upper_compact_proof_metadata_blob(
            tail_vector_upper_compact_proof_metadata,
            0,
            len(tail_vector_upper_compact_proof_metadata),
            base_records,
            dimensions,
        )
    if field_term_block_metadata:
        validate_field_term_block_metadata_blob(
            field_term_block_metadata,
            0,
            len(field_term_block_metadata),
            base_records,
        )
    if lexical_row_block_metadata:
        validate_lexical_row_block_metadata_blob(
            lexical_row_block_metadata,
            0,
            len(lexical_row_block_metadata),
            base_records,
        )
    if field_term_block_stream_metadata:
        validate_field_term_block_stream_metadata_blob(
            field_term_block_stream_metadata,
            0,
            len(field_term_block_stream_metadata),
            base_records,
        )
    if tail_compact_metadata:
        validate_tail_compact_metadata_blob(
            tail_compact_metadata,
            0,
            len(tail_compact_metadata),
            base_records,
        )
    if vector_pq_metadata:
        validate_vector_pq_metadata_blob(
            vector_pq_metadata,
            0,
            len(vector_pq_metadata),
            base_records,
        )
    if vector_rq_affine_metadata:
        rq_header = validate_vector_rq_affine_metadata_blob(
            vector_rq_affine_metadata,
            0,
            len(vector_rq_affine_metadata),
            base_records,
        )
        if rq_header.dimensions != dimensions:
            raise ValueError(
                'vector RQ-affine metadata requires shard dimensions'
            )
    if vector_affine_quant_metadata:
        quant_header = validate_vector_affine_quant_metadata_blob(
            vector_affine_quant_metadata,
            0,
            len(vector_affine_quant_metadata),
            base_records,
        )
        if quant_header.dimensions != dimensions:
            raise ValueError(
                'vector affine quant metadata requires shard dimensions'
            )
    if vector_field_metadata:
        validate_vector_field_metadata_blob(
            vector_field_metadata,
            0,
            len(vector_field_metadata),
        )
    if full_vector_metadata:
        validate_full_vector_metadata_blob(
            full_vector_metadata,
            0,
            len(full_vector_metadata),
            base_records,
        )
    if heap_tid_map_metadata:
        validate_heap_tid_map_metadata_blob(
            heap_tid_map_metadata,
            0,
            len(heap_tid_map_metadata),
            base_records,
        )
    if (
        lexical_upper_metadata or
        lexical_row_metadata or
        lexical_row_block_metadata or
        score_table_metadata or
        field_term_block_metadata or
        field_term_block_stream_metadata or
        tail_compact_metadata or
        tail_aware_proof_metadata or
        tail_vector_upper_metadata or
        tail_vector_upper_gather_metadata or
        tail_vector_upper_active_gather_metadata or
        tail_vector_upper_compact_proof_metadata or
        vector_pq_metadata or
        vector_rq_affine_metadata or
        vector_affine_quant_metadata or
        vector_field_metadata or
        full_vector_metadata or
        heap_tid_map_metadata
    ):
        metadata_extension_offset = hivf_blobs_offset + len(hivf_blobs)
        sections = []
        if lexical_upper_metadata:
            sections.append((LEXICAL_UPPER_MAGIC, lexical_upper_metadata))
        if lexical_row_metadata:
            sections.append((LEXICAL_ROW_MAGIC, lexical_row_metadata))
        if lexical_row_block_metadata:
            sections.append((
                LEXICAL_ROW_BLOCK_MAGIC,
                lexical_row_block_metadata,
            ))
        if field_term_block_metadata:
            sections.append((FIELD_TERM_BLOCK_MAGIC, field_term_block_metadata))
        if field_term_block_stream_metadata:
            sections.append((
                FIELD_TERM_BLOCK_STREAM_MAGIC,
                field_term_block_stream_metadata,
            ))
        if tail_compact_metadata:
            sections.append((TAIL_COMPACT_MAGIC, tail_compact_metadata))
        if tail_aware_proof_metadata:
            sections.append((
                TAIL_AWARE_PROOF_MAGIC,
                tail_aware_proof_metadata,
            ))
        if tail_vector_upper_metadata:
            sections.append((
                TAIL_VECTOR_UPPER_MAGIC,
                tail_vector_upper_metadata,
            ))
        if tail_vector_upper_gather_metadata:
            sections.append((
                TAIL_VECTOR_UPPER_GATHER_MAGIC,
                tail_vector_upper_gather_metadata,
            ))
        if tail_vector_upper_active_gather_metadata:
            sections.append((
                TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC,
                tail_vector_upper_active_gather_metadata,
            ))
        if tail_vector_upper_compact_proof_metadata:
            sections.append((
                TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC,
                tail_vector_upper_compact_proof_metadata,
            ))
        if score_table_metadata:
            sections.append((SCORE_TABLE_MAGIC, score_table_metadata))
        if vector_pq_metadata:
            sections.append((VECTOR_PQ_MAGIC, vector_pq_metadata))
        if vector_rq_affine_metadata:
            sections.append((
                VECTOR_RQ_AFFINE_MAGIC,
                vector_rq_affine_metadata,
            ))
        if vector_affine_quant_metadata:
            sections.append((
                VECTOR_AFFINE_QUANT_MAGIC,
                vector_affine_quant_metadata,
            ))
        if vector_field_metadata:
            sections.append((VECTOR_FIELD_MAGIC, vector_field_metadata))
        if full_vector_metadata:
            sections.append((FULL_VECTOR_MAGIC, full_vector_metadata))
        if heap_tid_map_metadata:
            sections.append((HEAP_TID_MAP_MAGIC, heap_tid_map_metadata))
        extension_payload = pack_section_directory(
            sections,
            metadata_extension_offset,
        )
    total_bytes = (
        hivf_blobs_offset +
        len(hivf_blobs) +
        len(extension_payload)
    )
    running_hivf_offset = hivf_blobs_offset
    fixed_records: list[ShardForestRecord] = []
    for record in records:
        fixed_records.append(ShardForestRecord(
            label_offset=record.label_offset,
            label_bytes=record.label_bytes,
            row_start=record.row_start,
            row_count=record.row_count,
            hivf_offset=running_hivf_offset,
            hivf_bytes=record.hivf_bytes,
            node_count=record.node_count,
            leaf_count=record.leaf_count,
        ))
        running_hivf_offset += record.hivf_bytes

    header = ShardForestHeader(
        magic=SHARD_FOREST_MAGIC,
        version=SHARD_FOREST_VERSION,
        header_bytes=SHARD_FOREST_HEADER_BYTES,
        shard_record_bytes=SHARD_FOREST_RECORD_BYTES,
        shard_count=len(shards),
        base_records=base_records,
        shard_records_offset=shard_records_offset,
        labels_offset=labels_offset,
        labels_bytes=len(labels),
        hivf_blobs_offset=hivf_blobs_offset,
        total_bytes=total_bytes,
        reserved=struct.pack(
            '<QQQ',
            layout_metadata_offset,
            len(layout_metadata_payload),
            metadata_extension_offset,
        ),
    )
    payload = b''.join((
        header.pack(),
        b''.join(record.pack() for record in fixed_records),
        bytes(labels),
        layout_metadata_payload,
        bytes(hivf_blobs),
        extension_payload,
    ))
    validate_shard_forest_metadata_blob(
        payload,
        0,
        len(payload),
        int(shards[0]['dimensions']) if shards else 0,
        base_records,
    )
    return payload


def read_shard_forest_metadata_summary(
    header: SegmentHeader,
) -> dict[str, Any]:
    return {
        'format': 'bm25v_shard_forest_metadata_v1',
        'offset': header.shard_forest_metadata_offset,
        'bytes': header.shard_forest_metadata_bytes,
    }


def read_lexical_upper_metadata_summary_from_blob(
    data: bytes,
    offset: int,
    byte_size: int,
) -> dict[str, Any]:
    header = validate_lexical_upper_metadata_blob(data, offset, byte_size)
    records: list[dict[str, int | str]] = []
    labels_start = offset + header.labels_offset
    for index in range(header.field_term_count):
        record_offset = (
            offset + header.field_term_records_offset +
            index * LEXICAL_UPPER_FIELD_TERM_BYTES
        )
        record = unpack_lexical_upper_field_term_record(data, record_offset)
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        records.append(record.to_dict(label))

    payload = header.to_dict()
    payload['offset'] = offset
    payload['bytes'] = byte_size
    payload['fixed_u32_f32_postings_bytes'] = (
        header.posting_count * LEXICAL_UPPER_POSTING_BYTES
    )
    payload['field_terms_sample'] = records[:16]
    return payload


def layout_metadata_summary(metadata: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'format': 'bm25v_shard_forest_layout_metadata_summary_v1',
        'metadata_key_count': len(metadata),
        'metadata_keys': sorted(metadata.keys()),
    }
    fields = (
        'allocator_kind',
        'selection_reason',
        'active_documents',
        'effective_term_family_buckets',
        'family_bucket_count_used',
        'explicit_label_count',
        'kept_explicit_labels',
        'largest_shard_size',
        'largest_shard_ratio',
        'largest_family_bucket_size',
        'membership_duplication_ratio',
        'explicit_membership_ratio',
        'family_entropy',
        'normalized_family_entropy',
        'target_max_family_bucket_size',
        'total_shard_memberships',
        'unique_candidate_labels',
    )
    for field in fields:
        if field in metadata:
            summary[field] = metadata[field]
    return summary


def read_shard_forest_metadata_summary_from_path(
    path: Path,
    header: SegmentHeader,
) -> dict[str, Any]:
    if not header.has_shard_forest_metadata:
        return read_shard_forest_metadata_summary(header)
    data = path.read_bytes()
    metadata_header = validate_shard_forest_metadata_blob(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        header.dimensions,
        header.base_records,
    )
    labels_start = header.shard_forest_metadata_offset + (
        metadata_header.labels_offset
    )
    records: list[dict[str, int | str]] = []
    for index in range(metadata_header.shard_count):
        record_offset = (
            header.shard_forest_metadata_offset +
            metadata_header.shard_records_offset +
            index * SHARD_FOREST_RECORD_BYTES
        )
        record = unpack_shard_forest_record(data, record_offset)
        label_start = labels_start + record.label_offset
        label = data[label_start:label_start + record.label_bytes].decode(
            'utf-8'
        )
        records.append(record.to_dict(label))
    payload = read_shard_forest_metadata_summary(header)
    payload.update(metadata_header.to_dict())
    if metadata_header.has_layout_metadata:
        metadata_start = header.shard_forest_metadata_offset + (
            metadata_header.layout_metadata_offset
        )
        metadata_end = metadata_start + metadata_header.layout_metadata_bytes
        metadata_bytes = data[metadata_start:metadata_end]
        payload['layout_metadata'] = json.loads(
            metadata_bytes.decode('utf-8')
        )
        payload['layout_metadata_summary'] = layout_metadata_summary(
            payload['layout_metadata']
        )
    extension_offset = metadata_header.metadata_extension_offset
    if extension_offset:
        metadata_start = header.shard_forest_metadata_offset + extension_offset
        extension_magic = data[metadata_start:metadata_start + 8]
        if extension_magic == SECTION_DIRECTORY_MAGIC:
            payload['section_directory'] = (
                read_section_directory_summary_from_blob(
                    data,
                    metadata_start,
                    metadata_header.total_bytes - extension_offset,
                    extension_offset,
                )
            )
    lexical_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        LEXICAL_UPPER_MAGIC,
    )
    if lexical_section is not None:
        metadata_start, metadata_bytes = lexical_section
        payload['lexical_upper_metadata'] = (
            read_lexical_upper_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
            )
        )
    lexical_row_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        LEXICAL_ROW_MAGIC,
    )
    if lexical_row_section is not None:
        metadata_start, metadata_bytes = lexical_row_section
        payload['lexical_row_metadata'] = (
            read_lexical_row_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    lexical_row_block_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        LEXICAL_ROW_BLOCK_MAGIC,
    )
    if lexical_row_block_section is not None:
        metadata_start, metadata_bytes = lexical_row_block_section
        payload['lexical_row_block_metadata'] = (
            read_lexical_row_block_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    heap_tid_map_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        HEAP_TID_MAP_MAGIC,
    )
    if heap_tid_map_section is not None:
        metadata_start, metadata_bytes = heap_tid_map_section
        payload['heap_tid_map_metadata'] = (
            read_heap_tid_map_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    field_term_block_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        FIELD_TERM_BLOCK_MAGIC,
    )
    if field_term_block_section is not None:
        metadata_start, metadata_bytes = field_term_block_section
        payload['field_term_block_metadata'] = (
            read_field_term_block_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    field_term_block_stream_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        FIELD_TERM_BLOCK_STREAM_MAGIC,
    )
    if field_term_block_stream_section is not None:
        metadata_start, metadata_bytes = field_term_block_stream_section
        payload['field_term_block_stream_metadata'] = (
            read_field_term_block_stream_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    tail_compact_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        TAIL_COMPACT_MAGIC,
    )
    if tail_compact_section is not None:
        metadata_start, metadata_bytes = tail_compact_section
        payload['tail_compact_metadata'] = (
            read_tail_compact_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    tail_aware_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        TAIL_AWARE_PROOF_MAGIC,
    )
    if tail_aware_section is not None:
        metadata_start, metadata_bytes = tail_aware_section
        payload['tail_aware_proof_metadata'] = (
            read_tail_aware_proof_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    tail_vector_upper_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        TAIL_VECTOR_UPPER_MAGIC,
    )
    if tail_vector_upper_section is not None:
        metadata_start, metadata_bytes = tail_vector_upper_section
        payload['tail_vector_upper_metadata'] = (
            read_tail_vector_upper_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
                header.dimensions,
            )
        )
    tail_vector_upper_gather_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        TAIL_VECTOR_UPPER_GATHER_MAGIC,
    )
    if tail_vector_upper_gather_section is not None:
        metadata_start, metadata_bytes = tail_vector_upper_gather_section
        payload['tail_vector_upper_gather_metadata'] = (
            read_tail_vector_upper_gather_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
                header.dimensions,
            )
        )
    tail_vector_upper_active_gather_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC,
    )
    if tail_vector_upper_active_gather_section is not None:
        metadata_start, metadata_bytes = tail_vector_upper_active_gather_section
        payload['tail_vector_upper_active_gather_metadata'] = (
            read_tail_vector_upper_active_gather_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
                header.dimensions,
            )
        )
    tail_vector_upper_compact_proof_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC,
    )
    if tail_vector_upper_compact_proof_section is not None:
        metadata_start, metadata_bytes = tail_vector_upper_compact_proof_section
        payload['tail_vector_upper_compact_proof_metadata'] = (
            read_tail_vector_upper_compact_proof_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
                header.dimensions,
            )
        )
    score_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        SCORE_TABLE_MAGIC,
    )
    if score_section is not None:
        metadata_start, metadata_bytes = score_section
        payload['score_table_metadata'] = (
            read_score_table_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
            )
        )
    vector_pq_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        VECTOR_PQ_MAGIC,
    )
    if vector_pq_section is not None:
        metadata_start, metadata_bytes = vector_pq_section
        payload['vector_pq_metadata'] = (
            read_vector_pq_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    vector_rq_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        VECTOR_RQ_AFFINE_MAGIC,
    )
    if vector_rq_section is not None:
        metadata_start, metadata_bytes = vector_rq_section
        payload['vector_rq_affine_metadata'] = (
            read_vector_rq_affine_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    vector_quant_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        VECTOR_AFFINE_QUANT_MAGIC,
    )
    if vector_quant_section is not None:
        metadata_start, metadata_bytes = vector_quant_section
        payload['vector_affine_quant_metadata'] = (
            read_vector_affine_quant_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    vector_field_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        VECTOR_FIELD_MAGIC,
    )
    if vector_field_section is not None:
        metadata_start, metadata_bytes = vector_field_section
        payload['vector_field_metadata'] = (
            read_vector_field_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
            )
        )
    full_vector_section = find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        FULL_VECTOR_MAGIC,
    )
    if full_vector_section is not None:
        metadata_start, metadata_bytes = full_vector_section
        payload['full_vector_metadata'] = (
            read_full_vector_metadata_summary_from_blob(
                data,
                metadata_start,
                metadata_bytes,
                header.base_records,
            )
        )
    payload['shards_sample'] = records[:16]
    payload['total_shard_rows'] = sum(
        int(record['row_count']) for record in records
    )
    return payload


def read_hivf_metadata_summary(
    header: SegmentHeader,
) -> dict[str, int | str | bool]:
    return {
        'format': 'bm25v_hivf_metadata_v1',
        'offset': header.hivf_metadata_offset,
        'bytes': header.hivf_metadata_bytes,
    }


def read_hivf_metadata_summary_from_path(
    path: Path,
    header: SegmentHeader,
) -> dict[str, int | str | bool]:
    if not header.has_hivf_metadata:
        return read_hivf_metadata_summary(header)
    data = path.read_bytes()
    metadata_header = validate_hivf_metadata_blob(
        data,
        header.hivf_metadata_offset,
        header.hivf_metadata_bytes,
        header.dimensions,
        header.base_records,
    )
    payload = read_hivf_metadata_summary(header)
    payload.update(metadata_header.to_dict())
    return payload


def segment_file_summary(path: Path) -> dict[str, Any]:
    header = read_segment_header(path)
    hivf_summary = (
        read_hivf_metadata_summary_from_path(path, header)
        if header.has_hivf_metadata else None
    )
    summary = segment_summary(header, hivf_summary)
    if header.has_shard_forest_metadata:
        summary['shard_forest_metadata'] = (
            read_shard_forest_metadata_summary_from_path(path, header)
        )
    return summary


def build_generation_header(
    generation: Any,
    block_size: int = DEFAULT_BLOCK_SIZE,
    hivf_metadata_bytes: int = 0,
    shard_forest_metadata_bytes: int = 0,
) -> SegmentHeader:
    if hivf_metadata_bytes > 0 and shard_forest_metadata_bytes > 0:
        raise ValueError('cannot write both hIVF and shard forest metadata')
    index = generation.base_index
    records = index.records
    code_bytes_per_record = index.harness_code_bytes_per_record
    metadata_bytes = hivf_metadata_bytes or shard_forest_metadata_bytes
    offsets = segment_payload_offsets(
        index.dimensions,
        len(records),
        code_bytes_per_record,
        block_size,
        metadata_bytes,
    )
    block_reserved = struct.pack(
        SEGMENT_BLOCK_METADATA_FORMAT,
        offsets['block_metadata_offset'],
        offsets['block_count'],
        offsets['block_metadata_bytes'],
    )
    return SegmentHeader(
        magic=SEGMENT_MAGIC,
        version=SEGMENT_VERSION,
        header_bytes=SEGMENT_HEADER_BYTES,
        flags=(
            (SEGMENT_FLAG_BLOCK_METADATA if block_size > 0 else 0) |
            (SEGMENT_FLAG_HIVF_METADATA if hivf_metadata_bytes > 0 else 0) |
            (
                SEGMENT_FLAG_SHARD_FOREST_METADATA
                if shard_forest_metadata_bytes > 0 else 0
            )
        ),
        levels=index.levels,
        dimensions=index.dimensions,
        code_bytes_per_record=code_bytes_per_record,
        full_vector_bytes_per_record=index.full_vector_bytes_per_record,
        reserved32=block_size,
        generation_id=generation.generation_id,
        base_records=len(records),
        mins_offset=offsets['mins_offset'],
        steps_offset=offsets['steps_offset'],
        errors_offset=offsets['errors_offset'],
        doc_ids_offset=offsets['doc_ids_offset'],
        codes_offset=offsets['codes_offset'],
        total_bytes=offsets['total_bytes'],
        reserved=block_reserved,
    )


def ordered_segment_records(
    generation: Any,
    record_order: list[int] | tuple[int, ...] | None = None,
) -> list[Any]:
    source_records = list(generation.base_index.records)
    if record_order is None:
        return source_records
    if sorted(int(row) for row in record_order) != list(range(len(source_records))):
        raise ValueError('record_order must be a permutation of rows')
    return [source_records[int(old_row)] for old_row in record_order]


def build_generation_segment_static_body(
    generation: Any,
    block_size: int = DEFAULT_BLOCK_SIZE,
    record_order: list[int] | tuple[int, ...] | None = None,
) -> bytes:
    index = generation.base_index
    records = ordered_segment_records(generation, record_order)
    for record in records:
        if len(record.code) != index.harness_code_bytes_per_record:
            raise ValueError('record code length does not match segment stride')
    return b''.join((
        pack_float32(index.mins),
        pack_float32(index.steps),
        pack_float32([record.error for record in records]),
        struct.pack(
            f'<{len(records)}Q',
            *[record.doc.doc_id for record in records],
        ),
        b''.join(record.code for record in records),
        pack_block_metadata(records, index.dimensions, block_size),
    ))


def write_generation_segment_from_static_body(
    generation: Any,
    path: Path,
    static_body: bytes,
    block_size: int = DEFAULT_BLOCK_SIZE,
    shard_forest_metadata: bytes = b'',
) -> SegmentHeader:
    header = build_generation_header(
        generation,
        block_size,
        0,
        len(shard_forest_metadata),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        handle.write(header.pack())
        handle.write(static_body)
        handle.write(shard_forest_metadata)
    validate_header(
        header,
        path.stat().st_size,
        path.read_bytes() if header.has_shard_forest_metadata else None,
    )
    return header


def write_generation_segment(
    generation: Any,
    path: Path,
    block_size: int = DEFAULT_BLOCK_SIZE,
    hivf_index: Any | None = None,
    leaf_contiguous: bool = False,
    hivf_quantized_boxes: bool = False,
    hivf_pivot_vectors: list[list[float]] | None = None,
    hivf_vector_cover_ball_count: int = 0,
    hivf_vector_cover_ball_bits: int = 8,
    hivf_vector_subspace_cover_ball_count: int = 0,
    hivf_vector_subspace_cover_count: int = 0,
    hivf_vector_subspace_cover_bits: int = 8,
    record_order: list[int] | None = None,
    shard_forest_metadata: bytes = b'',
) -> SegmentHeader:
    index = generation.base_index
    source_records = list(index.records)
    records = source_records
    row_map: dict[int, int] | None = None
    body_record_order: list[int] | tuple[int, ...] | None = None

    if hivf_index is not None and shard_forest_metadata:
        raise ValueError('single hIVF and shard forest metadata are exclusive')
    if record_order is not None and leaf_contiguous:
        raise ValueError('record_order and single hIVF leaf order conflict')
    if record_order is not None:
        row_map = {
            old_row: new_row
            for new_row, old_row in enumerate(record_order)
        }
        records = ordered_segment_records(generation, record_order)
        body_record_order = record_order
    if leaf_contiguous:
        if hivf_index is None:
            raise ValueError('leaf-contiguous layout requires hIVF metadata')
        row_order = hivf_leaf_row_order(hivf_index, len(source_records))
        row_map = {
            old_row: new_row
            for new_row, old_row in enumerate(row_order)
        }
        records = [source_records[old_row] for old_row in row_order]
        body_record_order = row_order
    hivf_metadata = (
        pack_hivf_metadata(
            hivf_index,
            index.dimensions,
            len(records),
            row_map,
            leaf_contiguous=leaf_contiguous,
            quantized_index=index if hivf_quantized_boxes else None,
            pivot_vectors=hivf_pivot_vectors,
            vector_cover_ball_count=hivf_vector_cover_ball_count,
            vector_cover_ball_bits=hivf_vector_cover_ball_bits,
            vector_subspace_cover_ball_count=(
                hivf_vector_subspace_cover_ball_count
            ),
            vector_subspace_cover_count=hivf_vector_subspace_cover_count,
            vector_subspace_cover_bits=hivf_vector_subspace_cover_bits,
        )
        if hivf_index is not None else b''
    )
    header = build_generation_header(
        generation,
        block_size,
        len(hivf_metadata),
        len(shard_forest_metadata),
    )

    for record in records:
        if len(record.code) != header.code_bytes_per_record:
            raise ValueError('record code length does not match segment stride')

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        handle.write(header.pack())
        handle.write(build_generation_segment_static_body(
            generation,
            header.block_size,
            body_record_order,
        ))
        handle.write(hivf_metadata)
        handle.write(shard_forest_metadata)

    validate_header(
        header,
        path.stat().st_size,
        path.read_bytes()
        if (header.has_hivf_metadata or header.has_shard_forest_metadata)
        else None,
    )
    return header


def write_query_vector(query: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pack_float32(query.query_vector))
