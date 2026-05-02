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
VECTOR_PQ_MAGIC = b'BM25VP1\0'
VECTOR_PQ_VERSION = 1
VECTOR_PQ_METRIC_L2 = 1
VECTOR_PQ_METRIC_NAMES = {VECTOR_PQ_METRIC_L2: 'l2'}
VECTOR_PQ_METRIC_CODES = {'l2': VECTOR_PQ_METRIC_L2}
VECTOR_PQ_HEADER_FORMAT = '<8sIIIIIIIIQQQQQQ24s'
VECTOR_PQ_HEADER_BYTES = struct.calcsize(VECTOR_PQ_HEADER_FORMAT)
FULL_VECTOR_MAGIC = b'BM25VV1\0'
FULL_VECTOR_VERSION = 1
FULL_VECTOR_DTYPE_FLOAT32 = 4
FULL_VECTOR_METRIC_L2 = 1
FULL_VECTOR_METRIC_NAMES = {FULL_VECTOR_METRIC_L2: 'l2'}
FULL_VECTOR_HEADER_FORMAT = '<8sIIIIIIQQQQ24s'
FULL_VECTOR_HEADER_BYTES = struct.calcsize(FULL_VECTOR_HEADER_FORMAT)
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
        elif record.tag == VECTOR_PQ_MAGIC:
            validate_vector_pq_metadata_blob(
                data,
                section_offset,
                record.section_bytes,
                base_records,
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
        else:
            raise ValueError('unsupported shard forest section tag')

    if SCORE_TABLE_MAGIC in seen_tags and LEXICAL_UPPER_MAGIC not in seen_tags:
        raise ValueError('score table extension requires lexical upper metadata')
    if LEXICAL_ROW_MAGIC in seen_tags and LEXICAL_UPPER_MAGIC not in seen_tags:
        raise ValueError('lexical row extension requires lexical upper metadata')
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
    score_table_metadata: bytes = b'',
    vector_pq_metadata: bytes = b'',
    full_vector_metadata: bytes = b'',
) -> bytes:
    labels = bytearray()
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
    if lexical_row_metadata and not lexical_upper_metadata:
        raise ValueError('lexical row metadata requires lexical upper metadata')
    if vector_pq_metadata:
        validate_vector_pq_metadata_blob(
            vector_pq_metadata,
            0,
            len(vector_pq_metadata),
            base_records,
        )
    if full_vector_metadata:
        validate_full_vector_metadata_blob(
            full_vector_metadata,
            0,
            len(full_vector_metadata),
            base_records,
        )
    if (
        lexical_upper_metadata and
        (
            score_table_metadata or
            lexical_row_metadata or
            vector_pq_metadata or
            full_vector_metadata
        )
    ):
        metadata_extension_offset = hivf_blobs_offset + len(hivf_blobs)
        sections = [(LEXICAL_UPPER_MAGIC, lexical_upper_metadata)]
        if lexical_row_metadata:
            sections.append((LEXICAL_ROW_MAGIC, lexical_row_metadata))
        if score_table_metadata:
            sections.append((SCORE_TABLE_MAGIC, score_table_metadata))
        if vector_pq_metadata:
            sections.append((VECTOR_PQ_MAGIC, vector_pq_metadata))
        if full_vector_metadata:
            sections.append((FULL_VECTOR_MAGIC, full_vector_metadata))
        extension_payload = pack_section_directory(
            sections,
            metadata_extension_offset,
        )
    elif lexical_upper_metadata:
        metadata_extension_offset = hivf_blobs_offset + len(hivf_blobs)
        extension_payload = lexical_upper_metadata
    elif vector_pq_metadata:
        metadata_extension_offset = hivf_blobs_offset + len(hivf_blobs)
        sections = [(VECTOR_PQ_MAGIC, vector_pq_metadata)]
        if full_vector_metadata:
            sections.append((FULL_VECTOR_MAGIC, full_vector_metadata))
        extension_payload = pack_section_directory(
            sections,
            metadata_extension_offset,
        )
    elif full_vector_metadata:
        metadata_extension_offset = hivf_blobs_offset + len(hivf_blobs)
        extension_payload = pack_section_directory(
            [(FULL_VECTOR_MAGIC, full_vector_metadata)],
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

    if hivf_index is not None and shard_forest_metadata:
        raise ValueError('single hIVF and shard forest metadata are exclusive')
    if record_order is not None and leaf_contiguous:
        raise ValueError('record_order and single hIVF leaf order conflict')
    if record_order is not None:
        if sorted(record_order) != list(range(len(source_records))):
            raise ValueError('record_order must be a permutation of rows')
        row_map = {
            old_row: new_row
            for new_row, old_row in enumerate(record_order)
        }
        records = [source_records[old_row] for old_row in record_order]
    if leaf_contiguous:
        if hivf_index is None:
            raise ValueError('leaf-contiguous layout requires hIVF metadata')
        row_order = hivf_leaf_row_order(hivf_index, len(source_records))
        row_map = {
            old_row: new_row
            for new_row, old_row in enumerate(row_order)
        }
        records = [source_records[old_row] for old_row in row_order]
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
        handle.write(pack_float32(index.mins))
        handle.write(pack_float32(index.steps))
        handle.write(pack_float32([record.error for record in records]))
        handle.write(struct.pack(
            f'<{len(records)}Q',
            *[record.doc.doc_id for record in records],
        ))
        handle.write(b''.join(record.code for record in records))
        handle.write(pack_block_metadata(
            records,
            header.dimensions,
            header.block_size,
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
