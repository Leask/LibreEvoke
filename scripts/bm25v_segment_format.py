#!/usr/bin/env python3

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SEGMENT_MAGIC = b'BM25VSG1'
SEGMENT_VERSION = 1
SEGMENT_HEADER_FORMAT = '<8sIIIIIIIIQQQQQQQQ24s'
SEGMENT_HEADER_BYTES = struct.calcsize(SEGMENT_HEADER_FORMAT)
SEGMENT_RESERVED_BYTES = b'\0' * 24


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


def validate_header(header: SegmentHeader, file_size: int) -> None:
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

    dim = header.dimensions
    records = header.base_records
    expected = segment_payload_offsets(
        dim,
        records,
        header.code_bytes_per_record,
    )
    observed = {
        'mins_offset': header.mins_offset,
        'steps_offset': header.steps_offset,
        'errors_offset': header.errors_offset,
        'doc_ids_offset': header.doc_ids_offset,
        'codes_offset': header.codes_offset,
        'total_bytes': header.total_bytes,
    }
    if observed != expected:
        raise ValueError('segment offsets do not match V1 canonical layout')

    code_bytes = records * header.code_bytes_per_record
    ranges = [
        (header.mins_offset, dim * 4),
        (header.steps_offset, dim * 4),
        (header.errors_offset, records * 4),
        (header.doc_ids_offset, records * 8),
        (header.codes_offset, code_bytes),
    ]
    if not all(range_is_valid(file_size, offset, length) for offset, length in ranges):
        raise ValueError('segment contains invalid offsets')


def read_segment_header(path: Path) -> SegmentHeader:
    file_size = path.stat().st_size
    with path.open('rb') as handle:
        header = unpack_header(handle.read(SEGMENT_HEADER_BYTES))
    validate_header(header, file_size)
    return header


def segment_summary(header: SegmentHeader) -> dict[str, Any]:
    code_payload_bytes = header.base_records * header.code_bytes_per_record
    full_vector_bytes = (
        header.base_records * header.full_vector_bytes_per_record
    )
    return {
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
        'segment_to_full_vector_ratio': (
            header.total_bytes / full_vector_bytes
            if full_vector_bytes else 0.0
        ),
        'payload_offsets': header.to_dict(),
    }


def segment_payload_offsets(
    dimensions: int,
    records: int,
    code_bytes_per_record: int,
) -> dict[str, int]:
    mins_offset = SEGMENT_HEADER_BYTES
    steps_offset = mins_offset + dimensions * 4
    errors_offset = steps_offset + dimensions * 4
    doc_ids_offset = errors_offset + records * 4
    codes_offset = doc_ids_offset + records * 8
    total_bytes = codes_offset + records * code_bytes_per_record
    return {
        'mins_offset': mins_offset,
        'steps_offset': steps_offset,
        'errors_offset': errors_offset,
        'doc_ids_offset': doc_ids_offset,
        'codes_offset': codes_offset,
        'total_bytes': total_bytes,
    }


def build_generation_header(generation: Any) -> SegmentHeader:
    index = generation.base_index
    records = index.records
    code_bytes_per_record = index.harness_code_bytes_per_record
    offsets = segment_payload_offsets(
        index.dimensions,
        len(records),
        code_bytes_per_record,
    )
    return SegmentHeader(
        magic=SEGMENT_MAGIC,
        version=SEGMENT_VERSION,
        header_bytes=SEGMENT_HEADER_BYTES,
        flags=0,
        levels=index.levels,
        dimensions=index.dimensions,
        code_bytes_per_record=code_bytes_per_record,
        full_vector_bytes_per_record=index.full_vector_bytes_per_record,
        reserved32=0,
        generation_id=generation.generation_id,
        base_records=len(records),
        mins_offset=offsets['mins_offset'],
        steps_offset=offsets['steps_offset'],
        errors_offset=offsets['errors_offset'],
        doc_ids_offset=offsets['doc_ids_offset'],
        codes_offset=offsets['codes_offset'],
        total_bytes=offsets['total_bytes'],
    )


def write_generation_segment(generation: Any, path: Path) -> SegmentHeader:
    header = build_generation_header(generation)
    index = generation.base_index
    records = index.records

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

    validate_header(header, path.stat().st_size)
    return header


def write_query_vector(query: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pack_float32(query.query_vector))
