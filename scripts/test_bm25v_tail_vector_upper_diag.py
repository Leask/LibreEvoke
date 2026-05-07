#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import bm25v_segment_format as segment_format
from test_bm25v_segment_format import small_generation
from test_bm25v_segment_format import small_shard_forest_blob
from test_bm25v_segment_format import small_tail_vector_upper_blob


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_tail_vector_upper_diag.c'


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def compile_diag(binary: Path) -> None:
    subprocess.run(
        [
            'cc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-pedantic',
            str(SOURCE),
            '-lm',
            '-o',
            str(binary),
        ],
        cwd=REPO_ROOT,
        check=True,
    )


def main() -> None:
    generation = small_generation()
    forest = small_shard_forest_blob(
        generation,
        tail_vector_upper_metadata=small_tail_vector_upper_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        binary = root / 'bm25v_tail_vector_upper_diag'
        segment_path = root / 'tail-vector-upper.bm25vseg'
        compile_diag(binary)
        segment_format.write_generation_segment(
            generation,
            segment_path,
            record_order=[0, 1, 2],
            shard_forest_metadata=forest,
        )
        completed = subprocess.run(
            [str(binary), str(segment_path)],
            text=True,
            capture_output=True,
            check=True,
        )
        projected = subprocess.run(
            [
                str(binary),
                str(segment_path),
                '0,1,2',
                '0,2',
                '1.0',
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        corrupt_path = root / 'tail-vector-upper-corrupt.bm25vseg'
        corrupt_payload = bytearray(segment_path.read_bytes())
        header = segment_format.read_segment_header(segment_path)
        section = segment_format.find_shard_forest_section(
            bytes(corrupt_payload),
            header.shard_forest_metadata_offset,
            header.shard_forest_metadata_bytes,
            segment_format.TAIL_VECTOR_UPPER_MAGIC,
        )
        assert_true(section is not None, 'tail vector section exists')
        section_offset, _section_bytes = section
        upper_header = segment_format.unpack_tail_vector_upper_header(
            corrupt_payload,
            section_offset,
        )
        row_offset = section_offset + upper_header.records_offset
        corrupt_payload[row_offset:row_offset + 8] = (99).to_bytes(
            8,
            'little',
        )
        corrupt_path.write_bytes(corrupt_payload)
        corrupt = subprocess.run(
            [str(binary), str(corrupt_path)],
            text=True,
            capture_output=True,
        )

    payload = json.loads(completed.stdout)
    assert_true(
        payload['format'] == 'bm25v_tail_vector_upper_input_v1',
        'tail vector-upper format',
    )
    assert_true(payload['row_count'] == 3, 'row count')
    assert_true(payload['record_count'] == 3, 'record count')
    assert_true(payload['dimensions'] == 3, 'dimensions')
    assert_true(payload['code_bytes_per_record'] == 3, 'code bytes')
    assert_true(payload['row_record_bytes'] == 19, 'row record bytes')

    projection = json.loads(projected.stdout)['projection']
    assert_true(projection['requested_row_count'] == 2, 'requested rows')
    assert_true(projection['record_count'] == 2, 'projected rows')
    assert_true(projection['projection_payload_bytes'] == 38, 'payload bytes')
    rows = projection['rows']
    assert_true([row['row_id'] for row in rows] == [0, 2], 'row ids')
    assert_true(abs(rows[0]['vector_upper'] - 1.0) < 1e-6, 'row 0 upper')
    assert_true(
        0.0 < rows[1]['vector_upper'] < 1.0,
        'row 2 upper is bounded',
    )
    assert_true(corrupt.returncode != 0, 'corrupt section rejected')
    assert_true('invalid BM25VU2 row' in corrupt.stderr, 'corrupt stderr')
    print('bm25v tail-vector upper C diagnostic tests passed')


if __name__ == '__main__':
    main()
