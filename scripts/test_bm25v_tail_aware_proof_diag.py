#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import bm25v_segment_format as segment_format
from test_bm25v_segment_format import small_generation
from test_bm25v_segment_format import small_shard_forest_blob
from test_bm25v_segment_format import small_tail_aware_proof_blob


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_tail_aware_proof_diag.c'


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
        tail_aware_proof_metadata=small_tail_aware_proof_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        binary = root / 'bm25v_tail_aware_proof_diag'
        segment_path = root / 'tail-aware-proof.bm25vseg'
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
            [str(binary), str(segment_path), '0,2'],
            text=True,
            capture_output=True,
            check=True,
        )
        corrupt_path = root / 'tail-aware-proof-corrupt.bm25vseg'
        corrupt_payload = bytearray(segment_path.read_bytes())
        header = segment_format.read_segment_header(segment_path)
        section = segment_format.find_shard_forest_section(
            bytes(corrupt_payload),
            header.shard_forest_metadata_offset,
            header.shard_forest_metadata_bytes,
            segment_format.TAIL_AWARE_PROOF_MAGIC,
        )
        assert_true(section is not None, 'proof section exists')
        section_offset, _section_bytes = section
        proof_header = segment_format.unpack_tail_aware_proof_header(
            corrupt_payload,
            section_offset,
        )
        bad_row = segment_format.TailAwareProofRow(
            row_id=99,
            lexical_upper=1.0,
            flags=segment_format.TAIL_AWARE_PROOF_ROW_VALID,
        )
        row_offset = section_offset + proof_header.proof_payload_offset
        corrupt_payload[
            row_offset:row_offset + segment_format.TAIL_AWARE_PROOF_ROW_BYTES
        ] = bad_row.pack()
        corrupt_path.write_bytes(corrupt_payload)
        corrupt = subprocess.run(
            [str(binary), str(corrupt_path)],
            text=True,
            capture_output=True,
        )

    payload = json.loads(completed.stdout)
    assert_true(
        payload['format'] == 'bm25v_tail_aware_proof_source_v1',
        'tail-aware proof format',
    )
    assert_true(payload['row_count'] == 3, 'row count')
    assert_true(payload['proof_row_count'] == 4, 'proof row count')
    assert_true(payload['block_rows'] == 2, 'block rows')
    assert_true(payload['block_count'] == 2, 'block count')
    assert_true(payload['proof_payload_bytes'] == 16, 'proof row bytes')
    assert_true(payload['payload_bytes'] == 64, 'payload bytes')
    assert_true(payload['padded_row_count'] == 1, 'padding count')
    assert_true(
        payload['blocks_sample'][0]['lexical_upper_max'] == 2.0,
        'first block upper',
    )
    projection = json.loads(projected.stdout)['projection']
    assert_true(projection['requested_row_count'] == 2, 'requested rows')
    assert_true(projection['block_count'] == 2, 'projected blocks')
    assert_true(projection['proof_payload_bytes'] == 32, 'projected bytes')
    assert_true(projection['requested_rows'] == [0, 2], 'requested row ids')
    assert_true(projection['block_ids'] == [0, 1], 'projected block ids')
    assert_true(projection['proof_row_count'] == 2, 'proof rows')
    assert_true(
        [row['row_id'] for row in projection['rows']] == [0, 2],
        'proof rows use direct row projection',
    )
    assert_true(corrupt.returncode != 0, 'corrupt section rejected')
    assert_true(
        'invalid BM25VU1 proof row' in corrupt.stderr,
        'corrupt stderr',
    )
    print('bm25v tail-aware proof C diagnostic tests passed')


if __name__ == '__main__':
    main()
