#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import bm25v_segment_format as segment_format
from test_bm25v_segment_format import small_generation
from test_bm25v_segment_format import small_lexical_row_blob
from test_bm25v_segment_format import small_lexical_upper_blob
from test_bm25v_segment_format import small_shard_forest_blob
from test_bm25v_segment_format import small_tail_compact_blob


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_tail_compact_diag.c'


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
        lexical_upper_metadata=small_lexical_upper_blob(),
        lexical_row_metadata=small_lexical_row_blob(),
        tail_compact_metadata=small_tail_compact_blob(),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        binary = root / 'bm25v_tail_compact_diag'
        segment_path = root / 'tail-compact.bm25vseg'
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
            [str(binary), str(segment_path), 'body:test,title:test'],
            text=True,
            capture_output=True,
            check=True,
        )
        filtered = subprocess.run(
            [
                str(binary),
                str(segment_path),
                'body:test,title:test',
                '0,2',
            ],
            text=True,
            capture_output=True,
            check=True,
        )

    payload = json.loads(completed.stdout)
    assert_true(
        payload['format'] == 'bm25v_tail_compact_source_v1',
        'tail compact format',
    )
    assert_true(payload['row_count'] == 3, 'row count')
    assert_true(payload['block_rows'] == 4, 'block rows')
    assert_true(payload['label_count'] == 2, 'label count')
    assert_true(payload['block_ref_count'] == 2, 'block ref count')
    assert_true(payload['row_ref_count'] == 4, 'row ref count')
    labels = {
        str(item['label']): item
        for item in payload['labels_sample']
    }
    assert_true(sorted(labels) == ['body:test', 'title:test'], 'labels')
    assert_true(labels['body:test']['row_ref_count'] == 2, 'body rows')
    assert_true(labels['title:test']['row_ref_count'] == 2, 'title rows')
    assert_true(
        abs(float(labels['body:test']['max_lexical_upper']) - 2.0) < 1e-6,
        'body max lexical upper',
    )
    assert_true(
        abs(float(labels['title:test']['max_lexical_upper']) - 1.0) < 1e-6,
        'title max lexical upper',
    )
    projection = json.loads(projected.stdout)['projection']
    assert_true(projection['requested_label_count'] == 2, 'requested labels')
    assert_true(projection['matched_label_count'] == 2, 'matched labels')
    assert_true(projection['row_count'] == 3, 'projected row count')
    assert_true(projection['rows'] == [0, 1, 2], 'projected rows')
    filtered_projection = json.loads(filtered.stdout)['projection']
    assert_true(
        filtered_projection['filtered_projection']['row_count'] == 2,
        'filtered row count',
    )
    assert_true(
        filtered_projection['filtered_projection']['block_ref_count'] == 2,
        'filtered block-ref count',
    )
    assert_true(
        filtered_projection['filtered_projection']['block_count'] == 1,
        'filtered block count',
    )
    assert_true(
        filtered_projection['filtered_projection']['rows'] == [0, 2],
        'filtered rows',
    )
    print('bm25v tail compact C diagnostic tests passed')


if __name__ == '__main__':
    main()
