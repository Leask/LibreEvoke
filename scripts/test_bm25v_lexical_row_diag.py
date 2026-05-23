#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_pq_gate as pq
import bm25v_segment_format as segment_format
from test_bm25v_source_union_segment import decoded_bm25_ranked_candidates
from test_bm25v_source_union_segment import read_section
from test_bm25v_source_union_segment import write_segment_with_source_metadata


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_lexical_row_diag.c'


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


def expected_hits(
    index: pq.PqIndex,
    segment_path: Path,
    header: segment_format.SegmentHeader,
    query: oracle.QuerySpec,
    k: int,
) -> list[tuple[int, int, float]]:
    data = segment_path.read_bytes()
    offset, size = read_section(data, header, segment_format.LEXICAL_ROW_MAGIC)
    postings = segment_format.read_lexical_row_metadata_postings_from_blob(
        data,
        offset,
        size,
        len(index.docs),
    )
    ranked = decoded_bm25_ranked_candidates(index, postings, query)
    return [
        (row, int(index.docs[row].doc_id), float(score))
        for score, row in ranked[:k]
    ]


def main() -> None:
    docs = oracle.make_fixture(256, oracle.DEFAULT_SEED)
    query = oracle.make_queries(k=10)[0]
    index = pq.build_pq_index(
        docs,
        subvector_count=1,
        centroid_count=32,
        iterations=2,
        seed=oracle.DEFAULT_SEED,
    )
    stats = oracle.build_bm25_stats(index.docs)
    query_terms_csv = ','.join(query.query_tokens)
    field_names_csv = 'title,body'
    field_weights_csv = f'{query.title_weight},{query.body_weight}'

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        binary = root / 'bm25v_lexical_row_diag'
        segment_path = root / 'source-union.bm25vseg'
        compile_diag(binary)
        header = write_segment_with_source_metadata(index, stats, segment_path)
        completed = subprocess.run(
            [
                str(binary),
                str(segment_path),
                query_terms_csv,
                field_names_csv,
                field_weights_csv,
                str(query.k),
                '8',
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        fallback_completed = subprocess.run(
            [
                str(binary),
                str(segment_path),
                query_terms_csv,
                field_names_csv,
                field_weights_csv,
                str(query.k),
                '64',
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        expected = expected_hits(index, segment_path, header, query, query.k)

    payload = json.loads(completed.stdout)
    fallback_payload = json.loads(fallback_completed.stdout)
    actual = [
        (
            int(row['row']),
            int(row['doc_id']),
            float(row['score']),
        )
        for row in payload['hits']
    ]
    assert_true(
        [(row, doc_id) for row, doc_id, _ in actual] ==
        [(row, doc_id) for row, doc_id, _ in expected],
        'C BM25VR2 diagnostic top-k rows/doc ids must match Python oracle',
    )
    for actual_hit, expected_hit in zip(actual, expected, strict=True):
        assert_true(
            abs(actual_hit[2] - expected_hit[2]) < 1e-5,
            'C BM25VR2 diagnostic scores must match Python oracle',
        )
    assert_true(payload['row_count'] == len(index.docs), 'row count')
    assert_true(payload['field_term_count'] > 0, 'field-term count')
    block_upper = payload['block_upper']
    assert_true(block_upper['enabled'] is True, 'block upper enabled')
    assert_true(block_upper['source'] == 'stored', 'block upper source')
    assert_true(block_upper['block_rows'] == 8, 'block rows')
    assert_true(block_upper['block_count'] > 0, 'block count')
    assert_true(block_upper['matched_records'] > 0, 'matched records')
    assert_true(block_upper['matched_postings'] > 0, 'matched postings')
    assert_true(block_upper['block_refs'] > 0, 'block refs')
    assert_true(block_upper['bound_violations'] == 0, 'bound violations')
    assert_true(
        block_upper['skippable_rows'] >= block_upper['skippable_blocks'],
        'skippable rows cover skippable blocks',
    )
    fallback_block_upper = fallback_payload['block_upper']
    assert_true(
        fallback_block_upper['source'] == 'computed',
        'mismatched block_rows should use computed fallback',
    )
    assert_true(
        fallback_block_upper['bound_violations'] == 0,
        'fallback bound violations',
    )
    print('bm25v lexical row C diagnostic tests passed')


if __name__ == '__main__':
    main()
