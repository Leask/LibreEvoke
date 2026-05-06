#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_pq_gate as pq
from test_bm25v_source_union_segment import write_segment_with_source_metadata


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_vector_pq_diag.c'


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
    query: oracle.QuerySpec,
    k: int,
) -> list[tuple[int, int, float]]:
    distances = pq.pq_adc_distances(index, query.query_vector)
    rows = sorted(
        range(distances.shape[0]),
        key=lambda row: (float(distances[row]), index.docs[row].doc_id),
    )[:k]
    return [
        (row, int(index.docs[row].doc_id), float(distances[row]))
        for row in rows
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
    query_csv = ','.join(str(value) for value in query.query_vector)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        binary = root / 'bm25v_vector_pq_diag'
        segment_path = root / 'source-union.bm25vseg'
        compile_diag(binary)
        write_segment_with_source_metadata(index, stats, segment_path)
        completed = subprocess.run(
            [str(binary), str(segment_path), query_csv, str(query.k)],
            text=True,
            capture_output=True,
            check=True,
        )
        row_probe = subprocess.run(
            [str(binary), str(segment_path), query_csv, str(query.k), '0,7'],
            text=True,
            capture_output=True,
            check=True,
        )
    payload = json.loads(completed.stdout)
    row_payload = json.loads(row_probe.stdout)
    actual = [
        (
            int(row['row']),
            int(row['doc_id']),
            float(row['distance']),
        )
        for row in payload['hits']
    ]
    expected = expected_hits(index, query, query.k)

    assert_true(
        [(row, doc_id) for row, doc_id, _ in actual] ==
        [(row, doc_id) for row, doc_id, _ in expected],
        'C BM25VP1 diagnostic top-k rows/doc ids must match Python ADC',
    )
    for actual_hit, expected_hit in zip(actual, expected, strict=True):
        assert_true(
            abs(actual_hit[2] - expected_hit[2]) < 1e-5,
            'C BM25VP1 diagnostic distances must match Python ADC',
        )
    assert_true(payload['row_count'] == len(index.docs), 'row count')
    assert_true(payload['dimensions'] == 3, 'dimensions')
    assert_true(payload['subvector_count'] == 1, 'subvector count')
    distances = pq.pq_adc_distances(index, query.query_vector)
    row_distances = row_payload['row_distances']
    assert_true(
        [(int(row['row']), int(row['doc_id'])) for row in row_distances] ==
        [(0, int(index.docs[0].doc_id)), (7, int(index.docs[7].doc_id))],
        'row-distance probe rows/doc ids',
    )
    assert_true(
        abs(float(row_distances[0]['distance']) - float(distances[0])) < 1e-5,
        'row-distance probe row 0',
    )
    assert_true(
        abs(float(row_distances[1]['distance']) - float(distances[7])) < 1e-5,
        'row-distance probe row 7',
    )
    print('bm25v vector PQ C diagnostic tests passed')


if __name__ == '__main__':
    main()
