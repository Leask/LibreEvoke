#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

import prepare_bm25v_standard_datasets as prep


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def write_bigann_binary(
    path: Path,
    rows: list[list[float]],
    file_format: str,
) -> None:
    dtype = prep.BIGANN_DTYPES[file_format]
    matrix = np.asarray(rows, dtype=dtype)
    if matrix.ndim != 2:
        raise ValueError('matrix must be 2D')
    header = np.asarray(
        [matrix.shape[0], matrix.shape[1]],
        dtype='<i4',
    )
    with path.open('wb') as handle:
        handle.write(header.tobytes())
        handle.write(matrix.tobytes(order='C'))


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def test_load_bigann_binary_matrix_limit() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / 'base.fbin'
        write_bigann_binary(
            path,
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
            ],
            'fbin',
        )
        matrix = prep.load_bigann_binary_matrix(path, 'fbin', limit=2)

        assert_true(matrix.shape == (2, 2), 'matrix limit should trim rows')
        assert_true(
            matrix.dtype == np.float32,
            'binary loader should produce float32 matrices',
        )
        assert_true(
            matrix.tolist() == [[1.0, 2.0], [3.0, 4.0]],
            'binary loader should preserve row order and values',
        )


def test_prepare_bigann_fixture_from_fbin() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        base_path = temp_root / 'base.fbin'
        query_path = temp_root / 'query.fbin'
        output_root = temp_root / 'fixtures'
        write_bigann_binary(
            base_path,
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ],
            'fbin',
        )
        write_bigann_binary(
            query_path,
            [
                [1.0, 0.0],
                [0.5, 0.5],
            ],
            'fbin',
        )
        args = argparse.Namespace(
            base_file=base_path,
            query_file=query_path,
            base_format='auto',
            query_format='auto',
            docs_limit=2,
            query_limit=2,
            hdf5_base_key=prep.HDF5_BASE_KEY,
            hdf5_query_key=prep.HDF5_QUERY_KEY,
            output_root=output_root,
            top_k=7,
            overwrite=True,
        )

        metadata = prep.prepare_bigann_fixture(prep.PROFILES['gist1m'], args)
        output_dir = output_root / 'gist1m'
        docs = read_jsonl(output_dir / 'docs.jsonl')
        queries = read_jsonl(output_dir / 'queries.jsonl')

        assert_true(
            metadata['vector_metric'] == 'l2',
            'fixture metadata should carry the profile vector metric',
        )
        assert_true(
            metadata['documents'] == 2 and metadata['queries'] == 2,
            'fixture metadata should reflect the applied limits',
        )
        assert_true(
            docs[0]['vector'] == [1.0, 0.0],
            'document fixture should preserve source vectors',
        )
        assert_true(
            docs[0]['category'] == 'gist1m',
            'document fixture should tag rows with the profile name',
        )
        assert_true(
            queries[0]['query_tokens'] == [],
            'vector-only queries should not emit lexical tokens',
        )
        assert_true(
            queries[0]['bm25_weight'] == 0.0 and
            queries[0]['vector_weight'] == 1.0,
            'vector-only queries should disable BM25 and enable vector scoring',
        )
        assert_true(
            queries[0]['k'] == 7,
            'prepared queries should inherit the requested top-k',
        )
        assert_true(
            metadata['prepared_at_source']['base_format'] == 'fbin' and
            metadata['prepared_at_source']['query_format'] == 'fbin',
            'metadata should record resolved source formats',
        )


def main() -> None:
    test_load_bigann_binary_matrix_limit()
    test_prepare_bigann_fixture_from_fbin()
    print('ok')


if __name__ == '__main__':
    main()
