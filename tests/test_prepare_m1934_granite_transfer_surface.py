from __future__ import annotations

import json

import numpy as np
from scipy import sparse

from scripts.prepare_m1934_granite_transfer_surface import (
    iter_text_rows,
    load_qrels,
    transform_surface,
)


def test_iter_text_rows_canonicalizes_beir_prefix(tmp_path) -> None:
    path = tmp_path / 'queries.jsonl'
    path.write_text(
        json.dumps(
            {
                'id': 'beir15:scidocs:q:7',
                'text': 'frozen query',
            }
        )
        + '\n',
        encoding='utf-8',
    )
    rows = list(iter_text_rows(path, dataset='scidocs', kind='q'))
    assert rows[0].row_id == '7'
    assert rows[0].text == 'frozen query'


def test_load_qrels_canonicalizes_query_and_document_ids(tmp_path) -> None:
    path = tmp_path / 'qrels.json'
    path.write_text(
        json.dumps(
            {
                'beir15:scidocs:q:7': {
                    'beir15:scidocs:d:9': 1,
                }
            }
        ),
        encoding='utf-8',
    )
    assert load_qrels(path, 'scidocs') == {'7': {'9': 1.0}}


def test_transform_surface_preserves_exact_support() -> None:
    matrix = sparse.csr_matrix(
        np.asarray(
            [
                [0.0, 2.0, 0.0],
                [1.0, 0.0, 3.0],
            ],
            dtype=np.float32,
        )
    )
    transformed = transform_surface(
        matrix,
        gamma=0.75,
        term_log_scale=np.zeros(3, dtype=np.float32),
        global_scale=1.0,
    )
    assert np.array_equal(transformed.indptr, matrix.indptr)
    assert np.array_equal(transformed.indices, matrix.indices)
    assert np.all(transformed.data > 0.0)
