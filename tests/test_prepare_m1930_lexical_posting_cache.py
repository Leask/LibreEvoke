from __future__ import annotations

import math

import numpy as np

from scripts.prepare_m1930_lexical_posting_cache import (
    canonical_id,
    lucene_idf,
    lucene_tfc,
    matrix_from_tokenized_documents,
    matrix_from_tokenized_queries,
)
from scripts.ii42_plain_query import plain_text_to_raw_terms


def test_canonical_id_accepts_prefixed_and_raw_values() -> None:
    assert canonical_id('beir15:fiqa:d:doc-1', 'fiqa', 'd') == 'doc-1'
    assert canonical_id('doc-1', 'fiqa', 'd') == 'doc-1'


def test_lucene_components_match_ii42_formula() -> None:
    idf = lucene_idf(10, np.asarray([2], dtype=np.uint32))[0]
    tfc = lucene_tfc(
        np.asarray([3], dtype=np.uint32),
        np.asarray([8], dtype=np.uint32),
        10.0,
    )[0]
    assert math.isclose(idf, math.log1p(8.5 / 2.5))
    assert math.isclose(tfc, 3.0 / (1.5 * (0.25 + 0.75 * 0.8) + 3.0))


def test_document_matrix_aligns_ids_and_counts_document_frequency() -> None:
    matrix, tokens, stats = matrix_from_tokenized_documents(
        [
            ('beir15:toy:d:b', ('red', 'blue', 'blue')),
            ('beir15:toy:d:a', ('red',)),
        ],
        expected_ids=('a', 'b'),
        dataset='toy',
    )
    assert tokens == ['red', 'blue']
    assert matrix.shape == (2, 2)
    assert matrix.nnz == 3
    assert stats['posting_count'] == 3
    assert stats['max_document_frequency'] == 2
    assert matrix[1, 1] > matrix[1, 0]


def test_query_matrix_preserves_query_term_frequency() -> None:
    matrix, stats = matrix_from_tokenized_queries(
        [
            ('beir15:toy:q:q2', ('red', 'red', 'missing')),
            ('beir15:toy:q:q1', ('blue',)),
        ],
        expected_ids=('q1', 'q2'),
        dataset='toy',
        vocabulary={'red': 0, 'blue': 1},
    )
    assert matrix[0, 1] == 1.0
    assert matrix[1, 0] == 2.0
    assert stats['unknown_token_occurrences'] == 1


def test_query_parser_matches_native_plain_raw_term_surface() -> None:
    text = 'What’s Driving America’s Obesity Problem?'
    assert plain_text_to_raw_terms(text).split() == [
        'what',
        's',
        'driving',
        'america',
        's',
        'obesity',
        'problem',
    ]
