#!/usr/bin/env python3
"""Regression tests for the BM25v rabitq8 entry source."""

from __future__ import annotations

import numpy as np

import bm25v_rabitq8_entry as rabitq8


def test_topk_tracks_cosine_order() -> None:
    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.95, 0.05, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    index = rabitq8.Rabitq8EntryIndex([10, 11, 12, 13], vectors)

    hits = index.topk([1.0, 0.0, 0.0], 3)

    assert [hit.doc_id for hit in hits[:2]] == [10, 11]
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_zero_query_has_stable_tiebreak_order() -> None:
    vectors = np.asarray(
        [
            [0.0, 1.0],
            [1.0, 0.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    index = rabitq8.Rabitq8EntryIndex([30, 10, 20], vectors)

    hits = index.topk([0.0, 0.0], 3)

    assert [hit.doc_id for hit in hits] == [10, 20, 30]
    assert all(hit.score == 0 for hit in hits)


def test_dimension_mismatch_is_rejected() -> None:
    vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
    index = rabitq8.Rabitq8EntryIndex([1], vectors)

    try:
        index.topk([1.0, 0.0, 0.0], 1)
    except ValueError as exc:
        assert 'dimensions' in str(exc)
    else:
        raise AssertionError('dimension mismatch should fail')


def test_random_quantized_recall_is_high() -> None:
    rng = np.random.default_rng(20260514)
    vectors = rng.normal(size=(200, 64)).astype(np.float32)
    queries = rng.normal(size=(10, 64)).astype(np.float32)
    matrix = rabitq8.normalize_matrix(vectors)
    index = rabitq8.Rabitq8EntryIndex(range(200), vectors)
    overlaps: list[float] = []

    for query in queries:
        query_norm = rabitq8.normalize_vector(query)
        exact = np.argsort(-(matrix @ query_norm))[:20]
        approx = [hit.doc_id for hit in index.topk(query, 20)]
        overlaps.append(len(set(map(int, exact)) & set(approx)) / 20.0)

    assert sum(overlaps) / len(overlaps) >= 0.95


def main() -> None:
    test_topk_tracks_cosine_order()
    test_zero_query_has_stable_tiebreak_order()
    test_dimension_mismatch_is_rejected()
    test_random_quantized_recall_is_high()


if __name__ == '__main__':
    main()
