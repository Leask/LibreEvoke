from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy import sparse

from scripts.audit_m1932_cross_corpus_semantic_budget import (
    AllocationSpec,
    atom_priority_factor,
    balanced_prune_rows_by_priority,
    query_utility,
    retrieval_cost_stats,
    semantic_idf,
)


def surface(queries: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(
        semantic_queries=sparse.csr_matrix(
            np.asarray(queries, dtype=np.float32)
        )
    )


def test_query_utility_combines_external_corpora_without_qrels() -> None:
    surfaces = {
        'a': surface([[1.0, 0.0], [3.0, 4.0]]),
        'b': surface([[2.0, 0.0]]),
    }
    np.testing.assert_allclose(
        query_utility(surfaces, ('a', 'b'), 'mean'),
        [2.0, 4.0 / 3.0],
    )
    np.testing.assert_allclose(
        query_utility(surfaces, ('a', 'b'), 'rms'),
        [np.sqrt(14.0 / 3.0), np.sqrt(16.0 / 3.0)],
    )
    np.testing.assert_allclose(
        query_utility(surfaces, ('a', 'b'), 'df'),
        [1.0, 1.0 / 3.0],
    )


def test_semantic_idf_penalizes_high_document_frequency_atoms() -> None:
    documents = sparse.csr_matrix(
        np.asarray(
            [
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    idf = semantic_idf(documents)
    assert idf[0] < idf[1]
    assert idf[0] < idf[2]


def test_priority_pruning_keeps_original_values_and_exact_budget() -> None:
    documents = sparse.csr_matrix(
        np.asarray(
            [
                [5.0, 4.0, 3.0],
                [2.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    result = balanced_prune_rows_by_priority(
        documents,
        target_postings=3,
        atom_factor=np.asarray([1.0, 1.0, 10.0]),
    )
    assert result.nnz == 3
    np.testing.assert_allclose(result.toarray(), [[5.0, 0.0, 3.0], [2.0, 0.0, 0.0]])


def test_query_idf_priority_combines_usage_and_local_cost() -> None:
    documents = sparse.csr_matrix(
        np.asarray(
            [
                [1.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    factor = atom_priority_factor(
        AllocationSpec('test', 'rms', 1.0, 1.0),
        query_utilities={'rms': np.asarray([1.0, 1.0])},
        documents=documents,
        floor_ratio=0.05,
    )
    assert factor[1] > factor[0]


def test_tempering_reduces_query_utility_concentration() -> None:
    documents = sparse.eye(2, dtype=np.float32, format='csr')
    utilities = {'rms': np.asarray([1.0, 100.0])}
    direct = atom_priority_factor(
        AllocationSpec('direct', 'rms', 1.0, 0.0),
        query_utilities=utilities,
        documents=documents,
        floor_ratio=0.05,
    )
    tempered = atom_priority_factor(
        AllocationSpec('tempered', 'rms', 0.5, 0.0),
        query_utilities=utilities,
        documents=documents,
        floor_ratio=0.05,
    )
    assert tempered[1] / tempered[0] < direct[1] / direct[0]


def test_retrieval_cost_counts_query_weighted_posting_work() -> None:
    documents = sparse.csr_matrix(
        np.asarray([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    )
    queries = sparse.csr_matrix(
        np.asarray([[1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    )
    scores = (queries @ documents.T).tocsr()
    stats = retrieval_cost_stats(queries, documents, scores)
    assert stats['posting_touches_mean'] == 2.0
    assert stats['matched_documents_mean'] == 1.5
