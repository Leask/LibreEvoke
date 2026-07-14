from __future__ import annotations

import numpy as np
from scipy import sparse

from scripts.audit_m1930b_one_index_additive_closure import DatasetSurface
from scripts.audit_m1935_incremental_tail_attribution import (
    TailSurface,
    assess_routes,
    filter_additions,
    nested_expand_rows,
    route_documents,
)


def make_surface() -> DatasetSurface:
    return DatasetSurface(
        dataset='test',
        document_ids=['d0', 'd1'],
        query_ids=['q0'],
        lexical_documents=sparse.csr_matrix((2, 1), dtype=np.float32),
        lexical_queries=sparse.csr_matrix((1, 1), dtype=np.float32),
        semantic_documents=sparse.csr_matrix((2, 3), dtype=np.float32),
        semantic_queries=sparse.csr_matrix(
            np.asarray([[1.0, 1.0, 0.0]], dtype=np.float32)
        ),
        qrels={'q0': {'d0': 1.0}},
        native_bm25_rankings={},
        bm25_scores=sparse.csr_matrix((1, 2), dtype=np.float32),
        bm25_metrics={},
        m1914_metrics={},
        baseline_validation={'passed': True},
    )


def make_tail() -> TailSurface:
    baseline = sparse.csr_matrix(
        np.asarray(
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
    )
    additions = sparse.csr_matrix(
        np.asarray(
            [[0.0, 0.5, 0.0], [0.0, 0.0, 0.25]],
            dtype=np.float32,
        )
    )
    return TailSurface(
        surface=make_surface(),
        baseline=baseline,
        candidate=baseline + additions,
        additions=additions,
        atom_df_ratio=np.asarray([1.0, 0.5, 0.5]),
        reference_swap_stats={
            'reference_added': 2,
            'reference_removed': 0,
            'reference_shared': 2,
        },
    )


def test_df_filter_preserves_only_allowed_added_postings() -> None:
    tail = make_tail()
    selected = filter_additions(tail, 0.5)
    assert selected.nnz == 2
    assert np.array_equal(selected.toarray(), tail.additions.toarray())
    assert filter_additions(tail, 0.1).nnz == 0


def test_df_one_route_reproduces_full_candidate() -> None:
    tail = make_tail()
    result = route_documents(tail, 1.0)
    assert np.array_equal(result.toarray(), tail.candidate.toarray())


def test_nested_expansion_preserves_baseline_and_exact_target() -> None:
    source = sparse.csr_matrix(
        np.asarray(
            [
                [1.0, 0.9, 0.8],
                [1.0, 0.7, 0.6],
            ],
            dtype=np.float32,
        )
    )
    baseline = sparse.csr_matrix(
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    result = nested_expand_rows(source, baseline, 4)
    assert result.nnz == 4
    assert np.all(result.toarray() >= baseline.toarray())


def result(metrics: dict[str, float], touches: float, postings: int) -> dict:
    row = {
        'metrics': metrics,
        'retrieval_cost': {
            'matched_documents_mean': 1.0,
            'matched_documents_p95': 1.0,
            'posting_touches_mean': touches,
            'posting_touches_p95': touches,
        },
        'semantic_stats': {
            'head_1pct_posting_share': 0.1,
            'max_df_ratio': 0.1,
            'postings': postings,
        },
    }
    return {
        'cost': {
            'posting_touches_mean_macro': touches,
            'semantic_postings': postings,
        },
        'datasets': {'test': row},
        'macro': metrics,
    }


def test_assessment_authorizes_efficient_gain_retention() -> None:
    base_metrics = {
        'candidate_upper_bound': 0.60,
        'map_at_100': 0.30,
        'mrr_at_20': 0.40,
        'ndcg_at_10': 0.35,
        'recall_at_100': 0.50,
    }
    full_metrics = {
        key: value + 0.01 for key, value in base_metrics.items()
    }
    partial_metrics = {
        key: value + 0.008 for key, value in base_metrics.items()
    }
    results = {
        'b1': result(base_metrics, 100.0, 100),
        'df_le_0.1': result(partial_metrics, 106.0, 106),
        'nested_b1.125': result(full_metrics, 110.0, 110),
    }
    assessment = assess_routes(results, ('test',))
    assert assessment['decision'] == 'authorize_seven_row_lodo'
    assert assessment['selected_diagnostic_route'] == 'df_le_0.1'


def test_assessment_rejects_expensive_partial_route() -> None:
    base_metrics = {
        'candidate_upper_bound': 0.60,
        'map_at_100': 0.30,
        'mrr_at_20': 0.40,
        'ndcg_at_10': 0.35,
        'recall_at_100': 0.50,
    }
    full_metrics = {
        key: value + 0.01 for key, value in base_metrics.items()
    }
    results = {
        'b1': result(base_metrics, 100.0, 100),
        'df_le_0.5': result(full_metrics, 109.0, 109),
        'nested_b1.125': result(full_metrics, 110.0, 110),
    }
    assessment = assess_routes(results, ('test',))
    assert assessment['decision'] == 'close_df_only_incremental_tail'
