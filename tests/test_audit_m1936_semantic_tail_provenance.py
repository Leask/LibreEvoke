from __future__ import annotations

import numpy as np
from scipy import sparse

from scripts.audit_m1936_semantic_tail_provenance import (
    assess_routes,
    partition_additions,
)


def test_partition_additions_is_exact_and_excludes_special_ids() -> None:
    additions = sparse.csr_matrix(
        np.asarray(
            [
                [0.0, 1.0, 2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 3.0, 4.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    aligned, expansion, stats = partition_additions(
        additions,
        document_ids=['d0', 'd1'],
        input_rows=[
            ('d0', np.asarray([0, 1, 5], dtype=np.int32)),
            ('d1', np.asarray([0, 3], dtype=np.int32)),
        ],
        special_ids=frozenset({0}),
    )
    assert aligned.nnz == 2
    assert expansion.nnz == 2
    np.testing.assert_allclose(
        (aligned + expansion).toarray(),
        additions.toarray(),
    )
    assert stats['input_aligned_fraction'] == 0.5
    assert stats['learned_expansion_fraction'] == 0.5


def test_partition_additions_rejects_document_reordering() -> None:
    additions = sparse.csr_matrix(np.asarray([[1.0]], dtype=np.float32))
    try:
        partition_additions(
            additions,
            document_ids=['expected'],
            input_rows=[
                ('wrong', np.asarray([0], dtype=np.int32)),
            ],
            special_ids=frozenset(),
        )
    except ValueError as error:
        assert 'document order mismatch' in str(error)
    else:
        raise AssertionError('document reordering was accepted')


def result(
    *,
    quality: float,
    recall: float,
    cub: float,
    postings: int,
    touches: float,
) -> dict:
    metrics = {
        'candidate_upper_bound': cub,
        'map_at_100': quality,
        'mrr_at_20': quality,
        'ndcg_at_10': quality,
        'recall_at_100': recall,
    }
    return {
        'cost': {
            'posting_touches_mean_macro': touches,
            'semantic_postings': postings,
        },
        'datasets': {'scidocs': {'metrics': metrics}},
        'macro': metrics,
    }


def test_assess_routes_authorizes_low_cost_provenance_canary() -> None:
    results = {
        'b1': result(
            quality=0.50,
            recall=0.50,
            cub=0.60,
            postings=100,
            touches=100.0,
        ),
        'input_aligned_tail': result(
            quality=0.501,
            recall=0.5005,
            cub=0.6005,
            postings=108,
            touches=108.0,
        ),
        'learned_expansion_tail': result(
            quality=0.508,
            recall=0.508,
            cub=0.608,
            postings=107,
            touches=107.0,
        ),
        'nested_b1.125': result(
            quality=0.51,
            recall=0.51,
            cub=0.61,
            postings=110,
            touches=110.0,
        ),
    }
    assessment = assess_routes(results, ['scidocs'])
    assert assessment['decision'] == 'authorize_three_row_provenance'
    assert assessment['selected_route'] == 'learned_expansion_tail'


def test_assess_routes_closes_expensive_provenance() -> None:
    results = {
        'b1': result(
            quality=0.50,
            recall=0.50,
            cub=0.60,
            postings=100,
            touches=100.0,
        ),
        'input_aligned_tail': result(
            quality=0.508,
            recall=0.508,
            cub=0.608,
            postings=109,
            touches=109.0,
        ),
        'learned_expansion_tail': result(
            quality=0.508,
            recall=0.508,
            cub=0.608,
            postings=109,
            touches=109.0,
        ),
        'nested_b1.125': result(
            quality=0.51,
            recall=0.51,
            cub=0.61,
            postings=110,
            touches=110.0,
        ),
    }
    assessment = assess_routes(results, ['scidocs'])
    assert assessment['decision'] == 'close_input_provenance_tail'
    assert assessment['selected_route'] is None
