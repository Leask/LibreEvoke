from __future__ import annotations

import numpy as np
from scipy import sparse

from scripts.audit_m1937_cost_neutral_provenance_swap import (
    assess_swap,
    cost_neutral_swap,
)


def test_cost_neutral_swap_preserves_each_row_count() -> None:
    baseline = sparse.csr_matrix(
        np.asarray(
            [
                [0.0, 1.0, 2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 3.0, 4.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    additions = sparse.csr_matrix(
        np.asarray(
            [
                [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],
            ],
            dtype=np.float32,
        )
    )
    swapped, stats = cost_neutral_swap(
        baseline,
        additions,
        document_ids=['d0', 'd1'],
        input_rows=[
            ('d0', np.asarray([0, 1], dtype=np.int32)),
            ('d1', np.asarray([0, 3], dtype=np.int32)),
        ],
        special_ids=frozenset({0}),
    )
    np.testing.assert_array_equal(
        np.diff(swapped.indptr),
        np.diff(baseline.indptr),
    )
    assert swapped[0, 1] == 0.0
    assert swapped[0, 3] == 5.0
    assert swapped[1, 3] == 0.0
    assert swapped[1, 5] == 6.0
    assert stats['swapped_postings'] == 2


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
        'datasets': {
            'scidocs': {
                'metrics': metrics,
                'semantic_stats': {'postings': postings},
            }
        },
        'macro': metrics,
    }


def test_assess_swap_authorizes_fixed_cost_gain() -> None:
    results = {
        'b1': result(
            quality=0.50,
            recall=0.50,
            cub=0.60,
            postings=100,
            touches=100.0,
        ),
        'cost_neutral_swap': result(
            quality=0.505,
            recall=0.504,
            cub=0.604,
            postings=100,
            touches=102.0,
        ),
        'nested_b1.125': result(
            quality=0.51,
            recall=0.51,
            cub=0.61,
            postings=110,
            touches=110.0,
        ),
    }
    assessment = assess_swap(results, ['scidocs'])
    assert assessment['decision'] == 'authorize_three_row_cost_neutral_swap'
    assert assessment['passed'] is True


def test_assess_swap_rejects_recall_exchange() -> None:
    results = {
        'b1': result(
            quality=0.50,
            recall=0.50,
            cub=0.60,
            postings=100,
            touches=100.0,
        ),
        'cost_neutral_swap': result(
            quality=0.51,
            recall=0.499,
            cub=0.608,
            postings=100,
            touches=102.0,
        ),
        'nested_b1.125': result(
            quality=0.51,
            recall=0.51,
            cub=0.61,
            postings=110,
            touches=110.0,
        ),
    }
    assessment = assess_swap(results, ['scidocs'])
    assert assessment['decision'] == 'close_cost_neutral_provenance_swap'
    assert assessment['gates']['recall_safe'] is False
