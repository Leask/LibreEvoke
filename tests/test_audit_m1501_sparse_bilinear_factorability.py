from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1501_sparse_bilinear_factorability import build_penalty_field
from audit_m1501_sparse_bilinear_factorability import dense_factors
from audit_m1501_sparse_bilinear_factorability import factorize
from audit_m1501_sparse_bilinear_factorability import refit_global_scale
from audit_m1501_sparse_bilinear_factorability import select_gate
from audit_m1501_sparse_bilinear_factorability import singular_spectrum
from audit_m1501_sparse_bilinear_factorability import topk_rows


def teacher_pair(
    *,
    neg: str,
    pos: str,
    role: str,
    weight: float,
) -> dict[str, object]:
    return {
        'dataset': 'fiqa',
        'neg_doc_id': neg,
        'pair_weight_query_normalized': weight,
        'pos_doc_id': pos,
        'query_id': 'q1',
        'role': role,
    }


def test_penalty_field_uses_target_pairs_and_zeroes_harm() -> None:
    field, queries, docs, summary = build_penalty_field([
        teacher_pair(
            neg='n1',
            pos='p1',
            role='target_gain',
            weight=1.0,
        ),
        teacher_pair(
            neg='n2',
            pos='p2',
            role='harm_nondegrade',
            weight=1.0,
        ),
    ])
    assert queries == [('fiqa', 'q1')]
    doc_index = {key: index for index, key in enumerate(docs)}
    assert field[0, doc_index[('fiqa', 'n1')]] == 0.5
    assert field[0, doc_index[('fiqa', 'p1')]] == -0.5
    assert field[0, doc_index[('fiqa', 'n2')]] == 0.0
    assert field[0, doc_index[('fiqa', 'p2')]] == 0.0
    assert summary['role_counts']['harm_nondegrade'] == 1


def test_dense_factorization_reconstructs_full_rank_field() -> None:
    field = np.asarray([[1.0, 0.0], [0.0, 2.0]])
    u, singular, vt = factorize(field)
    query, document = dense_factors(u, singular, vt, rank=2)
    np.testing.assert_allclose(query @ document.T, field, atol=1.0e-12)


def test_topk_rows_retains_largest_magnitudes() -> None:
    values = np.asarray([[1.0, -3.0, 2.0], [4.0, 0.5, -2.0]])
    actual = topk_rows(values, 1)
    np.testing.assert_allclose(
        actual,
        np.asarray([[0.0, -3.0, 0.0], [4.0, 0.0, 0.0]]),
    )


def test_refit_global_scale_reduces_scalar_error() -> None:
    target = np.asarray([[2.0, 0.0]])
    query = np.asarray([[1.0]])
    document = np.asarray([[1.0], [0.0]])
    query, document, scale = refit_global_scale(
        target,
        query,
        document,
    )
    assert scale == 2.0
    np.testing.assert_allclose(query @ document.T, target)


def test_spectrum_reports_effective_rank() -> None:
    summary = singular_spectrum(np.asarray([3.0, 1.0]))
    assert summary['effective_rank_90'] == 1
    assert summary['effective_rank_95'] == 2


def test_gate_requires_all_capacity_and_cost_checks() -> None:
    selected = {
        'lambda': 1.0,
        'utility_delta': 0.8,
    }
    method = {
        'method': 'sparse_bilinear',
        'rank': 16,
        'selected': selected,
        'selected_is_macro_nonnegative': True,
        'topk': 8,
        'touch_stats': {
            'added_touch_ratio_mean': 0.4,
            'touched_doc_fraction_mean': 0.2,
        },
    }
    query_control = {
        'method': 'query_only_bias',
        'selected': {'utility_delta': 0.0},
    }
    doc_control = {
        'method': 'document_only_bias',
        'selected': {'utility_delta': 0.2},
    }
    gate = select_gate(
        [query_control, doc_control, method],
        oracle_utility=1.0,
    )
    assert gate['passed']
    assert gate['decision'] == 'proceed_to_m1502'

    method['touch_stats']['added_touch_ratio_mean'] = 0.6
    gate = select_gate(
        [query_control, doc_control, method],
        oracle_utility=1.0,
    )
    assert not gate['passed']


def test_gate_rejects_document_id_memorization() -> None:
    sparse = {
        'method': 'sparse_bilinear',
        'rank': 16,
        'selected': {'lambda': 1.0, 'utility_delta': 0.9},
        'selected_is_macro_nonnegative': True,
        'topk': 8,
        'touch_stats': {
            'added_touch_ratio_mean': 0.2,
            'touched_doc_fraction_mean': 0.2,
        },
    }
    doc_control = {
        'method': 'document_only_bias',
        'selected': {'utility_delta': 0.8},
    }
    gate = select_gate([doc_control, sparse], oracle_utility=1.0)
    assert not gate['passed']
    assert gate['one_sided_retention'] == 0.8


def test_gate_selects_smallest_passing_factorization() -> None:
    def sparse(rank: int, topk: int, utility: float) -> dict[str, object]:
        return {
            'method': 'sparse_bilinear',
            'rank': rank,
            'selected': {'lambda': 1.0, 'utility_delta': utility},
            'selected_is_macro_nonnegative': True,
            'topk': topk,
            'touch_stats': {
                'added_touch_ratio_mean': 0.2,
                'touched_doc_fraction_mean': 0.2,
            },
        }

    gate = select_gate(
        [sparse(16, 4, 0.8), sparse(32, 16, 0.95)],
        oracle_utility=1.0,
    )
    assert gate['passed']
    assert gate['selected']['rank'] == 16
    assert gate['selected']['topk'] == 4
