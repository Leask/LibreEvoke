from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1500_sparse_bilinear_teacher_contract import annotate_pair
from audit_m1500_sparse_bilinear_teacher_contract import atom_map
from audit_m1500_sparse_bilinear_teacher_contract import build_gate
from audit_m1500_sparse_bilinear_teacher_contract import lineage_is_canonical
from audit_m1500_sparse_bilinear_teacher_contract import native_atom_score
from audit_m1500_sparse_bilinear_teacher_contract import normalize_query_weights
from audit_m1500_sparse_bilinear_teacher_contract import raw_item_id
from audit_m1500_sparse_bilinear_teacher_contract import summarize_pairs


def pair_row(source: str = 'rank_teacher_positive') -> dict[str, object]:
    return {
        'aligned_raw_delta': True,
        'dataset': 'fiqa',
        'joint_delta': 2.5,
        'movement': 4 if source == 'rank_teacher_positive' else -4,
        'neg_doc_id': 'd-neg',
        'neg_qrel': 0.0,
        'pos_doc_id': 'd-pos',
        'pos_qrel': 1.0,
        'qrel_gap': 1.0,
        'query_id': 'q-1',
        'source': source,
        'weight': 4.0,
    }


def test_native_atom_score_matches_exact_id_join() -> None:
    query = {0: 2.0, 3: 4.0}
    document = {0: 3.0, 2: 100.0, 3: -0.5}
    assert native_atom_score(query, document) == 4.0


def test_atom_map_rejects_mismatched_arrays() -> None:
    try:
        atom_map([1, 2], [1.0])
    except ValueError as exc:
        assert 'different lengths' in str(exc)
    else:
        raise AssertionError('expected mismatched atom arrays to fail')


def test_raw_item_id_prefers_metadata_then_prefix() -> None:
    assert raw_item_id(
        {
            'id': 'beir15:fiqa:q:wrapped',
            'metadata': {'raw_query_id': 'raw'},
        },
        dataset='fiqa',
        kind='q',
    ) == 'raw'
    assert raw_item_id(
        {'id': 'beir15:fiqa:d:doc-1'},
        dataset='fiqa',
        kind='d',
    ) == 'doc-1'


def test_lineage_gate_requires_canonical_m549u_surface() -> None:
    canonical = {
        'compiler': 'm549u_active_locked',
        'dense_dims': 1024,
        'namespace': 'm549u_signed_coordinate_v1',
    }
    assert lineage_is_canonical(canonical)
    assert not lineage_is_canonical(canonical | {'dense_dims': 768})


def test_pair_annotation_uses_penalty_gain_orientation() -> None:
    row = annotate_pair(
        pair_row(),
        query_atoms={0: 2.0, 1: 1.0},
        pos_atoms={0: 1.0},
        neg_atoms={1: 4.0},
        action_evidence={'winner': 'high'},
    )
    assert row['anchor_pos_score'] == 2.0
    assert row['anchor_neg_score'] == 4.0
    assert row['anchor_margin'] == -2.0
    assert row['minimum_gain_to_correct'] > 2.0
    assert row['residual_pair_gain_formula'] == 'penalty_neg - penalty_pos'
    assert row['role'] == 'target_gain'


def test_harm_rows_are_nondegrade_constraints() -> None:
    row = annotate_pair(
        pair_row('harm_penalty'),
        query_atoms={0: 1.0},
        pos_atoms={0: 2.0},
        neg_atoms={0: 1.0},
        action_evidence=None,
    )
    assert row['role'] == 'harm_nondegrade'
    assert 'zero_energy_prior' in row['residual_constraint']


def test_summary_and_gate_pass_on_complete_surface() -> None:
    target = annotate_pair(
        pair_row(),
        query_atoms={0: 1.0},
        pos_atoms={},
        neg_atoms={0: 1.0},
        action_evidence={'winner': 'high'},
    )
    harm = annotate_pair(
        pair_row('harm_penalty'),
        query_atoms={0: 1.0},
        pos_atoms={0: 1.0},
        neg_atoms={},
        action_evidence={'winner': 'baseline'},
    )
    rows = [target, harm]
    normalize_query_weights(rows)
    summary = summarize_pairs(rows)
    gate = build_gate(
        coverage={
            'doc_coverage': 1.0,
            'pair_coverage': 1.0,
            'query_coverage': 1.0,
        },
        lineage_ok=True,
        pair_summary=summary,
        action_evidence_required=True,
    )
    assert gate['passed']
    assert gate['decision'] == 'proceed_to_m1501'
    assert rows[0]['pair_weight_query_normalized'] == 1.0
    assert rows[1]['pair_weight_query_normalized'] == 1.0
