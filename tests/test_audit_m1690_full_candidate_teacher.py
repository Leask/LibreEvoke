from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1690_full_candidate_teacher.py'
)
SPEC = importlib.util.spec_from_file_location('m1690_teacher', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_minmax_rows_uses_author_formula() -> None:
    values = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float64)
    result = MODULE.minmax_rows(values, scale=30.0)
    np.testing.assert_allclose(result, [[0.0, 14.9999925, 29.999985]])


def test_masked_lm_logits_accepts_mapping_style_and_tuple_outputs() -> None:
    class Output:
        logits = 'mapping-style'

    assert MODULE.masked_lm_logits(Output()) == 'mapping-style'
    assert MODULE.masked_lm_logits(('tuple-style',)) == 'tuple-style'


def test_pairwise_agreement_and_spearman_detect_reversal() -> None:
    reference = np.asarray([[1.0, 2.0, 3.0]])
    same = np.asarray([[10.0, 20.0, 30.0]])
    reversed_values = same[:, ::-1]
    assert MODULE.pairwise_agreement(reference, same) == 1.0
    assert MODULE.pairwise_agreement(reference, reversed_values) == 0.0
    assert MODULE.row_spearman(reference, same) == 1.0
    assert MODULE.row_spearman(reference, reversed_values) == -1.0


def test_complementarity_counts_recovery_and_collateral() -> None:
    reference = np.asarray([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
    student = np.asarray([[1.0, 2.0], [2.0, 1.0], [2.0, 1.0]])
    ensemble = np.asarray([[2.0, 1.0], [1.0, 2.0], [2.0, 1.0]])
    result = MODULE.complementarity(student, ensemble, reference)
    assert result['student_top1_errors'] == 1
    assert result['student_errors_recovered'] == 1
    assert result['new_errors'] == 1
    assert result['net_recovered_rows'] == 0


def test_formal_gate_requires_joint_ordering_and_recovery() -> None:
    surfaces = {
        name: {
            'queries': {'mean_nonzero': 2.0},
            'documents': {'mean_nonzero': 3.0},
        }
        for name in ('student_root', 'sparse_teacher')
    }
    metrics = {
        'student_root': {
            'finite': True,
            'top1_agreement': 0.50,
            'pairwise_agreement': 0.70,
            'row_spearman': 0.60,
            'normalized_kl': 0.30,
        },
        'ensemble': {
            'finite': True,
            'top1_agreement': 0.55,
            'pairwise_agreement': 0.72,
            'row_spearman': 0.61,
            'normalized_kl': 0.25,
        },
    }
    recovery = {
        'student_error_recovery_ratio': 0.10,
        'new_errors': 1,
        'student_errors_recovered': 2,
    }
    gate = MODULE.observability_gate(
        'formal',
        metrics,
        recovery,
        surfaces,
    )
    assert gate['authorize_next_stage'] is True
    assert gate['decision'] == 'authorize_paired_training'
