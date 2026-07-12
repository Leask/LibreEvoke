from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1690_teacher_uncertainty.py'
)
SPEC = importlib.util.spec_from_file_location('m1690_uncertainty', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
from audit_m1690_full_candidate_teacher import mean_kl, minmax_rows  # noqa: E402

sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_row_deltas_reward_better_ordering() -> None:
    reference = np.asarray([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]])
    student = np.asarray([[1.0, 3.0, 2.0], [1.0, 2.0, 3.0]])
    ensemble = reference.copy()
    deltas = MODULE.row_deltas(
        reference,
        student,
        ensemble,
        score_scale=30.0,
    )
    assert np.all(deltas['top1'] > 0.0)
    assert np.all(deltas['pairwise'] > 0.0)
    assert np.all(deltas['spearman'] > 0.0)
    assert np.all(deltas['kl_reduction'] > 0.0)
    assert all(np.isfinite(values).all() for values in deltas.values())


def test_bootstrap_interval_is_deterministic() -> None:
    values = np.asarray([1.0, 1.0, 1.0, 1.0])
    result = MODULE.bootstrap_mean_interval(
        values,
        samples=100,
        seed=1690,
    )
    assert result['mean'] == 1.0
    assert result['ci95_low'] == 1.0
    assert result['ci95_high'] == 1.0
    assert result['robust_positive'] is True


def test_row_kl_matches_formal_mean_kl() -> None:
    reference = np.asarray([[4.0, 2.0, 1.0], [3.0, 2.5, 0.0]])
    candidate = np.asarray([[3.0, 2.0, 1.5], [2.0, 3.0, 0.0]])
    normalized_reference = minmax_rows(reference, 30.0)
    normalized_candidate = minmax_rows(candidate, 30.0)
    actual = MODULE.row_kl(normalized_reference, normalized_candidate)
    expected = mean_kl(normalized_reference, normalized_candidate)
    assert np.isclose(actual.mean(), expected, atol=1.0e-12)
