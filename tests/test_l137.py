"""Transpose checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l137_run import agreement, audit


def test_overlap_and_tied_choice():
    x = np.arange(20.)[None, :]
    assert np.allclose(agreement(x, x), [1., 1.])
    assert np.allclose(agreement(x, -x), [-1., 0.])
    assert np.allclose(agreement(x, x * 0.), [0., 0.])


def test_teacher_agreement_does_not_mean_human_win():
    result = audit(dict(teacher=np.array([1., -1., 0.]), frozen=np.ones(3),
                        learned=-np.ones(3)))
    assert result['right']['loss'] == result['wrong']['gain'] == result['ties'] == 1
