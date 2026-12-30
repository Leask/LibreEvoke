"""Factorial contrast checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l174_factorial import contrast, effects


def test_difference_of_differences():
    x = np.array([[0, 1, 0], [0, 1, 1], [0, 1, 1], [1, 0, 1]])
    r = effects(x, np.array([0, 1, 1]))
    assert r['delta'] == [1, 0, 1, 0, -1]
    np.testing.assert_allclose(r['macro'], [.25, .25, .25, .25, 0.])
    assert (r['new'], r['lost']) == (1, 1)


def test_tie_is_not_a_loss():
    scores = {k: np.array([0., 1., 2., 2.]) for k in ('document', 'ties', 'replay')}
    scores['learned'] = np.array([0., 1., 0., 1.])
    r = contrast(scores, np.arange(4).reshape(1, 4), np.array([0]))
    assert r['net']['delta'][-1] == -1 and r['win']['delta'][-1] == 0
