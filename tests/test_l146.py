"""Independent intervention checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l146_trigger import treatments


def test_distinct_gates():
    s = np.array([[1., 1.], [-1., -1.], [1., -1.], [-1., 0.], [0., 0.]])
    t = np.ones_like(s)
    arms = treatments(s, t, 0)
    assert arms['learned'][1].tolist() == [False, True, True, True, True]
    assert arms['missing'][1].tolist() == [False, False, True, True, True]
    assert arms['own'][1].tolist() == [False, False, False, True, False]
    np.testing.assert_array_equal(arms['mixed'][1], arms['learned'][1])
    assert arms['placebo'][1].sum() == arms['learned'][1].sum()


def test_flipping_preference_changes_only_teacher_gate():
    x = np.ones((8, 2))
    for sign in (1., -1.):
        arms = treatments(x, sign * x, 7)
        assert arms['missing'][1].sum() == 0
        assert arms['learned'][1].sum() == (8 if sign < 0 else 0)
        assert np.all(arms['opposite'][0] == -sign)


def test_ties_preserve_documents():
    x = np.array([[1., 0.], [-1., 1.]])
    for _, active in treatments(-x, x, 0).values():
        assert not active[1]
