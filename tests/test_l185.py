"""Conditional direction and strict boundary transitions."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l185_threshold import analyze, state


def test_boundaries():
    x = np.array([[-1., -1.], [-2., 1.], [-1., 2.], [3., 3.],
                  [0., 0.], [-1., 1.], [0., 1.]])
    np.testing.assert_array_equal(state(x), [0, 1, 2, 3, 1, 1, 2])
    np.testing.assert_array_equal(state(x), state(x[:, ::-1]))


def test_cartesian_outcomes():
    x = np.array([[-2., -1.], [-2., 1.], [2., -1.], [2., 1.]])
    a, b = x.repeat(4, 0), np.tile(x, (4, 1))
    r = analyze(a, b, -a, np.arange(len(a)) // 4)
    np.testing.assert_array_equal(r['transitions'], np.ones((4, 4)))
    assert r['attr']['total']['pooled'] == [0., 0.]
    assert r['sign'] == [[4, 0, 4], [4, 0, 4]]
    assert r['teacher'][1] == [0, 3, 1]
    assert r['teacher'][2] == [3, 1, 0]
