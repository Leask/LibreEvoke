"""Check reference draws and movement across banks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1133_supply import drift, sample


def test_draw_disjoint():
    left, right = sample(np.arange(10), 1, 4)
    assert len(set(left) | set(right)) == 8
    assert np.array_equal(left, sample(np.arange(10), 1, 4)[0])


@pytest.mark.parametrize('values', [np.arange(7), np.zeros(10)])
def test_short_sample(values):
    with pytest.raises(ValueError):
        sample(values, 1, 4)


def test_joint_success():
    z = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    a = np.array([1., 0., 1., 0., 1., 0., 0., 1.])
    b = np.array([1., 0., 0., 0., 0., 0., 1., 0.])
    d = drift(z, a, b)
    assert d['n'] == 2 and d['switched'] == 1
    assert d['rms'] == pytest.approx(np.sqrt(1.5))


def test_no_change_if_query_offsets():
    z = np.array([[0, 1, 2, 3]])
    x = np.arange(4.)
    d = drift(z, x, x + np.array([5., 5., 3., 3.]))
    assert not d['rms'] and not d['switched']
