"""Tests for independently encoded log odds."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l193_oraclehit import audit, center, profiles


def test_same_budget():
    x = np.array([[1., 2., 3., 4.], [0.] * 4])
    delta = center(np.array([[0., 0., 2., 3.], [0.] * 4]), x)
    np.testing.assert_allclose(delta[0], [-.125, -.25, .125, .25])
    assert not delta[1].any()
    with pytest.raises(ValueError, match='Invalid part'):
        center(2. * x, x)


def test_support_and_direction():
    rows = np.arange(4)[None, :]
    ptr = np.array([0, 2, 3, 4, 6])
    atom = np.array([0, 1, 1, 1, 1, 2])
    signals = ptr, atom, np.ones(6), np.ones(6)
    sem = np.diff(ptr)
    counts, _, moves = profiles(rows, signals, sem)
    assert counts.tolist() == [2, 0, 0, 1]
    np.testing.assert_allclose(moves['one'], [[1./12., -1./12., -1./12., 1./12.]])
    db = dict(group=np.zeros(4, int), block=np.ones(4, int))
    table = audit(rows, signals, sem, np.ones(4), db, True)
    arms = table['scopes']['all']['arms']
    assert arms['one']['total'] == [1., 1.]
    assert arms['minus_one']['total'] == [0., -1.]
    assert arms['lexical']['total'] == [0., 0.]


def test_two_sides_are_different():
    ptr = np.array([0, 2, 3, 4, 4])
    signals = ptr, np.array([1, 2, 1, 2]), np.ones(4), np.ones(4)
    _, _, moves = profiles(np.arange(4)[None, :], signals, np.diff(ptr))
    assert not moves['one'].any()
    assert moves['query'][0, 1] > 0. > moves['item'][0, 1]
