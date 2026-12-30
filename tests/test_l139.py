"""Privilege and symmetry checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l139_run import canonical, directions, sources


def test_orientation_removed():
    keys = np.array([[3, 2], [3, 1], [7, 2], [7, 1]])
    ix = np.array([[0, 1, 3, 2], [0, 1, 3, 2]])
    edges, human = canonical(ix, keys)
    other, inv = canonical(ix[:, [1, 0, 3, 2]], keys)
    assert np.array_equal(edges, other)
    assert np.array_equal(human, -inv)
    assert human.tolist() == [-1, 1]


def test_neutral_and_sampled():
    a = np.array([1, 0, -1, 1, -1])
    b = np.array([1, 0, 1, 1, 0])
    s = sources(a, b, a)
    assert s['consensus'].tolist() == [1, 0, 0, 1, 0]
    assert np.count_nonzero(s['subset']) == 2


def test_cancellation():
    q = sparse.csr_matrix([[1., 3.], [1., 2.]])
    d = sparse.csr_matrix(np.ones((2, 2)))
    g = directions(q, d, np.array([0, 1]), np.array([[0, 1], [0, 1]]), np.array([1, -1]))
    assert np.array_equal(g, [[0., .5], [0., -.5]])
