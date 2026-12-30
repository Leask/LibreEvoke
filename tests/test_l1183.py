"""Tests for protecting interchangeable posting choices."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1183_substitute import alternatives, extremes, guaranteed


def test_all_required_rectangles_with_stationary_partner():
    a, b, c = [(0, j, 1, .25) for j in range(3)]
    other = (3, 1, -1, -.25)
    rows = [(a, 1, 1), (a, 2, 2), (b, 1, 1), (c, 1, 1), (c, 2, 2),
            (other, 4, 3), (other, 0, 7)]
    union, safe, req = alternatives(rows, [a, other], [1, 2, 3])
    assert req == {0: {1, 2}, 3: {3}}
    assert union[0] == [a, b, c]
    assert safe[0] == [a, c]


def test_cartesian_bounds_are_not_allowed_to_abstain():
    q = csr_matrix([[1., 0.], [0., 1.]])
    d = csr_matrix([[1., 1.], [1., 1.], [1., 1.]])
    keys = np.array([[0, 0], [1, 1], [0, 2], [0, 1], [1, 0]])
    take = np.array([False, False, True, False, False])
    options = {0: [(0, 0, 1, .25), (0, 1, 1, .25)], 1: [(1, 0, -1, -.25)]}
    lex = np.zeros(5)
    lex[1] = .5
    base = lex + 1.
    lo, hi = extremes(q, d, keys, take, base, lex, options)
    np.testing.assert_array_equal(lo, [1., 1.5, 1., .75, 1.])
    np.testing.assert_array_equal(hi, [1.25, 1.5, 1., .75, 1.25])
    tasks = dict(dual=np.array([[0, 3, 1, 4]]))
    assert guaranteed(tasks, base, lo, hi).tolist() == [True]
    options[1].append((1, 1, 1, .25))
    assert guaranteed(tasks, base, *extremes(q, d, keys, take, base, lex, options)).tolist() == [False]
