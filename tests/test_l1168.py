"""Tests for contracted difference constraints."""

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

from l1167_offsetgraph import graph
from l1168_tiegraph import assign, can_fix, shuffle, signatures


def test_contract_can_block_new_paths():
    edges = np.array([[0, 1], [0, 2], [3, 1]])
    weights = np.array([4., 1., 1.])
    g = graph(edges, weights, 4)
    a = np.array([0, 0, 0])
    b = np.array([1, 1, 0])
    need = np.array([3., 1., 0.])
    assert can_fix(g, a, b, need).tolist() == [True, True, False]
    tie = np.array([0, 1, 2, 2])
    h = graph(tie[edges], weights, 3)
    assert can_fix(h, a, b, need).tolist() == [False, True, False]


def test_stable_signatures_and_capacity():
    x = csr_matrix([[1., 1., 0.], [2., 0., 1.], [1., 3., 0.], [1., 2., 0.], [0., 1., 3.]])
    ids = signatures(x, np.arange(5))
    assert ids.tolist() == [[0, 1], [0, 2], [1, 0], [1, 0], [2, 1]]
    index, count = assign(ids[:, :1])
    alt = shuffle(index, count, np.random.default_rng(9))
    assert alt[-1] == index[-1]
    np.testing.assert_array_equal(np.bincount(alt), count)
