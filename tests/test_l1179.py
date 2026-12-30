"""Tests for optimistic signed-class abstention bounds."""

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

from l1179_witness import envelope, summarize, witnesses


def test_repeated_link_not_independent_and_correct_rectangles_excluded():
    q = csr_matrix([[1., .5], [0., 1.]])
    d = csr_matrix([[1., 0.], [0., 1.]])
    keys = np.tile([[0, 0], [0, 1], [1, 1], [1, 0]], (3, 1))
    rows = np.arange(12).reshape(3, 4)
    base = np.tile([1., 1.2, 2., 1.], 3)
    take = np.zeros(12, bool)
    links = np.repeat([3, 3, 4], 4)
    base[8] = 2.
    assert witnesses(q, d, keys, take, base, rows, links).tolist() == [1, 0, 0, 0]
    base[8] = 1.1
    assert witnesses(q, d, keys, take, base, rows, links).tolist() == [2, 0, 0, 1]


def test_oracle_can_keep_one_endpoint_and_abstain_on_another_row():
    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    rows = np.array([[0, 1, 2, 3], [1, 0, 3, 2]])
    scores = dict(live=np.array([1., 2., 3., 2.]), effect=np.array([4., 5., 3., 2.]))
    base, fixed, best = envelope(keys, scores, rows, np.ones(2, bool))
    np.testing.assert_array_equal(fixed, base)
    assert best.tolist() == [[1, 1], [0, 0]]
    assert np.array_equal(envelope(keys, scores, rows, np.zeros(2, bool))[2], base)


def test_equal_component_then_equal_link_weight():
    y = np.array([[1, 1], [0, -1], [1, 1], [1, 1]])
    group = np.array([1, 1, 2, 0])
    links = np.array([0, 1, 1])
    r = summarize(y, group, links)
    np.testing.assert_allclose(r, [[3, 2.5 / 3., .875], [2, 2. / 3., .75]])
