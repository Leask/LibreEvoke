"""Tests for cross-link pair kernels."""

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

from l1162_pairkernel import analyze, average, compress, kernels, rectangles


def test_orient_and_deduplicate():
    keys = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
    rows = np.array([[0, 1, 2, 3], [2, 3, 0, 1]])
    docs = csr_matrix(np.eye(2))
    pairs, groups, x, count = rectangles(keys, rows, np.array([3, 3]), docs)
    assert count == 1 and groups.tolist() == [3] and pairs.tolist() == [[0, 1]]
    np.testing.assert_allclose(x.toarray(), np.array([[-1., 1.]]) / np.sqrt(2.))


def test_pair_exclusion_and_swap():
    q = csr_matrix(np.eye(3))
    p = np.array([[0, 1], [0, 2], [0, 1], [1, 0]])
    groups = np.array([0, 1, 0, 2])
    raw = kernels(q, p, groups)
    assert np.isclose(raw['contrast'][0, 1], .5)
    assert raw['wedge'][0, 1] == 0.
    for k in raw.values():
        assert k[0, 2] == 0. and np.isclose(k[0, 3], -1.)
    x = csr_matrix([[1., 0], [1., 0], [1., 0], [-1., 0]])
    # Make the third group comparable even after dropping group 0.
    p[1] = [0, 1]
    z = analyze(kernels(q, p, groups), x, groups, 43)[0]
    p[0] = p[0, ::-1]
    x.data[0] *= -1.
    assert z == analyze(kernels(q, p, groups), x, groups, 43)[0]
    assert np.isclose(z['wedge']['minimum'], 1.)


def test_equal_group_weight_and_deletion():
    labels = np.array([1, 2, 1, 5, 1])
    pool, counts = average(labels)
    assert counts.tolist() == [3, 1, 1]
    x = np.arange(25).reshape(5, 5)
    z = compress(pool, x + x.T)
    assert np.allclose(np.diag(z), 0.)
    assert np.isclose(z[0, 1], (x[[0, 2, 4], 1] + x[1, [0, 2, 4]]).mean())
    assert z.sum() - z[2].sum() - z[:, 2].sum() == z[:2, :2].sum()
