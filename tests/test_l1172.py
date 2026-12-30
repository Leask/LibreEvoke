"""Tests for independent axis controls."""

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

from l1172_slotaxes import decomposition, permute, strata, weights


def test_joint_and_interaction_are_not_equivalent():
    before = np.array([[0., 1., 4., 0.], [0., 1., 4., 0.], [2., 1., 4., 0.]])
    after = np.array([[2., 3., 4., 0.], [.6, .4, 4., 0.], [0., 3., 4., 0.]])
    x = decomposition(before, after)
    np.testing.assert_array_equal(x, [[.5, 0, 0, 1, 0, -1, 0],
                                      [0, 1, 1, 0, 1, 1, 0],
                                      [-1, -1, -1, 0, 0, 1, 1]])


def test_equal_link_weights():
    ids = np.array([0, 1, 2, 1, 3])
    wt = weights(ids, np.array([0, 0, 1, 2]), ids < 3)
    np.testing.assert_allclose(wt[:, 1], [.25, .125, .5, .125, 0.])


def test_fixed_width_active_only():
    width = np.array([3, 5, 3, 2, 3])
    rank = np.array([2, 4, 0, 1, 1])
    gate = np.array([True, True, False, True, True])
    groups = strata(width, gate)
    assert [x.tolist() for x in groups] == [[0, 4]]
    new = permute((rank, rank * 0 + 1, gate), 0, groups, np.random.default_rng(12))
    np.testing.assert_array_equal(new[0][1:4], rank[1:4])
    np.testing.assert_array_equal(np.sort(new[0]), np.sort(rank))
