"""Shared-slot ceiling checks."""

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
from l127_capacity import common, evidence, measure


def test_shared_and_oriented_cross_scores():
    q = sparse.csr_matrix([[1., 2., 0.], [3., 1., 1.]])
    d = sparse.csr_matrix([[4., 1., 2.], [2., 0., 1.]])
    hits, pairs = common(q, d, np.array([[0, 1, 0, 1]]))
    assert hits.tolist() == [[0, 0]]
    assert pairs.tolist() == [[2., 12.]]


def test_support_is_component_not_slot_frequency():
    h = np.array([[0, 0], [1, 0], [2, 0], [3, 1]])
    depth = evidence(h, np.array([1, 1, 2, 3]), np.array([True, True, False, True]), 3)
    assert depth.tolist() == [1, 1, 0]


def test_solo_requires_strict_wins():
    m = np.array([[-1., -.25], [0., .4], [.5, 1.]])
    h = np.array([[0, 1], [0, 2], [1, 1], [2, 3]])
    info = measure(m, np.arange(3), h, np.ones((4, 2)), np.ones(4, bool))
    assert info['saved'] == 2 and info['single'] == 1
    assert np.isclose(info['gain'], 2. / 3.)
