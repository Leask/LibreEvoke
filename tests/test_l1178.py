"""Tests for TRAIN-only atom projection."""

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

from l1173_sloteffect import center, choose
from l1178_atomcenter import adjoint, aggregate, reference, select


def test_atom_centering_adjoint_and_unseen_reference():
    doc = csr_matrix([[.5, 1., .5, 0.], [1., 0., .25, 1.], [0., .5, 0., .25]])
    token = np.array([0, 0, 1, 2, 3, -1, 4, 5])
    owner = np.array([0, 0, 1, 1, 2, 2])
    pos = np.array([0, 2, 3, 5])
    ref = reference(doc, token, owner, np.array([True, True, False]))
    assert ref[2].tolist() == [2, 1, 2, 0]
    rng = np.random.default_rng(52)
    delta = rng.normal(size=(len(pos), 8))
    h = rng.normal(size=(6, 8))
    w, c = center(doc, token, owner, pos, delta)
    y = adjoint(doc, token, owner, ref, pos, delta, w, c)
    x = h.copy()
    for i in range(3):
        ids = owner == i
        x[ids] -= w[ids] @ h[ids]
    avg = aggregate(*ref, x)
    np.testing.assert_array_equal(avg[3], np.zeros(8))
    p = np.array([.25, .25, .8])
    expected = (x[token[pos[:3]]] - avg[doc.indices[pos[:3]]]) * delta[:3]
    np.testing.assert_allclose((y * h).sum(0), p @ expected, atol=1.e-12)
    assert not y[owner == 2].any()


def test_uncentered_application_and_missing_position():
    doc = csr_matrix([[2., .5, .5], [2., 1., 0.]])
    token = np.array([-1, 0, 1, 2, 3])
    states = np.ones((4, 8))
    avg = np.zeros((3, 8))
    for x, y in zip(choose(doc, token, states), select(doc, token, states, avg)):
        np.testing.assert_array_equal(x, y)
    avg[1] = 1.
    assert select(doc, token, states, avg)[0].tolist() == [2, 3]
