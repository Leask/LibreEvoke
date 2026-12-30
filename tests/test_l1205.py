"""Crossed ordering and bilateral objective checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l1203_masscurve import design as conditional
from l1205_pairedcurve import design, explain, objective, train


def test_bilateral_design_preserves_signed_sum():
    w = np.arange(1., 65.)
    q = sparse.csr_matrix(np.stack([w, w[::-1]]))
    d = sparse.csr_matrix(np.stack([w ** 2, w]))
    ids = np.arange(2)
    old, t = conditional(q, d, ids, ids, ids[::-1])
    x = design(q, d, ids, ids, t, old)
    assert np.allclose(x.sum(1), old)
    assert x[0, 0, 0] > 0. > x[0, 1, 0]


def test_loss_penalizes_imbalance_with_equal_sum():
    x = np.zeros((1, 2, 4))
    x[0, :, 0] = [10., -2.]
    wrong = objective(x, np.ones(1), np.zeros(3))[0]
    x[0, :, 0] = [4., 4.]
    assert objective(x, np.ones(1), np.zeros(3))[0] < wrong


def test_gradient_and_orientation():
    x = np.random.default_rng(17).normal(size=(9, 2, 4))
    y = np.tile([0., .5, 1.], 3)
    b = np.array([.12, .23, -.08])
    loss, grad = objective(x, y, b)
    numeric = [(objective(x, y, b + h)[0] - objective(x, y, b - h)[0]) / 2.e-6
               for h in np.eye(3) * 1.e-6]
    assert np.allclose(numeric, grad)
    assert np.allclose(objective(-x, 1. - y, b)[1], grad)
    v, result = train(x, y)
    assert result['end'] <= result['start'] and np.linalg.norm(v) <= 1. + 1.e-12
    assert np.isclose(objective(-x, 1. - y, b)[0], loss)


def test_both_correct_from_equalizing_only():
    info = explain(np.arange(4)[None], np.array([10., 0., 0., 2.]), np.array([4., 0., 4., 0.]))
    assert info == dict(observed=[1, 1], contrast=[0, 0], imbalance=[1, 1])
