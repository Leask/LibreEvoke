"""Unit tests for per-side exclusivity."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

import torch

from l189_exclusive import evaluate, geometry, regress, targets, weights


def test_exclusive_counts_and_orientation():
    cell = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 4])
    atom = np.array([0, 1, 2, 3, 1, 3, 2, 3, 3, 1])
    rows = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
    keep, count, y = targets(rows, cell, atom, 5)
    assert not keep[-1] and keep.sum() == 9
    np.testing.assert_array_equal(count, np.full(9, 2))
    np.testing.assert_array_equal(y[:4], [[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0]])


def test_event_loss_for_compressed_repeats():
    m = evaluate(np.array([.25]), np.array([.5]), np.ones(1), np.zeros(1))
    assert m['component'][1] == pytest.approx(.25)
    np.testing.assert_allclose(m['pooled'], [np.log(2.), .25, .25, .5])


def test_per_text_alignment():
    x = csr_matrix(np.array([[1., 2.], [1., 2.]], dtype='f'))
    state = np.arange(4), np.repeat([0, 1], 2), np.tile(np.eye(2), (2, 1))
    f = geometry(x, state[1], x.indices, state, torch.eye(2), 101)
    np.testing.assert_allclose(f['learned'][:2], f['learned'][2:])
    np.testing.assert_allclose(f['column'][:, 1:], f['learned'][:, 1:])


def test_train_only():
    x = np.arange(12.).reshape(6, 2)
    mask = np.arange(6) < 4
    y = np.linspace(.1, .9, 6)
    w = weights(np.array([1, 1, 1, 2]), np.ones(4))
    assert w[3] == pytest.approx(.5)
    _, a = regress(x, y, w, mask)
    x[~mask] *= -100.
    y[~mask] = 0.
    _, b = regress(x, y, w, mask)
    assert a == b
