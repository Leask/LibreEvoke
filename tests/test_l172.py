"""Sensitivity and assignment checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import torch

from l172_diagonal import inputs, normalize, permutation


def test_scale_derivative():
    h = torch.arange(12).view(3, 4).double() + 1.
    b = torch.arange(4).double() / 3.
    w = torch.eye(4, dtype=h.dtype) + 1.
    ids = np.arange(4)
    pos = np.array([0, 0, 1, 2])
    f = inputs(h, b, w, ids, pos, permutation(pos, 4), 'learned')
    u = torch.linspace(-1., 1., 4).double()
    z = (h[pos] - b) * (1. + u)
    delta = (z @ w.T - (h[pos] - b) @ w.T).diagonal()
    torch.testing.assert_close(f @ u, delta)
    torch.testing.assert_close(normalize(f).square().mean(1), torch.ones(4).double())


def test_token_shuffle():
    pos = np.arange(40) % 3
    local, columns = permutation(pos, 64)
    np.testing.assert_array_equal(pos[local], pos)
    np.testing.assert_array_equal(np.sort(local), np.arange(40))
    np.testing.assert_array_equal(np.sort(columns), np.arange(64))
    h = torch.ones(3, 64)
    w = torch.eye(64)
    b = torch.zeros(64)
    for arm, expected in [('within', local), ('global', columns[:40])]:
        matrix = inputs(h, b, w, np.arange(40), pos, (local, columns), arm)
        np.testing.assert_array_equal(matrix.argmax(1).numpy(), expected)
        assert (expected != np.arange(40)).any()
