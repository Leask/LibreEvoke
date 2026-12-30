"""Signed spectral token feature checks."""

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

from l168_gate import contributions, features
from l180_slate import labels
from l182_spectral import ARMS, expand, modes, response


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


def test_first_order_score():
    d, pos, f = setup()
    r = np.arange(6)
    keys = np.c_[r // 4, r]
    hit = r, r % 4, np.ones(6), d.data[r * 4 + r % 4]
    terms = contributions(d, pos, keys, hit)
    held = r >= 4
    v = r.astype(float)
    aux = labels(keys, r % 2, r, r // 4, held, v, v, v, 4)
    i, j, wt, y, _ = aux
    base = np.array([1., 2., 3., 0., 2., 3.])
    e = response(f, terms, base, held, aux, 'learned')
    assert not e[16:].any()
    base[held] = np.nan
    np.testing.assert_array_equal(response(f, terms, base, held, aux, 'learned'), e)
    _, _, owner, mass, _, n = f
    t = torch.zeros(len(e), dtype=torch.double, requires_grad=True)
    mean = t.new_zeros(n).index_add(0, owner, mass * t)
    z = torch.cat([t - mean[owner], t.new_zeros(1)])
    score = torch.tensor(base) + .25 * z[terms[1]] * torch.tensor(terms[2])
    margins = (score[i] - score[j]) / np.sqrt(wt @ np.square(base[i] - base[j]))
    cost = torch.nn.functional.softplus(margins) - torch.tensor(y['learned']) * margins
    g = torch.autograd.grad(torch.tensor(wt) @ cost, t)[0]
    np.testing.assert_allclose(-g.numpy(), e, atol=1.e-9)


def test_modes_train_only():
    x = torch.tensor(np.random.default_rng(182).normal(size=(100, 20)))
    e = np.linspace(-1., 1., 100)
    e[80:] = 0.
    m, v, w, eig = modes(x, e, 4)
    z = (x - m) @ v
    want = z.T @ (z * torch.tensor(e / np.abs(e).sum())[:, None])
    np.testing.assert_allclose(want.numpy(), np.diag(eig), atol=1.e-10)
    x[80:] *= -10.
    other = modes(x, e, 4)
    torch.testing.assert_close(other[0], m)
    torch.testing.assert_close(other[1], v)
    for arm in ARMS:
        features_out, _ = expand(x, m, v, w, arm, 182)
        cols = features_out[:, -4:]
        torch.testing.assert_close(w @ cols, cols.new_zeros(4))
        torch.testing.assert_close(w @ cols.square(), cols.new_ones(4))
