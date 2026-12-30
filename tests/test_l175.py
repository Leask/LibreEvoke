"""Conditional ordinal likelihood checks."""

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

from l168_gate import comparisons, contributions, features
from l175_ordinal import ARMS, METRIC, fit, ordinal, risk, scales


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


def test_assignment_odds():
    logits = np.array([-.2, 1.3, .1, .6])
    for t, u in [(-1., 3.), (2., .54)]:
        a = np.exp(logits + np.arange(4) * t)
        b = np.exp(logits + np.arange(4) * u)
        for i, j in zip(*np.tril_indices(4, -1)):
            odds = a[i] * b[j] / (b[i] * a[j])
            assert np.log(odds) == pytest.approx((t - u) * (i - j))


def test_gradient_match_only_at_origin():
    scale = torch.tensor([.5, 2.])
    for val in (0., 1.):
        z = torch.full((2,), val, requires_grad=True)
        a, b = [torch.autograd.grad(risk(z, scale, w).sum(), z)[0] for w in (True, False)]
        assert torch.allclose(a, b) == (val == 0.)


def test_no_crossing():
    level = np.array([3, 2, 1, 3, 0])
    ids = np.arange(5)
    keys = np.c_[[0, 0, 0, 1, 1], ids]
    vals = ordinal(keys, np.c_[keys, METRIC[level]])
    np.testing.assert_array_equal(vals, level)
    wt = np.array([.25, .25, .5])
    a = scales(vals, keys, np.array([0, 0, 3]), np.array([1, 2, 4]), wt, 9)
    assert a['shuffle'][-1] == a['learned'][-1]
    for x in a.values():
        assert wt @ x == pytest.approx(1.)


@pytest.mark.parametrize('arm', ARMS)
def test_held_independence(arm):
    x, pos, f = setup()
    r = np.arange(6)
    keys = np.c_[r // 4, r]
    hit = r, r % 4, np.ones(6), x.data[r * 4 + r % 4]
    terms = contributions(x, pos, keys, hit)
    db = dict(ordinary=r.reshape(-1, 2), group=r // 4)
    held = r >= 4
    i, j, wt = comparisons(db, held, False)
    level = np.array([3, 2, 2, 0, -1, -1])
    factors = scales(level, keys, i, j, wt, 5)
    base = np.array([1., 2., 3., 0., 2., 3.])
    a, _ = fit(f, terms, base, db, held, factors, arm, steps=4)
    base[held] *= -100.
    b, _ = fit(f, terms, base, db, held, factors, arm, steps=4)
    assert torch.equal(a, b) and a.abs().max() > 0.
