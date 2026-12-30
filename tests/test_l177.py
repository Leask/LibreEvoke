"""Linearized step checks."""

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
from l176_geometry import tasks
from l177_firststep import ARMS, scalar, solve


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


def test_bound_on_linearized_risk():
    m = torch.linspace(-2., 3., 100).double()
    a = 1. - m
    w = torch.ones_like(a) / len(a)
    s, g, b = scalar(m, a, w)
    risk = torch.nn.functional.softplus
    change = w @ (risk(-m - a * s) - risk(-m)) + .001 * s.square()
    assert change <= -g * s + b * s.square() / 2. < 0.
    assert scalar(m, -a, w)[0] == 0.


def test_gradient_and_holdout():
    x, pos, f = setup()
    r = np.arange(6)
    keys = np.c_[r // 4, r]
    hit = r, r % 4, np.ones(6), x.data[r * 4 + r % 4]
    terms = contributions(x, pos, keys, hit)
    db = dict(ordinary=r.reshape(-1, 2), group=r // 4, dual=r[:4].reshape(1, 4))
    paired = dict(agree=(db['dual'], None))
    data = tasks(db, paired, r < 4, 'cpu')
    base = np.array([1., 2., 3., 0., 2., 3.])
    prev = torch.ones(64)
    for flag in (False, True):
        a = solve(f, terms, base, data, 1., prev, flag)
        base[4:] *= -100.
        b = solve(f, terms, base, data, 1., prev, flag)
        assert a == b
        assert set(a) == ({'shuffle'} if flag else set(ARMS) - {'shuffle'})
        assert a['shuffle' if flag else 'learned']['step'] > 0.
