"""Local influence and FP16 movement checks."""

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
from l177_firststep import solve as previous
from l179_locality import ARMS, influence, movement, solve


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


def test_influence():
    m = torch.tensor([-2., 0., 2.], dtype=torch.double, requires_grad=True)
    w = torch.tensor([.25, .25, .5], dtype=torch.double)
    g = torch.autograd.grad(w @ torch.sigmoid(m / .5), m)[0]
    torch.testing.assert_close(influence(m, w, .5, 'learned'), g / g.sum())
    u = influence(m, w, .5, 'local_pool')
    tail = np.exp(-4.) / (1. + np.exp(-4.)) ** 2
    expected = m.new_tensor([tail, .25, tail])
    torch.testing.assert_close(u, expected / expected.sum())
    assert influence(m, w, .5, 'pooled')[0] > .5


def test_movement():
    x, _, _ = setup()
    y = x.copy()
    y.data[:2] += [1., -1.]
    assert movement(x, y, [0, 0, 1]) == dict(count=2, moved=.05, changed=2)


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
    ref = previous(f, terms, base, data, 1., prev)['learned']
    args = data['ordinary'], 1., ref
    out = solve(f, terms, base, *args)
    assert out['plain']['coef'] == ref['coef']
    assert out['tau'] > 0.
    for name in ARMS:
        assert np.isclose(out[name]['norm'], ref['step'])
    base[4:] *= -100.
    assert out == solve(f, terms, base, *args)
