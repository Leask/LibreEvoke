"""Posting gate checks."""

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

from l168_gate import ARMS, contributions, encode, features, fit, gate


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


@pytest.mark.parametrize('arm', ARMS)
def test_bounded(arm):
    x, pos, f = setup()
    w = torch.linspace(-1., 1., 48 if arm == 'sketch' else 64)
    center = arm not in ('prior', 'full')
    zero = encode(x, pos, gate(f, w * 0., arm), center)
    np.testing.assert_array_equal(x.data, zero.data)
    delta = gate(f, w, arm)
    changed = encode(x, pos, delta, center)
    assert changed.nnz == x.nnz and changed.data[-1] == x.data[-1]
    assert not np.array_equal(changed.data, x.data)


def test_no_held_gradient():
    x, pos, f = setup()
    keys = np.column_stack([np.arange(6), np.arange(6)])
    r = np.arange(6)
    hit = r, r % 4, np.ones(6), x.data[r * 4 + r % 4]
    terms = contributions(x, pos, keys, hit)
    db = dict(ordinary=r.reshape(-1, 2), group=r // 2)
    held = r >= 4
    base = np.array([1., 2., 3., 0., 2., 3.])
    a, _ = fit(f, terms, base, db, held, 'learned', steps=4)
    base[held] *= -100.
    b, _ = fit(f, terms, base, db, held, 'learned', steps=4)
    assert torch.equal(a, b) and a.abs().max() > 0.


def test_within_item_exchange():
    _, _, f = setup()
    h, _, owner, _, p, _ = f
    assert torch.equal(owner, owner[p])
    assert not torch.equal(h, h[p])
