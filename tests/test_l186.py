"""Tests for orientation-independent agreement."""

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
from l186_event import ARMS, evaluate, fit, inputs, risk, strict


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


def test_event_exact():
    m = torch.tensor([[3., -1.], [-2., 1.], [1., 2.]])
    t = torch.tensor([1., 0., 1.])
    loss = risk(m, t, 'learned')
    torch.testing.assert_close(loss, risk(-m, t, 'learned'))
    torch.testing.assert_close(loss, risk(m.flip(1), t, 'learned'))
    flip = m * torch.tensor([1., -1.])
    torch.testing.assert_close(loss, risk(flip, 1. - t, 'learned'))
    p = m.sigmoid()
    same = p.prod(1) + (1. - p).prod(1)
    torch.testing.assert_close(loss, -torch.where(t.bool(), same, 1. - same).log())


def test_only_strict_and_no_credit_for_tied_predictions():
    rect = np.arange(16).reshape(-1, 4)
    g = np.array([0, 1, 2, 3, 1, 2, 3, 2, 1, 1, 3, 0, 0, 1, -1, 2])
    np.testing.assert_array_equal(strict(rect, g), rect[:2])
    group = np.zeros(16, int)
    v = dict(g=g, ties=np.zeros(16))
    out = evaluate(rect, g, group, v)
    for z in out.values():
        assert z['n'] == z['g'][2] == z['ties'][3] == 1
        assert z['ties'][2] == 0
    (ix, w, t), _ = inputs(rect, group, group > 0, g, g, 0)
    assert len(ix) == 2 and np.isclose(w @ t['shuffle'], .5)


@pytest.mark.parametrize('arm', ARMS)
def test_only_training_pairs(arm):
    d, pos, f = setup()
    r = np.arange(6)
    keys = np.c_[r // 2, r]
    hit = r, r % 4, np.ones(6), d.data[r * 4 + r % 4]
    terms = contributions(d, pos, keys, hit)
    held = r >= 4
    v = np.array([1., 2., 3., 0., 2., 3.])
    aux = labels(keys, r % 2, r, r // 4, held, v, v, v, 4)
    rect = r[:4].reshape(1, 4)
    extra, meta = inputs(rect, r // 4, held, v, r % 2, 0)
    assert meta['same'] == 1 and extra[-1]['soft'][0] < .5
    a, _ = fit(f, terms, v, held, aux, extra, arm, steps=4)
    v[held] *= -50.
    extra, _ = inputs(rect, r // 4, held, v, r % 2, 0)
    b, _ = fit(f, terms, v, held, aux, extra, arm, steps=4)
    torch.testing.assert_close(a, b)
    with pytest.raises(Exception, match='Training rectangle'):
        inputs(rect + 2, r // 4, held, v, r % 2, 0)
