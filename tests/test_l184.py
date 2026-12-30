"""Matched conditional exposure tests."""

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
from l184_opposite import ARMS, fit, inputs, risk


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


def test_order_and_common_shift():
    m = torch.tensor([[3., -1.], [-2., 1.], [1., 2.]])
    t = torch.tensor([.9, .05, .3])
    loss = risk(m, t, 'learned')
    torch.testing.assert_close(loss, risk(-m, 1. - t, 'learned'))
    torch.testing.assert_close(loss, risk(m + 2., t, 'learned'))
    torch.testing.assert_close(loss, risk(m.flip(1), 1. - t, 'learned'))
    assert not torch.allclose(loss, risk(m + 2., t, 'common'))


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
    extra = inputs(rect, r // 4, held, v, 0)
    assert extra[-1]['learned'][0] < .5 and extra[-1]['common'][0] > .5
    a, _ = fit(f, terms, v, held, aux, extra, arm, steps=4)
    v[held] *= -50.
    b, _ = fit(f, terms, v, held, aux, extra, arm, steps=4)
    torch.testing.assert_close(a, b)
    with pytest.raises(Exception, match='Training rectangle'):
        inputs(rect + 2, r // 4, held, v, 0)
