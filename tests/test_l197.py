"""Check parameter tying and training isolation."""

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

from l197_tiedgate import heads, movement, train


def test_norm_matched_shared_readouts():
    v = torch.tensor([[2., 3., -4.]], requires_grad=True)
    p = torch.tensor([2, 0, 1])
    a, b = heads(v, 'learned', p)
    assert torch.equal(a, b)
    (a.sum() + b.sum()).backward()
    assert torch.all(v.grad == 2.)
    c, d = heads(v, 'permuted', p)
    assert torch.equal(d, c[p]) and torch.equal(c.norm(), d.norm())
    with pytest.raises(ValueError, match='layout'):
        heads(v, 'untied', p)


def test_only_evaluate_held_movement():
    x = np.array([1., 2., 3.])
    assert movement(x, x * [2., 3., 4.], np.array([False, True, False])) == 2.


def test_unseen_examples_have_no_gradient():
    db = dict(ordinary=np.array([[0, 1], [2, 3]]), group=np.arange(4))
    test = np.arange(4) >= 2
    x = torch.eye(4)
    f = x, x, torch.tensor([0, 0, 1, 1]), torch.full((4,), .5), torch.arange(4), 2
    t = np.arange(4), np.arange(4), np.ones(4)
    s = np.array([.2, .1, .3, .5])
    for arm in ('learned', 'permuted', 'untied'):
        _, a = train((f, f), (t, t), s, db, test, arm, 2)
        _, b = train((f, f), (t, t), s + 10. * test, db, test, arm, 2)
        assert a == b
        assert a['loss'][0] > a['loss'][1]
