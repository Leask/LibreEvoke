"""Tests for weak ordinal training and grouped direction controls."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from itertools import product
from types import SimpleNamespace

from l1197_backbone import applied, create, margin_loss, preserve, sample, transport


def test_robust_loss_is_the_worst_independent_lexical_mask():
    s = torch.tensor([[.1, -.5], [.3, .2]])
    b = torch.tensor([[.7, -.1], [-.3, .1]])
    options = torch.stack([torch.logsumexp(torch.cat((torch.zeros(2, 1),
                           -(s + b * torch.tensor(pair)) / .2), 1), 1)
                           for pair in product((0, 1), repeat=2)])
    assert torch.allclose(margin_loss(s, b, .2, True), options.max(0).values.mean())
    assert margin_loss(s, b, .2, False) == options[-1].mean()


def test_support_clipping_and_zero_anchor():
    base = torch.tensor([1., 1., .5, .5, 0.])
    old = torch.tensor([2., 2., 2., 0., 1.])
    new = torch.tensor([3., 0., 2.25, 1., 4.], requires_grad=True)
    assert torch.equal(transport(base, old, old), base)
    z = transport(base, old, new)
    assert z.tolist() == [1.25, .75, .5625, .5, 0.]
    z.sum().backward()
    assert new.grad.tolist() == [0., 0., .25, 0., 0.]


def test_retention_only_protects_correct_sides_to_capped_margin():
    base = torch.tensor([-.3, .4, 1.5])
    assert preserve(base, base, 1.).item() == 0.
    loss = preserve(torch.tensor([-1., .1, .7]), base, 1.)
    assert loss.item() == pytest.approx(.2)


def test_adapter_is_local_differentiable_and_detaches_after_error():
    layers = [torch.nn.Linear(4, 4, bias=False).requires_grad_(False) for _ in range(2)]
    model = SimpleNamespace(backbone=SimpleNamespace(layers=[
        SimpleNamespace(mlp=SimpleNamespace(Wo=x)) for x in layers]))
    x = torch.eye(4)
    heads = create(model, 123)
    baseline = layers[0](x)
    with pytest.raises(RuntimeError):
        with applied(model, heads):
            y = layers[0](x)
            assert torch.equal(y, baseline)
            y.sum().backward()
            assert heads[0].b.grad.norm() > 0
            with torch.no_grad():
                heads[0].b.fill_(1.)
            assert not torch.equal(layers[0](x), baseline)
            raise RuntimeError('cancel')
    assert torch.equal(layers[0](x), baseline)
    assert not any(layer._forward_hooks for layer in layers)


def test_pair_schedule_is_reproducible_with_no_other_keys():
    tasks = dict(dual=np.arange(12).reshape(3, 4), agree=np.arange(12).reshape(3, 4),
                 ordinary=np.arange(12).reshape(6, 2))
    links = np.repeat([0, 0, 1, 2], 4)
    a, b = [sample(tasks, links, 7, 4) for _ in range(2)]
    assert a['dual'].shape == (4, 4, 4)
    for k, rows in a.items():
        assert np.array_equal(rows, b[k])
        assert rows.max() < 12
        assert (np.diff(rows, axis=-1) == 1).all()
