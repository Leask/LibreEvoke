"""Mass-preserving forward and causal control tests, no real data."""

import numpy as np
import torch

from l4_credit import balance, losses, network, predict, targets, tensors


def test_mass_and_identity():
    rng = np.random.default_rng(10)
    raw = rng.lognormal(size=(32, 64)).astype(np.float16).astype(float)
    raw[:, 10] = 0.
    out, count = balance(raw, raw * np.exp(rng.normal(size=raw.shape) * .15))
    assert np.array_equal(out.sum(1), raw.sum(1))
    assert np.array_equal(out > 0, raw > 0)
    assert np.array_equal(out, out.astype(np.float16))
    x = torch.randn(32, 64, 513)
    model = network()
    w = torch.from_numpy(raw)
    initial, count = predict(model, x, w)
    assert count == 0 and torch.equal(initial, w)
    initial[:, 0].sum().backward()
    assert model[-1].weight.grad.norm().item() > 0


def test_control_changes_only_position():
    q = dict(keys=np.array([[1, 2]]), weights=np.array([[1, 1]]))
    d = dict(keys=np.array([[1, 2], [1, 2]]), weights=np.array([[1, 1], [2, 2]]),
             spans=np.array([[[0, 1], [2, 3]], [[0, 1], [0, 1]]]))
    marks = {'0': dict(labels=[0, 1], lengths=[1, 1]), '1': dict(labels=[0], lengths=[1])}
    f = np.array([[2., 4.]])
    loc = [dict(i=0, j=0, y=1, control=0)]
    t = targets([dict(marks=marks)], q, d, dict(frozen=f, bm25=f * 0), loc)
    w = torch.ones((1, 2), dtype=torch.float64)
    v = w.clone().requires_grad_(True)
    h, p, e = losses(v, w, tensors(t, 'cpu'))
    gp = torch.autograd.grad(p - h, v, retain_graph=True)[0]
    ge = torch.autograd.grad(e - h, v)[0]
    assert torch.allclose(gp, -ge) and ge[0, 1] < 0
    assert e == p and p > h
