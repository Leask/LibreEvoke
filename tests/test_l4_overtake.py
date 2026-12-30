"""Exact intruder controls on a five-document fixture."""

import numpy as np
import torch

from l4_overtake import Overtake, match, mass


def test_only_a_new_unjudged_crossing_costs():
    panel = [dict(marks={'0': dict(labels=[1]), '1': dict(labels=[0])})]
    mask = np.array([True, True, True, True, False])
    q = dict(keys=np.array([[1, 2]]))
    d = dict(keys=np.tile([1, 2], (5, 1)),
             weights=np.array([[1, 1], [0, 1.9], [0, 4], [0, 1], [0, 1.8]]))
    old = d['weights'].sum(1)[None]
    g = Overtake(panel, mask, q, d, dict(frozen=old, bm25=old * 0), 'cpu')
    assert g(torch.ones((1, 2), dtype=torch.double)) == 0
    assert g(torch.tensor([[.1, 1.9]], dtype=torch.double)) == 0
    weight = torch.tensor([[0., 2.]], dtype=torch.double, requires_grad=True)
    assert g(weight) == 0
    # Move a previously trailing unknown above the positive in a new toy bank.
    d['weights'][3, 1] = 1.5
    old = d['weights'].sum(1)[None]
    guard = Overtake(panel, mask, q, d, dict(frozen=old, bm25=old * 0), 'cpu')
    assert guard(torch.ones((1, 2), dtype=torch.double)) == 0
    loss = guard(weight)
    assert loss.item() == 400.
    loss.backward()
    assert weight.grad[0, 1] > weight.grad[0, 0]
    assert guard.active == [0, 1]


def test_movement_match():
    w = np.ones((2, 2))
    a = np.array([[.5, 1.5], [1., 1.]])
    b = np.array([[1.25, .75], [1.25, .75]])
    x, y, errors, zeros = match(w, a, b)
    assert not errors.any() and zeros == 1
    assert np.array_equal(mass(w, x), mass(w, y))
    assert np.array_equal(x[0], [.75, 1.25])
