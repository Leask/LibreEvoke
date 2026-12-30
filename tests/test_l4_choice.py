"""Allocation targets cover deficits, not particular atom names."""

import numpy as np
import torch

from l4_choice import choose, features, plan, utility


def test_mass_has_no_preference_between_substitutes():
    a = torch.tensor([[[1., 1., 1., 0.], [0., 0., 1., 0.]]])
    limits = torch.tensor([[float('inf'), 0.]])
    data = plan(a, torch.ones(1, 4), limits, torch.tensor([[1., 0.]]))
    left = torch.tensor([[3., 0., 0., 0.]], requires_grad=True)
    first = utility(left, data)
    torch.testing.assert_close(first, utility(left[:, [1, 0, 2, 3]], data))
    assert first.sum() < utility(left[:, [2, 1, 0, 3]], data).sum()
    first.sum().backward()
    assert torch.isfinite(left.grad).all() and left.grad[0, 2] > 0


def test_three_slots_are_local_stable_and_preserve_sign():
    caps = np.array([[44, 0, -1, 3, -6], [7, 9, 0, 1, 1]], np.int8)
    scores = np.array([[.5, .9, .5, .5, .5], [1., 2., 3., 4., 5.]])
    use = np.array([True, False])
    selected = choose(caps, scores, use)
    np.testing.assert_equal(selected, [[44, 0, -1, 3, 0], [0] * 5])
    np.testing.assert_equal(choose(caps[::-1], scores[::-1], use[::-1]), selected[::-1])


def test_permuted_dictionary_preserves_identity_not_geometry():
    keys = np.array([[0, 3], [3, 1]])
    base = np.zeros((2, 2, 1))
    d = np.eye(5)
    v = features(base, d, keys, 41, 'R')
    np.testing.assert_equal(v[0, 1], v[1, 0])
    assert not np.array_equal(v, features(base, d, keys, 41, 'J'))
    assert not features(base, d, keys, 41, 'X').any()
