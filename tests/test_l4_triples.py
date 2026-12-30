"""Verify the full structured gradient, including equal scores and masked keys."""

from itertools import combinations

import numpy as np
import torch

from l4_triples import objective


def test_exact_value_and_gradient_on_overlapping_solutions():
    z = torch.tensor([[1., 2., 1., -1e9, 0.], [3., 0., -2., 5., 1.]],
                     dtype=torch.double, requires_grad=True)
    triples = np.array(list(combinations(range(5), 3)))
    choices = [np.array([[0, 1, 2], [0, 1, 4]]), np.array([[1, 3, 4]])]
    first = objective(z, choices)
    ref = torch.stack([torch.logsumexp(x[triples].sum(1), 0)
                       - torch.logsumexp(x[sel].sum(1), 0)
                       for x, sel in zip(z, choices, strict=True)]).mean()
    torch.testing.assert_close(first, ref)
    torch.testing.assert_close(torch.autograd.grad(first, z)[0], torch.autograd.grad(ref, z)[0])


def test_every_solution_accepted_has_zero_loss_and_gradient():
    z = torch.zeros(1, 6, requires_grad=True)
    choices = [np.array(list(combinations(range(6), 3)))]
    loss = objective(z, choices)
    loss.backward()
    assert abs(loss.item()) < 1e-12 and z.grad.abs().max() < 1e-12
