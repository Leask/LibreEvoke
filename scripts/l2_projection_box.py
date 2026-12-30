"""Fit a query-only readout with a range constraint on each activation."""

import numpy as np
import torch

from l1_encode import check
from l2_projection import error
from l2_projection_reduce import fingerprint


def objective(arm, inputs, w):
    h, e, weights, pairs, importance, background, teacher, wrong = inputs
    a = .25 * torch.tanh(4. * ((h @ w.T) * e).sum(-1))
    shift = a - (a * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True)

    def change(table):
        return table[:, :, 0] + torch.bmm(table[:, :, 1:], shift.unsqueeze(2)).squeeze(2)

    human = (torch.logaddexp(-change(pairs), torch.zeros_like(importance)) * importance).sum()
    pred = change(background)
    shape = error(pred, teacher)
    cost = human + w.square().sum() / (2. * len(w))
    if arm != 'Human':
        cost = cost + (error(pred, wrong) if arm == 'Wrong' else shape)
    return cost, human, shape


def solve(arm, inputs):
    dim = inputs[0].shape[-1]
    w = inputs[0].new_zeros((dim, dim), requires_grad=True)
    train = torch.optim.LBFGS([w], lr=1., max_iter=32, max_eval=64, history_size=10,
                              tolerance_grad=1.e-9, tolerance_change=1.e-12, line_search_fn='strong_wolfe')
    trace = []

    def closure():
        train.zero_grad()
        terms = objective(arm, inputs, w)
        terms[0].backward()
        trace.append(tuple(float(x.detach()) for x in terms))
        check(torch.isfinite(w.grad).all().item(), 'Gradient')
        return terms[0]

    train.step(closure)
    path = np.asarray(trace)
    with torch.no_grad():
        cost, human, err = map(float, objective(arm, inputs, w))
    value = w.detach().numpy().copy()
    check(cost <= path[0, 0] + 1.e-12 and np.isfinite(path).all(), 'Finite descent')
    return value, dict(steps=int(train.state[w]['n_iter']), calls=len(path), norm=float(np.linalg.norm(value, 2)),
                       cost=cost, human=float(human - path[0, 1]), alignment=float(path[0, 2] - err),
                       matrix=fingerprint([value]), path=fingerprint([path]))


def activation(w, h, e, weights):
    a = .25 * np.tanh(4. * ((e @ w) * h).sum(2))
    mean = (a * weights).sum(1) / weights.sum(1)
    r = a - mean[:, None]
    check(np.abs(r).max() <= .5 + 1.e-12, 'Bound')
    np.testing.assert_allclose((r * weights).sum(1), 0., atol=1.e-12)
    return r, float(np.mean(abs(a) >= .24))


def clip(w):
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    return (u * np.minimum(s, .25)) @ vt


def moved(weights, shift):
    return (weights * abs(shift)).sum(1) / (2. * weights.sum(1))


def match(weights, x, y):
    a, b = moved(weights, x), moved(weights, y)
    common = np.minimum(a, b)

    def scale(z, size):
        factor = np.divide(common, size, out=np.zeros_like(size), where=size > 0.)
        return z * factor[:, None]

    left, right = scale(x, a), scale(y, b)
    np.testing.assert_allclose(moved(weights, left), moved(weights, right), atol=1.e-12)
    return left, right
