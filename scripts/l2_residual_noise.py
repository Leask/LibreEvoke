"""Full-batch training with analytic noise on residual contributions only."""

import numpy as np
import torch

from l1_encode import check
from l2_disjoint import ORDER
from l2_impact import impacts
from l2_atom_distill import prediction
from l2_shift import Centered

ARMS = ('Plain', 'Identity', 'Displaced', 'Robust')


def parts(weights, initial, docs, tau, valid, target):
    delta = (weights.double() - initial.double())[:, :, None] * docs / tau[:, :, None]
    squared = (delta.sum(1) - target).square()
    variance = delta.square().sum(1)

    def average(v):
        return ((v * valid).sum(1) / valid.sum(1)).mean()

    return average(squared), average(variance)


def terms(t, weights, label):
    return parts(weights, t['base'], t['docs'], t['tau'], t['valid'], label)


def objective(t, weights, name, label):
    mse, variance = terms(t, weights, label)
    return mse if name == 'Plain' else mse + variance


def fit(t, kind, label, steps=32):
    check(kind in ARMS, 'Arm')
    torch.manual_seed(ORDER)
    model = Centered().to(label.device)
    torch.testing.assert_close(prediction(model, t), t['base'], atol=0., rtol=0.)
    opt = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=1, max_eval=25, history_size=10,
                            line_search_fn='strong_wolfe')
    trace = []
    evaluations = 0

    def loss():
        weights = impacts(model, t['x'], t['base'])
        return objective(t, weights, kind, label)

    def closure():
        nonlocal evaluations
        opt.zero_grad(set_to_none=True)
        value = loss()
        value.backward()
        evaluations += 1
        return value

    with torch.no_grad():
        last = loss().item()
    start = last
    for _ in range(steps):
        old = opt.step(closure).item()
        with torch.no_grad():
            actual = loss().item()
            grad = torch.stack([p.grad.square().sum() for p in model.parameters()]).sum().sqrt().item()
        check(np.isfinite([old, actual, grad]).all() and abs(last - old) <= 1.e-7
              and actual <= last + 1.e-7, 'Nonmonotone optimization')
        trace.append(dict(loss=actual, last_closure_gradient=grad, evaluations=evaluations))
        last = actual
    return model, dict(initial=start, final=last, steps=trace)
