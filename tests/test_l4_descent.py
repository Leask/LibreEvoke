"""Step rejection and preservation of the original hard forward rule."""

import torch

from l4_descent import admission, minimize


def test_descent_rejects_dead_region():
    head = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(head.weight, .5)

    def evaluate():
        g = head.weight.clamp(0., 1.)
        return (g.square() - .04).square().sum(), g

    final, trace, trials = minimize(head, evaluate, 10, lambda v: v.item() > 0.)
    assert trials[0] > 1 and final.item() > 0.
    assert trace[-1] < .04 ** 2 and all(a > b for a, b in zip(trace, trace[1:]))
    torch.testing.assert_close(final, evaluate()[1])


def test_restore_on_discontinuous_step():
    head = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(head.weight, .4)

    def evaluate():
        v = head.weight
        rounded = v.round().detach() + (v - v.detach())
        return (rounded - .1).square().sum(), rounded

    before = head.weight.detach().clone()
    _, trace, trials = minimize(head, evaluate, 80, lambda _: True)
    assert len(trace) == 1 and trials == [12]
    assert torch.equal(head.weight, before)


def test_six_heads_required():
    heads = {f'{a}{i}': dict(loss=dict(trace=[1., .5], empty=.6, active=1))
             for a in ('E', 'W') for i in range(3)}
    assert admission(heads)
    heads['W2']['loss']['active'] = 0
    assert not admission(heads)
