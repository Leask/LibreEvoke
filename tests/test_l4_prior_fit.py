"""The document selector never needs an oracle at inference."""

import numpy as np
import torch

from l4_prior_fit import greedy, logits, network, objective


def fixture():
    prior = torch.tensor([[10., 1., 1., .9, .8]], dtype=torch.double).log()
    valid = torch.tensor([[False, True, True, True, True]])
    unary = torch.zeros((1, 5, 2))
    pair = torch.zeros((1, 5, 5, 1))
    pair[0, 1, 3] = pair[0, 2, 4] = 1.
    return prior, valid, unary, pair


def test_zero_matches_static_ties_and_never_repeats():
    data = fixture()
    ids = torch.tensor([0])
    net = network(4, 1, 'cpu')
    assert greedy(net, 'C', data, ids).tolist() == [[1, 2, 3]]
    assert data[1].sum() == 4
    assert torch.equal(logits(net, 'C', data, ids, torch.tensor([[1, 3]])),
                       logits(net, 'C', data, ids, torch.tensor([[3, 1]])))


def test_only_conditioned_arm_can_act_on_the_previous_key():
    data = fixture()
    net = network(4, 2, 'cpu')
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].bias.zero_()
        net[0].weight[0, -1] = 2.
        net[2].weight[0, 0] = 2.
    ids = torch.tensor([0, 0])
    prefix = torch.tensor([[1], [2]])
    c = logits(net, 'C', data, ids, prefix)
    r = logits(net, 'R', data, ids, prefix)
    assert c.argmax(1).tolist() == [3, 4]
    assert r.argmax(1).tolist() == [2, 1]
    assert torch.equal(r, logits(net, 'X', data, ids, prefix))
    assert np.isneginf(c.detach().numpy()[:, 0]).all()
    valid = torch.isfinite(c)
    assert ((c - data[0])[valid].abs() < np.log(2.) + 1e-7).all()


def test_conditional_complement_can_be_learned_from_legal_prefixes():
    data = fixture()
    paths = torch.tensor([[1, 3, 2], [2, 4, 1]])
    ids = torch.tensor([0, 0])
    net = network(4, 419, 'cpu')
    opt = torch.optim.AdamW(net.parameters(), lr=.03)
    for _ in range(30):
        opt.zero_grad()
        loss = objective(net, 'C', data, ids, paths)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    assert logits(net, 'C', data, ids, paths[:, :1]).argmax(1).tolist() == [3, 4]
