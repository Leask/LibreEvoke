"""The teacher cannot move the margin, and selection is document-local."""

import numpy as np
import torch

from l4_repair import (compile_codes, cuts, infer, network, objective,
                       permute, problem)


def test_sham_keeps_each_document_and_inactive_positions():
    values = np.arange(40).reshape(2, 10, 2)
    mask = values[:, :, 0] % 4 == 0
    other = permute(values, mask, 41301)
    assert not np.array_equal(values, other)
    np.testing.assert_equal(np.sort(values, axis=1), np.sort(other, axis=1))
    np.testing.assert_equal(values[~mask], other[~mask])


def test_margin_is_not_capped_at_one_key():
    rows = [dict(positive=[0], negative=[1], dev=False)]
    u = np.array([[1., -1.]])
    c = np.array([[127, -127], [2, 3]], np.int8)
    x = dict(keys=np.array([[1, 2]]), weights=np.ones((1, 2)))
    y = dict(keys=np.array([[1, 2], [1, 2]]))
    coef, gap = problem(rows, np.array([[0., 1.7]]), x, y, u, c,
                        np.array([[127, -96], [0, 0]], np.int8), np.array([[True, False]]))
    assert gap[0] == 1.75 and coef[0].sum() == 2. / 127.


def test_gap_loss_sees_rounded_amplitude():
    cap = torch.full((2, 3), 100.)
    target = torch.tensor([[90., 80., 0.], [0., 0., 0.]])
    coef = torch.ones(2, 3).double() / 100.
    gap = torch.tensor([1.65, 0.])
    ratio = torch.full((2, 3), .824, requires_grad=True)
    pred = torch.zeros(2), torch.zeros(2, 3), ratio
    losses = objective(pred, cap, target, coef, gap)
    assert torch.isfinite(losses).all() and losses[3] > 0
    losses[3].backward()
    assert ratio.grad[0, 0] < 0 and ratio.grad[0, 2] == 0


def test_cutoffs_do_not_recalibrate_on_subsets():
    values = np.random.default_rng(1).normal(size=(8, 6, 262)).astype('f')
    code = np.tile(np.array([-90, 0, 127, 30, 25, 46], dtype=np.int8), (8, 1))
    target = np.zeros_like(code)
    target[:3, 2:4] = code[:3, 2:4]
    net = network(41, 'cpu')
    full = infer(net, values, code, 'cpu')
    fixed = cuts(full, code, target)
    result = compile_codes(full, code, fixed)
    assert (result != 0).sum() == 6
    sub = np.arange(7, 0, -2)
    pred = infer(net, values[sub], code[sub], 'cpu')
    np.testing.assert_equal(compile_codes(pred, code[sub], fixed), result[sub])
