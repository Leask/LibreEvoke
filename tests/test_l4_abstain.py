"""No online pair head, no negative scores and no rejected teacher."""

import numpy as np
import pytest
import torch

from l4_abstain import compile_gate, labels, need, read, train
from test_l4_decide import rows


def test_teacher_can_veto_not_invent():
    data = rows()
    base = np.array([[1., 2., 3.]] * 6)
    np.testing.assert_equal(need(data[0], base[0], 1.), [1.])
    np.testing.assert_equal(need(data[1], base[1], 1.), [0.])
    risk = [(0, 2), (3, 2)]
    with pytest.raises(ValueError):
        labels(data, base, 1., risk, None, 'E', 1)
    evidence = np.zeros_like(base)
    i, j, y, w = labels(data, base, 1., risk, evidence, 'E', 1)
    assert np.all(y[(i % 3 == 0) & (j == 0)] == .25)
    assert not y[(i % 3 == 1) | (j != 0)].any()
    assert w[j == 2].sum() == .125
    evidence[0, 0] = np.nan
    with pytest.raises(ValueError):
        labels(data, base, 1., risk, evidence, 'P', 1)


def test_split_signs_and_zero_postings():
    x = dict(keys=np.array([[1, 2], [1, 2]]), weights=np.ones((2, 2)))
    u = np.array([[1., -1.], [0., 0.]])
    c = np.array([[127, -127], [-127, 0]], np.int8)
    score, work, n = read(x, x, u, c, .125)
    np.testing.assert_equal(score, [[.25, 0.], [0., 0.]])
    np.testing.assert_equal(work, [2, 0])
    assert n == 3


def test_quantized_training_matches_walk():
    r = rows()
    base = np.ones((6, 3))
    targets = labels(r, base, .13, [(0, 2), (3, 2)], None, 'W', 1)
    x, y = [dict(keys=np.tile([1, 2], (n, 1)), weights=np.ones((n, 2)))
            for n in (6, 3)]
    features = [torch.zeros(n, 2, 256) for n in (6, 3)]
    original = [torch.tensor([[1., -1.]] * 6), torch.tensor([[87., -85.]] * 3)]
    model, _, delta = train(features, original, x, y, r, targets, 1, steps=2)
    new = compile_gate(model, features, original)
    matrix, _, _ = read(x, y, *new, 1.)
    np.testing.assert_allclose(matrix[targets[:2]], delta, rtol=1e-13)
