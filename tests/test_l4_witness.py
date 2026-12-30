"""Counterexamples to independent and unprotected repair bounds."""

import numpy as np
import pytest

from l4_witness import contributions, feasible, guards, proposals


def test_individually_possible_jointly_impossible():
    row = dict(positive=[0, 1], negative=[2])
    f = np.array([0., 0., .5])
    a = np.array([[2., 0.], [0., 2.], [1., 1.]])
    assert proposals(row, f, a, None)[-1] == [0, 1]
    g, chosen = feasible(f, a, [2], [0, 1], [])
    assert len(chosen) == 1
    assert (f + a @ g)[chosen[0]] > (f + a @ g)[2]
    assert not feasible(f, a.sum(1, keepdims=True), [2], [0, 1], [])[1]


def test_guard_blocks_overtaking_by_unjudged():
    f = np.array([0., .4, -.1, .8])
    a = np.array([[1.], [0.], [3.], [0.]])
    protect = guards(f, [0, 3], [1])
    assert (0, 2) in protect and (3, 1) in protect
    assert feasible(f, a, [1], [0], [])[1] == [0]
    assert not feasible(f, a, [1], [0], protect)[1]


def test_teacher_order_does_not_scale_a_multikey_gap():
    f = np.array([0., 1.6])
    a = np.array([[1., 1.], [0., 0.]])
    row = dict(positive=[0], negative=[1])
    for margin in (1e-7, 100.):
        assert proposals(row, f, a, np.array([margin, 0.]))[-1] == [0]
    assert not proposals(row, f, a, np.array([0., 0.]))[-1]
    with pytest.raises(ValueError):
        proposals(row, f, a, np.array([np.nan, 0.]))
    g, selected = feasible(f, a, [1], [0], [])
    assert selected == [0] and g.sum() == pytest.approx(1.65)


def test_same_sign_contribution_matrix():
    x = dict(keys=np.array([[1, 2]]), weights=np.ones((1, 2)))
    y = dict(keys=np.array([[1, 2], [1, 2]]), weights=np.ones((2, 2)))
    raw = contributions(x, y, np.array([[.5, -1.]]), np.array([[-2, -127], [127, 1]], np.int8))
    np.testing.assert_allclose(raw, [[[0., 1.], [.5, 0.]]])
