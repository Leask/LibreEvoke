"""Cross-request feasibility differs from overlap of individually best keys."""

import numpy as np

from l4_joint import solve


def test_disjoint_complete_substitutes():
    a = np.array([[1., 1., 0.], [1., 0., 1.]])
    cap = np.array([2, 2, 2], np.int8)
    limit = np.full(2, np.inf)
    goal = np.array([2., 2.])
    first = solve(a, cap, limit, goal)
    second = solve(a, cap * (first == 0), limit, goal)
    assert not (first * second).any()
    for code in first, second:
        assert (a @ code >= goal).all()


def test_two_possible_repairs_may_conflict_with_other_view_guard():
    a = np.array([[1., 0.], [0., 1.], [0., 1.]])
    cap = np.array([2, 2], np.int8)
    limit = np.array([np.inf, 1., np.inf])
    goal = np.array([1., 0., 2.])
    for block in (slice(2), slice(2, None)):
        assert solve(a[block], cap, limit[block], goal[block]).any()
    assert not solve(a, cap, limit, goal).any()


def test_integer_only_tiny_conflict_and_no_request():
    cap = np.array([2], np.int8)
    a = np.ones((2, 1))
    limit = np.array([np.inf, 1.9])
    for goal in (np.array([1.1, 0.]), np.zeros(2)):
        assert not solve(a, cap, limit, goal).any()
