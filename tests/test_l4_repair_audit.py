"""Localize disjoint fit losses without counting a failure twice."""

import numpy as np

from l4_repair_audit import attrition


def test_first_failure_and_forced_replay():
    rows = [dict(negative=[5])]
    base = np.array([[0., 0., 0., 0., 0., 1.]])
    claims = base == 0
    opened = [False, True, True, True, True, True]
    cap = np.array([[0., 1., 2., 2., 3., 1.]])
    change = np.array([[0., .5, .9, 1.2, 2., .5]])
    fixed = np.array([[1.2, .5, 1.2, 1., 2., 0.]])
    report = attrition(rows, base, claims, opened, cap, change, fixed)
    assert report['first'] == dict(document=1, support=1, amount=1, competition=1, fixed=1)
    assert report['forced_support'] == 3
