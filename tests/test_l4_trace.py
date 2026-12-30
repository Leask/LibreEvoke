"""Explain rank displacement without assigning labels to new hits."""

import numpy as np

from l4_trace import attribute, crossings


def test_crossings_split():
    panel = [dict(marks={'0': dict(labels=[1]), '1': dict(labels=[0])})]
    before = np.array([[3., 2., 1.]])
    after = np.array([[1., 3., 2.]])
    assert crossings(before, after, panel).tolist() == [[1, 1, 0, 0]]
    assert crossings(after, before, panel).tolist() == [[0, 0, 1, 1]]


def test_share_alone_does_not_prove_increased_evidence():
    q = dict(keys=np.array([[0, 1, 2]]), weights=np.array([[1., 1., 1.]]))
    d = dict(keys=np.array([[0, 1, 2]]), weights=np.array([[1., 1., 1.]]),
             spans=np.array([[[0, 1], [2, 3], [-1, -1]]]))
    panel = [dict(marks={'0': dict(labels=[1, 0], lengths=[1, 1])})]
    shifted = np.array([[1., .5, 1.5]])
    values, n = attribute(q, d, panel, shifted, np.array([[3.]]))
    assert n == 1
    np.testing.assert_allclose(values, [[1., .5, 1.5, 3., 2 / 3]])
