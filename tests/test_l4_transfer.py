"""Paired frame accounting and action selection."""

import numpy as np
import pytest

from l4_transfer import frames, harmful, reconcile, useful


def test_frames_keep_both_directions_with_the_same_family():
    rows = [dict(group='g', side=i, positive=[i], negative=[1-i])
            for i in range(2)]
    q = dict(base=np.arange(8).reshape(4, 2))
    a, b = frames(rows * 2, q)
    assert a[0] == b[0] == rows
    assert a[1]['base'][1, 1] == 3 and b[1]['base'][0, 0] == 4
    with pytest.raises(ValueError):
        frames(rows + rows[::-1], q)


def test_no_contact_is_not_risk_and_expensive_gain_is_not_suppressed():
    z = np.zeros(5)
    m = dict(own=np.array([.1, 0., .1, .1, 0.]), opposite=z,
             unknown=np.array([0., 0., -.2, 0., .1]), exits=z,
             visits=np.ones(5), loss=np.array([0, 0, 0, 1, 0]))
    assert useful(m).tolist() == [True, False, False, False, False]
    assert harmful(m).tolist() == [False, False, True, True, False]
    reconcile(m, m, {k: v * 2 for k, v in m.items()})
    with pytest.raises(ValueError):
        reconcile(m, m, m)
