"""Paired frame accounting and action selection."""

import numpy as np
import pytest

from l4_transfer import frames, harmful, reconcile, useful
from l4_transfer_cross import controls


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


def test_controls_share_documents_and_match_incoming_cost_not_target_gain():
    t = dict(S1=np.tile(np.arange(3), (3, 1)),
             merit=np.tile([9., 8., 7., 6., 5.], (3, 1)))
    t['1'] = np.ones((3, 5), np.int8)
    m = {k: np.zeros((3, 3, 5))
         for k in ('own', 'opposite', 'unknown', 'loss', 'exits', 'visits')}
    m['own'][0, 0, 4] = 1.
    m['visits'][0, 0, 4] = 1
    m['own'][2, 1, 3] = .2
    arms, forced = controls(t, 1, m, np.random.default_rng(421))
    assert forced == 1 and arms['capped'][0].tolist() == [2]
    assert arms['matched'][0].tolist() == [0, 2]
    assert arms['matched'][1].tolist() == [0, 1]
    assert m['visits'][arms['matched']].tolist() == [1, 0]
