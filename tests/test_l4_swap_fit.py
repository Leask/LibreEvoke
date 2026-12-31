"""L4.20: unknown displacement is not positive supervision."""

import numpy as np

from l4_swap_fit import FOLDS, reserve, supervision


def test_fit_calibration_and_readout_do_not_share_families():
    for held, (fit, cal) in FOLDS.items():
        assert sorted(held + fit + cal) == list('abcf')


def test_reward_requires_own_gain_and_full_safety():
    m = dict(own=np.array([0., 1., 1., .1, .1]),
             opposite=np.zeros(5), unknown=np.array([1., -.5, -2., .2, 0.]),
             loss=np.array([0, 0, 0, 0, 1]), exits=np.zeros(5),
             visits=np.array([-1, 0, 0, 1, 0]))
    w = supervision(m)
    assert w[:, 0].tolist() == [0., .5, 0., 0., 0.]
    assert w[:, 1].tolist() == [0., 0., 1., 0., .1]


def test_conflict_on_shared_key_or_shared_request():
    signed = np.array([[6, 7], [7, 8], [1, 2], [5, 9]])
    slots = np.zeros((4, 1), int)
    moves = np.arange(4), np.zeros(4, int), np.ones(4, int)
    hot = np.array([[1], [0], [1], [0]], bool)
    accepted = reserve(signed, slots, moves, hot, np.array([4., 3., 2., 1.]))
    assert accepted.tolist() == [True, False, False, True]
