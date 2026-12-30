"""Fit may use outcomes. The deployed cut must be document-local."""

import numpy as np

from l4_admission import decide, labels, masks, prefix, price, stratified


def test_conflict_abstention_and_missing_evidence_are_different():
    a = np.zeros((4, 9))
    b = np.zeros_like(a)
    a[0, 0] = a[1, 0] = 1
    b[1, 0] = b[1, 2] = b[2, 4] = 1
    np.testing.assert_equal(labels(a, b), [[.5, 0], [1, 1], [0, 1], [0, 0]])


def test_price_counts_only_same_sign_and_live_postings():
    y = dict(keys=np.array([[0, 1, 2]]), weights=np.ones((1, 3)))
    code = np.array([[10, -100, 0]], np.int8)
    h = np.zeros(65536)
    h[[0, 1, 2, 32769]] = [1, 100, 500, 3]
    np.testing.assert_equal(price(y, code, h), [4])


def test_prefix_stops_before_tie_and_budget_overflow():
    rank = np.array([.6, .4, .4, .1])
    valid = np.ones_like(rank, bool)
    visits = np.ones((20, 4), int)
    for maximum, total, p95 in [(2, 80, 4), (4, 40, 4), (4, 80, 2)]:
        cut, chosen = prefix(rank, valid, visits, dict(total=total, p95=p95), maximum)
        assert cut == .6
        np.testing.assert_equal(chosen, [True, False, False, False])


def test_estimated_charge_and_risk_have_distinct_effects():
    prob = np.array([[.99, .5], [.4, 0], [.9, .1], [.9, .1]])
    charge = np.array([0., 0., 1., 4.])
    expected = [False, False, True, False]
    np.testing.assert_equal(decide(prob, charge, .3), expected)
    np.testing.assert_equal(decide(prob[::-1], charge[::-1], .3), expected[::-1])


def test_stratified_and_post_hoc_matches():
    w = np.arange(40).reshape(10, 4) % 2
    z = dict(priority=np.arange(4.), old=np.ones(4, bool))
    prob = np.array([[.9, .1], [.2, .7], [.4, .2], [.9, 0]])
    policies = masks(prob, prob[::-1], np.zeros(4), .5, z, w, 41)
    assert all(policies[k].sum() == 2 for k in 'ENPHUS')
    assert w[:, policies['B']].sum() <= w[:, policies['E']].sum()
    other = stratified(policies['E'], w.sum(0), 42)
    assert w[:, other].sum() == w[:, policies['E']].sum()
