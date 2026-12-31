"""Matched spend must not buy rank by exceeding the source budget."""

import numpy as np

from l4_transfer_matched import match, proxy
from l4_transfer_routes import classify


def test_same_price_replacement_cannot_exceed_tail():
    work = np.array([4, 2, 3])
    step = np.array([[0, -1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]])
    local = np.array([1, 0, 0, 0], bool)
    observed = np.array([1, 1, 0, 0], bool)
    choice = match(work, step, local, observed, np.array([2, 3, 1, 0]))
    assert choice.tolist() == [True, False, False, True]


def test_tied_displacement_matches_independent_full_reinsertions():
    rng = np.random.default_rng(421)
    base = rng.integers(5, size=(6, 21))
    changed = rng.integers(5, size=(6, 21))
    docs = np.array([18, 1, 10, 19, 0, 20])

    def discount(x, d):
        r = np.argsort(-x, kind='stable').argsort()[:, d] + 1
        return np.where(r <= 10, 1./np.log2(1+r), 0.).sum()

    expected = []
    for d in docs:
        y = base.copy()
        y[:, d] = changed[:, d]
        expected.append(discount(y, d) - discount(base, d))
    np.testing.assert_allclose(proxy(base, changed, docs), expected, atol=1e-14)


def test_shared_contact_alone_does_not_guarantee_a_safe_boundary_change():
    source = np.ones(5), np.zeros(5)
    target = np.array([0., 1., 1., 1., 1.]), np.array([0., 1., 0., 0., 0.])
    own = np.array([0., 0., 0., .2, .1])
    safe = np.array([False, False, False, False, True])
    assert classify(source, target, own, safe) == dict(
        moved=5, missing=1, offset=1, no_gain=1, unprotected=1, safe=1, identical=1)
