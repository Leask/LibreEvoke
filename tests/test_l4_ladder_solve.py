"""Feasibility and attribution checks for the L4.18 two-view ladder."""

from itertools import combinations

import numpy as np
import pytest

from l4_ladder_solve import ablate, cohort, triple


def test_joint_solution_not_independent_best_triples():
    scores = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
    assert triple(scores, np.full(2, 2.), np.ones(4, bool)) is None
    # One repair key, two fillers: both fillers together may violate a bound.
    scores = np.array([[1., 0., 0.]] * 2)
    assert triple(scores, np.ones(2), np.ones(3, bool),
                  np.array([[0., .6, .6]]), np.ones(1)) is None


def test_guarded_triples_match_exhaustive_small_atoms():
    rng = np.random.default_rng(418)
    for _ in range(500):
        n = int(rng.integers(2, 13))
        scores = rng.integers(0, 3, (2, n))
        guard = rng.integers(0, 2, (4, n)) * (rng.random((4, n)) < .3)
        live = rng.random(n) > .2
        gap = rng.integers(1, 6, 2)
        bound = rng.integers(0, 3, 4)
        choices = [list(a) for a in combinations(np.flatnonzero(live), 3)]

        def valid(a):
            return ((scores[:, a].sum(1) >= gap).all() and
                    (guard[:, a].sum(1) <= bound).all())

        hit = triple(scores, gap, live, guard, bound)
        assert (hit is not None) == any(valid(a) for a in choices)
        if hit is not None:
            assert len(set(hit)) == 3 and live[hit].all() and valid(hit)


def test_sign_relaxation_does_not_turn_zero_codes_into_postings():
    raw = np.array([[1., -.5, 1.], [-1., -.5, -1.]])
    codes = np.array([127, -64, 0], np.int8)
    assert ablate(raw, codes, np.full(2, .45)) == dict(
        aligned=True, unsigned=True, query_full=True,
        doc_full=True, actual=False)
    assert not ablate(raw, codes, np.full(2, 1.5))['unsigned']


def test_cohort_requires_same_document_and_side():
    gap = np.array([[.1, 0., 0.], [0., .2, 0.], [0., 0., 0.]])
    b = gap.copy()
    b[0, 0] = 0.
    _, docs, owners, gaps = cohort([(gap, gap), (b, b)])
    assert docs.tolist() == [1] and owners.tolist() == [1]
    assert gaps.tolist() == [[.2, .2]]
    with pytest.raises(ValueError, match='cohort'):
        cohort([(gap, gap), (b, b[[1, 0, 2]])])
