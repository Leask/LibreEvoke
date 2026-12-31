"""Only legal continuations count after teacher forcing."""

import numpy as np

from l4_prior_prefix import viable


def test_frontier_respects_the_pair_and_all_permutations():
    options = np.array([[0, 1, 2], [0, 1, 3], [1, 3, 4]])
    paths = np.array([[2, 0, 1], [1, 0, 3], [3, 4, 1]])
    v = viable(options, paths, 6)
    assert v.shape == (3, 3, 6)
    assert v[:, 0].sum() == 15
    assert np.flatnonzero(v[0, 1]).tolist() == [0, 1]
    assert np.flatnonzero(v[1, 2]).tolist() == [2, 3]
    assert np.flatnonzero(v[2, 2]).tolist() == [1]
