"""An individually good key can exhaust the final combination."""

from itertools import combinations

import numpy as np

from l4_prefix import feasible_sets, prefixes


def test_prefix_loses_the_last_compatible_partner():
    effect = np.array([[1., 0., 0., 0., 0.], [0., 1., 1., 0., 0.],
                       [0., 1., 1., 0., 0.]])
    valid = np.array([True, True, True, True, False])
    triples = np.array(list(combinations(range(5), 3)))
    limit = np.array([np.inf, np.inf, 1.])
    need = np.array([1., 1., 0.])
    options, n = feasible_sets(effect, valid, limit, need, triples)
    assert n == 3 and len(options) == 2
    assert prefixes(options, [1, 2, 0]) == [True, False, False]
    assert prefixes(options, [1, 3, 0]) == [True, True, True]
