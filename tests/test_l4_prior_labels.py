"""L4.19: no silent fold leakage or one-solution imitation."""

import numpy as np
import pytest

from l4_prior_labels import restrict, sample


def test_local_columns_cannot_silently_refer_to_an_excluded_label():
    rows = [dict(positive=[4], negative=[0, 2])]
    assert restrict(rows, [0, 2, 4], 6) == [dict(positive=[2], negative=[0, 1])]
    with pytest.raises(ValueError, match='outside fold'):
        restrict(rows, [0, 4], 6)


def test_prefix_conditionals_follow_prior_times_legal_continuation_mass():
    rng = np.random.default_rng(419)
    options = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3]])
    paths = sample(options, np.array([1., 1., 1., 3.]), rng, 60000)
    assert np.all(np.diff(np.sort(paths.astype(int)), axis=1) > 0)
    one = paths[paths[:, 0] == 0]
    two = one[one[:, 1] == 1]
    assert np.mean(paths[:, 0] == 0) == pytest.approx(4 / 21, abs=.01)
    assert np.mean(one[:, 1] == 1) == pytest.approx(.5, abs=.02)
    assert np.mean(two[:, 2] == 3) == pytest.approx(.75, abs=.02)
