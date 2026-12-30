"""Per-claim intervals and pair damage cannot be replaced by rank averages."""

import numpy as np

from l4_choice_eval import losses, summarize


def test_lost_pair_without_having_beaten_the_best():
    rows = [dict(positive=[0], negative=[1, 2])]
    assert losses(rows, np.array([[2., 3., 1.]]), np.array([[2., 3., 2.]])) == 1


def test_equal_weight_by_claim_and_no_harm_gate():
    v = {a: np.zeros((3, 47, 2)) for a in 'IAPFJ'}
    v['J'][0, :, 0] = .6
    result = {'s': {'J': {'pair_loss': 0}}}
    stats = summarize(v, result)
    assert stats['admitted']
    np.testing.assert_allclose(stats['d10']['I'], [.2] * 3)
    result['s']['J']['pair_loss'] = 1
    assert not summarize(v, result)['admitted']
