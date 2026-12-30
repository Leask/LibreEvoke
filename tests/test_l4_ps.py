import json

import numpy as np

from l4_ps_encode import questions
from l4_ps_judge import audit, pair_stats
from l4_ps_votes import ballot


def test_unrelated_votes_are_not_opposition():
    meta = json.dumps(dict(votes=[1, 2, 3, 4, 5]))
    assert ballot(dict(metadata=meta, labels='SUPPORT')) == (3, 15, 5)
    assert ballot(dict(metadata=meta, labels='UNDERMINE')) == (7, 15, 5)


def test_counterfactual_triplet():
    a, b, both = questions([dict(group='G', claim='abc', sides=[[2, 4], [1, 3]], dev=True)])
    assert a['positive'] == b['negative'] == [2, 4]
    assert b['positive'] == a['negative'] == [1, 3]
    assert both['positive'] == [1, 2, 3, 4] and not both['negative']
    assert all(r['dev'] and r['query'].endswith(': abc') for r in (a, b, both))


def test_order_flips_and_claim_free_veto():
    rows = questions([dict(group='G', claim='A', sides=[[0, 2], [1]], dev=False)])
    t = np.array([[2., 1., 3.], [-2., -1., -3.], [0., 0., 0.]])
    flat = t * 0
    assert pair_stats(t, rows).tolist() == [[1., 1., 0.]]
    assert pair_stats(-t, rows).tolist() == [[0., 0., 1.]]
    assert pair_stats(flat, rows).tolist() == [[.5, 0., 0.]]
    arms = dict(teacher=t, F=flat, sae=flat, blank=flat, swap=-t)
    assert audit(arms, rows)['admitted']
    assert not audit(dict(arms, blank=t), rows)['admitted']
