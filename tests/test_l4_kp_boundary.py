import numpy as np

from l4_kp_boundary import audit


def test_cut_both_directions_tail_and_no_pairs():
    rows = [dict(group='a', positive=[10, 100], negative=[1]),
            dict(group='b', positive=[2], negative=[11]),
            dict(group='c', positive=[1], negative=[4])]
    f = np.tile(-np.arange(101.), (3, 1))
    scores = dict(F=f, sae=-f, bm25=f)
    teacher = np.array([-f, f, f])
    result = audit(rows, scores, teacher)
    counts = result['counts']
    assert counts['eligible'] == 2 and counts['high_miss_100'] == 1
    assert counts['F_fixed'] == counts['F_harmed'] == 1
    assert counts['F_fixed_boosted'] == 1 and counts['F_harmed_boosted'] == 0
    assert counts['lex_flip_wrong'] == 2 and counts['lex_flip_right'] == 1
    assert counts['unknown_ten'] == 26
    assert not result['gate'] and result['paired']['F'][0] == 0
