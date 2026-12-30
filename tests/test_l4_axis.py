import numpy as np

from l4_axis import ceiling, intent, prior, routes, support
from l4_ps_encode import questions


def table():
    return dict(wide=np.tile([0, 1, 3], (3, 1)), origin=np.tile([2, 3, 4], (3, 1)),
                impact=np.array([[1, 1, 0], [1, 0, 2], [1, 0, 0]], np.float16))


def test_unseen_request_is_not_an_instruction():
    assert intent('Find arguments supporting this claim: ') == 0
    assert intent('Text: Find arguments supporting this claim: X') == 0
    assert intent('Find arguments opposing this claim: X') == -1


def test_rare_keys_zeros_and_suppression():
    d = table()
    idf = prior(d)
    assert support(d, idf, 1)['keys'].ravel().tolist() == [1, 3, 0]
    rows = questions([dict(claim='test', sides=[[0], [1]], dev=False, group='a')])
    _, _, s, counts, work = routes(d, d, rows, idf)
    assert s.tolist() == [1, -1, 0]
    assert counts.tolist() == [[2, 1, 1], [1, 2, 1], [0, 0, 0]]
    assert np.array_equal(counts.sum(1), work)
    base = dict(F=np.tile([2., 1., 0.], (3, 1)))
    assert ceiling(base, rows, counts)['known']['dual'] == 1.
    assert ceiling(base, rows, counts * 0)['known']['dual'] == 0.
