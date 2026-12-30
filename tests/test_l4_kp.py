import numpy as np

from l4_kp_encode import inputs
from l4_kp_eval import gaps, measure, report


def test_cold_scope():
    docs = [dict(text=t, dev=t == 'unseen') for t in ('a', 'b', 'unseen')]
    rows = [dict(query='seen', positive=[0], negative=[1], dev=False),
            dict(query='held', positive=[2], negative=[], dev=True)]
    a = inputs('first', docs, rows)
    assert 'held' not in a['query'] and 'unseen' not in a['document']
    assert inputs('reverse', docs, rows) == a
    assert inputs('bank', docs, rows)['document'] == ['a', 'b', 'unseen']
    assert inputs('allq', docs, rows)['query'] == ['seen', 'held']


def test_judged_and_unjudged_do_not_merge():
    docs = [dict(topic='T', side=s) for s in (1, 1, -1, 1)]
    rows = [dict(topic='T', side=1, positive=[i], negative=[1 - i]) for i in (0, 1)]
    order = np.array([[2, 1, 4, 3], [0, 3, 1, 2]])
    info = report(order, docs, rows)
    assert info['switches'] == [1, 0, 1, 0]
    assert info['top'] == dict(positive=2, low_other_high=2,
                               unjudged_same=2, unjudged_reverse=2)
    assert measure(order, rows)[0, 0] == .5
    assert measure(np.ones_like(order), rows)[:, 2].tolist() == [1., 0.]
    order[1] = order[0]
    assert report(order, docs, rows)['switches'] == [0, 0, 0, 0]


def table(keys, extra):
    return dict(keys=np.array(keys), weights=np.ones_like(keys),
                wide=np.array(extra), impact=np.ones_like(extra))


def test_one_side_or_both_reserves():
    scores = np.arange(11)[None, :]
    rows = [dict(positive=[0], negative=[10])]
    query = table([[2]], [[2, 3]])
    document = table([[3]] + [[2]] * 10, [[3, 4]] + [[2, 4]] * 10)
    result = gaps(scores, rows, query, document)
    assert result['no_match'] == result['extra_q'] == result['extra_both'] == 1
    assert result['unique'] == result['extra_d'] == 0
    assert result['dominated'] == 1 and result['identical'] == 0
    assert gaps(-scores, rows, query, document) == {}
