"""The scored universe is independent of human judgments."""

import math

import numpy as np

from l4_score import LEX, baseline, bucket, lexical, ranks, traverse


def test_judgments_do_not_remove_competitors():
    items = [dict(marks={'10': dict(labels=[1]), '105': dict(labels=[1])})]
    scores = np.zeros((1, 110))
    assert ranks(scores, items).tolist() == [[0., .5, 0.]]
    scores[0, 105] = scores[0, 10] = 1.
    np.testing.assert_allclose(ranks(scores, items), [[1, 1, 1]])


def test_lexical():
    bm, work = traverse(*lexical(['HELLO Hello!', '?'], ['Hello moon.', 'Moon again']))
    np.testing.assert_allclose(bm, [[math.log(2), 0], [0, 0]])
    assert work.tolist() == [1, 0]


def test_ambiguous():
    mark = dict(labels=[0, 1], lengths=[3, 3])
    spans = np.array([[-1, -1], [0, 2], [3, 4], [4, 5], [2, 6]])
    assert bucket(spans, mark).tolist() == [2, 0, 2, 1, 2]


def test_full_score():
    q = dict(keys=np.array([[1, 2, 3]]), weights=np.array([[3, 2, 1]], np.float16))
    d = dict(keys=np.array([[1, 2, 3], [1, 3, 4]]),
             weights=np.array([[1, 2, 3], [4, 5, 0]], np.float16),
             spans=np.array([[[1, 3], [4, 7], [-1, -1]], [[0, 1], [2, 3], [3, 4]]]))
    marks = {'0': dict(labels=[1, 0], lengths=[3, 3])}
    scores, details = baseline(['cat dog', 'toy dog'], [dict(marks=marks, query='cat')], q, d)
    np.testing.assert_allclose(scores['frozen'], [[10 + LEX * math.log(2), 17]])
    assert details['work']['frozen']['mean'] == 6
    assert details['coverage']['credit'] == [4, 3, 3]
    assert details['coverage']['counts']['both_have_credit'] == 1
