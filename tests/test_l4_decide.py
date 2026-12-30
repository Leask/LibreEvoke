"""L4.14 teacher evidence must be incremental, not a stance prior."""

import numpy as np
import pytest

from l4_decide import challengers, prompts, slates, statistics
from l4_ps_encode import request


def rows():
    return [dict(group=g, dev=False, query=request(k, str(g)),
                 positive=[0, 1] if k == 2 else [k],
                 negative=[] if k == 2 else [1 - k])
            for g in range(2) for k in range(3)]


def test_known_and_unknown_do_not_overlap():
    base = np.arange(6., 0., -1)
    changes = np.array([[0., 0., 0., 0., 10., 20.]])
    assert challengers(base, changes, {0, 4}, depth=3, limit=1) == {1, 5}
    r = rows()
    r[0]['dev'] = True
    with pytest.raises(ValueError):
        slates(r, None, None)


def test_mismatch_preserves_question_side():
    docs = [dict(text='a', group=0, fit=True), dict(text='b', group=0, fit=True),
            dict(text='c', group=1, fit=True)]
    tasks = prompts(docs, rows(), [(0, 0)], [(0, 2)])
    assert [q for q, _ in tasks] == [request(k, g) for g in ('0', '', '1', '0') for k in (0, 1)]
    docs[2]['fit'] = False
    with pytest.raises(ValueError):
        prompts(docs, rows(), [(0, 0)], [(0, 2)])


def test_only_real_improvement_admitted():
    v = np.zeros((2, 2, 14))
    v[:, 0, :2] = [1., 1.]
    v[:, 0, 8:10] = [1., -1.]
    result = statistics(v, rows())
    assert result['admitted'] and result['rates']['repair'] == .5
    for k in (0, 2, 10, 12):
        sham = v.copy()
        sham[:, :, k:k + 2] = v[:, :, 8:10]
        assert not statistics(sham, rows())['admitted']
