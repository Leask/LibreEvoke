"""No development data: verify independent units and judgment boundaries."""

import numpy as np

from l4_credit import ARMS, SEEDS
from l4_dense import embed
from l4_eval import evaluate, summarize


def test_average_by_question_before_bootstrap():
    base = np.array([[.5, 1., 1.], [.2, 1., 0.]])
    table = dict(frozen=base, sae=base)
    fresh = {}
    for i, seed in enumerate(SEEDS):
        for arm in ARMS:
            key = f'{seed}-{arm}'
            data = base.copy()
            if arm == 'E':
                data[:, 0] += [.25, -.2, .1][i]
            table[key] = data
            fresh[key] = np.zeros((2, 2), int)
    info = summarize(table, fresh)
    np.testing.assert_allclose(info['primary'], [.05, .05, .05])
    assert info['effects']['P']['win'] == 2
    assert info['direction'] and info['already_first'] == 1


def test_new_unknown_and_judged():
    panel = [dict(marks={'10': dict(labels=[1])})]
    base = np.zeros((1, 12))
    scored = base.copy()
    scored[0, 10:] = 1.
    values, counts = evaluate(scored, base, panel)
    assert values.tolist() == [[1., 1., 1.]]
    assert counts.tolist() == [[2, 1]]


def test_dense_restore_order():
    texts = ['abcde', 'a', 'z', 'hello world'] * 3

    def stub(rows):
        return np.stack([np.full(4096, ord(t[0]), dtype=np.float32) for t in rows])

    assert np.array_equal(embed(stub, texts), stub(texts))
