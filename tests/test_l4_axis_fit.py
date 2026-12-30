import numpy as np
import pytest

from l4_axis import prior, routes
from l4_axis_fit import compile_codes, features, inputs, network, posting, train, walk
from l4_ps_encode import questions
from l4_score import semantic
from test_l4_ps_gate import sample


def test_nonnegative_assumptions_break_signed_retrieval():
    x = dict(keys=np.array([[1], [2]]), weights=np.array([[1.], [0.]]))
    y = dict(keys=np.array([[1], [2], [1]]), weights=np.ones((3, 1)))
    u = np.array([[1.], [0.]])
    c = np.array([[-127], [40], [127]], np.int8)
    pred = walk(x, y, u, c, 2., [2, 0])
    assert pred.tolist() == [[-2., 0., 2.], [0., 0., 0.]]
    assert np.argsort(-pred[0]).tolist() == [2, 1, 0]
    with pytest.raises(ValueError, match='Posting codes'):
        posting(y, c.astype(float))


def test_local_origin_not_key_and_missing_has_no_false_evidence():
    t = dict(context=np.ones((1, 1, 128), np.float32), weights=np.ones((1, 1)),
             pos=np.array([[4]]))
    route = dict(keys=np.array([[5, 6, 8]]), pos=np.array([[4, 1, -2]]))
    h = features(t, route)
    assert h[0, 0, 0] > 0 and not h[0, 1:, :128].any()
    assert h[0, 1:, 128:].all()


def test_compiled_full_walk_and_strict_neutral():
    q, d, rows, scores, _ = sample()
    for t in (q, d):
        t['pos'] = np.tile(np.arange(4), (6, 1))
        t.update(origin=t['pos'], wide=t['keys'], impact=t['weights'])
    rows = questions([dict(claim=str(i), group=i, sides=[[i, i + 1], [i + 2]], dev=False)
                      for i in (0, 3)])
    x, y, sign, _, work = routes(q, d, rows, prior(d))
    net = network(41, 'cpu')
    tensors = inputs(q, d, x, y, sign, None, 'cpu')
    _, (i, j, g) = train(net, tensors, rows, x, y, 'H', 41, scores['F'], .4, .1, steps=5)
    u, c = compile_codes(net, tensors)
    delta = walk(x, y, u, c, .4, work)
    assert delta.any() and not delta[2::3].any()
    assert np.allclose((scores['F'] + delta)[i, j], g, rtol=1e-13, atol=1e-14)
    assert np.array_equal(semantic(x).getnnz(axis=1) == 0, sign == 0)
