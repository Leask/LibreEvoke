import numpy as np
import pytest
import torch

from l4_response import (compile_docs, index, judge_links, new_model, pairs,
                         quantize, ranks, walk)
from l4_score import semantic
from l4_response_eval import contrast, impact, write
from l4_response_fit import fit
from l4_response import features


def sample():
    def table(weights):
        w = np.asarray(weights, np.float16)
        return dict(keys=np.tile([0, 2, 5], (len(w), 1)), weights=w,
                    context=np.zeros((*w.shape, 128), np.float32),
                    pos=np.full(w.shape, -2), spans=np.full((*w.shape, 2), -1))

    q = table([[1, 1, 0], [1, 0, 0]])
    d = table([[1, 2, 3], [0, .1, 2.**-24]])
    d['keys'][1] = [0, 1, 2]
    rows = [dict(positive=[0], negative=[1]), dict(positive=[1], negative=[0])]
    return q, d, rows


def test_cold_identity_support_and_signed_scoring():
    q, d, _ = sample()
    a, c = compile_docs(new_model(42, 'cpu'), d, 'cpu')
    assert np.array_equal(a, d['weights']) and not c.any()
    u = ranks(q, 'E', 42)
    assert u.tolist() == [[-1, 1, 0], [0, 0, 0]]
    assert not ranks(q, 'M', 42).any()
    assert np.array_equal(np.sort(ranks(q, 'P', 42)), np.sort(u))
    scores, work = walk(q, u, index(d, a, c), 2)
    assert work.tolist() == [3, 1]
    assert np.array_equal(scores, (semantic(q) @ semantic(d).T).toarray())
    c[0, 0] = -127
    c[0, 1] = 127
    z, _ = walk(q, u, index(d, a, c), 2)
    assert np.isclose(z[0, 0], 3.6) and z[1, 0] == 1
    a[1, -1] = 0
    with pytest.raises(ValueError):
        index(d, a, c)


def test_constraints_and_gradient():
    z = torch.full((1, 3, 2), -.2, requires_grad=True)
    a, c, _ = quantize(z, torch.tensor([[0., 2.**-24, .1]]))
    assert torch.equal(a, a.half().float())
    assert a[0, 0] == c[0, 0] == 0 and a[0, 1] > 0
    assert torch.equal(c, c.round())
    (a.sum() + c.sum()).backward()
    assert (z.grad[0, 2] > 0).all()


def test_teacher_weight_not_label_and_missed_key():
    q, d, rows = sample()
    i, j, loc, weights = judge_links(rows, q, d)
    assert i.tolist() == [0, 0, 1, 1] and j.tolist() == [0, 1, 1, 0]
    s = (semantic(q) @ semantic(d).T).toarray()
    assert np.allclose((weights * d['weights'].ravel()[loc]).sum(1), s[i, j])
    rows = [dict(positive=[0], negative=[1, 2])]
    scores = np.array([[3., 2., 1.]])
    teacher = np.array([[[2., 1., 3.]], [[1., 1., 3.]], [[2., 1., 0.]]])
    l, r, w, t = pairs(rows, scores, teacher)
    assert l.tolist() == [0, 0] and r.tolist() == [1, 2]
    base = pairs(rows, scores)[2]
    assert np.isclose(w.sum(), 1) and np.isclose(w[0] / w[1], 2 * base[0] / base[1])
    assert np.allclose(t, .2)


def test_fit_quantized_links_and_disk(tmp_path):
    q, d, rows = sample()
    links = judge_links(rows, q, d)
    reference = (semantic(q) @ semantic(d).T).toarray()
    u = ranks(q, 'E', 42)
    model = new_model(42, 'cpu')
    a, c, predicted, losses = fit(model, torch.from_numpy(features(d)),
                                  torch.tensor(d['weights'], dtype=torch.float32),
                                  u, links, np.zeros_like(reference), pairs(rows, reference),
                                  'cpu', steps=2)
    assert np.isfinite(losses).all()
    aa, cc = compile_docs(model, d, 'cpu')
    assert np.array_equal(a, aa) and np.array_equal(c, cc)
    payload = index(d, a, c)
    stored, size = write(tmp_path, 'demo', payload)
    assert size == sum(t.nbytes for t in payload.values())
    scores, _ = walk(q, u, stored, 2)
    assert np.allclose(scores[links[0], links[1]], predicted, rtol=2e-14, atol=0)


def test_new_unknown_and_equal_cluster_weights():
    rows = [dict(group='abc', positive=[1], negative=[2])]
    old = np.arange(12.)[None, :]
    assert impact(-old, old, rows) == dict(unknown=1, positive=1, judged_low=0)
    scores = np.ones((1, 3))
    info = contrast(scores, scores, rows, np.ones(1, bool))
    assert info['outcomes'] == [0, 0, 1] and info['ordinary'] == [0, 0, 0]
