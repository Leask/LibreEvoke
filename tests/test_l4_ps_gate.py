import numpy as np
import pytest
import torch

from l4_kp_eval import frozen
from l4_ps_bounds import extreme, separation
from l4_ps_encode import questions
from l4_ps_eval import report
from l4_ps_fit import fit
from l4_ps_gate import inputs, model, objective, read, schedule, templates
from l4_ps_margins import margins
from l4_response import judge_links


def sample():
    rng = np.random.default_rng(45)

    def table(n):
        keys = np.tile([0, 2, 3, 7], (n, 1))
        w = rng.uniform(.2, 1., keys.shape).astype(np.float16)
        w[0] = [1, 0, 0, 0]
        return dict(keys=keys, weights=w,
                    context=rng.normal(size=(*w.shape, 128)).astype(np.float32) / 12)

    q, d = table(6), table(6)
    d['keys'][0, 0] = 1
    rows = questions([dict(group=i, dev=False, claim='A', sides=[[i, i + 1], [i + 2]])
                      for i in (0, 3)])
    docs = [dict(text='A relevant') for _ in range(6)]
    scores, _, work = frozen(docs, rows, q, d)
    return q, d, rows, scores, work


@pytest.mark.parametrize('arm', ['H', 'T', 'X'])
def test_no_lookup_oracle_and_compiled_replay(arm):
    q, d, rows, scores, work = sample()
    links = judge_links(rows, q, d)
    qi, di = links[:2]
    labels = schedule(rows, qi, di, scores['F'], arm, 41203)
    assert np.isclose(labels[0][2].sum(), 1.)
    assert np.isclose(labels[1][4].sum(), 1.)
    actual = schedule(rows, qi, di, scores['F'], 'H', 41203)
    assert (labels[1][3] != actual[1][3]).sum() == (3 if arm == 'X' else 0)
    tensors = inputs(q, d, templates(q) if arm == 'T' else None, 'cpu')
    net = model(41203, 'cpu')
    original = [head[0].weight.detach().clone() for head in net]
    assert np.array_equal(read(net, tensors, q, d, scores, work)[0], scores['F'])
    compute = objective(scores, links, labels, d, 'cpu')
    _, judged = fit(net, tensors, compute, 4)
    assert all(not torch.equal(w, h[0].weight) for w, h in zip(original, net))
    result, u, c = read(net, tensors, q, d, scores, work)
    assert c.dtype == np.int8 and c.any() and result[0, 0] == scores['F'][0, 0]
    assert np.allclose(result[qi, di], judged, rtol=1e-12, atol=1e-15)
    if arm == 'T':
        assert np.array_equal(u[0], u[3]) and np.ptp(u[0]) == 0
    rows[2]['dev'] = True
    with pytest.raises(ValueError, match='Fit only'):
        schedule(rows, qi, di, scores['F'], arm, 41203)


def test_retention_is_mandatory_and_zero_lift_does_not_pass():
    baseline = np.full((32, 7), .5)
    values = {k: baseline for k in ('H', 'X', 'T', 'F', 'sae')}
    assert not report(values)['gate']['primary']
    values['H'] = baseline.copy()
    values['H'][:, [0, 5]] += .1
    assert report(values)['passed']
    values['H'][:, 2] -= .003
    assert not report(values)['passed']


def test_ceiling_can_fail_and_constant_movement_is_not_polarity():
    rows = questions([dict(group='A', claim='A', sides=[[0], [1]], dev=True)])
    base = np.array([[2., 1.], [2., 1.], [2., 1.]])
    assert extreme(dict(F=base, sae=base), rows, True)['dual'] == 0
    assert separation(base, rows).tolist() == [[.5, 0., 2.5, 2.5]]
    base[1] = [-2., -1.]
    assert separation(base, rows).tolist() == [[1., 2.5, 0., 2.5]]


def test_correct_direction_can_still_lose_to_common_gap():
    rows = questions([dict(group='A', claim='A', sides=[[0], [1]], dev=True)])
    s = np.array([[4., 1.], [2., 1.], [0., 0.]])
    assert margins(s, rows).tolist() == [[1., 1., 0., 0., 1., 4.]]
    s[1] = [1., 1.]
    assert margins(s, rows)[0, 1] == 1.
    s[1] = [0., 1.]
    assert margins(s, rows)[0, 2] == 1.
