import numpy as np
import pytest
import torch

import l4_profile_eval

from l4_profile import center, objective, shuffled, split, subset, supervision, targets
from l4_profile_eval import read_index
from l4_score import semantic


def example():
    items = [dict(positive=[0], negative=[1, 2]),
             dict(positive=[1], negative=[0]),
             dict(positive=[3], negative=[0, 1])]
    scores = np.array([[1., 2., 3., 0.], [4., 1., 0., 2.], [4., 3., 2., 1.]])
    t = np.array([[3., 3., 2., 0.], [1., 4., 0., 0.], [0., 3., 0., 1.]])
    return items, scores, t


def test_aggregate_same_document_and_strict_teacher():
    items, scores, t = example()
    signals = targets(items, scores, t)
    assert signals['p'].tolist() == [.5, 0, 1, 1, 1, .5, 1, 0]
    assert (signals['r'] == 1).all()
    assert signals['loc'].tolist() == [[0, 4, 6], [1, 3, 7]]
    before = signals['p'].copy()
    perm = shuffled(items, signals, 5)
    assert np.array_equal(before, signals['p'])
    assert perm[0] == perm[5] == .5 and perm[1] + perm[2] == 1
    with pytest.raises(ValueError):
        supervision(items, signals, 5)
    with pytest.raises(ValueError):
        targets(items[:1], scores[:1], t[:1])


def test_centered_profile_has_no_common_mode_gradient():
    z = targets(*example())
    target = z['r'] * z['p'] * z['y']
    fn = objective(z, target, 'cpu')
    common = np.array([1., -2., 0., -2., 1., 0., 1., -2.])
    temp = z['temperatures']
    exact = z['refs'] + temp * target
    assert fn(torch.tensor(exact + temp * common)).item() < 1.e-25
    scores = torch.tensor(z['refs'], requires_grad=True)
    loss = fn(scores)
    loss.backward()
    ref = center(target, z['loc'])
    assert np.isclose(loss.item(), (ref ** 2).mean())
    assert np.allclose((scores.grad.numpy() * temp)[z['loc']].sum(1), 0.)
    assert (scores.grad.numpy()[[2, 5]] == 0).all()


def test_placebo_preserves_grade_and_error_band_marginals():
    rng = np.random.default_rng(819)
    rows = []
    for _ in range(32):
        ids = rng.permutation(60)
        rows.append(dict(positive=ids[:30].tolist(), negative=ids[30:].tolist()))
    signals = targets(rows, rng.random((32, 60)), rng.random((32, 60)))
    p = shuffled(rows, signals, 3)
    values, note = supervision(rows, signals, 3)
    assert note['documents'] == 60 and note['moved'] >= 32
    assert np.array_equal(values['P'], signals['y'] * signals['r'] * p)
    assert np.array_equal(shuffled(rows, signals, 3), p)
    for start in range(0, len(p), 30):
        group = np.arange(start, start + 30)
        bucket = np.ceil(3 * signals['r'][group])
        for band in range(4):
            ids = group[bucket == band]
            assert np.array_equal(np.sort(signals['p'][ids]), np.sort(p[ids]))


def test_profile_topics_do_not_leak_or_set_global_ids():
    docs = [dict(group=str(i // 2)) for i in range(32)]
    rows = [dict(group=str(i), positive=[2 * i], negative=[2 * i + 1])
            for i in range(16)]
    for k in range(4):
        idx, ids, remapped = subset(rows, k, docs)
        assert (split(rows)[idx] != k).all()
        assert len(remapped) == 12 and len(ids) == 24
        for i, r in zip(idx, remapped, strict=True):
            assert ids[r['positive'][0]] == rows[i]['positive'][0]
            assert ids[r['negative'][0]] == rows[i]['negative'][0]


def test_single_fp16_readout(tmp_path):
    d = dict(keys=np.array([[0, 3], [1, 2]]),
             weights=np.array([[0., 1.], [.1, .3]], np.float16))
    z = np.zeros_like(d['weights'], np.int8)
    scores, work, size = read_index(tmp_path, 'model', d, d['weights'], z, d)
    assert np.array_equal(scores, (semantic(d) @ semantic(d).T).toarray())
    assert work.tolist() == [1, 2] and size == 32769 * 4 + 3 * 6
    with pytest.raises(ValueError):
        read_index(tmp_path, 'bad', d, d['weights'], z + 1, d)


def test_global_query_selection_keeps_all_documents(monkeypatch):
    rows = [dict(query='x', dev=False), dict(query='y', dev=True)]
    docs = [dict(text='u'), dict(text='v')]
    monkeypatch.setattr(l4_profile_eval, 'parent', lambda *a: ('p', None, None))
    monkeypatch.setattr(l4_profile_eval, 'data', lambda: (docs, rows))
    monkeypatch.setattr(l4_profile_eval, 'encoded',
                        lambda src, role, texts: {'ids': np.array(texts)})
    lib, items, q, d = l4_profile_eval.library(['a', 'b', 'c', 'd'])
    assert lib == docs and items == rows[:1]
    assert q['ids'].tolist() == ['x'] and d['ids'].tolist() == ['u', 'v']
