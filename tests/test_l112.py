"""Invariants for L1.12 atom interventions and calibration gates."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('safetensors')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l112_data import permutation, teacher
from l112_eval import component_mean, gates
from l112_head import QueryHead, centered, channels, similarities


def test_shuffle_is_stable_and_frequency_stratified():
    freq = np.repeat([0, 1, 7, 120], 10)
    norm = np.ones(len(freq))
    idx = permutation(freq, norm, np.random.default_rng(112))
    np.testing.assert_array_equal(idx, permutation(freq, norm, np.random.default_rng(112)))
    np.testing.assert_array_equal(np.sort(idx), np.arange(len(freq)))
    np.testing.assert_array_equal(freq[idx], freq)
    assert (idx != np.arange(len(freq))).all()


def test_teacher_handles_conflict_and_radius():
    a = torch.tensor([[1.], [-1.], [1.], [1.]])
    b = torch.tensor([.1, .1, .8, .101])
    u, err = teacher((a, b, torch.tensor([0, 0, 1, 2])))
    np.testing.assert_allclose(u.ravel().numpy(), [0., .25, .1], atol=1.e-6)
    assert err < 1.e-6


def test_affinity_omits_self_and_empty_origins():
    z = torch.tensor([[[1., 0.], [1., 0.], [0., 1.]]])
    x = similarities(z, torch.tensor([[3, 3, 7]]), torch.ones((1, 3)))
    torch.testing.assert_close(x[0, 0], torch.tensor([1., 1., 0., 0.]))
    torch.testing.assert_close(x[0, 2], torch.zeros(4))
    s = similarities(z, torch.arange(3)[None, :], torch.tensor([[1., 3., 1.]]))
    torch.testing.assert_close(s[0, 0], torch.tensor([0., 0., .5, .75]))


def test_centering_is_local_and_sum_zero():
    x = torch.tensor([0., 2., 6., 4.])
    shared, residual = centered(x, torch.tensor([0, 1, 0, 2]), torch.tensor([2, 1, 1]))
    torch.testing.assert_close(shared, torch.tensor([3., 2., 3., 4.]))
    torch.testing.assert_close(residual, torch.tensor([-3., 0., 3., 0.]))


def test_geometry_channels_and_shared_null():
    rng = np.random.default_rng(112)
    p = dict(atoms=np.tile(np.arange(64), (2, 1)), origins=np.zeros((2, 64), dtype=int),
             strength=np.ones((2, 64)), base=rng.standard_normal((2, 64, 102)))
    v = torch.tensor(rng.standard_normal((64, 768), dtype='f'))
    args = (p, v, np.ones(64))
    real = channels(*args, 'G', 41)
    other = channels(*args, 'V', 41)
    assert len(real[-1]) == 2
    torch.testing.assert_close(real[1][:, :-4], other[1][:, :-4])
    assert not other[1][:, -4:].any()
    assert not channels(*args, 'B', 41)[1][:, -52:].any()
    model = QueryHead()
    assert not model(real, 'G').any()
    with torch.no_grad():
        model.atom[-1].weight.fill_(1.)
    assert not model(real, 'T').any()
    assert 0. < model(real, 'G').abs().max() <= .25


def test_gate_requires_every_control_and_strict_endpoint():
    m = dict(mean=.01, ci=[.001, .02])
    d = dict(details={'G': dict(net=m)}, vs={k: m.copy() for k in ('base', 'B', 'I', 'S', 'R')})
    assert all(gates(d).values())
    d['vs']['S']['ci'] = [0., .02]
    assert not gates(d)['positive']
    np.testing.assert_allclose(component_mean(np.array([0., 0., 1.]), np.array([2, 2, 3])), [0., 1.])


def test_pooled_ridge_matches_expanded_weighted_design():
    from l112_transfer import RIDGE, pooled_ridge

    v = np.array([[1., 3.], [2., 4.], [6., 7.]])
    ids = np.array([0, 1, 1])
    x = v[ids]
    w = np.array([1., 2., .5])
    y = np.array([1., 3., -1.])
    gram = x.T @ (w[:, None] * x) + RIDGE * np.eye(2)
    want = v @ np.linalg.solve(gram, x.T @ (w * y))
    got = pooled_ridge(v, np.bincount(ids, weights=w, minlength=3),
                       np.bincount(ids, weights=w * y, minlength=3))
    np.testing.assert_allclose(got, want)


def test_transfer_keeps_component_together_and_centers_per_query():
    from l112_transfer import residual, split

    s = np.array([[1, 1, 1], [1, 1, 2]])
    x = np.array([[1., 5., 6.], [4., 8., 7.]])
    np.testing.assert_allclose(residual(x, s), [[-3., 1., 2.], [-2., 2., 0.]])
    args = dict(row=np.array([0, 1, 2, 3, 1, 4]), ids=np.arange(5),
                g=np.array([0, 1, 0]), w=np.ones(6) / 6)
    g, _, folds = split(args)
    assert g[0] == g[1] == g[4]
    assert sorted(np.concatenate(folds)) == [0, 1]
    args['g'][-1] = 3
    with pytest.raises(Exception, match='Query overlap'):
        split(args)


def test_opponents_never_leak_across_partitions():
    from l112_opponents import partition

    e = np.array([[0, 1, 4, 7], [1, 2, 7, 4], [2, 3, 4, 9], [0, 3, 1, 3]])
    for seed in range(10):
        a, b = partition(e, 'pair', seed)
        assert (a ^ b).all() and a[0] == a[1]
        a, b = partition(e, 'product', seed)
        assert not np.isin(e[a, 2:], e[b, 2:]).any()


def test_match_distinct_usable_comparisons_per_query():
    from l112_matched import matched

    q = np.array([1, 1, 1, 1, 2, 3, 3])
    docs = np.array([[8, 4], [4, 8], [1, 4], [2, 8], [8, 9], [3, 8], [7, 8]])
    use = np.array([1, 1, 1, 1, 1, 0, 1], dtype=bool)
    left = np.array([1, 1, 0, 0, 1, 1, 0], dtype=bool)
    a, b = matched(q, docs, use, left, ~left, np.random.default_rng(1))
    assert a.tolist() == [0] and b[0] in {2, 3} and len(b) == 1
