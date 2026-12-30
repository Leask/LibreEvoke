"""Test causal contrasts, feasible budgets and query isolation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l1246_intervene import H, allocate, features, fit, metrics, moments, perturb, responses


def test_moments_include_zeros_and_no_coverage():
    v = np.array([[1., 0., 0.], [0., 3., 0.], [1., 4., 0.]])
    bank = moments([sparse.csr_matrix(x) for x in (v[:1], v[1:])])
    np.testing.assert_allclose(bank[:, 0], [2., 2., 0.])
    np.testing.assert_allclose(bank[:, 1], v.std(0))
    np.testing.assert_allclose(bank[:, 2], [1., 3.5, 0.])


def test_orthogonality_is_only_before_projection():
    assert np.array_equal(H @ H.T, 64 * np.eye(63))
    w = np.linspace(.11, .23, 64).astype('e').astype(float)
    d = perturb(np.arange(64), w, 1)
    assert np.array_equal(d, perturb(np.arange(64), w, 1))
    assert (d.sum(1) == 0.).all() and np.ptp(abs(d).sum(1)) == 0.
    assert (abs(d) <= .25 * w).all()
    assert np.array_equal(w + d, (w + d).astype('e'))
    assert np.array_equal(w - d, (w - d).astype('e'))


def test_contrasts_reverse_across_all_fields():
    grades = np.arange(8) % 4
    good = grades.astype(float)
    scores = np.stack([good, -good], axis=1)
    y = responses(scores, grades)
    assert y[0, 3] == y[0, 1] == 1.
    assert 0 < y[0, 2] <= y[0, 0]
    np.testing.assert_allclose(y, -responses(scores[:, ::-1], grades))
    assert not responses(scores, np.zeros(8, dtype=int)).any()
    assert (metrics(scores, np.zeros(8, dtype=int)) == -1).all()


def test_normal_equations_and_ablation():
    rng = np.random.default_rng(1246)
    x = rng.normal(size=(3, 63, 7))
    y = rng.normal(size=(3, 63, 4))
    y[1] = 0.
    params, active = fit(dict(gram=x.transpose(0, 2, 1) @ x / 63.,
                              rhs=x.transpose(0, 2, 1) @ y / 63.,
                              utility=y, flip=np.array([-1., 1., -1.])), 3)
    assert active == [2] * 4
    np.testing.assert_allclose(params['joint'], -params['flip'])
    for name, ids in [('joint', [0, 1, 2]), ('active', [0, 2])]:
        mat = x[ids].reshape(-1, 7)
        rhs = y[ids, :, 0].ravel()
        np.testing.assert_allclose(mat.T @ (rhs - mat @ params[name]), 63 * params[name])


def test_batching_cannot_change_the_decision():
    rng = np.random.default_rng(67)
    bank = rng.normal(size=(256, 3))
    ids = np.arange(128).reshape(2, 64)
    w = rng.uniform(.11, .38, ids.shape).astype('e').astype(float)
    params = dict(joint=rng.normal(size=7))
    steps = allocate(ids, w, bank, params)
    assert np.array_equal(steps['joint'], -steps['reverse'])
    assert np.array_equal(steps['raw'], -steps['reflect'])
    assert features(ids, w, bank).shape == (2, 64, 7)
    for k, v in allocate(ids[:1], w[:1], bank, params).items():
        assert np.array_equal(v, steps[k][:1])
