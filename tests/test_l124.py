"""Matched lexical fit and support checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse
from l124_lexical import channels, dataset, fit, objective


def test_common_word_cancels_without_mutation():
    d = sparse.csr_matrix([[2., 1., 0.], [.5, 0., 3.]])
    binary, shuffled = channels(d, np.random.default_rng(1))
    assert binary[0, 0] == binary[1, 0]
    assert d[0, 0] == 2. and d[1, 0] == .5
    for x in (binary, shuffled):
        assert np.array_equal(d.indptr, x.indptr)
        assert np.array_equal(d.indices, x.indices)
    assert np.allclose(np.sort(d.toarray()), np.sort(shuffled.toarray()))


def test_held_out_is_invisible():
    values, weights = dataset(np.arange(4), np.array([0, 0, 1, 1]),
                              np.array([True, True, False, True]))
    assert values.tolist() == [0, 1, 3]
    assert np.allclose(weights, [.25, .25, .5])


def test_smooth_joint_gradient():
    rng = np.random.default_rng(200)
    w = np.array([.6, .3])
    data = [(rng.normal(0., .03, size=(3, n, 3)), np.ones(3) / 3) for n in (2, 1)]
    _, grad = objective(w, data)
    for delta, g in zip(1.e-6 * np.eye(2), grad):
        diff = objective(w + delta, data)[0] - objective(w - delta, data)[0]
        assert np.isclose(diff / 2.e-6, g)


def test_total_budget_and_correct_corner():
    margins = np.array([[[0., -.02, .01], [0., .01, .025]]])
    w = fit([(margins, np.ones(1)), (margins[:, :1], np.ones(1))])
    assert w[0] < 1.e-6 and 3.99 < w[1] <= 4.00001
