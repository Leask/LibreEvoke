"""Document correction invariance and leakage checks."""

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
from l123_bias import balance, components, quantize, shape, train
from l123_run import margins, universe


def test_common_bias_and_opposite_signs():
    v = np.array([1., .3, .7, .9])
    m = margins(v, np.array([[0, 1, 2, 3]]))
    c, bias = components(m)
    assert np.allclose(c, .25) and np.allclose(bias, .45)
    assert np.allclose(c - abs(bias), m.min(1))


def test_rescale_keeps_all_postings_and_positive_fp16():
    x = sparse.csr_matrix(np.arange(1, 25).reshape(3, 8).astype('f'))
    y = quantize(x, np.array([.1, -.1, 0.]))
    assert np.array_equal(x.indices, y.indices)
    assert np.array_equal(y.data, y.data.astype('e'))
    assert np.allclose(shape(x)[:, 6], 1.)


def test_held_pairs_cannot_change_document_rule():
    rng = np.random.default_rng(22)
    stats = rng.normal(size=(8, 7))
    products = np.arange(8).reshape(4, 2)
    m = rng.normal(size=(4, 2))
    groups = np.array([0, 1, 1, 2])
    assert np.allclose(balance(groups), [1/3, 1/6, 1/6, 1/3])

    def fit():
        return train(stats, products, m, np.ones(4), groups, groups != 2, products[-1], 123)

    before, params = fit()
    m[-1] = np.nan
    after, new = fit()
    assert params == new and np.array_equal(before['learned'], after['learned'])
    assert np.array_equal(np.sort(before['shuffle']), np.sort(before['learned']))


def test_reversal_products_survive_filtering_extra_pairs():
    rows = np.array([[0, 2, 1.], [0, 4, .1]])
    items, q, d = universe(rows, np.array([[0, 1, 2, 3]]))
    assert items.tolist() == [[0, 2], [0, 3], [0, 4], [1, 2], [1, 3]]
    assert q.tolist() == [[0, 0, 1, 1]]
    assert d.tolist() == [[2, 3, 3, 2]]
