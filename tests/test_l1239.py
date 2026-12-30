"""Check projection features and independent location prediction and decision rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1239_headplace import ARMS, features, fit, metrics, relations, select


def test_independent_and_order_invariant():
    rng = np.random.default_rng(1239)
    vec = rng.normal(size=(96, 40))
    unit = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    head = unit, rng.random(96), rng.random(96), rng.uniform(.1, 1., 96), rng.permutation(96)
    ids = np.stack([rng.permutation(96)[:64] for _ in range(12)])
    w = rng.uniform(.1, .7, (12, 64)).astype('e').astype(float)
    x, bins = features(head, ids, w)
    private = rng.random((10, 2, 2, 64)) * (bins[:10, None, None] > 0)
    params = fit(x[:10], bins[:10], ids[:10], private)
    picks = select(params, x, bins, ids, w)
    order = rng.permutation(64)
    a, b = ids[-1:, order], w[-1:, order]
    another = select(params, *features(head, a, b), a, b)
    assert np.array_equal(a[0, another[0]], ids[-1, picks[-1]])
    assert np.all(np.take_along_axis(bins, picks, axis=1) > 0)


def test_repeated_projection_is_less_novel():
    vectors = np.array([[1., 0.], [1., 0.], [0., 1.]])
    novelty = relations(vectors, np.ones(3))[-1]
    assert novelty[0] == novelty[1] < novelty[2]


def test_oracle_counts_only_newly_exposed_boundaries():
    base = np.array([-1., 1., -1., 1.])
    local = np.array([.5, .5, 1.5, 1.5])
    gains = np.array([[[1., 0.], [0., 0.]]] * 4)
    picks = np.zeros((4, len(ARMS)), dtype=int)
    result, diff = metrics(picks, np.ones((4, 2)), base, local, gains)
    assert (diff == .5).all()
    assert result['static']['fix'] == result['geometry']['risk'] == 1
