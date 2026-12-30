"""Tests for direct supervision with grouped holdouts."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1190_polarityfit import conflicts, layout, predict, unit


def test_means_match_direct_link_exclusion_with_unequal_weights():
    x = np.array([[1., 2.], [1., 3.], [3., 3.], [-1., 2.], [-4., 0.], [1., 1.]])
    y = np.array([1, 1, -1, 1, -1, -1])
    rows = np.array([0, 0, 1, 2, 3, 4])
    g, w = layout(rows, np.array([0, 0, 1, 2, 2]))
    assert np.allclose(w, [.25, .25, .5, 1., .5, .5])
    score = predict(x, g, w, y)
    for j in range(len(x)):
        centers = []
        for sign in [-1, 1]:
            take = (y == sign) & (g != g[j])
            centers.append(np.average(x[take], axis=0, weights=w[take]))
        dist = np.sum((x[j] - centers) ** 2, axis=1)
        assert np.isclose(2 * score[j], dist[0] - dist[1])
        flip = np.where(g == g[j], -y, y)
        assert np.isclose(score[j], predict(x, g, w, flip)[j])


def test_no_positive_or_negative_examples_has_zero_vote():
    out = predict(np.array([[1.], [-1.]]), np.arange(2), np.ones(2), np.array([1, -1]))
    assert not out.any()
    assert not unit(np.zeros((2, 3))).any()


def test_mixed_item_is_not_necessarily_a_contradiction():
    y = np.array([1, -1, 1, -1])
    assert conflicts(np.array([2, 2, 3, 3]), y) == 2
    assert conflicts(np.array([4, 5, 6, 6]), y) == 1
