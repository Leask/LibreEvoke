"""Title sketches checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from collections import Counter

from l143_phrases import features, labels, select, tokens, train


def test_relative_votes_and_unique_words():
    a = tokens('Blue Blue chair')
    b = tokens('Red chair')
    y = labels([a, b], {0: set(a), 1: set(b)}, np.array([[0, 1, 0, 1]]))
    assert y[0].tolist() == y[1].tolist() == [1., 0.]


def test_stable_subset_and_empty_title():
    t = tokens('B A c E d c')
    x = features(t, ['b'], Counter(), 10)
    out = select(t, x, {}, np.random.default_rng(0))
    assert out['distinct'] == ('a', 'c', 'e', 'd')
    assert out['prefix'] == ('b', 'a', 'c', 'e')
    empty = features([], [], Counter(), 10)
    assert not select([], empty, {}, np.random.default_rng(0))['prefix']


def test_dataset_mask_controls_coefficients():
    x = [np.eye(4), np.eye(4)]
    y = [np.arange(4.), np.zeros(4)]
    old = train(x, y, [True, False])
    y[1] = np.arange(4.)[::-1]
    x[1] *= 2.
    assert np.array_equal(old, train(x, y, [True, False]))
