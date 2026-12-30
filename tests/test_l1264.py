"""Check lexical units, pair attribution and half isolation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1264_lexreplay import attribute, bm25, grams, row
from l1246_intervene import metrics


def test_channels_and_repeated_terms():
    assert grams('ABC, F 012 日本語') == 'ab bc f 01 12 日本 本語'
    docs = ['ABC abc', '日本語', '日本']
    for mode in ('word', 'pair'):
        scores = bm25(['abc abc', '日本'], docs, [1, 2], mode)
        assert scores[0] > 0. and scores[2] > 0.
        assert (scores[1] > 0.) == (mode == 'pair')
        np.testing.assert_array_equal(scores, bm25(['abc', '日本'], docs, [1, 2], mode))


def test_strict_attribution_including_ties():
    grade = np.array([3, 2, 1])
    lex = np.array([1., 0., 1.])
    z = np.array([[2., 0.], [1., 2.], [1., 1.]])
    counts, delta = attribute(grade, lex, z)
    np.testing.assert_array_equal(counts, [[1, 1, 0], [1, 1, 0], [1, 0, 1]])
    np.testing.assert_allclose(delta, [1. / 3, 1. / 3, -1. / 3])
    empty, zero = attribute(grade * 0, lex, z)
    assert not empty.any() and not zero.any()


def test_only_opposite_half_scored():
    docs = np.eye(4)
    grade = np.array([3, 3, 2, 2])
    w = np.array([1., 1., 2., 2.])
    steps = np.zeros((2, 12, 4))
    old = np.zeros((2, 12, 4))
    old[:, :, 2:] = metrics(np.tile(w[::2], (12, 1)).T, grade[::2])
    lex = np.array([[3., 0.], [0., 3.], [0., 0.], [0., 0.]])
    v = row(docs, grade, w, steps, old, lex, np.ones((2, 2)))
    np.testing.assert_array_equal(np.asarray(v['values'])[:, :, 0, 0], [[0., 1.], [1., 0.]])
