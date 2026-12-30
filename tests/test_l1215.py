"""Verify sources, controls, and exact local movements."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1211_separate import steps
from l1215_localvote import decisions, evaluate, moves, path, ranks


def test_midranks_and_ties():
    x = np.array([-4., 2., -4., -1.])
    assert np.array_equal(ranks(x), [-2, 3, -2, 1])
    assert np.array_equal(ranks(-x), -ranks(x))


def test_weak_gain_first_and_no_relay():
    ids = np.arange(4)
    x = np.array([[0, 0, 2, 4], [0, 1, 2, 0]])
    assert path(ids, x, np.ones(4, int), 2) == [(0, 2, 1)]
    assert not moves(ids, np.ones(4), np.stack([ids, -ids]), .25).any()


def test_matched_budget_and_reversals():
    rng = np.random.default_rng(352)
    w = rng.uniform(.5, 2., (5, 64)).astype('e').astype(float)
    ids = np.tile(np.arange(64), (5, 1))
    source = rng.integers(-8, 9, (5, 2, 64)).astype(float)
    y = rng.choice([-1, 1], size=(5, 2))
    original = np.stack([steps(*r) for r in zip(w, source, ids, strict=True)])
    acts, local, ratio = decisions(ids, w, source, y, original)
    alt, again, _ = decisions(ids, w, source, -y, original)
    assert 0. < ratio <= 1.
    assert np.array_equal(local, again)
    assert np.array_equal(acts['human'], -alt['human'])
    assert np.array_equal(acts['global'], -alt['global'])
    assert np.array_equal(acts['native'], alt['native'])
    assert np.array_equal(abs(acts['human']).sum(2), abs(acts['global']).sum(2))
    assert ((acts['human'] * source).sum(2) * y >= 0.).all()


def test_decisions_ignore_target():
    ids = np.tile(np.arange(64), (2, 1))
    products = np.repeat(np.arange(64)[None, :], 10, axis=0)
    dw = np.random.default_rng(5).uniform(1., 2., (10, 64)).astype('e').astype('f')
    w = np.ones((2, 64))
    source = np.stack([dw[2:6:2] - dw[3:6:2], dw[6::2] - dw[7::2]]).astype(float)
    old = np.stack([steps(*r) for r in zip(w, source, ids, strict=True)])
    params = dict(qi=ids, qw=w, di=products, dw=dw, labels=np.ones((2, 2)), step=old, target=np.ones(1))
    _, first = evaluate(params)
    dw[:2] = 0.5
    params['target'] *= -1
    _, second = evaluate(params)
    assert first['local'].any()
    for key in ('local', 'control'):
        assert np.array_equal(first[key], second[key])
