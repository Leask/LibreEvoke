"""Validate Cartesian expectations and source-only budget matching."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from itertools import product

from l1211_separate import decisions, evaluate, expected, steps, trim


def test_cartesian_expectation_with_ties():
    m = np.array([[1., -1., 0., -1.], [1., 0., 1., -1.]])
    outcomes = []
    for a, b in product(*m):
        good = int(a > 0.) + int(b > 0.)
        win, lost = int(good == 2), int(a < 0. and b < 0.)
        outcomes.append([win, win - lost, lost, good])
    assert np.array_equal(expected(m)[0], np.mean(outcomes, axis=0))


def test_exact_mass_and_full_reflection():
    rng = np.random.default_rng(73)
    w = rng.uniform(.1, 2., (6, 64)).astype('e').astype(float)
    ids = np.tile(np.arange(64), (6, 1))
    h = rng.normal(size=(6, 2, 64))
    y = rng.choice([-1, 1], size=(6, 2))
    a, matrices, native = decisions(w, ids, h, y)
    reverse, _, _ = decisions(w, ids, h, -y)
    assert np.array_equal(a['human'], -reverse['human'])
    assert np.array_equal(a['native'], reverse['native'])
    assert np.array_equal(decisions(w, ids, h, native)[0]['human'], a['native'])
    assert np.all(abs(matrices).sum(2) > 0.)
    assert not matrices.sum(2).any()
    for v in a.values():
        x = w[:, None, :] + v
        assert np.array_equal(x, x.astype('e'))


def test_zero_and_partial_budgets():
    ids = np.arange(64)
    assert not steps(np.ones(64), np.stack([ids, ids]), ids).any()
    x = np.array([.5, .125, -.375, -.25])
    y = trim(x, np.array([3., 1., -1., -2.]), np.arange(4), .375)
    assert np.array_equal(y, [.375, 0., -.125, -.25])


def test_target_identity_and_label_do_not_affect_action():
    item = dict(qi=np.tile(np.arange(64), (2, 1)), qw=np.ones((2, 64)),
                di=np.arange(10).reshape(-1, 1), dw=np.ones((10, 1)),
                labels=np.ones((2, 2)), clean=np.array([False]), target=np.ones(1))
    _, a = evaluate(item)
    item['target'] *= -1
    item['di'][:2] = [[4], [2]]
    _, b = evaluate(item)
    assert np.array_equal(a['step'], b['step'])
    assert np.array_equal(a['native'], b['native'])
    item['di'][6:] = np.arange(11, 15).reshape(-1, 1)
    _, c = evaluate(item)
    assert np.array_equal(b['step'][0], c['step'][0])
    assert np.array_equal(b['margin_human'][0], c['margin_human'][0])
