"""Test equal exposure, abstention mass and analytic inner products."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1109_jointgrad import center, gradient
from l1113_horizon import horizon
from l1114_matchedhorizon import RULES, outcomes, sample, weights


def fixture():
    rows = np.arange(8).reshape(4, 2)
    sem = np.array([.5, .25, .5, .25, 1., 0., 0., 0.])
    lexical = np.zeros(len(sem))
    old, inc = np.zeros((8, 1)), np.zeros((8, 3))
    old[0] = .25
    inc[3, 1] = .5
    inc[5, 0] = .25
    inc[6, 2] = .5
    return rows, sem, lexical, old, inc, np.zeros(3, int), np.arange(3)


def test_uniform_ties_or_no_move():
    np.testing.assert_allclose(weights(np.array([1., -1., 1.])), [.5, 0., .5])
    assert not weights(np.array([0., -1.])).any()
    assert not weights(np.array([])).size


def test_exact_dot_equals_exhaustive_single_sample():
    rows, sem, lex, old, inc, u, v = fixture()
    has, vote = horizon(rows, sem, lex, old, inc, u, v)
    args = rows, (sem, lex, sem, old, inc), u, v, 1., vote, (12, 0)
    p, out, n = sample(*args)
    assert n.tolist() == [4, 3, 1, 1, 1]
    for j, part in enumerate((rows[has], rows[~has], rows)):
        g = np.stack([gradient(r[None], sem, old, inc, u, v, 1.)[0] for r in part])
        expect = np.mean(center(g, u) * center(vote[None], u))
        assert out[j, 0] == pytest.approx(expect)
    np.testing.assert_allclose(p[0], (p[1] + p[2]) / 2)
    np.testing.assert_allclose(p, sample(*args)[0])


def test_missing_comparator_cannot_activate_matched():
    rows, sem, lex, old, inc, u, v = fixture()
    p, out, n = sample(rows[-1:], (sem, lex, sem, old, inc), u, v, 1., np.ones(3), (1, 1))
    assert not p[:, :6].any() and not out.any() and not n[2:].any()
    assert p[:, 6].any()


def test_abstention_uses_original_score_not_zero():
    rows, sem, lex, old, inc, u, v = fixture()
    p = np.zeros((3, len(RULES), 3))
    p[0, 0, 1] = .25
    prob = outcomes(rows, sem, lex, old, inc, u, v, p)
    np.testing.assert_allclose(prob[1, 0, 0], [.75, .25])
    np.testing.assert_allclose(prob[1, 0, 1], [1., 0.])
