"""Test feasibility, exact flips and opposite-half probabilities."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1107_tiepolicy import policies, probabilities as reference
from l1113_horizon import align, decompose, horizon, policy, probabilities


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


def test_tie_is_reachable_and_sign_symmetric():
    rows, *rest = fixture()
    has, vote = horizon(rows, *rest)
    assert has.tolist() == [True, True, False, True]
    np.testing.assert_array_equal(horizon(rows[:, ::-1], *rest)[0], has)
    np.testing.assert_allclose(vote, [-.25, -.5, 0.])


def test_additive_split_and_negative_control():
    rows, sem, *rest = fixture()
    g, n = decompose(rows, sem, sem, *rest, 1., 22)
    np.testing.assert_allclose(g[0] + g[2], g[1])
    assert n.tolist() == [4, 3, 1, 1, 1]
    assert g[2, 0] < 0. and not g[2, 1:].any()
    _, e = align((g, g), rest[-2])
    assert e[1] == pytest.approx(e[0] + e[2] + e[3])


def test_matches_previous_tie_integration():
    rows, sem, lex, x, z, u, v = fixture()
    df = np.array([1, 2, 3])
    g = np.tile([1., 1., -2.], (5, 1))
    g[1] *= 0.
    p = policy(u, df, g)
    out = probabilities(rows, sem, lex, x, z, u, v, p)
    prev = reference(rows, sem, lex, x, z, u, v, policies(u, df, g[0]))
    np.testing.assert_allclose(out[:, [0, 1, 5, 6, 7, 8]], prev[:, [3, 0, 0, 4, 6, 7]])


def test_no_data_or_no_legal_moves():
    rows, sem, lex, x, z, u, v = fixture()
    g, n = decompose(rows[:0], sem, sem, lex, x, z, u, v, 1., 42)
    assert not g.any() and not n.any()
    has, votes = horizon(rows, sem, lex, x, z, u[:0], v[:0])
    assert not has.any() and not votes.size
