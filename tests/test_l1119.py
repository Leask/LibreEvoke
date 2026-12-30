"""Check conditional link omission and strict reversal counts."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1118_switches import WORDS, choose, panels, score
from l1119_fragility import accept, audit, by_link, coverage


def test_accept_strict_and_relaxation():
    m = np.ones((6, 12))
    m[0, :6] = 0.
    m[1, 0] = -.1
    m[2, 7] = 0.
    m[3, 9] = 0.
    m[4, 6:] = 0.
    np.testing.assert_array_equal(accept(m), [True, False, False, False, False, True])
    info = coverage(m)
    assert info['relax'] == [1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0]
    assert info['positive'] == [5, 4, 4, 4, 5, 3]


def test_conditional_omission_matches_explicit_rescoring():
    rng = np.random.default_rng(1119)
    r = np.arange(48).reshape(-1, 4)
    g = np.repeat(np.arange(6), [4, 8, 4, 12, 16, 4])
    db = dict(group=g, links=np.array([71, 24, 71, 33, 24, 60]),
              dual=r, ordinary=r[:, :2])
    pair = {'agree': (r[1:],)}
    skip = g == 5
    base, raw, lex = rng.normal(size=(3, len(g)))
    delta = rng.normal(size=(len(g), 9))
    z = lex[:, None] + (base[:, None] + delta @ WORDS.T)
    indexed = panels(db, pair, skip)
    stats, mass = by_link(db, indexed, base, delta, lex, raw)
    a = score(z, indexed)
    b = score((raw + lex)[:, None], indexed)[0]
    prev = choose(a, b, 'guard')
    result = audit(stats, mass, prev)
    assert result['n'] == 3
    for i, key in enumerate([24, 33, 71]):
        inputs = panels(db, pair, skip | (db['links'][g] == key))
        actual = score(z, inputs)
        control = score((raw + lex)[:, None], inputs)[0]
        v = (stats.sum(0) - stats[i]) / (mass.sum(0) - mass[i])
        np.testing.assert_allclose(actual, v[:-1], atol=1.e-12)
        np.testing.assert_allclose(control, v[-1], atol=1.e-12)
        assert result['decisions'][i]['word'] == choose(actual, control, 'guard')['word']
