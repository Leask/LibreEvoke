"""Check lexical transfers, query pairing and strict episode outcomes."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1293_pairhybrid import ARMS, evaluate, index, paired, score, summarize, tokens


def test_out_of_vocabulary():
    ref = index(['red red', 'red blue'], 'word')
    q = tokens('Green green', 'word')
    v, u = score(q, q, ref)
    assert u == 1
    assert v == pytest.approx(np.log(6.) * 4.4 / 3.2)
    assert 'green' not in ref[1]


def test_private_order_and_both_queries():
    titles = ['red', 'blue', 'red', 'blue', 'blue', 'red', 'blue', 'red', 'red', 'blue']
    cols = paired(['red', 'blue'], titles, 'word', index(titles, 'word'))
    gaps = cols[:, :, 0, 0] - cols[:, :, 1, 0]
    np.testing.assert_equal(np.sign(gaps), [[1., 1., -1.], [-1., 1., -1.]])


def test_strict_and_fair():
    s = np.zeros((6, 3, len(ARMS)))
    s[:2, 0, 0] = 1.
    s[:2, 0, -1] = -1.
    s[2:4, 0, ARMS.index('base')] = 1.
    s[4:, 0, 0] = -1.
    v = summarize(s)
    assert v['dd'] == dict(wins=1., net=0., private=0., repairs=1., loss=1.)
    assert v['fair']['wins'] == .25
    assert v['fair']['net'] == -.25


def test_constant_gaps_are_neutral():
    s = np.random.default_rng(7).normal(size=(8, 3, len(ARMS)))
    result = evaluate(s, np.ones((8, 3)), np.ones((2, 8, 3, 2, 2)), np.ones((2, 2)))
    assert len(result) == 4
    assert all(r['learned'] == summarize(s) and r['tied'] == 4 for r in result)
