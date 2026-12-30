"""Check strict endpoints, ties and protection without product data."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1298_familytail import ARMS, intervals, verdict, verify


def manifest():
    return dict(rows=[['q', 1, [['a', 'A']]], ['r', 1, [['b', 'B']]]],
                grades=['E', 'S'], reserved=['C'], excluded=['s'])


def test_disjoint_existing_roster():
    assert verify(manifest(), 2) == 2
    for field, value in enumerate(['a', 'A']):
        m = manifest()
        m['rows'][1][2][0][field] = value
        with pytest.raises(ValueError):
            verify(m, 2)


def test_exclude_previous_probes():
    for key, value in [('excluded', 'q'), ('reserved', 'A')]:
        m = manifest()
        m[key].append(value)
        with pytest.raises(ValueError):
            verify(m, 2)


def test_draw_whole_slate():
    x = np.zeros((2, 4, len(ARMS), 2))
    x[0, :, 0, 0] = 1.
    x[1, :, 0, 1] = 1.
    ci, draws = intervals(x)
    np.testing.assert_equal(draws.sum(-1), np.ones(draws.shape[:2]))
    np.testing.assert_equal(ci['base'][0], [.5, .5])


def test_disallow_scale_or_identity_confusion():
    ci = {k: [[.01, .02], [.001, .002]] for k in ('base', 'raw', 'opposite')}
    table = {k: {j: int(k == 'relative') for j in ('accuracy', 'ndcg', 'wins', 'net', 'private')}
             for k in ARMS}
    assert verdict(table, ci)['passed']
    ci['raw'][1][0] = -.01
    assert verdict(table, ci) == dict(sign=True, identity=False, passed=False)
