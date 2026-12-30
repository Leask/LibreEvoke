"""Factor effects and cancellation in cross-market movement."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1219_factorbank import CELLS, breakdown, contrasts, cross, verdict


def test_swap_only_bank():
    rng = np.random.default_rng(1219)
    ids = np.stack([rng.permutation(125)[:64] for _ in range(12)])
    w = rng.uniform(.01, .4, (2, 64)).astype('e').astype(float)
    b = np.array([.1, -.4, .3])
    steps = cross(dict(e=ids[2:7], j=ids[7:]), dict(e=b, j=b), ids[:2], w)
    for k in 'ej':
        assert np.array_equal(steps['e' + k], steps['j' + k])
    assert not np.array_equal(steps['ee'], steps['ej'])


def test_effects_and_interaction():
    r = breakdown(dict(ee=[1], ej=[3], je=[4], jj=[8]))
    assert r == dict(bank=[3.], weight=[4.], interaction=[2.])


def test_distinguish_cancellation_and_tie():
    rows = np.arange(8).reshape(2, 4)
    a = np.array([1, 0, 1, 0, 1, 1, 1, 0])
    scores = {k: a if k[1] == 'e' else np.roll(a, 4) for k in CELLS}
    d = np.array([[1., -1.], [0., 0.]])
    steps = {k: d if k[1] == 'e' else -d for k in CELLS}
    t = contrasts(rows, np.array([1, 1]), scores, steps)
    assert t['bank'][0] == dict(distance=.5, identical=1, changes=2, links=1,
                                net_changes=2, lost=1, fixed=1)
    assert verdict(dict(a=t, b=t)) == 'bank'
    assert verdict(dict(a=t, b=dict(weight=t['bank'], bank=t['weight']))) == 'mixed'
