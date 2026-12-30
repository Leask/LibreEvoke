"""Check centering, peeling and transfer ceilings."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1127_spectrum import assess, centered, combine, core, measure, optimal


def test_peel_recursively_and_preserve_cycle():
    keys = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 2], [2, 3], [3, 3]])
    assert core(keys).tolist() == [True] * 4 + [False] * 4
    x = np.random.default_rng(127).normal(size=(8, 3))
    out = assess(keys, x)
    assert out['core']['info']['rank'] == out['all']['info']['rank'] == 1
    assert out['core']['info']['interaction'] == pytest.approx(out['all']['info']['interaction'])
    assert not core(keys[1:]).any()


def test_shift_invariance():
    keys = np.array([[1, 1], [0, 0], [1, 0], [0, 2]])
    x = np.arange(12).reshape(4, 3)
    np.testing.assert_allclose(centered(keys, x + keys[:, :1] * 19), centered(keys, x))


def test_restricted_maximum_and_fixed_transfer():
    g = np.diag([0., 2., 5.])
    h = np.diag([0., .2, 3.])
    v, eig = optimal(g, h)
    np.testing.assert_allclose(eig, [.1, .6])
    assert measure(g, h, v)['ratio'] == pytest.approx(.6)
    assert measure(g, np.diag([0., 1., .5]), v)['ratio'] == pytest.approx(.1)


def test_aggregate_uses_raw_energy():
    def row(n, d):
        return dict(target=dict(all=dict(transfer=dict(signal=n, total=d, ratio=n/d))))
    h = [dict(doc=row(1., 2.), query=row(4., 6.)),
         dict(doc=row(1., 8.), query=row(.5, 1.))]
    r = combine(h, 'all')
    assert r['wins'] == 1 and r['better']
    assert r['doc']['ratio'] == pytest.approx(.2)
