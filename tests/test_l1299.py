"""Test swap conservation and the separation of products."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1246_intervene import metrics
from l1299_topcross import crossings, project, promote, residual


def test_boundary():
    s = np.arange(12.)
    scores = np.stack([s, s.copy()], axis=1)
    scores[0, 0] = 2.5
    grade = np.zeros(12, dtype=int)
    grade[0] = 3
    count, effect = crossings(scores, grade)
    assert count.tolist() == [0, 0, 1, 1]
    assert effect[2] == pytest.approx(1 / np.log2(11))
    assert effect[3] == 0.


def test_conservation():
    rng = np.random.default_rng(19)
    for n in range(1, 25):
        s = rng.integers(4, size=(n, 2))
        for y in (rng.integers(4, size=n), np.zeros(n, dtype=int)):
            count, effect = crossings(s, y)
            plus, minus = metrics(s, y)
            assert effect.sum() == pytest.approx(plus[1] - minus[1])
            a, b = np.argsort(np.argsort(-s, axis=0, kind='stable'), axis=0).T
            i, j = np.where(y[:, None] > y)
            assert count.sum() == ((a[i] > a[j]) != (b[i] > b[j])).sum()


def test_no_self_credit():
    v = np.zeros((1, 2, 4, 3, 2))
    v[0, 0, :, 0] = 1.
    x, info = project(v, np.array([6]))
    assert not np.any(x['head'])
    assert info['both'] == 0
    v[0, 1, :, 1, 1] = .5
    x, info = project(v, np.array([6]))
    assert x['head'][0, 1] == pytest.approx(-.375)
    assert x['pair'][0, 1] == pytest.approx(-.125)
    assert info['cap'] == pytest.approx(.25)


def test_center():
    x = np.array([[1., 1.], [-1., 0.], [1., 0.]])
    y = residual(x, np.zeros_like(x), np.array([14, 14, 21]))
    np.testing.assert_allclose(y, [[1., 2 / 3], [-1., -1 / 3], [0., -1 / 3]])


def test_gate():
    rec = dict(bounds=[[.01, .1], [.03, .2]],
               learned={k: dict(accuracy=0., ndcg=v) for k, v in
                        [('head', .1), ('residual', .01), ('plus', 0.),
                         ('minus', 0.), ('unchanged', .05)]})
    assert promote(rec)
    rec['bounds'][0][0] = 0.
    assert not promote(rec)
