"""Check teacher orientation, source calibration and rank accounting."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1143_witnessgap import calibrate, conditional, ranking


def test_sign_does_not_encode_human_preference():
    s = np.stack([np.arange(8., 0., -1), np.arange(8.)])
    ix = np.array([[0, 3], [5, 2]])
    key = np.array([3, 21])
    y = np.array([1., -1.])
    _, _, g, x = conditional(s, ix, key, y)
    _, _, a, b = conditional(s, ix[:, ::-1], key, -y)
    assert np.allclose(x, -3.) and np.allclose(g, a) and np.array_equal(x, b)


def test_nonnegative_mixture():
    s = np.stack([np.arange(8., 0., -1), np.arange(8.)])
    ix = np.array([[0, 3], [2, 5], [1, 7]])
    w, _ = calibrate(s, ix)
    assert w[0] > 0. and w[1] == 0.
    v, _ = calibrate(s * np.array([[5.], [1.]]), ix)
    assert np.allclose(w, v * [5., 1.])


def test_query_equal_weight():
    y = np.tile([3, 1, 0, 0, 0, 0, 0, 0], (3, 1))
    ix = np.array([[0, 1], [0, 2], [8, 9], [16, 17]])
    scores = np.zeros((3, 24))
    scores[0, 0] = 1.
    scores[2, [8, 16]] = 1.
    r = ranking(y, ix, scores)
    a, b = r['arms']['soft'], r['arms']['mixture']
    assert a['acc'] == 1. / 3. and b['acc'] == 2. / 3.
    assert r['worst'] == 0. and a['ties'] == b['ties'] == 2
    assert b['saved'] == b['lost'] == 2 and b['ndcg'] == pytest.approx(1.)
    with pytest.raises(ValueError):
        ranking(y, ix[:, ::-1], scores)


def test_whole_question_exclusion():
    y = np.tile([3, 1, 0, 0, 0, 0, 0, 0], (4, 1))
    ix = np.arange(32).reshape(4, 8)[:, :2]
    scores = np.zeros((3, 32))
    scores[2, [0, 8, 16]] = 1.
    assert ranking(y, ix, scores)['worst'] == pytest.approx(2. / 3.)
