"""Check conditional comparisons and partial regression."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1142_gaptest import compare, gap_columns, learn, predict


def test_rank_orientation():
    s = np.arange(8., 0., -1)
    ix = np.array([[0, 3], [5, 2]])
    key = np.array([3, 21])
    y = np.array([1., -1.])
    g = gap_columns(s, ix, key, y)
    assert np.allclose(g[:, 0], 3.)
    assert np.allclose(g[:, 1], 3. / np.std(s))
    with pytest.raises(ValueError):
        gap_columns(s, ix, key, -y)
    with pytest.raises(ValueError):
        gap_columns(s, ix, key[::-1], y)


def test_partial_regression():
    rng = np.random.default_rng(42)
    key = np.tile([0, 1], 50)
    g = rng.uniform(size=(100, 2))
    x = rng.normal(size=(100, 8))
    y = np.sign(x[:, 0] + 2. * g[:, 1])
    m = learn(key, y, g, x)
    extra = rng.normal(size=(2, 8))
    other = learn(key, y, g, x + extra[key])
    for k in m:
        assert np.allclose(m[k], other[k])
    explicit = np.column_stack([np.eye(2)[key], g, x])
    coef = np.linalg.lstsq(explicit, y, rcond=None)[0]
    assert np.allclose(predict(m, g, x)[:, 4], explicit[:, 2:] @ coef[2:])
    with pytest.raises(ValueError):
        learn(key, y, g, x * 0.)


def test_tied_and_separated():
    key = np.tile([1, 2], 4)
    y = np.repeat([1., 1., -1., -1.], 2)
    p = np.zeros((8, 5))
    p[:, -1] = y
    res = compare(key, y, p)
    assert res['questions'] == 2 and res['matched'] == 4
    assert res['controls'] == 8 and res['passed']
    assert res['auc']['joint'] == 1. and res['worst'] == .5
    assert not compare(key, y, p * 0.)['passed']


def test_question_weight_and_drop_control():
    key = np.array([1, 2, 1, 2, 1, 2, 1, 3])
    y = np.array([1., 1., 1., 1., -1., -1., -1., -1.])
    p = np.zeros((8, 5))
    p[:, -1] = [1, 1, 3, 3, 0, 0, 2, 0]
    res = compare(key, y, p)
    assert res['errors'] == 4 and res['matched'] == 3
    assert np.isclose(res['auc']['joint'], .75)
    assert np.isclose(res['worst'], 0.) and not res['passed']


def test_no_control_or_duplicate_cell():
    with pytest.raises(ValueError):
        compare(np.tile([1, 2], 4), -np.ones(8), np.zeros((8, 5)))
    with pytest.raises(ValueError):
        compare(np.ones(8), np.ones(8), np.zeros((8, 5)))
