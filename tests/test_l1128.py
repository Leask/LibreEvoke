"""Check descent signs and a common training movement."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1128_orient import metric, orient, quantized


def test_sign_invariance_and_equal_motion():
    rows = np.array([[0, 1], [2, 3], [4, 5]])
    base = np.array([1., 0., -.1, 1., 0., 2.])
    u = np.array([1., 0., .2, .1, 2., 0.])
    norm, slope, _ = metric(rows, np.zeros(6, int), base)
    hp, goal = orient({'a': u, 'b': -3. * u, 'c': base}, norm, slope)
    assert hp['a']['step'] == pytest.approx(-3. * hp['b']['step'])
    for v in hp.values():
        assert v['alignment'] > 0.
        assert v['norm'] * abs(v['step']) == pytest.approx(goal)


def test_global_movement_is_constant_before_fp16():
    x = csr_matrix([[1., .25], [2., 0.]])
    ref = (np.array([.012, .21]), np.array([2., .6]))
    z = quantized(x, ref, np.ones(9), -.125)
    np.testing.assert_array_equal(z.data, (x.data * .875).astype('e'))
    np.testing.assert_array_equal(x.indices, z.indices)


def test_all_arms_reject_one_vanishing_direction():
    with pytest.raises((AssertionError, RuntimeError, ValueError)):
        orient({'a': np.zeros(4), 'b': np.ones(4)}, np.linalg.norm, np.sum)


def test_orientation_does_not_use_other_rows():
    rows = np.array([[1, 2], [0, 1]])
    scores = np.array([1., 0., 2., -10.])
    x = np.array([1., .5, -.2, 300.])
    a = metric(rows, np.ones(4), scores)
    scores[3] = 1.e9
    b = metric(rows, np.ones(4), scores)
    assert a[2] == b[2] and a[1](x) == b[1](x)
