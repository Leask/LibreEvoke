"""Margin replacement checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l157_project import PAIRS
from l159_axes import mixed, split, spread


def test_pure_intent_and_tie():
    a = np.array([[1., -1.], [0., 0.]])
    b = np.array([[3., 1.], [-1., -1.]])
    c = split(a, b)
    np.testing.assert_array_equal(c['contrast'], [[1., 1.], [0., -1.]])
    assert not c['common'].any()
    np.testing.assert_array_equal(mixed(a, a), [[0., 0.], [0., 0.]])


def test_replacement_symmetry():
    rng = np.random.default_rng(19)
    a, b = rng.normal(size=(2, 100, 2))
    for k in ('contrast', 'common', 'total'):
        np.testing.assert_equal(split(a, b)[k], -split(b, a)[k])
        np.testing.assert_equal(split(a, b)[k], split(a[:, ::-1], b[:, ::-1])[k])


def test_excluded_rows_do_not_set_scale():
    b = np.arange(10) % 4
    t = b.astype(float)
    s = np.arange(10.)
    k = PAIRS.index((0, 1))
    before = spread(s, t, b)[:, k]
    s[b < 2] += 100.
    np.testing.assert_equal(before, spread(s, t, b)[:, k])
