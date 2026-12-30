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

from itertools import product

from l1220_pairnoise import grid
from l1294_mixreach import margins, measure, outcomes


def test_strict_dual():
    m = np.array([[0., 2.], [-1., 0.], [1., 1.], [-1., -1.]])
    wins, p = outcomes(m)
    np.testing.assert_equal(wins, [False, False, True, False])
    np.testing.assert_equal(p, [0, 0, 1, -1])


def test_independent_side_signs_and_channel_order():
    lex = np.zeros((2, 2, 3, 2, 2))
    lex[:, :, 0, 0, 0] = [[1., 3.], [2., 4.]]
    signs = np.ones((2, 3))
    signs[1] = -1.
    scale = np.array([[1., 10.], [5., 20.]])
    base, _ = margins(np.zeros_like(signs), signs, lex, scale)
    np.testing.assert_equal(base[0, :, :, 0], [[1, -3], [5, -15], [20, -40], [40, -80]])


def test_crossed_private_veto_and_endpoint_tie():
    b = np.ones((3, 4, 2, 3))
    b[:, :, 0, 0] = -1.
    b[2, 3, 0, 0] = -2.
    d = np.zeros((6, 3))
    d[::2, 0] = 2.
    d[2, 2] = -1.
    cells, summary = measure(b, d, b * 0., b)
    assert summary['common'] == 2 and summary['safe'] == 1
    assert summary['any'] == 3 and summary['quiet'] == 2
    assert cells['gram_b']['ceiling'] == 2
    assert cells['gram_b']['tied'] == 2
    assert cells['word_b']['safe'] == 2


def test_balanced_grid_exhaustive():
    # The maximum weight fixes the shared quantum at 1/1024.
    w = np.array([[1., .0078125, .01171875, .015625]])
    ids = np.arange(4)[None]
    allowed = np.array([v for v in product(range(-4, 5), range(-2, 3), range(-3, 4), range(-4, 5))
                        if not sum(v) and sum(map(abs, v)) == 8]) / 1024.
    for y in product((-1., 0., 1.), repeat=4):
        g = np.array(y)
        step = grid(ids, w, g[None, :, None])(np.ones(1))[0]
        assert abs(step).sum() == 8 / 1024.
        assert step @ g == np.max(allowed @ g)
        assert -step @ g == np.min(allowed @ g)
