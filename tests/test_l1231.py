"""Test the masked-information guarantee under arbitrary ties."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from itertools import permutations

from l1231_visiblegap import bounded, exposure


@pytest.mark.parametrize('mask', [0, 1, 3, 5, 11, 15])
def test_every_best_tie_is_covered(mask):
    step = np.array([.125, -.0625, -.0625, 0.])
    seen = (mask & (1 << np.arange(4))) != 0
    gap = np.array([2., -1., 0., 2.])
    _, (floor, actual) = bounded(np.ones(4), step, gap, seen)
    choices = np.array([p for s in (-1., 1.) for p in permutations(s * step)])
    know = choices @ (gap * seen)
    other = choices @ (gap * ~seen)
    optima = (choices @ gap)[know == know.max()]
    assert floor == know.max() + other.min()
    assert floor <= optima.min() and actual in optima
    if mask == 15:
        assert floor == actual == (choices @ gap).max()


def test_only_distinct_document_values_count_once():
    ids = np.tile([1, 2], (20, 1))
    w = np.ones((20, 2))
    w[0, 1] = w[10, 1] = 2.
    w[11, 0] = 3.
    n = exposure(dict(di=ids, dw=w))
    assert n[1] == 1 and n[2] == 2 and n.sum() == 3
