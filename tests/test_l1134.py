"""Check locked supervision supply on development queries."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1134_supervision import budget, decode, supply


def test_order_and_exact_membership():
    rows = [(7, i, c) for i, c in enumerate('ICSEESCI')]
    x = decode([[7, list(range(8))]], [*rows[::-1], (7, 55, 'E')])
    assert x.tolist() == [[0, 1, 2, 3, 3, 2, 1, 0]]
    for invalid in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            decode([[7, list(range(8))]], invalid)


def test_all_ties():
    s = supply(np.full((256, 8), 3))
    assert s['effective'] == s['strict'] == budget([s, s]) == 0


def test_all_counts_vs_disjoint():
    s = supply(np.array([[0, 1, 1, 2, 2, 3, 3, 3]] * 256))
    assert s['at_least'] == [256] * 4 and s['disjoint'] == 1024
    assert s['strict'] == 23 * 256 and s['exact'] == 15 * 256
    single = supply(np.array([[0] + [3] * 7] * 256))
    assert single['strict'] == 7 * 256 and single['disjoint'] == 256
    assert budget([s, single]) == 1 and budget([s, s]) == 2
