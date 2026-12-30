"""Tests for matched diagnosis of signs and activation."""

from pathlib import Path
import sys
from itertools import combinations, product

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1174_signcredit import decompose, visibility


def test_document_randomization_equals_full_enumeration():
    base = np.array([[0., 1., 3., 2.]])
    up = np.array([[2., 1.5, 3.5, 2.4]])
    down = 2 * base - up
    first = np.array([[True, False, False, True]])
    data = decompose(first, True, base, up, down, up, 5, 2)

    def win(a, b):
        v = np.where(first, a, b)[0]
        return int(v[0] > v[1] and v[2] > v[3])

    expected = np.mean([win(up if 0 in p else base, up if 1 in p else base)
                        for p in combinations(range(5), 2)])
    assert data['gate'][1][0, 0] == pytest.approx(expected)
    assert data['sign'][1][0, 0] == np.mean([win(a, b) for a, b in product((up, down), repeat=2)])


def test_visible_budget_is_per_item_not_per_key():
    keys = np.array([[0, 1], [0, 2], [1, 1], [1, 3]])
    x = dict(live=np.zeros(4), disagree=np.array([1., 0., -.25, 1.]),
             effect=np.array([1., 0., -.25, 0.]))
    assert visibility(keys, np.ones(4, bool), x) == (2, 1)
