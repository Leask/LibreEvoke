"""Tests for a shared priority and actual score interactions."""

from pathlib import Path
import sys
from itertools import permutations

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1174_signcredit import value
from l1186_coupling import actual, draws, priority


@pytest.mark.parametrize('left,right', [
    ([0, 1, 2], [1, 2, 3, 4]), ([1, 2], [2, 1]), ([1], [2, 3]), ([3], [2, 3])])
def test_permutation_law(left, right):
    p = priority(np.array(left), np.array(right))
    counts = np.zeros_like(p)
    for seq in permutations(set(left + right)):
        i = next(x for x in seq if x in left)
        j = next(x for x in seq if x in right)
        counts[left.index(i), right.index(j)] += 1.
    np.testing.assert_allclose(p, counts / counts.sum())


def test_both_orientations_and_interaction():
    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    rows = np.array([[0, 1, 2, 3], [1, 0, 3, 2]])
    y = np.array([[2., 0.], [1., 0.], [2., 1.], [1., 0.]])
    base = y[rows, 0]
    first = keys[rows, 1] == keys[rows[:, :1], 1]
    sm = value(base, base, first, True)
    p = np.array([[0, 1], [0, 1]])
    result = draws(rows, keys, first, base, sm, y, np.array([2, 2]), p)
    independent, shared = [], []
    for a in range(2):
        for b in range(2):
            after = y[np.arange(4), [a, b, b, a]]
            r = actual(first, base, after[rows])
            independent.append(r)
            if a == b:
                shared.append(r)
    np.testing.assert_allclose(result[0], np.mean(independent, axis=0))
    np.testing.assert_allclose(result[1], np.mean(shared, axis=0))
