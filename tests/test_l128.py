"""Counterfactual attribution checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse
from l128_attribution import dissect, shapley, subsets


def test_three_types_including_one_sided_cuts():
    x = np.array([[1.], [-1.]])
    m = sparse.csr_matrix(np.ones((2, 2)))
    edge = np.array([[0, 1, 0, 1]])
    hits = np.array([[0, 0], [0, 1]])
    bank = [(0, [1.], 0., [1.], 0.), (1, [1.], 2., [1.], 0.)]
    total = np.array([[1., 1., 1., 2.5]])
    a, b, c = dissect(m, m, x, x, edge, hits, bank, total)
    assert a.tolist() == [[0., 1., 0., 1.]]
    assert b.tolist() == [[1., 0., 0., 1.]]
    assert c.tolist() == [[0., 0., 1., .5]]


def test_synergy_is_shared():
    sem = np.ones((1, 4))
    losses = np.zeros((3, 1, 4))
    losses[0, 0, 1] = losses[1, 0, 3] = .5
    win = subsets(sem, np.zeros_like(sem), losses)
    assert np.allclose(shapley(win).ravel(), [.5, .5, 0.])
