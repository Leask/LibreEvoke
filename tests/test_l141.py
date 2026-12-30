"""Information removal checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from itertools import permutations
from scipy import sparse

from l141_mining import mine, nearest, signal


def test_assignment_and_exclusion():
    rng = np.random.default_rng(141)
    x = rng.normal(size=(9, 18))
    bank = np.arange(2, 9)
    j = np.roll(np.arange(18), 1)
    m = mine(x, bank, j)
    x[:2] = 100.
    assert np.array_equal(m, mine(x, bank, j))
    for a, (i, k) in enumerate(m):
        best = max(x[s, a] + x[t, j[a]] for s, t in permutations(bank, 2))
        assert best == max(x[i, a] + x[k, j[a]], x[k, a] + x[i, j[a]])


def test_signal_invariant_to_item_and_probe_intercepts():
    x = np.arange(9.).reshape(3, 3) ** 2
    m = np.array([[0, 1], [0, 2], [1, 2]])
    peer = np.array([2, 0, 1])
    shifted = x + [0., 3., 1.] + np.arange(3.)[:, None]
    assert np.array_equal(signal(x, m, peer).sum(1), signal(shifted, m, peer).sum(1))


def test_peer_cannot_match_self():
    d = sparse.csr_matrix([[1., 0.], [0., 1.], [.2, .9]])
    assert nearest(d).tolist() == [2, 2, 1]
