"""Check permutation optima and nested outcome gates."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1228_slotreach import assign, best_permutations, decision, moves


@pytest.mark.parametrize('local', [True, False])
def test_constrained_permutation(local):
    from itertools import permutations

    cap = np.array([5, 1, 5, 2, 1])
    step = np.array([3, -1, 0, -2, 0])
    gap = np.array([1., 5., -4., 0., 6.])
    rows = best_permutations(step, gap, cap, local)
    for row, s in zip(rows, (1, -1), strict=True):
        choices = [np.array(p) for p in permutations(step * s)]
        legal = [q @ gap for q in choices if (abs(q) <= cap).all()
                 and (not local or np.array_equal(q != 0, step != 0))]
        assert row @ gap == max(legal)
        assert np.array_equal(np.sort(row), np.sort(step * s))


def test_grid_cost_and_zero():
    assert len(assign(*[np.array([])] * 3)) == 0
    w = np.full(64, .125)
    ids = np.arange(64)
    from l1216_companions import transfer

    step = transfer(ids, w, ids.astype(float))[0]
    gap = (ids % 5).astype(float)
    act, m = moves(w, ids, gap, step)
    assert (abs(act).sum(1) == abs(step).sum()).all()
    assert (np.diff(m) >= 0.).all()


def test_rule_keeps_markets_separate():
    assert decision([4, 4, 4, 4])['mode'] == 'mixed'
    assert decision([4, 5, 7, 10])['mode'] == 'landing'
    assert decision([4, 5, 7, 11])['mode'] == 'mixed'
    assert decision([4, 7, 9, 10])['mode'] == 'local'
    assert decision([4, 6, 8, 10])['mode'] == 'mixed'
