"""Check distinct supervision and exact movement matching."""

from itertools import permutations
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1243_firstsupply import decision, evaluate, null


def steps(n):
    v = np.zeros((n, 2, 64))
    v[:, :, :2] = [1 / 1024, -1 / 1024]
    return v


def test_exact_joint_randomization():
    cost = np.array([[3, 3], [3, 5], [5, 7]])
    active = np.array([[0, 1], [0, 1], [0, 1]], dtype=bool)
    prob, mixed = null(cost, active)
    assert mixed == 5
    expected = np.zeros_like(prob)
    for a, b, c in permutations([0, 1, 0]):
        for d, e in permutations([0, 1]):
            expected[0, 2 * a + b] += 1
            expected[1, 2 * c + d] += 1
            expected[2, 2 * e + 1] += 1
    np.testing.assert_allclose(prob, expected / 12)
    assert prob[0, 3] == 0.


def test_same_episode_two_changed_queries_not_two_wins():
    m = -np.ones((1, 2, 2, 3))
    m[:, :, 1, 0] = 1
    m[:, 0, 1, 1] = 1
    r, _ = evaluate(m, steps(1))
    assert r['episodes']['dual_gain'] == 1
    assert r['dual'][2] == [1, 1, 0, 0]
    assert r['bounds']['off']['w'] == 0
    assert r['bounds']['on']['w'] == 1


def test_private_flip_on_other_query_does_not_supply_the_decision():
    m = np.ones((1, 2, 2, 3))
    m[:, 0, 1, 0] = -1
    m[:, 1, 1, 2] = -1
    r, _ = evaluate(m, steps(1))
    assert r['episodes']['dual_private'] == 0
    assert r['bounds']['on']['w'] == 0
    assert r['bounds']['off']['w'] == 1


def test_private_conflict_not_a_pure_gain():
    m = np.ones((1, 2, 2, 3))
    m[:, 0, 0, 1] = 0
    m[:, 0, 1, 2] = -1
    m[:, 0, 0, 0] = 0
    r, s = evaluate(m, steps(1))
    assert r['dual'][2] == [0, 0, 0, 1]
    assert s['masks'][0, 0].tolist() == [0., 1.]
    assert r['ties'] == 1


def test_require_one_common_default():
    def row(off, on):
        return dict(base=dict(w=1), bounds=dict(off=dict(w=off), on=dict(w=on)),
                    policies=dict(gain=dict(clears=True), veto=dict(clears=False)))

    assert not decision(dict(a=row(6, 1), b=row(1, 6)))['proceed']
    assert decision(dict(a=row(6, 1), b=row(6, 1)))['proceed']
