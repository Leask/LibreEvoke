"""Test quota sampling without replacement against full enumeration."""

from pathlib import Path
import sys
from itertools import combinations

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1115_triggernull import assignment, designs, inventory, joint


def test_hypergeometric_joint_with_mixed_outcomes():
    unit = np.array([[0, 2], [2, 4], [4, 0]])
    data = np.array([True, False, True, False, True, False])
    quota = np.array([True, False, False, False, True, False])
    design = assignment(data, quota, np.zeros((6, 1)))
    rng = np.random.default_rng(1)
    x = rng.dirichlet([1., 1., 1.], (3, 2))[:, :, :2]
    y = rng.dirichlet([1., 1., 1.], (3, 2))[:, :, :2]
    outcomes = []
    for pair in combinations([0, 2, 4], 2):
        scores = np.where(np.isin(unit, pair)[:, :, None], y, x)
        outcomes.append(scores.prod(1))
    np.testing.assert_allclose(joint(unit, x, y, design), np.mean(outcomes, axis=0))


def test_single_quota_excludes_joint_activation():
    keys = np.zeros((4, 1))
    z = assignment(np.ones(4, bool), np.array([1, 0, 0, 0], bool), keys)
    a = np.zeros((1, 2, 2))
    b = a.copy()
    b[:, :, 0] = 1.
    np.testing.assert_allclose(joint(np.array([[0, 2]]), a, b, z), 0.)
    np.testing.assert_allclose(joint(np.array([[0]]), a[:, :1], b[:, :1], z), [[.25, 0.]])


def test_budgets_and_query_only_strata():
    data = np.array([[1., i % 2, 9., 4., -8., -3.] for i in range(8)])
    choices = list(designs(data))
    for design in choices[3:]:
        info = inventory(data, design)
        assert info['active'] == 4 and info['train'] == -32. and info['held'] == -12.
    assert inventory(data, choices[3])['movable'] == 0
    assert inventory(data, choices[-1])['movable'] == 8


def test_no_eligible_moves():
    data = np.zeros((12, 6))
    assert all(inventory(data, d)['active'] == 0 for d in designs(data))
