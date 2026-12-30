"""Tied support probabilities and expected cost controls."""

import ast
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1107_tiepolicy import RULES, effects, joint, policies, probabilities


def test_bracket_and_equal_cost():
    u = np.array([0, 0, 0, 1, 1, 2])
    df = np.array([1, 2, 4, 3, 3, 8])
    gain = np.array([0, 1, 0, 1, 0, 1])
    p, moved = policies(u, df, gain)
    assert np.isclose(moved, 2 / 3)
    np.testing.assert_allclose(p[4], [2 / 9, 0, 1 / 9, 0, 1 / 3, 1 / 3])
    cost = effects(p, (df + 10)[None], df[None])
    assert np.isclose(cost[0, 3], cost[0, -1])
    assert policies(u, df, -gain) is None


def test_one_move_not_mean_score():
    u, v = np.zeros(2, dtype=int), np.arange(2)
    policy = policies(u, np.array([2, 4]), np.ones(2))
    row = probabilities(np.array([[0, 1]]), np.array([0., 1.]), np.zeros(2),
                        np.zeros((2, 1)), np.array([[4., 0.], [0., 0.]]), u, v, policy)
    np.testing.assert_allclose(row[0, RULES.index('ties')], [.5, .5])
    np.testing.assert_allclose(row[0, RULES.index('first')], [1., 0.])
    np.testing.assert_allclose(row[0, RULES.index('drop')], [0., 1.])


def test_joint_and_no_double_counting():
    a = np.array([[[[.25, .5]], [[.5, .125]]]])
    np.testing.assert_allclose(joint(a, np.array([[2, 3]])), [[[.125, .0625]]])
    with pytest.raises(ValueError, match='Dependent'):
        joint(a, np.array([[3, 3]]))


def test_no_op_strict_tie():
    row = probabilities(np.array([[0, 1]]), np.ones(2), np.zeros(2), None, None, None, None, None)
    assert not row.any()


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1107_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
