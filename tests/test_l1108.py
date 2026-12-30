"""Independent evidence needs four families, not four rows."""

import ast
from itertools import combinations
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1108_witnesses import disjoint, inventory, ready, safe


def test_exact_two_matching_against_brute_force():
    edges = np.array(list(combinations(range(5), 2)) + [(1, 1), (1, 2)])
    rng = np.random.default_rng(108)
    for _ in range(200):
        pick = edges[rng.permutation(len(edges))[:rng.integers(len(edges) + 1)]]
        assert disjoint(pick) == any(len(set([*a, *b])) == 4 for a, b in combinations(pick, 2))


def test_distinct_pairs_without_shared_action():
    a = inventory(np.ones(2, bool), -np.ones(2), np.zeros((2, 1)), 2 * np.eye(2),
                  np.zeros(2, int), np.arange(2), np.arange(2), np.arange(4).reshape(2, 2))
    np.testing.assert_array_equal(a, [1, 1, 0, 1, 0, 0, 1, 1, 0])


def test_entry_specific_and_deletion_only():
    for w, expected in [(0., 1), (-2., 0)]:
        x = inventory(np.ones(1, bool), -np.ones(2), np.full((2, 1), w), np.full((2, 1), 2.),
                      np.zeros(1, int), np.zeros(1, int), np.arange(2), np.arange(4).reshape(2, 2))
        np.testing.assert_array_equal(x, [1, 1, 1] + [expected] * 6)


def test_tying_a_win_is_not_safe():
    m = safe(np.array([[0, 1], [2, 3]]), np.array([1., 0., 0., 1.]),
             np.zeros((4, 1)), np.array([[0., 0.], [1., 0.], [2., 2.], [0., 0.]]),
             np.zeros(2, dtype=int), np.arange(2))
    np.testing.assert_array_equal(m, [False, True])


def test_supply_floor_is_per_fold():
    assert ready([25, 12, 10])
    assert not ready([24, 20, 20])
    assert not ready([50, 10, 9])


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1108_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
