"""Strict flips, panel isolation and abstention."""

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

from l1105_portable import canonical, choose, evaluate_panel, outcomes
from l1105_portable import partition, partition_pairs, votes


def test_no_family_overlap_or_nested_duplicate():
    mask = partition(np.array([5, 2, 8, 5, 2, 8]))
    np.testing.assert_array_equal(mask[:3], mask[3:])
    assert len(np.unique(mask)) == 2
    ix = np.array([[0, 3], [1, 4], [2, 5]])
    np.testing.assert_array_equal(partition_pairs(ix, mask), ix)
    np.testing.assert_array_equal(canonical(np.vstack([ix, ix])), ix)
    with pytest.raises(ValueError, match='Conflicting'):
        canonical(np.vstack([ix, ix[:, ::-1]]))


def test_strict_order_and_ties():
    z = votes(np.array([1., -1., 1.]), np.array([[-1., 1.], [2., 0.], [-3., 1.]]),
              [np.array([1., 1., 0.]), np.array([-1., 1., 0.])])
    np.testing.assert_array_equal(z[:, 0], [[0, 2, 2], [1, 2, 2]])
    assert choose({'x': z[0], 'y': z[1]}) == dict(x=None, y=0)


def test_mixed_pools_rejected_and_unseen_rows_unused():
    a = np.arange(2)
    teacher = np.array([1., 0., np.nan])
    base = np.array([0., 1., 2.])
    args = base, teacher, np.zeros((3, 1)), np.array([[2.], [0.], [9.]]), a[:1], a[:1], 5
    with pytest.raises(ValueError, match='Mixed'):
        evaluate_panel(a, np.array([[0, 2]]), *args)
    r = evaluate_panel(a, np.array([[0, 1]]), *args)
    for k in ('teacher', 'matched', 'human'):
        np.testing.assert_array_equal(r[k], [[1, 1, 1]])


def test_transfer_distinguishes_silent_and_wrong():
    a = np.array([[1, 2, 1], [1, 4, 3]])
    b = np.array([[0, 0, 0], [-1, 3, 1]])
    np.testing.assert_array_equal(outcomes(0, a, b), [1, 1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(outcomes(1, a, b), [1, 1, 1, 1, 0, 1, -1, 0])
    assert not outcomes(None, a, b).any()


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1105_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
