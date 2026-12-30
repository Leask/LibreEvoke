"""Check choice, score calibration and missing information."""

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

from l1102_decision import decide, measure, pooled_rank, report


def test_same_outgoing_and_singleton():
    r = measure(np.array([1, 1, 2]), np.array([[4, 1], [1, 2], [3, 5]]), np.array([2., 1., 0.]))
    np.testing.assert_array_equal(r[0], [4, 2, 1, 1, 2, 0])
    np.testing.assert_array_equal(r[1], [5, 0, -1, 0, -2, 1])


def test_grouped_midrank_and_constant_strata():
    x = np.array([1., 2., 2., 8., 9., 0.])
    y = np.array([3., 2., 2., 7., 9., 4.])
    groups = np.array([[0], [0], [0], [1], [1], [2]])
    a = pooled_rank(x, y, groups)
    assert a['n'] == 5 and np.isclose(a['rho'], -.2)
    assert pooled_rank(x, np.zeros(6), groups) == dict(n=0, rho=None)


def test_zero_policy_cannot_pass():
    pair = measure(np.array([0, 1]), np.zeros((2, 2)), np.zeros(2))
    tab = report([((1, 1, 2), pair)] * 3)
    assert tab['learned']['signs'] == [0, 0, 3]
    assert decide({'all': tab, 'outside': tab}) == dict(choice=False, fire=False)


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1102_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
