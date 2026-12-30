"""Set intersection, tie averaging and removal-matched nulls."""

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

from l1105_portable import evaluate_panel
from l1106_jointmoves import direction, effects, ledger, overlap, passed, report


def test_strict_losses_even_when_net_is_zero():
    x = effects(np.array([1., -1.]), np.array([[-2.], [2.]]), np.ones(2))
    np.testing.assert_array_equal(x, [[0, 2, 2, 1]])


def test_strict_shared_positive_need_not_be_safe_or_top():
    a = np.array([[2, 3, 2, 0], [1, 4, 3, 1]])
    b = np.array([[0, 0, 0, 0], [3, 3, 3, 0]])
    np.testing.assert_array_equal(overlap(a, b), [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(overlap(b, b), [0, 0, 1, 1, 1, 1])


def test_match_on_each_removal_and_ties():
    a = np.array([[2], [2], [0], [1], [2]])
    b = np.array([[1], [-2], [4], [0], [1]])
    n, hit, rows = direction(a, b, np.array([0, 0, 0, 0, 1]))
    assert (n, hit) == (3, 1)
    np.testing.assert_allclose(rows[1], [2 / 3, 1 / 3, 0.])
    np.testing.assert_allclose(rows[-1], [2 / 3, 1 / 6, 5 / 6])
    assert direction(-a, b, np.zeros(5, dtype=int)) is None


def test_ledger_matches_older_votes():
    rng = np.random.default_rng(7)
    args = (np.arange(48), np.arange(48).reshape(-1, 2), rng.normal(size=48),
            rng.normal(size=48), rng.normal(size=(48, 3)), rng.normal(size=(48, 3)),
            np.arange(3), np.arange(3), 42)
    old, new = evaluate_panel(*args), ledger(*args)
    for k, a in old.items():
        np.testing.assert_array_equal(new[k][:, :3], a)


def test_component_average_and_no_signal():
    z = np.zeros((5, 3))
    result = report([(0, (2, 1, z)), (0, (1, 0, z)), (1, (1, 0, z + 1))])
    assert result['mean'][0][0] == 1 / 3
    assert result['component'][0][0] == .5
    assert not passed(result, result)
    assert not passed(result, report([(0, None)]))


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1106_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
