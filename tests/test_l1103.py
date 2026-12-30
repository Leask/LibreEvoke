"""Check first-peak identity, FP16 replay and ownership."""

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

from l1103_origins import check_rows, trace


def test_tie_and_noncontiguous_ids():
    idx = np.array([[4, 2], [1, 4], [1, 3]])
    val = np.array([[3., 1.], [2., 3.], [1., 4.]])
    gate = np.array([0., .75, 0., 0., 1.25])
    y = np.array([0., 1.5, 0., 0., 3.75])
    loc, x = trace(np.array([1, 4]), idx, val, gate, y)
    np.testing.assert_array_equal(loc, [1, 0])
    np.testing.assert_array_equal(x[:, 4], [0, 1])
    np.testing.assert_allclose(x[:, 0], [2 / 3, .5])
    with pytest.raises(ValueError, match='replay'):
        trace(np.array([4]), idx, val, gate, y + 1)
    with pytest.raises(ValueError, match='Unmatched'):
        trace(np.array([0]), idx, val, gate, y)


def test_padding_and_ownership():
    ids = np.arange(2)
    slots = np.tile(np.arange(66), (2, 1))
    origin = np.repeat(ids, 66).reshape(2, 66)
    origin[:, -2:] = [[2, -1], [1, -1]]
    mass = np.ones((2, 66))
    mass[:, -1] = 0.
    h = np.ones((3, 5))
    assert check_rows(ids, ids, slots, mass, origin, np.array([0, 1, 0]), h) == 1
    with pytest.raises(ValueError, match='Crossed'):
        check_rows(ids, ids, slots, mass, origin, np.array([0, 1, 1]), h)
    with pytest.raises(ValueError, match='Padding'):
        check_rows(ids, ids, slots, mass + 1, origin, np.array([0, 1, 1]), h)


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1103_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
