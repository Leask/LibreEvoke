"""The candidate side cannot reach held item inputs or padded slots."""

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

from l1104_peakchoice import augment, evidence


def fixture():
    mass = np.r_[np.ones(67), np.zeros(61)]
    orig = np.r_[np.arange(67), np.full(61, -1)]
    orig[0] = orig[64] = orig[16]
    attr = np.broadcast_to(np.arange(128)[:, None], (128, 5))
    return [9, np.arange(16), np.arange(128), mass, orig, attr, np.eye(67), np.eye(67)]


def test_shared_peak_and_immutable_base():
    arms = evidence(*fixture())
    a = np.arange(3), np.arange(3), np.ones((3, 77))
    for k, val in arms.items():
        u, v, z = augment(a, val)
        assert z.shape == (3, 91)
        np.testing.assert_array_equal(z[:, :77], a[2])
        if k == 'learned':
            np.testing.assert_allclose(z[:, -2:], [[1, 1], [0, 0], [0, 0]])
            assert np.isclose(z[0, 82], 1. / 48)
            assert z[0, 82] == z[0, 88]


def test_scramble_preserves_each_group():
    arms = evidence(*fixture())
    replay = evidence(*fixture())
    for j in (0, 1):
        a, b = arms['learned'][j], arms['misplaced'][j]
        np.testing.assert_array_equal(np.sort(a[:, 0]), np.sort(b[:, 0]))
        np.testing.assert_array_equal(b, replay['misplaced'][j])
    assert not np.array_equal(arms['learned'][0], arms['misplaced'][0])


def test_missing_peak_or_inner_padding_rejected():
    for i, j, x in [(3, 65, 0.), (4, 1, -1)]:
        args = fixture()
        args[i][j] = x
        with pytest.raises(ValueError):
            evidence(*args)


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1104_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
