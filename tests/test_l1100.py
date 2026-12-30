"""Check query consistency and safety constraints."""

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

from scipy.sparse import csr_matrix

from l1100_safeswap import choose, rebuild


def test_early_stop_and_df():
    m = np.array([-1., -1., 1.])
    x = np.zeros((3, 2))
    y = np.array([[2., 0.], [0., 2.], [0., 0.]])
    df = np.array([[1, -1], [1, -1]])
    partner = np.array([True, False])
    assert choose(m, 2, partner, x, y, df, 'swap') == [(0, 1)]
    assert choose(m, 2, partner, x, y, df, 'free') == [(0, 0), (1, 1)]
    y[2, 1] = -2.
    assert not choose(m, 2, partner, x, y, df, 'swap')


def test_no_sacrifices_between_steps():
    m = np.array([-1., -1.])
    x = np.array([[-2., 2.], [0., -2.]])
    assert choose(m, 2, np.array([True, False]), x, np.zeros_like(x),
                  np.zeros_like(x), 'drop') == [(0, 0)]


def test_rebuild_uses_single_vector():
    x = csr_matrix(np.r_[np.ones(64), 0., 0.][None, :])
    inputs = (x, np.array([[0, 1]]), np.array([[64, 65]]), np.array([[.5, .75]]))
    y = rebuild(*inputs, [[(1, 0)]], False)
    assert y[0, 1] == 0. and y[0, 64] == .5 and y.nnz == 64
    assert x[0, 1] == 1. and rebuild(*inputs, [[(1, 0)]], True).nnz == 63
    with pytest.raises(ValueError, match='Duplicate'):
        rebuild(*inputs, [[(0, 0), (1, 0)]], False)


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1100_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
