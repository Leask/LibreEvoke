"""Check one-move supervised learning."""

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

from l1101_oneswap import decide, features, fit, utility


def test_local_win_and_double_loss():
    rows = np.array([[0, 1], [2, 3]])
    score = np.array([0., 1., 1., 2.])
    old = np.zeros((4, 1))
    add = np.array([[2.], [0.], [2.], [0.]])
    a = utility(score, rows, np.array([1., -1.]), old, add, [0], [0])
    np.testing.assert_allclose(a[:, 0], [.5, 1.])


def test_legality_excludes_padding_and_unseen():
    stats = np.array([1, 5, 4, 0, 8]), np.ones(5)
    x = features(0, np.array([[1]]), np.array([[1.]]), np.array([[0, 2, 3, 4]]),
                 np.array([[0., .5, .6, .4]]), stats, np.eye(5), np.ones((1, 5)))
    assert x[1].tolist() == [1] and x[2].shape == (1, 77)


def test_decision_and_inactivity():
    x = np.array([[1.], [-1.], [0.]])
    a = np.zeros(3, int), np.arange(3), x
    df = np.array([12, 5, 13])
    out = decide(a, df, np.arange(3), np.array([[1., 0.]]), np.zeros(2))
    assert out['learned'] == [(0, 0)] and not out['permuted']
    assert out['neighbor'] == [(0, 2)] and out['remove'] == out['learned']


def test_equal_query_weight():
    a = np.array([[1.], [-1.]]), np.array([2., -2.])
    b = np.array([[1.], [-1.]]), np.array([1., -1.])
    coef, bias, counts = fit([a, b])
    np.testing.assert_allclose(coef[0, 0], 1.5 / 1.01)
    assert bias[0] == 0. and counts == [2, 2, 0]
    duplicate = tuple(np.repeat(x, 5, axis=0) for x in b)
    assert np.isclose(fit([a, duplicate])[0][0, 0], coef[0, 0])


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1101_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
