"""Test separation of labels, shared shrinkage and realized gains."""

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

from l1107_tiepolicy import policies
from l1109_jointgrad import alignment, center, finite, gradient, summarize


def test_decreasing_derivative_and_score_only_control():
    rows = np.array([[0, 1], [1, 2]])
    base = np.array([.3, -.5, .2])
    old = np.eye(3)
    inc = np.roll(old, 1, axis=0)
    u, v = np.arange(3), np.arange(3)
    g = gradient(rows, base, old, inc, u, v, .4)
    r = gradient(rows[:, ::-1], base, old, inc, u, v, .4)
    np.testing.assert_allclose(g[1], (g[0] + r[0]) / 2)
    np.testing.assert_allclose(g[1], r[1])

    def loss(t):
        d = base[:, None] + t * (inc - old)
        return np.logaddexp(0., (d[rows[:, 1]] - d[rows[:, 0]]) / .4).mean(0)

    np.testing.assert_allclose(g[0], (loss(-1.e-6) - loss(1.e-6)) / 2.e-6, atol=1.e-9)


def test_removal_fixed_and_zero_direction():
    u = np.array([2, 1, 2, 2])
    g = np.array([[.2, .1, .2, .2], [1., 2., 4., 7.]])
    np.testing.assert_allclose(center(g, u), [[0, 0, 0, 0], [-3, 0, 0, 3]])
    a = alignment(g, g, u)
    np.testing.assert_allclose(a[0], [0, 0])
    np.testing.assert_allclose(a[3], [1., 4.5])
    np.testing.assert_allclose(alignment(g, g * 0., u), 0.)


def test_empty_kept_in_average():
    zero, ones = np.zeros(2), np.ones(2)
    data = [(1, zero, zero), (1, zero, zero), (2, ones, ones)]
    s = summarize(data)
    np.testing.assert_allclose(s['align'], [[1 / 3, 1 / 3], [.5, .5]])


def test_finite_step_averages_losses_not_logits():
    u = np.zeros(2, dtype=int)
    v = np.arange(2)
    p = policies(u, np.ones(2), np.ones(2))
    values = finite(np.array([[0, 1]]), p, np.zeros(2), np.zeros((2, 1)),
                    np.array([[0., 2.], [2., 0.]]), u, v, 1.)
    assert np.all(values < 0.)
    np.testing.assert_allclose(values, np.log(2.) - np.logaddexp(0., [-2., 2.]).mean())


def test_runner_parent_literal():
    folder = Path(__file__).resolve().parent
    script = folder / 'l1109_run.py'
    if not script.is_file():
        script = folder.parent / 'scripts' / script.name
    tree = ast.parse(script.read_text(encoding='utf-8'))
    parent, = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], 'id', '') == 'PARENT']
    assert len(parent) == 64 and bytes.fromhex(parent).hex() == parent
