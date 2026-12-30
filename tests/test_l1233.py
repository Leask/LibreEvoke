"""Check source exclusion, exact centering, and direction gates."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1233_selfgap import ARMS, decision, solve_map, window


def test_single_replacement_and_wrap():
    for n in (314, 404):
        for i in (0, 4, 312, n - 1):
            inside = window(i, n, 'inside')
            outside = window(i, n, 'outside')
            assert i not in outside and inside[-1] == i
            assert np.array_equal(inside[:-1], outside[:-1])
            assert len(set(window(i, 314, 'across'))) == 313


def test_compact_solver_matches_primal_without_omitted_episodes():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(9, 6))
    q = rng.normal(size=(9, 6))
    y = rng.normal(size=(9, 4))
    ask = rng.normal(size=(2, 6))
    keep = np.array([7, 8, 0, 1, 2])
    lhs = np.eye(9) + x @ x.T
    center = q @ x.T
    coef = solve_map(lhs, center, ask @ x.T, keep)
    b = np.linalg.solve(np.eye(6) + x[keep].T @ x[keep], x[keep].T @ y[keep])
    assert np.allclose(coef @ y[keep], (ask - q[keep].mean(0)) @ b)
    lhs[6] = center[6] = 1.e6
    assert np.array_equal(solve_map(lhs, center, ask @ x.T, keep), coef)


def test_self_label_reflection_required():
    scores = {k: dict(wins=0, net=0, private=4) for k in ARMS}
    scores['inside'].update(wins=2, net=2, private=3)
    assert decision(scores)['inside'] == dict(direction=True, ranking=True, retained=False)
    scores['reflected']['net'] = 2
    assert not decision(scores)['inside']['direction']
