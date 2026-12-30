"""Analytic graph checks and target exclusion."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1126_cycles import anchored, arms, split


def test_elimination_matches_lstsq_and_offsets():
    keys = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 4], [1, 2], [2, 5]])
    x = np.random.default_rng(126).normal(size=(7, 9))
    a = np.column_stack([np.eye(3)[keys[:, 0]], np.eye(6)[keys[:, 1]]])
    r, y, info = split(keys, x)
    np.testing.assert_allclose(y, a @ np.linalg.lstsq(a, x, rcond=None)[0], atol=1.e-12)
    np.testing.assert_allclose(r[4:], 0., atol=1.e-12)
    np.testing.assert_allclose(split(keys, y)[0], 0., atol=1.e-12)
    assert info['rank'] == 1 and info['parts'] == 2


def test_no_four_corner_requirement():
    keys = np.array([[0, 1], [1, 1], [1, 2], [2, 2], [2, 0], [0, 0]])
    t = np.array([1., -1.] * 3)[:, None]
    np.testing.assert_allclose(split(keys, t)[0], t)
    assert split(keys[:-1], t[:-1])[2]['rank'] == 0


def test_response_baseline_not_projected():
    x = np.random.default_rng(61).normal(size=(15, 9))
    b = np.arange(15, dtype=float)
    z = anchored(b, x)
    np.testing.assert_allclose(z @ np.ones(10), b, atol=1.e-12)
    c = np.linspace(.5, 1.5, 9)
    np.testing.assert_allclose(z @ np.r_[1., c], b + x @ (c - 1.), atol=1.e-12)


def test_no_target_edges_or_effect_from_held_values():
    keys = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 4], [2, 5]])
    db = dict(ordinary=np.arange(6).reshape(3, 2))
    held = keys[:, 0] == 2
    z = np.eye(6)
    a, hp = arms(db, keys, held, z, 10)
    z[held] = 1.e5
    b, alt = arms(db, keys, held, z, 10)
    assert hp == alt and hp['edges'] == 4
    for k, v in a.items():
        np.testing.assert_array_equal(v, b[k])
        assert not v[held].any()
