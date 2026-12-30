"""Check whole-query exclusion, sign symmetry and isolation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1301_scorecent import (
    ARMS, FIELDS, calibrate, fit, observations, policy, promote, split_side,
)


def test_no_query_in_own_calibration():
    q = np.array([0, 0, 1, 2, 3, 3])
    key = np.array([0, 0, 0, 0, 0, 1])
    y = np.array([-1., 1., 1., 1., -1., 1.])
    before = calibrate(q, key, y, 4)
    assert before[-1] == 0.
    assert before[0] == before[1] == pytest.approx(1. / 5.)
    y[:2] = -1
    after = calibrate(q, key, y, 4)
    np.testing.assert_equal(after[:2], before[:2])
    assert after[2] != before[2]


def test_grade_flip_preserves_cell_and_semantic_direction():
    doc = np.eye(2, 64)
    w = np.arange(64.)
    grade = np.array([1, 2])
    offset = np.arange(8).reshape(2, 4)
    a, b, c = observations(doc, grade, w, offset)
    d, e, f = observations(doc, grade[::-1], w, offset)
    np.testing.assert_equal(a, d)
    np.testing.assert_equal(b, -e)
    np.testing.assert_equal(c, f)
    silent = observations(doc, grade * 0, w, offset)
    axes, cnt, _ = split_side([(a, b, c), silent], 0)
    assert cnt.tolist() == [1, 0]
    assert not axes[1].any()


def test_linear_split_and_weighting():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 64, 7))
    y = rng.normal(size=(4, 2, 4, 64))
    y[:, :, 1] = y[:, :, 0] + y[:, :, 2]
    cnt = np.ones((4, 2), dtype=int)
    cnt[0] = 0
    b = fit(x, y, cnt)
    np.testing.assert_allclose(b, fit(x[1:], y[1:], cnt[1:]))
    np.testing.assert_allclose(b[:, 0] + b[:, 2], b[:, 1])
    ids = np.tile(np.arange(64), (4, 1))
    w = np.ones_like(ids, dtype=float)
    u = policy(ids, w, x, b)
    np.testing.assert_equal(u[1:2], policy(ids[1:2], w[1:2], x[1:2], b))
    assert (u[:, 0] == -u[:, 5]).all()
    assert not u[:, -1].any()


def test_screen():
    rec = {arm: {k: float(arm == 'residual') for k in FIELDS} for arm in ARMS}
    assert promote(rec, [[.1, .2]] * 4)
    rec['base']['private'] = 2.
    assert not promote(rec, [[.1, .2]] * 4)
