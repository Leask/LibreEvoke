"""Tests for common and directional value decomposition."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1173_sloteffect import choose, encode
from l1180_actionvalue import compare, record, scale, select


def test_value_sum_identity():
    up = np.array([[2., 1.], [-1., 0.]])
    down = np.array([[1., -2.], [-2., 2.]])
    base = np.linalg.norm(up - down, axis=0)
    b = np.linalg.norm(up + down, axis=0)
    common = scale((up + down) / b, b, base)
    direction = (up - down) / base
    np.testing.assert_allclose(common + direction, 2 * up / base, atol=1.e-15)
    np.testing.assert_allclose(common - direction, 2 * down / base, atol=1.e-15)


def test_early_competition_new_action_and_sign_tie():
    d = csr_matrix([[1., 1., 1.], [0., 1., 1.]])
    token = np.array([0, 1, -1, 2, 2])
    direction = np.array([[10., -1.], [-1., -1.], [0., 0.]])
    b = np.array([[0., 0.], [-2., -2.], [1., 1.]])
    ids = np.arange(2)
    old = choose(d, token, direction)
    assert record(d, old, ids).tolist() == [0, 0]
    feasible = select(d, token, direction, 0.)
    assert record(d, feasible, ids).tolist() == [-2, 0]
    joint = select(d, token, direction, b)
    assert record(d, joint, ids).tolist() == [0, 2]
    changed, stats = encode(d, token, joint, True)
    assert stats == [1, 1] and changed[1, 1] == 1.25
    assert not record(d, select(d, token, direction, 0., False), ids).any()


def test_compete_both_signs_against_brute_force():
    rng = np.random.default_rng(123)
    doc = csr_matrix(rng.random((10, 5)))
    token = rng.integers(-1, 12, size=50)
    d = rng.normal(size=(12, 3))
    b = rng.normal(size=(12, 3))
    a = record(doc, select(doc, token, d, b), np.arange(10))
    for item, chosen in enumerate(a):
        options = [(0., 0)]
        for j in range(5 * item, 5 * item + 5):
            ix = token[j]
            for s in (1, -1):
                y = b[ix] + s * d[ix]
                if ix >= 0 and (y > 0.).all():
                    options.append((doc.data[j] * y.sum(), s * (doc.indices[j] + 1)))
        assert chosen == max(options, key=lambda v: v[0])[1]


def test_change_partition():
    count = compare(np.array([0, 1, 2, -3, -4, 0]), np.array([1, 0, 2, 3, 5, 0]))
    assert set(count.values()) == {1} and len(count) == 6
