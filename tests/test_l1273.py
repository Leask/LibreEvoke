"""Verify positive anchoring, matched backgrounds and sampling units."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1273_rivalmean import average, groups, partition, prepare


def fixture():
    g = np.array([3, 1, 2, 3] * 3)
    return dict(grade=np.repeat(g, 2), length=np.array([8, 8, 8]), qi=np.tile(np.arange(64), (3, 1)),
                qw=np.tile(np.arange(1., 65.) / 64, (3, 1)), di=np.arange(24)[:, None], dw=np.ones((24, 1)))


def test_exact_grade_counts_not_total():
    grades = [[3, 1, 2], [1, 3, 1], [2, 1, 3, 3], [0, 1], [3], [3, 2, 1]]
    assert groups(list(map(np.array, grades))) == [[0, 2, 5], [1]]


def test_only_competitors_change():
    d = fixture()
    result, n = prepare(partition(d, 0), 0)
    size, f, steps = result[0, 0]
    assert n == size == 3
    for k in (0, 6):
        np.testing.assert_array_equal(f[:3, k], [.5, .5, .5])
    assert f[0, 2] == -.5 and f[1, 2] == 0.
    for k in (10, 12, 18, 20):
        assert f[1, k] == -.25 and f[0, k] == 0.
    np.testing.assert_array_equal(steps[0], -steps[4])


def test_singleton_is_not_a_donor():
    d = fixture()
    d['grade'][2] = 0
    result, n = prepare(partition(d, 0), 0)
    assert n == 3 and set(result) == {(1, 0), (2, 0)}


def test_weight_questions_not_directions():
    r = np.array([[8, 0], [8, 1], [9, 1]])
    q, values = average(r, np.array([1., 3., 0.])[:, None, None, None])
    assert q.tolist() == [8, 9] and values.mean() == 1.


def test_held_half_cannot_change_actions():
    d = fixture()
    before, n = prepare(partition(d, 0), 0)
    assert n == 3
    d['grade'][1::2] = 0
    d['di'][1::2] += 20
    d['dw'][1::2] *= 3.
    after, _ = prepare(partition(d, 0), 0)
    assert before.keys() == after.keys()
    for key in before:
        for a, b in zip(before[key], after[key], strict=True):
            np.testing.assert_array_equal(a, b)
