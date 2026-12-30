"""Verify eligibility, matched donor background and held-half isolation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1272_exactonly import actions, donors, partition, prepare


def test_donor_preserves_size_and_wraps():
    groups = [np.array(x) for x in ([3, 3], [2, 3], [3, 3, 3], [3, 3], [3], [3, 3])]
    match, eligible = donors(groups)
    assert eligible == 5
    assert match.tolist() == [3, -1, -1, 5, -1, 0]


def fixture():
    grades = np.full(24, 3, dtype=np.int32)
    grades[16:] = 2
    return dict(grade=grades, length=np.array([8, 8, 8]), qi=np.tile(np.arange(64), (3, 1)),
                qw=np.tile(np.arange(1., 65.) / 64, (3, 1)), di=np.arange(24)[:, None], dw=np.ones((24, 1)))


def test_counterfactual_held_half_cannot_change_actions():
    d = fixture()
    before, n = prepare(partition(d, 0), 0)
    assert n == 2
    d['grade'][1::2] = 0
    d['di'][1::2] += 20
    d['dw'][1::2] *= 3.
    after, _ = prepare(partition(d, 0), 0)
    assert before.keys() == after.keys()
    for key in before:
        for a, b in zip(before[key], after[key], strict=True):
            np.testing.assert_array_equal(a, b)


def test_exclude_both_from_reference():
    prepared, _ = prepare(partition(fixture(), 0), 0)
    j, size, means, steps = prepared[0, 0]
    assert (j, size) == (1, 4)
    assert means[0, 0] == means[1, 8] == .25
    assert means[0, 8] == means[1, 0] == 0.
    assert means[0, 16] == means[1, 16] == -.25
    assert means[2, 16] == 0.
    np.testing.assert_array_equal(steps[0], -steps[2])


def test_constant_uses_strength():
    d = fixture()
    steps = actions(d['qi'][0], d['qw'][0], np.zeros((3, 64)))
    for j in (0, 1, 6):
        np.testing.assert_array_equal(steps[j], steps[3])
