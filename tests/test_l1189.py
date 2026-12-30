"""Tests for linked direction removal and protected proposal filtering."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1189_funnel import balanced, funnel, without_group


def test_group_subtraction_matches_direct_excluded_fit():
    from l1173_sloteffect import normalize, response

    rng = np.random.default_rng(189)
    owner = np.repeat(np.arange(4), 2)
    group = np.array([0, 0, 1, 2])
    h = rng.normal(size=(len(owner), 6))
    weight = np.tile([.25, .75], 4)
    coef = rng.normal(size=(len(h), 8))
    raw = normalize(h).T @ coef
    needed = np.array([True, False, True, True])
    y = without_group(h, owner, weight, coef, raw, group, needed)
    for i in np.flatnonzero(needed):
        other = group[owner] != group[i]
        head = normalize(h[other]).T @ coef[other]
        x = response(h, owner, weight, head / np.linalg.norm(head, axis=0))
        assert np.allclose(y[owner == i], x[owner == i], atol=1.e-12)
    assert not y[owner == 1].any()


def test_equal_item_then_group_and_leave_one_out():
    items = np.array([0, 0, 1, 2])
    sign = np.array([1, -1, -1, 1])
    r = balanced(items, np.array([0, 0, 1]), sign, np.array([1., 0., -1., -1.]))
    assert r['rate'] == .4375
    assert r['up'] == .625
    assert r['advantage'] == -.1875
    assert r['worst'] == -1.


def test_multiple_repairs_cover_one_target_only_once():
    from scipy.sparse import csr_matrix

    doc = csr_matrix(np.array([[1., 2.], [1., 2.]]))
    token = np.arange(4)
    work = [((0, 0, 1), 1, 2), ((0, 1, 1), 1, 2), ((1, 0, -1), 0, 4)]
    x = np.ones((4, 8))
    x[2, 0] = -10.
    r = funnel(doc, token, work, np.arange(3), np.arange(2), x)
    assert r['stages'][:3] == [[2, 2], [1, 1], [1, 1]]
    assert r['actions'] == 3 and r['items'] == 2
