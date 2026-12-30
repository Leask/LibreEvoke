"""Tests for compensated wins and endpoint attribution."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1187_bridge import account, worlds


def test_partition_losses_and_only_joint_failure():
    items = np.array([[0, 1], [0, 2], [2, 3]])
    links = np.array([3, 4, 4])
    full = np.ones(3, bool)
    live = np.array([False, True, True])
    kept = np.array([True, False, True])
    before = (live, kept, full, full)
    crossed = (full, live, np.array([False, False, True]), ~full)
    r, lost = account(before, crossed, items, links)
    assert lost.all()
    assert [r[k] for k in ['rescue', 'other', 'protected', 'either', 'both', 'one']] == [1] * 6
    assert r['max_link'] == r['max_item'] == 2


def test_counterfactual_must_switch_all_keys_of_same_item():
    first = np.array([[True, False, False, True]])
    base = np.array([[2., 1., 2., 1.]])
    after = np.array([[4., 3., 4., 3.]])
    assert [a.item() for a in worlds(first, base, after)] == [True, False, False, True]


def test_model_names_cannot_shadow_scalar_outputs():
    from l1187_bridge import FIELDS, NEW, summarize

    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    rows = np.array([[0, 1, 2, 3]])
    scores = {k: np.array([2., 1., 2., 1.]) for k in ('live', 'eligible', *NEW)}
    table = summarize(rows, keys, scores, np.array([0]))
    for record in table['arms'].values():
        assert all(isinstance(record[f], int) for f in FIELDS)
        assert record['isolated'] == 0
