"""L1.5: preserve the candidate slate and separate supervision from occupancy."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l13_scores import D, SIZE
from l15_direction import directions, pairs
from l15_eval import decision
from l15_packets import assignments, order_delta, packet
from l15_scale import rms
from l15_slates import attach, local_view
from l15_train import loss, targets


def sample():
    ids = np.arange(SIZE)[None, :]
    return attach(dict(ids=ids), [[0, 1, 39]], [[1., 0., 1.]])


def test_missing_is_not_irrelevant():
    ds = sample()
    assert ds['judged'].sum() == 2
    assert ds['total'][0] == 2
    assert ds['ideal'][0] == pytest.approx(1. + D[1])
    w, p = targets(ds)
    assert w[0, 0, 1] > 0 and np.count_nonzero(w) == 1
    assert p[0, 0, 1] == 0 and p[0, 0, 2] > 0
    assert p.sum() == pytest.approx(.5 * w.sum())
    ds['judged'][:] = False
    assert not any(t.any() for t in targets(ds))


def test_prior_preserves_offsets_and_masks_padding():
    ds = sample()
    ds['ids'][0, -1] = -1
    w, p = [torch.from_numpy(x) for x in targets(ds)]
    assert not p[:, :, -1].any()
    b = torch.zeros((1, SIZE))
    before = loss(b, b, w, None)
    assert loss(b + 1, b, w, p) == before
    moved = b.clone()
    moved[0, 2] = 1.
    assert loss(moved, b, w, None) == before
    assert loss(moved, b, w, p) > before


def test_normalize_only_the_head():
    ds = sample()
    ds['ids'][0, 4:] = -1
    ds['x'] = np.ones((1, SIZE, 12), 'f')
    ds['x'][0, :, 0] = np.arange(SIZE)
    ds['start'] = ds['x'][:, :, 0].copy()
    out = local_view(ds)
    assert out['start'] is ds['start'] and out['ids'] is ds['ids']
    assert not out['x'][0, 4:].any()
    assert out['x'][0, :4, 0].mean() == pytest.approx(0., abs=1.e-6)
    assert (out['x'][0, :4, 1] == 0.).all()
    assert ds['x'][0, 1, 0] == 1.


def test_acceptance_requires_judged_improvement():
    row = dict(delta=dict(gain=.005, ci=[.001, .008], r10_delta=.0),
               seeds=[.003] * 3, parts=[0.])
    p = dict(runs={'XA-P': row})
    assert not all(decision(dict(eval=p, wands=p)).values())
    row['parts'][0] = .001
    assert all(decision(dict(eval=p, wands=p)).values())


def test_control_zero_is_eligible_and_never_reused():
    mask = np.array([True, False, True, False, False])
    delta = np.array([.01, .4, -.5, -.2, .0])
    assert list(assignments(mask, delta)) == [(1, 0), (3, 2)]
    delta[4] = .1
    assert list(assignments(mask, delta))[-1] == (4, None)


def test_packets_disclose_only_blinded_keys():
    rows = [dict(query='q', product='p', pid='1', grade=0)]
    a = packet(rows, 'a')[0]
    b = packet(rows, 'b')[0]
    assert a['id'] != b['id'] and a['id'] == rows[0]['a']
    assert set(a) == {'id', 'query', 'product', 'judgment'} and a['judgment'] is None


def test_discount_uses_inverse_ranking():
    r = np.roll(np.arange(SIZE), 1)
    assert np.allclose(order_delta(np.array([[r]]))[0], np.roll(D, -1) - D)


def test_gap_rms_invariant_to_per_query_offset():
    x = np.array([[1., 4., 0.], [-1., -2., .5]])
    gaps = x[:, None, :] - x[:, :, None]
    assert rms(x) == pytest.approx(np.sqrt(np.mean(gaps ** 2)))
    assert rms(x + np.array([[11.], [19.]])) == pytest.approx(rms(x))


def test_balanced_directions_ignore_scale_offsets_and_unknowns():
    ds = sample()
    ds['judged'][0, 2] = True
    ds['gains'][0, 2] = 2.
    masks = pairs(ds)
    assert masks[2].sum() == 1 and masks[3].sum() == 2
    delta = ds['gains'].copy()
    delta[0, 3] = -1000.
    assert directions(delta * .02 + 10., masks)[0] == 1.
    assert directions(-delta, masks)[0] == 0.
    assert directions(delta * 0., masks)[0] == .5
