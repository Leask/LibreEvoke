"""L1.6: matched labels, projection, leakage boundaries and actual crossings."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l13_scores import SIZE, unchanged
from l16_eval import accuracy, crossings, quality
from l16_grades import levels
from l16_pairs import I, J, design, forward, inputs, network, project, shuffle
from l16_review import flow
from l16_train import schedule


def example():
    ids = np.arange(SIZE)[None, :]
    y = np.zeros(ids.shape)
    y[0, :4] = [1., 2., 0., 2.]
    x = np.zeros_like(y, dtype='f')
    x[0, :4] = [1., .98, .93, .5]
    return dict(ids=ids, gains=y, start=x, judged=ids < 4)


def test_matching_and_cutoff():
    d = design(example())
    assert d['matches'].sum() == pytest.approx(1.)
    assert d['matches'][0, (I == 0) & (J == 3)] == 0.
    assert d['matches'][0, J >= 4].sum() == 0.
    for k in range(6):
        assert np.sum(d['sign'] * d['matches'] * (d['cell'] == k)) == pytest.approx(0.)
    assert accuracy(d, d['sign'])[0] == pytest.approx(1.)
    assert accuracy(d, -d['sign'])[0] == 0.
    assert accuracy(d, np.zeros_like(d['gap']))[0] == pytest.approx(.5)
    y = shuffle(d['sign'], d['cell'], 41)
    assert np.sum(y * d['matches']) == pytest.approx(0.)


def test_crossings_ignore_unknowns():
    ds = example()
    d = design(ds)
    ranks = unchanged(ds).copy()
    ranks[0, :5] = [4, 1, 0, 2, 3]
    assert crossings(d, ranks) == [1, 0]
    ranks[0, :5] = [4, 2, 0, 1, 3]
    assert crossings(d, ranks) == [0, 2]


def test_grade_one_not_answer_for_trec():
    ds = dict(example(), total=np.array([2]), ideal=np.array([4.]), year=np.array([19]))
    assert quality(ds, unchanged(ds))[0, 1] == 1.


def test_cycle_projection_and_padding():
    e = torch.tensor([[[0., 1., -1., 9.], [-1., 0., 1., -7.],
                       [1., -1., 0., 2.], [-9., 7., -2., 0.]]])
    mask = torch.tensor([[True, True, True, False]])
    _, u = project(e, mask)
    assert not u.any()
    r = torch.tensor([[1., 2., -3., 0.]])
    _, v = project(e + r[:, :, None] - r[:, None, :], mask)
    torch.testing.assert_close(r, v)


@pytest.mark.parametrize('arm', ['D', 'P', 'M'])
def test_permutation_and_no_judgment_input(arm):
    torch.manual_seed(13)
    ds = example()
    for k in ('x', 't', 'xtra', 'a'):
        ds[k] = torch.randn(1, SIZE, 3).numpy()
    x = torch.from_numpy(inputs(ds, arm))
    ds['judged'][:] = False
    ds['gains'] *= 0.
    assert np.array_equal(inputs(ds, arm), x.numpy())
    net = network(x.shape[-1])
    mask = torch.from_numpy(ds['ids'] >= 0)
    e, v = forward(net, x, mask, arm)
    perm = torch.randperm(SIZE)
    out, r = forward(net, x[:, perm], mask[:, perm], arm)
    torch.testing.assert_close(e, -e.transpose(1, 2))
    torch.testing.assert_close(out, e[:, perm][:, :, perm])
    torch.testing.assert_close(r, v[:, perm])


def test_wands_only_when_requested():
    for mix in (False, True):
        sched = schedule(np.random.default_rng(19), 23, 5, mix)
        assert len(sched) == 23
        assert np.sum(sched >= 23) == (4 if mix else 0)
        assert max(sched) < 28


def test_swap_accounting_separates_unknowns_and_matched_pairs():
    from l13_scores import D

    ds = example()
    mask = np.zeros((SIZE, SIZE), bool)
    mask[0, 1] = True
    y, m = ds['gains'][0], ds['judged'][0]
    ids = np.arange(SIZE)
    ids[:2] = [1, 0]
    parts = flow(ids, y, m, mask, 1.)
    assert parts[0, 0] == pytest.approx(D[0] - D[1])
    assert not parts[1:].any()
    ids[0], ids[5] = 5, 1
    parts = flow(ids, y, m, mask, 1.)
    assert parts[2, 1] < 0
    assert parts.sum() == pytest.approx((y[ids] - y) @ D)


def test_thresholds_isolate_swapping_good_and_perfect():
    ds = example()
    ds['gains'][0, 0:2] = [2., 3.]
    ds['ideal'] = np.ones(1)
    rank = unchanged(ds).copy()
    rank[0, :2] = [1, 0]
    change = levels(ds, rank)
    assert (change[0, :2] == 0.).all()
    assert change[0, 2] > 0.
