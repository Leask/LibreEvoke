"""L1.3 offline invariants, with no dependency on Rio data or GPU."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l13_data import assignment, group, paired
from l13_eval import bootstrap, calibrate, decision, select
from l13_scores import fixed, metrics, order, pack, restore_blend, unchanged
from l13_train import gate_targets, infer, net, pair_weights


def sample(n=25):
    s = np.arange(n, 0, -1, dtype='f')
    y = np.zeros(n)
    y[-1], y[0], y[1] = 1., .1, .01
    row = s, -s, np.arange(n), y, np.sort(y)[::-1], 3
    ds = pack([row])
    ds.update(keys=np.array(['a']), domains=np.array(['us']))
    return ds


def test_group_and_fold():
    keys = [group(q) for q in ['new TIRES!', 'Tires new', 'NＥＷ tires']]
    assert len(set(keys)) == 1
    assert len(set(map(assignment, keys))) == 1
    assert group('car 15') != group('car 14')


def test_pair_scoring_with_duplicate_product():
    from scipy import sparse

    x = sparse.csr_matrix([[1., 2.], [0., 1.]])
    y = sparse.csr_matrix([[1., 1.], [2., 0.]])
    assert paired(x, y, [0, 1, 0], [0, 0, 1]).tolist() == [3, 1, 2]


def test_unreachable_grade_stays_in_denominator():
    ds = sample()
    a = metrics(ds, unchanged(ds))
    assert a[0, 0] < .11
    assert a[0, 1] == pytest.approx(2 / 3)
    assert ds['ids'].shape == (1, 20)
    assert ds['ids'].max() == 19


def test_padding_cannot_enter_top_ten():
    ds = sample(8)
    r = order(np.ones((1, 20)), ds['ids'])
    assert np.array_equal(unchanged(ds), r)
    np.testing.assert_allclose(metrics(ds, r)[:, 1], 1.)
    with pytest.raises(ValueError):
        metrics(ds, r[:, ::-1])
    with pytest.raises(ValueError):
        metrics(ds, np.zeros_like(r))


def test_legacy_blend_requires_identical_order():
    ds = sample(20)
    b = np.nextafter(ds['start'], np.inf)
    restore_blend(ds, ds['ids'], b)
    assert np.array_equal(ds['start'], b)
    with pytest.raises(ValueError, match='order mismatch'):
        restore_blend(ds, ds['ids'], b[:, ::-1])


def test_swap_gain_matches_metric():
    ds = sample(20)
    r = unchanged(ds).copy()
    r[0, [0, 19]] = r[0, [19, 0]]
    true = (metrics(ds, r) - metrics(ds, unchanged(ds)))[0, 0]
    w = pair_weights(ds['gains'], ds['ideal'])
    assert w[0, 19, 0] == pytest.approx(true)
    assert w[0, 0, 19] == w[0, 19, 11] == 0


def test_guard_uses_signed_risk():
    ds = sample()
    proposal = unchanged(ds)[:, ::-1]
    pred = np.array([[.03, .02]])
    assert np.array_equal(select(ds, proposal, pred, 1)[0], proposal)
    assert np.array_equal(select(ds, proposal, pred, 2)[0], unchanged(ds))
    assert not select(ds, proposal, np.zeros((1, 2)), 1)[1][0]
    target = gate_targets(np.array([-.3, .2, 0.]))
    np.testing.assert_allclose(target, [[0., .3], [.2, 0.], [0., 0.]])


def test_scorer_can_run_without_labels_or_identifiers_other_than_tie_order():
    ds = sample(8)
    models = (net(12, False), net(38, True), torch.zeros(38), torch.ones(38))
    r, pred = infer(models, ds['x'], ds['start'], ds['ids'])
    assert np.isfinite(pred).all() and np.array_equal(r, unchanged(ds))
    assert np.array_equal(fixed(ds, 1 / 6), r)


def test_selection_ties_keep_more_conservative_gate():
    ds = sample()
    same = unchanged(ds)
    choices = calibrate(ds, [(same, np.zeros((1, 2)))])
    assert choices['risk'] == 2


def test_cluster_bootstrap_and_stop():
    ds = dict(keys=np.array(['x', 'x']), domains=np.array(['a', 'a']), ideal=np.ones(2))
    assert bootstrap(ds, np.array([-.5, .5])) == [0., 0.]
    row = dict(vs_static=dict(gain=.01, ci=[-.001, .02], r10_delta=0),
               seeds=[dict(vs_static=.01)], vs_random=dict(gain=.001), vs_base=dict(gain=0.))
    checks = decision(dict.fromkeys(['hold', 'dev', 'fresh', 'wands'], row))
    assert not checks['ci'] and sum(checks.values()) == 5
