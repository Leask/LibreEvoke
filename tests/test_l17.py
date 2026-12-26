"""L1.7: discount derivative, ordered utility, teacher masks and accounting."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l13_scores import D, SIZE
from l17_eval import attribute
from l17_gate import accuracy, calibrate, random_mask
from l17_opportunity import proposal
from l17_review import count, match, split
from l17_train import point_weights
from l17_utility import (I, J, TAU, center, expected, incident, normalize, ordered,
                         point_loss, projection, sensitivity)


def test_tie_at_cutoff_and_in_tail():
    for k in (0, 9, 10):
        scores = 4. * np.sign(k + .5 - np.arange(SIZE))
        scores[k:k + 2] = 0.
        b = torch.from_numpy(scores[None])
        edge = sensitivity(b).numpy()
        predicted = (D[k] - D[k + 1]) / (TAU * np.sqrt(2 * np.pi))
        assert edge[0, (I == k) & (J == k + 1)].item() == pytest.approx(predicted)
        assert incident(edge).sum() == pytest.approx(2 * edge.sum())


def test_integral_and_translation():
    b = torch.linspace(1., -.4, SIZE, dtype=torch.float64)[None]
    rates = sensitivity(b)
    assert torch.allclose(rates, sensitivity(b + 3.))
    ref = sensitivity(b, nodes=64)
    assert (rates - ref).abs().sum() < .01 * ref.sum()


def test_ordinal_identity_and_gradients():
    logits = torch.tensor([[100., -80., 0., 9.], [1., .1, 2., 3.]], requires_grad=True)
    prob = ordered(logits).sigmoid()
    assert torch.all(prob.diff(dim=1) <= 0.)
    assert torch.allclose(prob @ torch.tensor([.01, .09, .9]), expected(logits))
    y = torch.tensor([.01, 1.])
    for kind in (True, False):
        point_loss(logits, y, kind).sum().backward()
        assert torch.isfinite(logits.grad).all()


def test_orthogonal_residual_and_zero_mask():
    b = np.array([[1., 2., 5.], [2., 3., 4.]])
    m = b ** 2
    x = center(m) - projection(m, b) * center(b)
    assert abs((x * center(b)).sum()) < 1.e-10
    assert np.array_equal(normalize(b * 0.), b * 0.)


def test_calibration_cannot_see_aux_grades_or_overwrite_known():
    scores = np.tile(-4. * np.arange(SIZE), (36, 1))
    ds = dict(start=scores * .001, judged=np.ones_like(scores, dtype=bool),
              gains=np.tile([1., .1, .01, 0.] + [0.] * 16, (36, 1)))
    ds['judged'][32:, 2:] = False
    aux, report = calibrate(ds, scores, cal=32)
    assert report['cells']['keep'][0]['passed']
    assert not report['cells']['reverse'][0]['passed']
    for v in aux.values():
        assert not v[:32].any()
        assert not v[:, (I == 0) & (J == 1)].any()
    ds['gains'][32:] = 1.
    assert calibrate(ds, scores, cal=32)[1] == report


def test_bootstrap_support_is_queries_and_random_counts_match():
    mask = np.ones((1, len(I)), dtype=bool)
    a = accuracy(mask, np.ones_like(mask), (np.arange(SIZE) < 10)[None])
    assert a['pairs'] == 100 and a['n'] == 1 and not a['passed']
    pool = np.ones((20, 12), dtype=bool)
    keep = np.tril(pool)
    draw = random_mask(pool, keep)
    assert np.array_equal(draw.sum(1), keep.sum(1))
    assert not np.array_equal(draw, keep)


def test_single_known_outlier_has_unit_mass_without_changing_other_rows():
    mask = np.zeros((3, SIZE), dtype=bool)
    mask[0, 0] = True
    mask[1, :2] = True
    out = point_weights(mask, np.zeros((3, len(I))))
    assert out[0, 0] == 1. and out.sum() == 1.


def test_swap_into_unknown_slot():
    y = np.zeros((1, SIZE))
    y[0, 1] = .1
    r = np.arange(SIZE)[None]
    r[0, :2] = [1, 0]
    ds = dict(ideal=np.array([.1]), gains=y, judged=y > 0)
    out = attribute(ds, [r], D[0] - D[1])
    assert sum(out['known']) == 0.
    assert sum(out['unknown']) == pytest.approx(1. - D[1])
    components = split(ds, r)
    assert components[0, 0] == 0.
    assert components[0, 1] == pytest.approx(1. - D[1])
    ds['judged'][:] = True
    assert split(ds, r)[0, 0] == pytest.approx(1. - D[1])


def test_fit_crossing_budget():
    ids = np.arange(SIZE)[None, :]
    b = -ids.astype('d')
    delta = np.zeros_like(b)
    delta[0, 5] = 2.
    assert count(b, delta * match(b, delta, 3), ids) == 3


def test_proposal_holds_unknown_slots_and_respects_scale():
    b = -np.arange(SIZE, dtype='d')
    mask = np.ones(SIZE, dtype=bool)
    mask[1] = False
    delta = np.zeros_like(b)
    delta[1], delta[-1] = 100., 100.
    assert proposal(mask, b, delta) is None
    delta[2], delta[6] = 5., 1.5
    assert proposal(mask, b, delta) == (0, 2)
    assert proposal(mask, b, delta * .1) is None
