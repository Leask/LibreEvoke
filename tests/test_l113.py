"""Invariants of the L1.13 comparison graph and teacher-only screen."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('torch')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l11_metrics import lexical
from l113_expand import extension
from l113_run import CONTROL, gates, summarize
from l113_score import evaluate, masks, matched
from l113_split import assignment, comparisons, covered, families, sides


def test_normalized_and_variant_titles_stay_together():
    text = ['ski coat', 'Coat SKI', 'cheap new bright waterproof running shoe red 40',
            'cheap new bright waterproof running shoe blue 44', 'camera strap']
    group = families(text, ['', '', 'red', 'blue', ''])
    assert group[0] == group[1] and group[2] == group[3] and len(set(group)) == 3
    for k in range(5):
        bins = assignment(group, k)
        assert bins[2] == bins[3] and bins[0] == bins[1]


def test_comparisons_cannot_include_ties_or_same_family():
    rows = np.array([[1, 1, .25], [1, 2, 0.], [1, 3, .25], [2, 3, 1.]])
    np.testing.assert_array_equal(comparisons(rows, np.array([0, 1, 1, 2])), [[1, 3, 2]])


def test_cross_pool_pairs_are_discarded_and_both_questions_must_be_covered():
    e = np.array([[1, 2, 0, 1], [1, 3, 2, 3], [1, 4, 0, 1]])
    pools = sides(e, np.array([0, 0, 1, 2]))
    np.testing.assert_array_equal(pools, [0, -1, 0])
    keep = covered(e, pools, np.array([1, 2, 4, 1, 2]), np.array([1, 1, 1, 2, 2]), 0)
    np.testing.assert_array_equal(keep, [True, False, False])


def test_lexical_vocabulary_and_document_lengths_stay_frozen():
    q, d = ['hat bags'], ['hats and bags', 'hat hat']
    def docs(seq):
        return [dict(text=t) for t in seq]

    _, ld = lexical(docs(q), docs(d))
    result = extension(q, d, ['hat orange', 'hat new new new'])
    np.testing.assert_allclose(result[:2].toarray(), ld.toarray(), atol=5.e-7)
    assert result[2].sum() > result[3].sum() > 0.


def test_masks_keep_same_sign_only_and_match_magnitudes():
    a = np.array([[.1, .01, .1, -.2], [0., 0., 0., 0.]])
    b = np.array([[.1, -.2, .0001, -.04], [0., .1, .2, 0.]])
    v = masks(a, b)
    x = v['agree']
    np.testing.assert_allclose(x[0], [.1, 0., 0., -.12])
    np.testing.assert_allclose(x + v['complement'], v['mean'])
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), np.linalg.norm(v['shrink'], axis=1))
    draws = matched(v['mean'], x, np.ones_like(a), np.random.default_rng(12))
    assert (np.sort(abs(draws), axis=2) == np.sort(abs(x), axis=1)).all()
    assert (draws * v['mean'] >= 0.).all()
    assert not draws[:, 1].any()


def test_control_can_move_within_stratum_and_zero_coverage_is_retained():
    mu = np.full((2, 64), .05)
    keep = mu.copy()
    keep[:, :48] = 0.
    draws = matched(mu, keep, np.ones_like(mu), np.random.default_rng(112))
    assert (draws[:, :, :48] > 0.).any()
    fit = dict(row=np.array([0, 1]), strength=np.ones((2, 2)), x=np.eye(2),
               sem=np.array([[1., 1.]]), lex=np.zeros((1, 2)), alpha=.1)
    z = np.zeros((2, 2))
    score = evaluate(fit, np.array([True]), z, z, z, 3)
    assert score['agree'][0] == score['base'][0] == 1.
    assert not score['active'][0]


def test_repeat_weight_and_minimum_evidence():
    g = np.array([3, 3, 4])
    rec = {k: np.zeros(3) for k in CONTROL}
    rec.update(group=g, seed=np.zeros(3), ix=g, active=np.ones(3), agree=np.array([1., 1., 0.]))
    result = summarize(rec, np.arange(5))
    assert result['groups'] == result['active_groups'] == 2
    assert result['means']['agree'] == .5
    assert not gates(result)['effective']


def test_missing_evidence_is_not_opposition():
    from l113_diagnostic import components

    a = np.array([.10, .10, 0., -.10, 0., .0001])
    b = np.array([.05, 0., -.10, .10, 0., -.02])
    c = components(a, b)
    np.testing.assert_array_equal(sum(c.values()), np.ones(len(a)))
    np.testing.assert_array_equal(np.flatnonzero(c['one']), [1, 2, 5])
    np.testing.assert_array_equal(np.flatnonzero(c['opposite']), [3])


def test_scalar_gain_preserves_sign_and_box_including_empty_updates():
    from l113_diagnostic import match_length

    a = np.array([[.1, -.01], [0., 0.], [.2, -.1]])
    b = np.array([[.25, .2], [.05, .01], [.02, .01]])
    z = match_length(a, b)
    np.testing.assert_allclose(z, [[.25, -.2], [0., 0.], [.02, -.01]], atol=1.e-10)
    assert abs(z).max() <= .25


def test_permute_preserves_each_sign_stratum_and_energy():
    from l113_magnitude import permute

    v = np.arange(64, dtype='d').reshape(1, -1) - 13.
    q = np.arange(64)[None]
    swapped = permute(v, q, np.random.default_rng(31))
    assert (v != swapped).any()
    np.testing.assert_array_equal(np.sign(v), np.sign(swapped))
    for part in [slice(0, 32), slice(32, 64)]:
        np.testing.assert_array_equal(np.sort(v[:, part]), np.sort(swapped[:, part]))


def test_replay_hash_is_not_replaced_by_panel(monkeypatch):
    import l113_magnitude as replay

    monkeypatch.setattr(replay, 'digest', lambda path: path.name)
    rec = replay.provenance()
    assert 'diagnostic' not in rec and 'broad' not in rec
    rec['diagnostic'] = {'means': {}}
    assert rec['diagnostic_sha'] == 'diagnostic.json'


def test_replay_accepts_only_float_noise_in_motion():
    from copy import deepcopy
    from l113_magnitude import verify_replay

    old = dict(report='hash', draws=16)
    for key in ('broad', 'diagnostic'):
        old[key] = dict(versus={}, means={'moves': 2., 'scrambled': .3})
    new = deepcopy(old)
    new['broad']['means']['moves'] += 1.e-8
    assert verify_replay(old, new)['broad'] > 0.
    new['broad']['means']['scrambled'] += 1.e-12
    with pytest.raises(ValueError, match='Ranking drift'):
        verify_replay(old, new)
    new = deepcopy(old)
    new['diagnostic']['means']['moves'] += 1.e-5
    with pytest.raises(ValueError, match='Movement drift'):
        verify_replay(old, new)
