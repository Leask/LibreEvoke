"""Regression checks for fixed product-family isolation."""

from itertools import combinations
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l113_split import families
from l122_catalog import clusters, pack, verify
from l122_contrast import intervene, regression, shared
from l122_features import gather, views
from l122_peer import neighbors, ordered


def test_prefix_join_matches_exact_family_closure():
    words = 'one two three four five six seven eight nine ten eleven twelve'.split()
    titles = [' '.join(t) for t in combinations(words, 9)]
    titles += ['red two three four five six 9', 'six five four three two', 'cat', 'CAT']
    colors = [''] * len(titles)
    colors[-4] = 'red'
    actual = np.array(clusters(titles, colors))
    exact = families(titles, colors)
    assert np.array_equal(actual[:, None] == actual, exact[:, None] == exact)


def test_overlapping_dyads_cannot_share_old_or_new_families():
    by = {1: set('abcdex'), 2: set('abcdfy'), 3: set('gzhdi'), 4: set('gjhdk')}
    fam = {x: x for x in set.union(*by.values()) | {'old'}}
    fam.update(old='a', y='i', j='d')
    edges = [(1, 2), (1, 3), (3, 4)]
    panels = pack(edges, by, fam, {'old'})
    stats = verify(panels, by, fam, {'old'})
    assert sum(x['units'] for x in stats.values()) == 2
    assert pack(edges, by, fam, {'old'}) == panels
    assert 'a' not in panels['dev'][0]['b']
    panels['repeat'].append(panels['dev'][0])
    with pytest.raises(ValueError, match='Query reuse'):
        verify(panels, by, fam, {'old'})


def test_projected_document_slots_exclude_padding_and_holdout_from_support():
    from scipy import sparse

    items = [dict(q=[3, 5], b=['b1', 'b2'], a=[['a1'], ['a2']])]
    queries, docs, idx = views(items)
    assert queries == [3, 5] and docs == ['b1', 'b2', 'a1', 'a2']
    assert idx[:, [0, 1, 8]].tolist() == [[0, 1, 2], [0, 1, 3]]
    d = sparse.csr_matrix(np.arange(16).reshape(4, 4))
    x = gather(d, idx, np.array([[1, 3], [0, 2]]))
    assert x[0, :2].tolist() == [[1, 3], [5, 7]]
    assert x[1, 8].tolist() == [12, 14]
    assert not x[idx == -1].any()


def test_shared_counts_intents_not_repeated_products():
    q = np.array([[2., 1.], [1., 1.], [2., 1.]])
    ids = np.array([[1, 2], [1, 3], [1, 2]])
    pairs = np.array([[0, 1], [1, 0], [0, 2]])
    y = shared(q, ids, pairs)
    assert np.allclose(y, [[.75, .5], [1., 0.], [1., 1.]])


def test_priority_mass_fp16_and_controls():
    q = np.linspace(.011, .09, 64).astype('e').astype(float)[None, :]
    up, down = intervene(q, q), intervene(q, -q)
    assert np.array_equal(up + down, 2 * q)
    assert np.array_equal(up.sum(1), q.sum(1))
    assert np.array_equal(up, up.astype('e'))


def test_held_responses_do_not_enter_regression():
    x = np.arange(30.).reshape(5, 3, 2)
    y = x[:, :, 1].copy()
    test = np.arange(5) == 2
    before, _ = regression(x, y, ~test, test)
    y[test] = np.nan
    after, _ = regression(x, y, ~test, test)
    assert np.array_equal(before, after)


def test_peer_lookup_never_supplies_a_held_answer():
    ids = np.column_stack([np.zeros(10, int), np.repeat(np.arange(1, 6), 2)])
    q = np.ones_like(ids, dtype=float)
    pairs = np.arange(10).reshape(5, 2)
    scores, cover = neighbors(q, ids, np.repeat(np.arange(5), 2), pairs)
    assert cover['bank1'] == 1. and cover['held4'] == cover['nonpeer4'] == 0.
    assert (scores['bank1'] == -1.).all()
    assert (scores['held4'][:, 1] == 0.).all()
    assert ordered(np.array([[1., 1., 0.]]), np.array([[.4, .1, .7]])).tolist() == [[2, 1, 0]]
