from itertools import product

import numpy as np
import pytest

from l4_disagreement import ROUTES, bounds, judgments, missing, packet, rank_map


@pytest.mark.parametrize('dcg', [True, False])
def test_paired_bounds_agree_with_joint_enumeration(dcg):
    rng = np.random.default_rng(123)
    for _ in range(20):
        first, second = rng.permutation(8), rng.permutation(8)
        unknown = [2, 3, 4, 5, 6]
        values = []
        for assignment in product([0, 1], repeat=len(unknown)):
            y = np.array([1, 1, *assignment, 0])
            diff = (y[first] - y[second])[:4]
            if dcg:
                w = 1 / np.log2(2 + np.arange(4))
                values.append(w @ diff / w[:y.sum()].sum())
            else:
                values.append(diff.sum() / y.sum())
        actual = bounds(first.argsort(), second.argsort(), [0, 1], unknown, 4, dcg)
        assert np.allclose(actual, [min(values), values[0], max(values)])
        same = bounds(first, first, [0], np.array([], int), 4, dcg)
        assert same == [0., 0., 0.]


def test_judgments_are_not_inferred_from_topic():
    docs = [dict(topic='t', side=1)] * 3 + [dict(topic='t', side=-1)]
    row = dict(positive=[0], negative=[1], topic='t', side=1)
    full, narrow = judgments(row, docs)
    assert full.tolist() == [2, 3] and narrow.tolist() == [2]
    with pytest.raises(ValueError):
        judgments(dict(row, negative=[0]), docs)


def test_private_pair_map_matches_blind_stratified_draws():
    docs = [dict(text=str(i), topic='t', side=1) for i in range(120)]
    row = dict(positive=[119], negative=[8, 9], query='q', topic='t', side=1)
    orders = {k: np.arange(120)[None, :] for k in ROUTES}
    orders['dense'][0, [0, 10]] = [10, 0]
    ranks = rank_map(orders, (1, 120))
    pool, keys, stats = packet([row], docs, ranks)
    assert (pool, keys, stats) == packet([row], docs, ranks)
    assert len(pool) == len(keys) == 5
    assert sum(stats['population'].values()) == 120
    assert stats['population']['dense_only'] == 1
    for item in pool:
        assert set(item) == {'code', 'query', 'document', 'label', 'evidence'}
        assert item['label'] is item['evidence'] is None
        private = keys[item['code']]
        assert int(item['document']) == private['j']
        assert private['probability'] == 1 / stats['population'][private['group']]
    orders['sae'][0, 1] = 0
    with pytest.raises(ValueError):
        rank_map(orders, (1, 120))


def test_no_native_match_is_not_the_same_as_no_reserve():
    rows = [dict(positive=[100], negative=[1])]
    ranks = {k: np.arange(101)[None, :] for k in ROUTES}
    ranks['dense'][0, [0, 100]] = [100, 0]
    q = dict(keys=[[1]], weights=[[1]], wide=[[1, 2]], impact=[[1, 1]])
    d = dict(keys=[[2]] * 101, weights=[[1]] * 101,
             wide=[[2, 3]] * 101, impact=[[1, 1]] * 101)
    result = missing(rows, q, d, ranks)
    assert result['native'] == result['widen_d'] == 0
    assert result['widen_q'] == result['dense_no_native'] == 1
    assert result['dominated_pairs'] == result['pairs'] == 1
