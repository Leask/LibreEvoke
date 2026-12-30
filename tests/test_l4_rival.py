import numpy as np

from l4_rank_burden import decompose
from l4_rival import attribute, categories, composition, displacement


def test_complete_partition_and_opposite_only_crossing():
    docs = [dict(topic='a', side=1)] * 3 + [dict(topic='a', side=-1)]
    docs += [dict(topic='b', side=1)] * 8
    row = dict(topic='a', side=1, positive=[0], negative=[1])
    groups = categories(row, docs)
    first = np.array([1, 2, 3, 0, *range(4, 12)])
    second = np.array([0, 2, 3, 1, *range(4, 12)])
    assert composition(first[None], [row], [groups]) == dict(
        positive=1, low=1, same=1, opposite=1, outside=6)
    parts = attribute(*(displacement(x, row, groups) for x in (first, second)))
    assert np.allclose(parts[[0, 1, 3]], 0)
    assert np.isclose(parts[2, 0], 1 / np.log2(3) - 1)


def test_group_order_preserves_both_cutoffs_and_symmetry():
    rng = np.random.default_rng(23)
    groups = [list(range(a, a + 30)) for a in (10, 40, 70, 100)]
    row = dict(positive=list(range(10)), negative=groups[0])
    for _ in range(8):
        left, right = rng.permutation(130), rng.permutation(130)
        a, b = (displacement(x, row, groups) for x in (left, right))
        ref = decompose(left, right, row)
        parts = attribute(a, b)
        assert np.allclose(parts, -attribute(b, a))
        assert np.allclose(parts[0], ref[2:4])
        assert np.allclose(parts[1:].sum(0), ref[4:6])
        assert np.allclose(parts.sum(0), ref[:2])
