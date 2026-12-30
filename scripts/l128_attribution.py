"""Exact decomposition of matched semantic mass removed on each corner."""

from itertools import permutations

import numpy as np

from l1_encode import check
from l123_bias import balance
from l111_eval import interval


def dissect(q, d, x, y, edge, hits, bank, total):
    keys = np.array([v[0] for v in bank])
    rows, slots = hits[np.isin(hits[:, 1], keys)].T
    rule = np.searchsorted(keys, slots)
    i, j, a, b = edge[rows].T

    def bit(feature, pos, idx):
        vec = np.array([v[pos] for v in bank])
        cut = np.array([v[pos + 1] for v in bank])
        return np.einsum('ij,ij->i', feature[idx], vec[rule]) > cut[rule]

    def impact(matrix, idx):
        return np.asarray(matrix[idx, slots], dtype=float).ravel()

    left, right = bit(x, 1, i), bit(x, 1, j)
    first, last = bit(y, 3, a), bit(y, 3, b)
    qi, qj, da, db = impact(q, i), impact(q, j), impact(d, a), impact(d, b)
    loss = np.column_stack([qi * da * (left != first), qi * db * (left != last),
                            qj * db * (right != last), qj * da * (right != first)])
    both = (left != right) & (first != last)
    terms = np.zeros((3, len(edge), 4))
    np.add.at(terms[0], rows[both], loss[both])
    np.add.at(terms[1], rows[~both], loss[~both])
    terms[2] = total - terms[0] - terms[1]
    check(terms.min() >= -1.e-14, 'Negative residual')
    check(np.allclose(terms.sum(0), total, rtol=0., atol=1.e-14), 'Lost mass')
    return terms


def subsets(semantic, bm, terms):
    win = {}
    for mask in range(8):
        score = semantic.copy()
        for i in range(3):
            if mask & (1 << i):
                score -= terms[i]
        score += bm
        win[mask] = (score[:, ::2] > score[:, 1::2]).all(1).astype(float)
    return win


def shapley(win):
    out = np.zeros((3, len(win[0])))
    for order in permutations(range(3)):
        mask = 0
        for j in order:
            new = mask | (1 << j)
            out[j] += (win[new] - win[mask]) / 6.
            mask = new
    check(np.allclose(out.sum(0), win[7] - win[0]), 'Nonadditive accounting')
    return out


def summarize(win, group):
    effects = shapley(win)
    weight = balance(group)
    return dict(pooled=effects.mean(1).tolist(), macro=(effects @ weight).tolist(),
                net=[int(x.sum() - win[0].sum()) for x in win.values()],
                changes=[float(weight @ (x - win[0])) for x in win.values()])


def paired(delta, group, links):
    keys, ix, count = np.unique(group, return_inverse=True, return_counts=True)
    change = np.bincount(ix, delta) / count
    _, ix, count = np.unique(links[keys], return_inverse=True, return_counts=True)
    return dict(component=interval(change), linked=interval(np.bincount(ix, change) / count))
