"""Strict comparison replay at two zero points."""

import numpy as np
from scipy import sparse

from l1_encode import check


def restore(cache, q, ids):
    check(np.array_equal(cache['ids'], ids), 'Identity drift')
    check(np.array_equal(cache['ptr'], q.indptr) and np.array_equal(cache['col'], q.indices),
          'Posting path changed')
    v = cache['values']
    check(np.isfinite(v).all() and (v > 0.).all() and np.array_equal(v.astype('e'), v), 'FP16')
    return sparse.csr_matrix((v, q.indices, q.indptr), shape=q.shape)


def changes(old, new, rows):
    def signed(s):
        margin = s[rows[:, ::2]] - s[rows[:, 1::2]]
        check(np.isfinite(margin).all(), 'Nonfinite')
        return np.sign(margin).astype(int)

    before, after = signed(old), signed(new)
    gain = (after > 0).all(1)
    prior = (before > 0).all(1)
    lose = (after < 0).all(1)
    lost = (before < 0).all(1)
    matrix = np.bincount((3 * (before + 1) + after + 1).ravel(), minlength=9)
    return dict(gain=int((gain & ~prior).sum()), drop=int((prior & ~gain).sum()),
                losses_added=int((lose & ~lost).sum()), losses_removed=int((lost & ~lose).sum()),
                changed=int((before != after).any(1).sum()), n=len(rows),
                signs=matrix.reshape(3, 3).tolist())


def verify(p, t):
    check(t['n'] == p['n'], 'Rank count')
    old, new = (t['arms'][name] for name in ('soft', 'live'))
    wins = p['gain'] - p['drop']
    net = wins - p['losses_added'] + p['losses_removed']
    check(new[0][0] - old[0][0] == wins and new[1][0] - old[1][0] == net, 'Strict rank')


def compare(db, paired, scores, mask, table):
    rows = dict(ordinary=db['ordinary'], dual=db['dual'], agree=paired['agree'][0])
    out = {}
    for name, ix in rows.items():
        active = ix[mask[ix[:, 0]]]
        check(mask[active].all(), 'Mixed role')
        out[name] = changes(scores['soft'], scores['live'], active)
        verify(out[name], table[name])
    return out
