"""Account for surrogate changes under paired strict decisions."""

import numpy as np

from l1_encode import check
from l123_bias import balance


def loss(m):
    return np.logaddexp.reduce(m * -1., axis=1, initial=0.)


def account(before, after, groups):
    check(before.shape == after.shape and len(groups) == len(before), 'Shape')
    check(np.isfinite(before).all() and np.isfinite(after).all(), 'Missing margin')
    x, y = before.min(1), after.min(1)
    code = (x > 0.).astype(int) * 2 + (y > 0.)
    delta = loss(before) - loss(after)
    side = ((before > 0.) != (after > 0.)).any(1)
    counts = np.bincount(code, minlength=4)
    check(counts.sum() == len(groups), 'Missing outcome')
    out = dict(n=len(groups), counts=counts.tolist(), sides=int(side.sum()),
               improving=int((delta > 0.).sum()),
               opposed=int(((delta > 0.) & (y <= x)).sum()))
    for name, w in [('component', balance(groups)), ('pooled', np.full(len(groups), 1. / len(groups)))]:
        contribution = np.bincount(code, weights=delta * w, minlength=4)
        check(abs(contribution.sum() - w @ delta) < 1.e-9, 'Decomposition')
        out[name] = dict(loss=float(w @ delta), boundary=float(w @ (y - x)),
                         crossing=float(contribution[1:3].sum()),
                         same_side=float(w @ (delta * ~side)),
                         parts=contribution.tolist())
    return out


def partition(db, paired, scores, scale, mask):
    out = {}
    for name in ('dual', 'agree', 'ordinary'):
        ix = paired['agree'][0] if name == 'agree' else db[name]
        ix = ix[mask[ix[:, 0]]]
        check(mask[ix].all(), 'Crossed fold')

        def oriented(s):
            return (s[ix[:, ::2]] - s[ix[:, 1::2]]) / scale[ix[:, :1]]

        x = oriented(scores['lexical'])
        group = db['group'][ix[:, 0]]
        out[name] = {k: account(x, oriented(scores[k]), group)
                     for k in ('learned', 'shuffle', 'replay')}
    return out
