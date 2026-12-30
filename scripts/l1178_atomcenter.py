"""Remove token response shared by TRAIN instances of the same slot ID."""

import numpy as np

from l1_encode import check
from l1173_sloteffect import ARMS as PRIOR

NEW = ('conditioned', 'adjoint_only', 'subtract_only', 'sign_inverse', 'null_center')
ARMS = (*PRIOR, *NEW)


def reference(doc, token, owner, train):
    ix = np.flatnonzero((token >= 0) & train[owner[token]])
    ids = token[ix]
    atom = doc.indices[ix]
    size = np.bincount(atom, minlength=doc.shape[1])
    return ids, atom, size


def aggregate(ids, atom, size, states):
    avg = np.empty((len(size), states.shape[1]))
    for k, column in enumerate(states.T):
        total = np.bincount(atom, column[ids], minlength=len(size))
        avg[:, k] = total / size.clip(min=1)
    return avg


def adjoint(doc, token, owner, ref, pos, contrast, weight, baseline):
    ids, atom, size = ref
    mapped = token >= 0
    base = np.bincount(owner[token[mapped]], doc.data[mapped], minlength=doc.shape[0])
    keep = mapped[pos]
    use = pos[keep]
    p = doc.data[use] / base[owner[token[use]]]
    mass = p[:, None] * contrast[keep]
    corrected = baseline.copy()
    for j, col in enumerate(mass.T):
        total = np.bincount(doc.indices[use], col, minlength=len(size))
        mean = total / size.clip(min=1)
        adjust = np.bincount(ids, mean[atom], minlength=len(owner))
        # Transpose of document centering on a token-level supervision.
        avg = np.bincount(owner, adjust, minlength=doc.shape[0])
        corrected[:, j] -= adjust - weight * avg[owner]
    return corrected


def select(doc, token, states, avg):
    check((np.diff(doc.indptr) > 0).all(), 'Empty document')
    best = np.empty(doc.shape[0], int)
    sign = np.empty(doc.shape[0], int)
    active = np.empty(doc.shape[0], bool)
    agree = np.empty(doc.shape[0], bool)
    for i in range(0, doc.shape[0], 512):
        j = min(doc.shape[0], i + 512)
        start = doc.indptr[i:j + 1]
        sl = slice(start[0], start[-1])
        values = states[token[sl]] - avg[doc.indices[sl]]
        value = doc.data[sl] * np.abs(values.sum(1))
        value[token[sl] < 0] = -1.
        local = start[:-1] - start[0]
        peak = np.maximum.reduceat(value, local)
        win = value == np.repeat(peak, np.diff(start))
        pick = np.minimum.reduceat(np.where(win, np.arange(len(win)), len(win)), local)
        r = values[pick]
        s = np.sign(r.sum(1)).astype(int)
        best[i:j] = start[0] + pick
        sign[i:j] = s
        active[i:j] = peak > 0.
        agree[i:j] = (s[:, None] * r > 0.).all(1)
    return best, sign, active, agree


def tail(db, take, before, after):
    rows = db['ordinary']
    a, b = rows[take[rows[:, 0]]].T
    change = (after[a] > after[b]).astype(int) - (before[a] > before[b])
    _, group = np.unique(db['links'][db['group'][a]], return_inverse=True)
    raw = np.bincount(group, change)
    return dict(won=int((change > 0).sum()), lost=int((change < 0).sum()),
                worst=int(raw.min()), best=int(raw.max()), positive=int((raw > 0).sum()),
                negative=int((raw < 0).sum()))


def screen(table):
    a = table['dual']['arms']
    gate = {k: bool(np.all(np.array(a['conditioned']) > np.array(a[k]) + 1.e-12))
            for k in a if k != 'conditioned'}
    for task in ('agree', 'ordinary'):
        w = table[task]['arms']
        gate[task] = all(bool((np.asarray(w['conditioned'][0]) + 1.e-12 >= w[k][0]).all())
                         for k in ('lexical', 'live', 'soft'))
    return gate
