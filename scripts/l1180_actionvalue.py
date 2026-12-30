"""Learn per-sign action value against doing nothing on existing slots."""

import numpy as np

from l1_encode import check
from l1178_atomcenter import ARMS as PRIOR

NEW = ('joint_value', 'feasible_sign', 'negative_common', 'null_common',
       'late_veto', 'value_reverse')
ARMS = (*PRIOR, *NEW)


def scale(common, raw_norm, direction_norm):
    check((np.asarray(direction_norm) > 0.).all(), 'Missing reference scale')
    return common * (raw_norm / direction_norm)


def select(doc, token, contrast, common, early=True):
    # Token projections are shared by all its postings. Compete both signs
    # once per token before weighting by the mass of each mapped posting.
    check((np.diff(doc.indptr) > 0).all(), 'Empty document')
    value = np.full(len(contrast), -np.inf)
    sign = np.zeros(len(contrast), int)
    safe = np.zeros(len(contrast), bool)
    for s in (1, -1):
        scores = common + s * contrast
        total = scores.sum(axis=1)
        good = (scores > 0.).all(axis=1)
        ok = total > value
        if early:
            ok &= good
        sign[ok] = s
        safe[ok] = good[ok]
        value[ok] = total[ok]
    pos = doc.indptr[:-1]
    weighted = np.where(token >= 0, doc.data * value[token], -np.inf)
    peak = np.maximum.reduceat(weighted, pos)
    win = weighted == np.repeat(peak, np.diff(doc.indptr))
    best = np.minimum.reduceat(np.where(win, np.arange(doc.nnz), doc.nnz), pos)
    ids = token[best]
    return best, sign[ids], peak > 0., safe[ids]


def record(doc, selected, items):
    pos, sign, active, agree = selected
    keep = active[items] & agree[items]
    return np.where(keep, (doc.indices[pos[items]] + 1) * sign[items], 0)


def compare(old, new):
    same = old == new
    both = (old != 0) & (new != 0)
    counts = dict(added=(old == 0) & (new != 0), removed=(old != 0) & (new == 0),
                  retained=both & same, flipped=both & (old == -new),
                  swapped=both & (np.abs(old) != np.abs(new)), idle=(old == 0) & same)
    check(np.all(np.sum(list(counts.values()), axis=0) == 1), 'Action partition')
    return {k: int(v.sum()) for k, v in counts.items()}


def screen(table):
    a = table['dual']['arms']
    gate = {k: bool(np.all(np.array(a['joint_value']) > np.array(a[k]) + 1.e-12))
            for k in a if k != 'joint_value'}
    for task in ('agree', 'ordinary'):
        w = table[task]['arms']
        gate[task] = all(bool((np.asarray(w['joint_value'][0]) + 1.e-12 >= w[k][0]).all())
                         for k in ('lexical', 'live', 'soft'))
    return gate
