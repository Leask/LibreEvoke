"""Same-query anchor construction with disjoint document-family roles."""

import numpy as np

from l1_encode import check

SEED = 13201
ARMS = ('learned', 'student', 'uniform', 'all')


def project(docs, idx, slot):
    view = docs[idx[:, None], slot]
    if hasattr(view, 'toarray'):
        view = view.toarray()
    return np.asarray(view, dtype=float)


def roles(family, dual, ordinary):
    used = np.unique(family[dual])
    keys, ix = np.unique(family, return_inverse=True)
    role = np.random.default_rng(SEED).choice([1, 2], len(keys), p=[.75, .25])
    role[np.isin(keys, used)] = 0
    sides = role[ix[ordinary]]
    support, held = [(sides == k).all(1) for k in (1, 2)]
    check(not np.intersect1d(family[ordinary[support]], family[ordinary[held]]).size,
          'Crossing families')
    return support, held


def anchors(pairs, teacher, student):
    """Every eligible winner has exactly one matched loser per arm."""
    pairs = np.unique(pairs, axis=0)
    pos, neg = pairs.T
    check((pos != neg).all(), 'Self judgment')
    preferred, start, n = np.unique(pos, return_index=True, return_counts=True)
    eligible = n >= 2
    check(eligible.any(), 'No competing negatives')
    rng = np.random.default_rng(SEED + 1)
    ties = rng.random(len(pairs))

    def hard(v):
        order = np.lexsort((ties, -v[neg], pos))
        return neg[order[start[eligible]]]

    draw = start + rng.integers(n)
    return preferred[eligible], dict(learned=hard(teacher), student=hard(student),
                                     uniform=neg[draw[eligible]]), (neg, start, n, eligible)


def directions(pairs, teacher, student, query, x, count):
    pos, selected, full = anchors(pairs, teacher, student)
    neg, start, n, eligible = full
    owners = query[pos]
    check((query[pairs[:, 0]] == query[pairs[:, 1]]).all(), 'Wrong query')
    totals = np.bincount(owners, minlength=count)
    out = {}
    for name in ARMS:
        vec = np.zeros((count, x.shape[1]))
        if name == 'all':
            loser = (np.add.reduceat(x[neg], start, axis=0) / n[:, None])[eligible]
        else:
            loser = x[selected[name]]
        np.add.at(vec, owners, x[pos] - loser)
        out[name] = vec / np.maximum(1, totals[:, None])
    used = np.logical_and.reduce([np.ptp(v, axis=1) > 0. for v in out.values()])
    rng = np.random.default_rng(SEED + 2)
    out['inverse'] = -out['learned']
    out['random'] = rng.standard_normal(out['learned'].shape)
    stats = dict(winners=len(pos), eligible=int((totals > 0).sum()), moved=int(used.sum()),
                 agreement={k: int((selected['learned'] == selected[k]).sum())
                            for k in ('student', 'uniform')})
    return out, used, stats
