"""Full-corpus binary retrieval and simultaneous single-key interventions."""

import numpy as np

from l1_encode import check

TOP = 100
DCG = 1. / np.log2(2. + np.arange(10))
MASS = np.r_[0., np.cumsum(DCG)]


def metric(scores, gold, allowed=None):
    """Per-column tie expectation; absent gold has rank infinity."""
    if scores.ndim == 1:
        scores = scores[:, None]
    check(len(gold) > 0 and np.isfinite(scores).all(), 'Rank inputs')
    out = np.zeros((scores.shape[1], 3))
    for doc in gold:
        pos = doc if allowed is None else allowed.get(doc)
        if pos is None:
            continue
        x = scores[pos]
        greater = (scores > x).sum(axis=0)
        end = greater + (scores == x).sum(axis=0)
        live = (x > 0) / (end - greater)
        out[:, 0] += (MASS[end.clip(max=10)] - MASS[greater.clip(max=10)]) * live
        out[:, 1] += (end.clip(max=TOP) - greater.clip(max=TOP)) * live
        out[:, 2] += (end.clip(1, TOP) - greater.clip(1, TOP)) * live
    out[:, 0] /= MASS[min(10, len(gold))]
    out[:, 1] /= len(gold)
    return out


def columns(d, q, i):
    a, b = q.indptr[i:i + 2]
    x = d[:, q.indices[a:b]].copy()
    check(x.format == 'csc', 'Columns')
    x.data = x.data.astype(float) * np.repeat(q.data[a:b], np.diff(x.indptr))
    return x


def total(x):
    return np.bincount(x.indices, weights=x.data, minlength=x.shape[0]).astype(float)


def interventions(sem, lex, alpha, gold, verify=False):
    s, l = total(sem), total(lex)
    base = s + alpha * l
    maximum = np.zeros(len(base))
    np.maximum.at(maximum, sem.indices, sem.data)
    np.maximum.at(maximum, lex.indices, alpha * lex.data)
    # Every deletion leaves at least these scores. Keep all ties at the cut.
    lower = base - maximum
    cut = np.partition(lower, -TOP)[-TOP] if len(base) >= TOP else 0.
    tol = np.finfo(float).eps * (1 + float(base.max())) * 64
    ids = np.flatnonzero((base > 0.) & (base >= cut - tol))
    check(ids.size > 0, 'No matches')
    lookup = {int(d): i for i, d in enumerate(ids)}
    delete_s = (s[ids, None] - sem[ids, :].toarray()) + alpha * l[ids, None]
    delete_l = s[ids, None] + alpha * (l[ids, None] - lex[ids, :].toarray())
    trials = np.column_stack((base[ids], delete_s, delete_l))
    result = metric(trials, gold, lookup)
    if verify:
        # Sum remaining columns from scratch and compare against all documents.
        def replay(x, omit):
            acc = np.zeros(x.shape[0])
            for j in range(x.shape[1]):
                if j != omit:
                    p = slice(x.indptr[j], x.indptr[j + 1])
                    acc[x.indices[p]] += x.data[p]
            return acc
        for j in range(-1, trials.shape[1] - 1):
            direct = replay(sem, j) + alpha * replay(lex, j - sem.shape[1])
            np.testing.assert_allclose(trials[:, j + 1], direct[ids], rtol=1.e-12, atol=1.e-14)
            np.testing.assert_allclose(result[j + 1], metric(direct, gold)[0], rtol=0., atol=1.e-12)
    return result[0], result[0, :2] - result[1:, :2], len(ids)


def scale(q, d, fit):
    # RMS over ten ranks per fit question, including any uncovered slots.
    power = 0.
    for start in range(0, len(fit), 32):
        scores = (q[fit[start:start + 32]].astype(float) @ d.T).toarray()
        top = np.partition(scores, -10, axis=1)[:, -10:]
        power += np.square(top).sum()
    check(power > 0, 'No signal')
    return float(np.sqrt(power / (10 * len(fit))))


def gate(scores, lengths, changes):
    enough = int((scores[:, 0] < 1. - 1.e-10).sum())
    competing = int((scores[:, 2] > 0).sum())
    offsets = np.r_[0, lengths.cumsum()[:-1]]
    wins = int((np.maximum.reduceat(changes[:, 0], offsets) > 1.e-8).sum())
    losses = int((np.minimum.reduceat(changes[:, 0], offsets) < -1.e-8).sum())
    changed = int((np.maximum.reduceat(abs(changes[:, 0]), offsets) > 1.e-8).sum())
    return dict(nonperfect=enough, competing=competing, changed=changed, keep_better=wins,
                remove_better=losses, passed=bool(min(enough, competing) >= 256
                                                 and changed >= 128 and min(wins, losses) >= 32))
