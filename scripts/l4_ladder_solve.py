"""L4.18: signed magnitudes, exact common triples, and guard constraints."""

import numpy as np

from l4_run import check


def triple(scores, gap, live, guards=None, limit=None):
    """Return one feasible triple, never three independent per-row optima."""
    check(scores.shape == (2, len(live)) and gap.shape == (2,) and
          (gap > 0).all() and (scores >= 0).all(), 'Invalid target')
    if limit is None:
        limit = np.empty(0)
        guards = np.empty((0, len(live)))
    check(guards.shape == (len(limit), len(live)) and (guards >= 0).all()
          and (limit >= 0).all(), 'Invalid guard')
    # Nonnegative effects: one illegal key disqualifies every triple using it.
    ok = live & (guards <= limit[:, None]).all(0)
    use = ok & scores.any(0)
    if ok.sum() < 3 or not use.any():
        return None
    if (np.sort(scores[:, use])[:, -3:].sum(1) < gap).any():
        return None

    # Every solution needs a useful key. Two inert fillers dominate any
    # other pair of non-useful fillers; otherwise keep all candidates.
    inert = np.flatnonzero(ok & ~use & ~guards.any(0))
    other = inert[:2] if len(inert) >= 2 else np.flatnonzero(ok & ~use)
    ids = np.r_[np.flatnonzero(use), other]
    s = scores[:, ids]
    for a in range(min(int(use.sum()), len(ids) - 2)):
        for b in range(a + 1, len(ids) - 1):
            left = s[:, a] + s[:, b]
            feasible = (left[:, None] + s[:, b + 1:] >= gap[:, None]).all(0)
            if not feasible.any():
                continue
            last = ids[b + 1:][feasible]
            pair = guards[:, ids[a]] + guards[:, ids[b]]
            candidates = last[(pair[:, None] + guards[:, last] <= limit[:, None]).all(0)]
            if len(candidates):
                return np.array([ids[a], ids[b], candidates[0]])
    return None


def ablate(raw, c, gap):
    """Compare unit/free-sign envelopes only where a nonzero code exists."""
    same = raw * c > 0
    scale = np.abs(c.astype(float)) / 127.
    absolute = np.abs(raw)
    values = dict(unsigned=absolute * scale, aligned=same,
                  query_full=same * scale, doc_full=same * absolute,
                  actual=same * absolute * scale)
    return {k: bool((a.sum(1) >= gap).all()) for k, a in values.items()}


def cohort(problems):
    limit, target = [np.stack(z) for z in zip(*problems, strict=True)]
    check(len(target) == 2 and ((target > 0).sum(1) <= 1).all(),
          'Repeated owner')
    docs = np.flatnonzero(target.any(1).all(0))
    owners = target[:, :, docs].argmax(1)
    check(len(docs) and np.array_equal(owners[0], owners[1]) and
          not (owners[0] % 3 == 2).any(), 'Wrong dual cohort')
    i = owners[0]
    gap = target[:, i, docs].T
    return limit.reshape(-1, len(limit[0, 0])), docs, i, gap
