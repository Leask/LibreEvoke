"""L4.20: exhaustive isolated replacements against the original S index."""

from pathlib import Path
import sys

import numpy as np

from l4_abstain import read, split
from l4_axis_fit import SEEDS
from l4_kp_eval import measure
from l4_ladder import load, prefix
from l4_ladder_readout import top
from l4_prior_bank import walk
from l4_prior_final import sources
from l4_prior_labels import queries, read_rows
from l4_run import check, save


PANELS = 'fabc'
EPS = 1e-12
ROLES = ('own', 'opposite', 'unknown')


def inputs(name, pin):
    _, record = walk(name, pin, 'j59')
    latest, _, bank, unit = sources(*record['source'])
    return load(bank, 'docs'), unit, bank, latest


def panel(bank, latest, label):
    folder, stem = (latest, 'next') if label == 'c' else (bank, label)
    rows = read_rows(folder, stem) * 2
    batch = queries(folder, [stem])
    use = np.arange(len(rows)) % 3 != 2
    q = {k: np.vstack([t[k] for t in batch])[use] for k in batch[0]}
    return [r for r, ok in zip(rows, use, strict=True) if ok], q


def replay(q, t, seed, unit, slots, masked=False):
    code = top(t[str(seed)], slots)
    if masked:
        code[~t[f'E{seed}']] = 0
    delta, visits, size = read(prefix(q, 32), prefix(t, 96), q[str(seed)],
                               code, unit)
    check(size == 3 * np.count_nonzero(code.any(1)), 'Posting budget')
    return q['base'] + delta, visits


def legal(c, slots):
    mask = c != 0
    np.put_along_axis(mask, slots, False, 1)
    return np.broadcast_to(mask[:, None], (len(c), 3, c.shape[1]))


def effects(row, s, doc, new):
    """Exact changes for many single-document edits on one ranked list.

    Each OTHER positive moves at most one position. Reinsert the changed
    positive itself using its distinct possible scores, excluding itself.
    """
    pos, neg = (np.asarray(row[k], dtype=int) for k in ('positive', 'negative'))
    rank = np.argsort(-s, kind='stable').argsort() + 1
    axis = np.arange(len(s))
    discount = np.zeros(len(s) + 2)
    cutoff = min(10, len(s))
    discount[1:cutoff + 1] = 1 / np.log2(2 + np.arange(cutoff))
    gain = np.zeros(len(doc))
    recall = np.zeros(len(doc), int)
    exits = np.zeros(len(doc), int)
    loss = np.zeros(len(doc), int)
    opponent = np.isin(doc, neg)
    for p in pos:
        r = rank[p]
        own = doc == p
        ahead = (new > s[p]) | ((new == s[p]) & (doc < p))
        after = r + ahead.astype(int) - (rank[doc] < r)
        loss += opponent & (s[doc] < s[p]) & (new >= s[p])
        if own.any():
            levels, idx = np.unique(new[own], return_inverse=True)
            z = levels[:, None]
            higher = (s > z) | ((s == z) & (axis < p))
            higher[:, p] = False
            after[own] = 1 + higher.sum(1)[idx]
            loss[own] = ((s[neg] < s[p]) & (s[neg] >= z)).sum(1)[idx]
        gain += discount[after] - discount[r]
        recall += (after <= 100).astype(int) - int(r <= 100)
        exits += (r <= 100) & (after > 100)
    gain /= discount[1:1 + min(len(pos), 10)].sum()
    return gain, recall / len(pos), exits, loss


def matches(q, t, seed):
    c = t[str(seed)]
    signed = t['keys'].astype(int) + 32768 * (c < 0)
    return split(prefix(q, 32), q[str(seed)]), signed, np.abs(c.astype(float))


def enumerate_one(rows, q, t, seed, unit):
    slots, c = t[f'S{seed}'], t[str(seed)]
    mask = legal(c, slots)
    m = {k: np.zeros(mask.shape) for k in (*ROLES, 'recall')}
    for k in ('exits', 'loss', 'visits'):
        m[k] = np.zeros(mask.shape, np.int32)
    scores, work = replay(q, t, seed, unit, slots)
    query, signed, amp = matches(q, t, seed)
    for i, row in enumerate(rows):
        h = query.getrow(i).toarray().ravel()[signed] * amp
        old = np.take_along_axis(h, slots, axis=1)
        s = q['base'][i] + old.sum(1) * (unit / 127.)
        check(np.array_equal(s, scores[i]) and np.count_nonzero(old) == work[i],
              'Reference vs sparse S')
        active = np.flatnonzero(h.any(1))
        local, k, a = np.nonzero(mask[active] &
                                 (h[active, None, :] != old[active, :, None]))
        d = active[local]
        next_sum = old[d, (k+1) % 3] + old[d, (k+2) % 3] + h[d, a]
        new = q['base'][i, d] + next_sum * (unit / 127.)
        g, r, exits, loss = effects(row, s, d, new)
        own, opp = (np.isin(d, row[key]) for key in ('positive', 'negative'))
        # Each (d,k,a) appears at most once per request.
        ix = d, k, a
        for field, role in zip(ROLES, (own, opp, ~(own | opp)), strict=True):
            m[field][ix] += g * role
        m['recall'][ix] += r
        m['exits'][ix] += exits
        m['loss'][ix] += loss
        m['visits'][ix] += (h[d, a] > 0).astype(int) - (old[d, k] > 0)
    return m, scores, work


def main(out, name, pin):
    t, unit, bank, latest = inputs(name, pin)
    results, seen = {}, set()
    for label in PANELS:
        rows, q = panel(bank, latest, label)
        families = {r['group'] for r in rows}
        check(not seen & families and len(rows) == 4 * len(families), 'Split')
        seen.update(families)
        for seed in SEEDS:
            m, scores, work = enumerate_one(rows, q, t, seed, unit)
            net = sum(m[k] for k in ROLES)
            slots = t[f'S{seed}']
            d, k, a = np.unravel_index(net.argmax(), net.shape)
            alt = slots.copy()
            alt[d, k] = a
            new, visits = replay(q, t, seed, unit, alt)
            base = measure(scores, rows)[:, :2]
            gain = (measure(new, rows)[:, :2] - base).sum(0)
            check(net.max() > EPS and np.allclose(
                gain, [net.max(), m['recall'][d, k, a]], rtol=0, atol=EPS)
                and (visits - work).sum() == m['visits'][d, k, a],
                'Best swap vs full sparse replay')
            results[f'{label}{seed}'] = dict(
                requests=len(rows), legal=int(legal(t[str(seed)], slots).sum()),
                S=base.mean(0).tolist(), visits=int(work.sum()),
                positive=int((net > EPS).sum()), negative=int((net < -EPS).sum()),
                own=int((m['own'] > EPS).sum()), best=float(net.max()/len(rows)))
            np.savez(out / f'{label}{seed}.npz', **m)
            print(label, seed, results[f'{label}{seed}'], flush=True)
    check(len(seen) == 143, 'Only exposed families')
    save(out / 'summary.json', dict(source=[name, pin], panels=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
