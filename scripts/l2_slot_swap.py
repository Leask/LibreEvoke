"""Actual transfer of a list slot from one judged answer to another."""

from collections import Counter

import numpy as np
from scipy import sparse

from l1_encode import check
from l2_rank_credit import DISCOUNT, explicit, frontier, gains, intersections

SEED = 26901
EPS = 1.e-12
ARMS = ('Oracle', 'Permuted')


def grades(rows, i):
    ids = np.array([j for j, _ in rows], dtype=int)
    y = np.array([g - 1. for _, g in rows])
    check(len(set(ids)) == len(ids) and (y >= 0.).all(), 'Judgments')
    return ids, np.column_stack([y, np.random.default_rng(SEED + i).permutation(y)])


def recall(row, ids, y):
    good = ids[y >= 2.]
    if not len(good):
        return 0.
    if len(row) <= 100:
        return float((row[good] > 0.).mean())
    threshold = np.partition(row, -100)[-100]
    if threshold == 0.:
        return float((row[good] > 0.).mean())
    mass = (100 - (row > threshold).sum()) / (row == threshold).sum()
    return float(((row[good] > threshold) + mass * (row[good] == threshold)).mean())


def board(row, ids, y):
    best = np.sort(y, axis=0)[::-1][:10]
    scale = np.maximum(1., DISCOUNT[:len(best)] @ best)
    selected = np.union1d(frontier(row), ids)
    known = np.searchsorted(selected, ids)
    gain = np.zeros((len(selected), y.shape[1]))
    gain[known] = y
    return row[selected], gain, known, scale


def endpoints(q, complete, row, ids, width):
    donor, receiver = {}, {}
    for loc, j in enumerate(ids):
        keys, rank, values = intersections(q, complete[j:j + 1], width)
        kept = rank <= 96
        check(abs(sum(values[kept], 0.) - row[j]) < 1.e-10, 'Cut reconstruction')
        for t in np.flatnonzero(rank > 32):
            after = kept.copy()
            after[t] = not after[t]
            score = sum(values[after], 0.)
            category = donor if kept[t] else receiver
            category.setdefault(int(keys[t]), []).append((loc, score))
    return donor, receiver


def propose(row, ids, y, endpoints_by_key, stats, audit):
    s, gain, lookup, scale = board(row, ids, y)
    before = gains(s, gain) / scale
    if audit['questions'] < 32:
        np.testing.assert_allclose(before, explicit(row, ids, y) / scale, atol=1.e-12, rtol=0.)
        audit['questions'] += 1
    winners = [None, None]
    donor, receiver = endpoints_by_key
    for key in sorted(donor.keys() & receiver.keys()):
        for a, low in donor[key]:
            for b, high in receiver[key]:
                d, r = int(ids[a]), int(ids[b])
                check(d != r and low < row[d] and high > row[r], 'Transfer direction')
                pref = y[b] > y[a]
                for j in np.flatnonzero(pref):
                    stats[j]['preferred'] += 1
                if row[r] > row[d] or not pref.any():
                    continue
                for j in np.flatnonzero(pref):
                    stats[j]['wrong_or_tied'] += 1
                if high <= low:
                    continue
                i, k = lookup[a], lookup[b]
                s[i], s[k] = low, high
                after = gains(s, gain) / scale
                s[i], s[k] = row[d], row[r]
                if audit['actions'] < 64:
                    full = row.copy()
                    full[d], full[r] = low, high
                    np.testing.assert_allclose(after, explicit(full, ids, y) / scale, atol=1.e-12, rtol=0.)
                    audit['actions'] += 1
                for j in np.flatnonzero(pref):
                    c = stats[j]
                    c['flipped'] += 1
                    diff = float(after[j] - before[j])
                    if diff <= EPS:
                        c['harm' if diff < -EPS else 'flat'] += 1
                        continue
                    c['benefit'] += 1
                    action = (-diff, key, d, r)
                    if winners[j] is None or action < winners[j]:
                        winners[j] = action
    return winners, [before[0], recall(row, ids, y[:, 0])]


def combine(actions):
    accepted, taken = [], set()
    for item in sorted(actions, key=lambda z: (z[0], z[4])):
        _, key, d, r, _ = item
        if (key, d) in taken or (key, r) in taken:
            continue
        accepted.append(item)
        taken.update(((key, d), (key, r)))
    return accepted


def apply(sem, thin, actions):
    if not actions:
        return thin
    _, key, donor, receiver, _ = np.array(actions).T.astype('i8')
    old = np.asarray(thin[donor, key]).ravel()
    new = np.asarray(sem[receiver, key]).ravel()
    check((old > 0.).all() and (new > 0.).all() and not np.asarray(thin[receiver, key]).any(), 'Slots')
    for j, k in zip(donor, key, strict=True):
        a, b = sem.indptr[j:j + 2]
        values, ids = sem.data[a:b], sem.indices[a:b]
        order = np.lexsort((ids, -values))
        check(k in ids[order[32:96]], 'Protected or ineligible')
    transfer = sparse.csr_matrix((np.r_[-old, new], (np.r_[donor, receiver], np.r_[key, key])), shape=sem.shape)
    updated = thin + transfer
    updated.eliminate_zeros()
    check(transfer.nnz == 2 * len(actions) and (updated != thin).nnz == transfer.nnz, 'Duplicate')
    check(updated.has_canonical_format and (updated.data > 0.).all(), 'Index')
    np.testing.assert_array_equal(updated.getnnz(axis=0), thin.getnnz(axis=0))
    np.testing.assert_array_equal(np.asarray(updated[receiver, key]).ravel(), new)
    check(not np.asarray(updated[donor, key]).any(), 'Donor still present')
    return updated


def scan(q, index):
    query = q.astype(float)
    inverted = index.T.tocsr().astype(float)
    for start in range(0, query.shape[0], 16):
        scores = (query[start:start + 16] @ inverted).toarray()
        yield from enumerate(scores, start)


def visits(q, index):
    return q.astype(bool).astype('i8') @ index.getnnz(axis=0).astype('i8')


def paired(values, draws):
    sample = values[draws].mean(axis=1)
    return dict(mean=float(values.mean()), ci=np.quantile(sample, [.025, .975]).tolist(),
                wins=int((values > EPS).sum()), losses=int((values < -EPS).sum()))


def decision(measures, summary):
    rng = np.random.default_rng(SEED)
    n = len(measures['Cut'])
    draws = rng.integers(n, size=(4096, n))
    pairs = {}
    for other in ('Cut', 'Permuted'):
        delta = measures['Oracle'] - measures[other]
        pairs[other] = {k: paired(delta[:, j], draws) for j, k in enumerate(('ndcg', 'recall'))}
    cut, shuffled = pairs['Cut'], pairs['Permuted']
    gates = dict(supply=summary['accepted'] >= 384 and summary['keys'] >= 128 and summary['effective'] >= 128.,
                 improvement=cut['ndcg']['mean'] >= .01 and cut['ndcg']['ci'][0] > 0.,
                 retained=summary['isolated'] > 0. and cut['ndcg']['mean'] >= .8 * summary['isolated'],
                 control=shuffled['ndcg']['mean'] >= .005 and shuffled['ndcg']['ci'][0] > 0.,
                 recall=cut['recall']['ci'][0] >= -.002)
    return pairs, dict(**gates, advance=all(gates.values()))
