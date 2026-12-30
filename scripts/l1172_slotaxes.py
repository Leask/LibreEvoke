"""One-axis permutations and joint interactions on frozen FIT scores."""

import numpy as np

from l1_encode import check
from l127_router import match
from l1169_slotbounds import inward
from l1171_slotchoice import corpus, features, predict

DRAWS = 31
SEED = 117201
AXES = ('gate', 'rank', 'sign')
FIELDS = ('single', 'joint', 'net', 'conflict', 'synergy', 'interaction', 'broken')
NAMES = ('count', 'linked')


def weights(group, links, mask):
    ids, c, n = np.unique(group[mask], return_inverse=True, return_counts=True)
    _, j, size = np.unique(links[ids], return_inverse=True, return_counts=True)
    w = np.zeros((len(group), 2))
    w[mask, 0] = 1.
    w[mask, 1] = 1. / (len(size) * size[j[c]] * n[c])
    check(np.isclose(w[:, 1].sum(), 1.), 'Linked normalization')
    return w


def restore(doc, q, keys, take, record):
    freq = corpus(doc, q, keys[~take])
    ids = np.unique(keys[take, 1])
    beta, norm = (np.asarray(record[k]) for k in ('beta', 'norm'))
    picks, atoms, values = [], [], []
    for i in range(0, len(ids), 512):
        block, atom, value, _ = features(doc, ids[i:i + 512], freq, norm)
        picks.append(predict(block, beta))
        atoms.append(atom)
        values.append(value)
    policy = tuple(np.concatenate(v) for v in zip(*picks))
    width = np.diff(doc.indptr)[ids].astype(np.int64)
    start = np.cumsum(width) - width
    return ids, width, (start, np.concatenate(atoms), np.concatenate(values)), policy


def strata(width, eligible):
    ids = np.flatnonzero(eligible)
    order = ids[np.argsort(width[ids], kind='stable')]
    return [x for x in np.split(order, np.flatnonzero(np.diff(width[order])) + 1) if len(x) > 1]


def permute(policy, ix, groups, rng):
    out = list(policy)
    v = out[ix] = policy[ix].copy()
    for g in groups:
        v[g] = policy[ix][rng.permutation(g)]
    return tuple(out)


def rescore(q, queries, local, semantic, lex, slots, policy):
    start, atom, values = slots
    rank, sign, gate = policy
    pos = start + rank
    old = values[pos]
    shift = inward(old, np.inf, sign) * sign * gate
    query = np.asarray(q[queries, atom[pos[local]]]).ravel().astype(float)
    return lex + (semantic + query * shift[local])


def decomposition(before, after):
    # The same document occurs in columns 0,3 and its opponent in 1,2.
    masks = np.array([[0, 0, 0, 0], [1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 1, 1]], bool)
    table = np.where(masks[:, None], after, before)
    gap = table[:, :, ::2] - table[:, :, 1::2]
    win = (gap > 0.).all(2)
    net = win.astype(int) - (gap < 0.).all(2)
    old, a, b, now = win.astype(int)
    single = (a + b) / 2. - old
    conflict = (now == 0) & ((a + b) > 0)
    synergy = (now == 1) & ((a + b) == 0)
    broken = ((gap[0] > 0.) & (gap[3] <= 0.)).sum(1)
    return np.c_[single, now - old, net[3] - net[0], conflict, synergy, now - a - b + old, broken]


def replay(q, doc, keys, take, rows, lex, record, scores, fold, wt):
    ids, width, slots, policy = restore(doc, q, keys, take, record)
    check(take[rows].all(), 'Mixed holdouts')
    check(np.array_equal(keys[rows, 1], keys[rows[:, ::-1], 1]), 'Pair layout')
    used, inv = np.unique(rows, return_inverse=True)
    inv = inv.reshape(rows.shape)
    semantic = match(q, doc, keys[used])
    qa, da = keys[used].T
    local = np.searchsorted(ids, da)
    zero = lex[used] + semantic
    check(np.array_equal(zero, scores['live'][used]), 'Live')

    def actual(pred):
        return rescore(q, qa, local, semantic, lex[used], slots, pred)

    def metrics(value):
        return wt.T @ decomposition(zero[inv], value[inv])

    rank, sign, gate = policy
    value = actual(policy)
    forced = actual((rank, sign, np.ones_like(gate)))
    for x, arm in ((value, 'choice'), (forced, 'forced_choice')):
        check(np.allclose(x, scores[arm][used], atol=1.e-13, rtol=0.), 'Direct score')
        check(np.array_equal(metrics(x), metrics(scores[arm][used])), 'Counterfactual replay')
        prev = scores[arm][used]
        check(np.array_equal(np.sign(x[inv[:, ::2]] - x[inv[:, 1::2]]),
                             np.sign(prev[inv[:, ::2]] - prev[inv[:, 1::2]])), 'Margin')
    data = {'chosen': metrics(value)}
    stats = dict(items=len(ids), moves=int(gate.sum()), up=int((gate & (sign > 0)).sum()))
    for name, ix in zip(AXES, [2, 0, 1]):
        groups = strata(width, gate if ix != 2 else np.ones_like(gate))
        rng = np.random.default_rng(SEED + 10 * fold + ix)
        draws = []
        changed = 0
        for _ in range(DRAWS):
            new = permute(policy, ix, groups, rng)
            check(new[2].sum() == gate.sum(), 'Budget')
            changed += int((new[ix] != policy[ix]).sum())
            draws.append(metrics(actual(new)))
        stats[name] = changed / DRAWS
        data[name] = np.stack(draws)
    return stats, data


def summarize(total):
    obs = total['chosen']
    bounds = {k: np.quantile(total[k], .95, axis=0) for k in AXES}
    passed = {name: {k: bool((obs[:, j] > bounds[k][:, j] + 1.e-12).all()) for k in AXES}
              for j, name in enumerate(FIELDS[:2])}
    return dict(actual=obs.tolist(), p95={k: x.tolist() for k, x in bounds.items()},
                passed=passed, positive=bool((obs[:, 0] > 1.e-12).all()))
