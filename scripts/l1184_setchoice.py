"""Conditional slot prediction for jointly substitutable action sets."""

import numpy as np
from scipy.optimize import minimize

from l1_encode import check
from l127_router import match
from l1169_slotbounds import capacity, guards, inward, lookup
from l1170_slotpack import edit, pack, plans
from l1171_slotchoice import REG, features
from l1173_sloteffect import normalize
from l1181_tokenreach import slots
from l1182_eligible import ARMS as PRIOR
from l1183_substitute import alternatives

NEW = ('set_value', 'single', 'uniform_set', 'random_set')
ARMS = (*PRIOR, *NEW)
SEED = 118401


def training_sets(q, doc, keys, take, scores, tasks, peak, ref):
    view = lookup(q, doc, keys, take)
    cap = capacity(view, guards(tasks, scores))
    entries = plans(keys, tasks['dual'], scores, view, cap)['fixed']
    items, atoms = np.array([x[0][:2] for x in entries]).T
    keep = peak[slots(doc, items, atoms)]
    entries = [x for x, ok in zip(entries, keep) if ok]
    moves, cert = pack(entries)
    _, safe, _ = alternatives(entries, moves, cert)
    check(len(moves) == ref['moves'] and len(cert) == ref['certified'], 'Assignment')
    check(sum(map(len, safe.values())) == ref['intersection'], 'Coverage')
    d, atom, sign = np.array([a[:3] for a in sorted(moves)]).T
    check(all(all(a[2] == s for a in safe[i]) for i, s in zip(d, sign)), 'Sign ambiguity')
    return d, sign, atom, safe


def design(doc, peak, token, h, items, freq, norm=None):
    check(len(items) > 0, 'Empty assignment')
    sub = doc[items].copy()
    loc = np.arange(sub.nnz) - np.repeat(sub.indptr[:-1] - doc.indptr[items], np.diff(sub.indptr))
    sub.data[~peak[loc]] = 0.
    sub.eliminate_zeros()
    block, atom, _, norm = features(sub, np.arange(len(items)), freq, norm)
    x, start, row, width = block
    pos = slots(doc, items[row], atom)
    check(peak[pos].all(), 'Token mapping')
    state = normalize(h[token[pos]])
    return (np.c_[x, state], start, row, width), atom, norm


def labels(block, ids, atom, original, safe, seed):
    _, start, row, width = block
    single = atom == original[row]
    valid = np.zeros_like(single)
    random = np.zeros_like(single)
    rng = np.random.default_rng(seed)
    for i, d in enumerate(ids):
        sl = slice(start[i], start[i] + width[i])
        wanted = [a[1] for a in safe[d]]
        valid[sl] = np.isin(atom[sl], wanted)
        check(valid[sl].sum() == len(wanted), 'Missing label')
        random[sl] = rng.permutation(valid[sl])
    check(valid[single].all() and np.all(np.add.reduceat(single, start) == 1), 'Lost original')
    return dict(set_value=valid, single=single, uniform_set=valid, random_set=random)


def objective(beta, block, mask, uniform, count):
    x, start, row, _ = block
    z = x @ beta

    def distribution(y):
        peak = np.maximum.reduceat(y, start)
        mass = np.exp(y - peak[row])
        size = np.add.reduceat(mass, start)
        return peak + np.log(size), mass / size[row]

    total, prediction = distribution(z)
    if uniform:
        target = mask / np.add.reduceat(mask, start)[row]
        positive = np.add.reduceat(target * z, start)
    else:
        positive, target = distribution(np.where(mask, z, -np.inf))
    grad = (prediction - target) @ x / count
    return (total - positive).sum() / count + .5 * REG * (beta @ beta), grad + REG * beta


def train(block, sign, mask, uniform):
    x, _, row, width = block
    beta = np.zeros((x.shape[1], 2))
    steps = []
    for k in (0, 1):
        use = (sign < 0) == k
        check(use.any(), 'Missing sign')
        w = width[use]
        start = w.cumsum() - w
        part = (x[use[row]], start, np.repeat(np.arange(len(w)), w), w)
        result = minimize(objective, beta[:, k], args=(part, mask[use[row]], uniform, len(sign)),
                          method='L-BFGS-B', jac=True, options=dict(gtol=1.e-7, ftol=1.e-12, maxiter=120))
        check(result.success and np.isfinite(result.x).all(), str(result.message))
        beta[:, k] = result.x
        steps.append(int(result.nit))
    return beta, steps


def predict(block, sign, beta):
    x, start, row, _ = block
    z = (x @ beta)[np.arange(len(row)), (sign[row] < 0).astype(int)]
    best = np.maximum.reduceat(z, start)
    return np.minimum.reduceat(np.where(z == best[row], np.arange(len(row)), len(row)), start)


def rescore(doc, q, keys, lex, mask, items, atom, sign):
    old = doc.data[slots(doc, items, atom)].astype(float)
    step = sign * inward(old, np.inf, sign)
    mat = edit(doc, list(zip(items, atom, sign, step)))
    return lex[mask] + match(q, mat, keys[mask])


def changes(rows, before, after):
    a, b = rows[:, ::2], rows[:, 1::2]
    x = (before[a] > before[b]).all(1)
    y = (after[a] > after[b]).all(1)
    return dict(won=int((~x & y).sum()), lost=int((x & ~y).sum()))


def screen(table):
    a = table['dual']['arms']
    gate = {k: bool(np.all(np.array(a['set_value']) > np.array(a[k]) + 1.e-12))
            for k in a if k != 'set_value'}
    for task in ('agree', 'ordinary'):
        w = table[task]['arms']
        gate[task] = all(bool((np.asarray(w['set_value'][0]) + 1.e-12 >= w[k][0]).all())
                         for k in ('lexical', 'live', 'soft', 'eligible'))
    return gate
