"""Train token directions from exact single-posting counterfactual ranks."""

import numpy as np
from scipy.sparse import csr_matrix

from l1_encode import check
from l127_router import match
from l1169_slotbounds import inward, lookup
from l1170_slotpack import edit
from l1171_slotchoice import ARMS as PRIOR

SEED = 117301
NEW = ('effect', 'disagree', 'effect_reverse', 'token_null')
ARMS = (*PRIOR, *NEW)


def prepare_hits(q, doc, keys, take):
    row, atom, weight, old, index, unique, _ = lookup(q, doc, keys, take)
    ids, cols = np.divmod(unique, doc.shape[1])
    locator = doc.copy()
    locator.data = np.arange(doc.nnz, dtype=np.int32) + 1
    pos = np.asarray(locator[ids, cols]).ravel() - 1
    check((pos >= 0).all() and np.array_equal(doc.data[pos[index]], old), 'Slot identity')
    design = csr_matrix((weight, (row, index)), shape=(len(keys), len(pos)))
    check(design.nnz == len(row), 'Repeated slot')
    v = doc.data[pos].astype(float)
    return design, pos, np.array([inward(v, np.inf, 1), -inward(v, np.inf, -1)])


def margins(a, b, dx, row, slot, delta, sem, lex):
    # Each document occupies only one endpoint of a given side.
    c = np.asarray(dx[row, slot]).ravel()
    x, y = a[row], b[row]
    u = lex[x] + (sem[x] + np.maximum(c, 0.) * delta)
    v = lex[y] + (sem[y] - np.minimum(c, 0.) * delta)
    return u - v


def outcomes(gap, dual):
    w = (gap > 0.).all(1).astype(int)
    return [w, w - (gap < 0.).all(1)] if dual else [w]


def effects(design, delta, terms, sem, lex):
    result = np.zeros((2, design.shape[1], 8))
    events = []
    offset = 0
    for task, (left, right, mass) in enumerate(terms):
        before = outcomes((lex[left] + sem[left]) - (lex[right] + sem[right]), task == 1)
        count = np.zeros((2, len(before), 2), dtype=np.int64)
        for start in range(0, len(left), 4096):
            sl = slice(start, start + 4096)
            a, b = left[sl], right[sl]
            dx = [design[i] - design[j] for i, j in zip(a.T, b.T)]
            support = abs(dx[0])
            for part in dx[1:]:
                support = support.maximum(abs(part))
            row, slot = support.nonzero()
            if not len(row):
                continue
            for j, step in enumerate(delta):
                gap = np.column_stack([margins(i, k, part, row, slot, step[slot], sem, lex)
                                       for i, k, part in zip(a.T, b.T, dx)])
                for t, after in enumerate(outcomes(gap, task == 1)):
                    gain = after - before[t][sl][row]
                    ok = gain != 0
                    count[j, t] += [(gain > 0).sum(), (gain < 0).sum()]
                    ix = offset + 2 * t
                    np.add.at(result[j, :, ix:ix + 2], slot[ok], gain[ok, None] * mass[sl][row[ok]])
        events.append(count.tolist())
        offset += 2 * len(before)
    check(offset == 8, 'Objectives')
    return result, events


def summary(scores, terms):
    out = []
    for index, (a, b, weight) in enumerate(terms):
        for value in outcomes(scores[a] - scores[b], index == 1):
            out.extend(value @ weight)
    return np.asarray(out)


def verify(q, doc, keys, terms, sem, lex, pos, delta, effect):
    base = summary(sem + lex, terms)
    sample = np.unique(np.abs(effect).max(0).argmax(0))
    for i in sample:
        d = np.searchsorted(doc.indptr, pos[i], side='right') - 1
        row = np.flatnonzero(keys[:, 1] == d)
        for j, sign in enumerate((1, -1)):
            col = doc.indices[pos[i]]
            mat = edit(doc[d], [(0, col, sign, delta[j, i])])
            y = sem.copy()
            y[row] = match(q, mat, np.c_[keys[row, 0], np.zeros(len(row), int)])
            change = summary(y + lex, terms) - base
            check(np.allclose(change, effect[j, i], atol=1.e-12, rtol=0.), 'Effect replay')
    return int(len(sample))


def normalize(h):
    out = h.astype(float)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def center(doc, token, owner, pos, contrasts):
    keep = token >= 0
    total = np.bincount(token[keep], doc.data[keep], minlength=len(owner))
    denom = np.bincount(owner, total, minlength=doc.shape[0])
    check((total > 0.).all(), 'Token mass')
    weight = total / denom[owner]
    use = pos[token[pos] >= 0]
    t = token[use]
    scale = doc.data[use] / denom[owner[t]]
    data = np.zeros((len(owner), 8))
    np.add.at(data, t, scale[:, None] * contrasts[token[pos] >= 0])
    avg = np.zeros((doc.shape[0], 8))
    np.add.at(avg, owner, data)
    data -= avg[owner] * weight[:, None]
    return weight, data


def fit(h, owner, coef, train, seed):
    ids = np.flatnonzero(train[owner])
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.permutation(g) for g in np.split(ids, np.flatnonzero(np.diff(owner[ids])) + 1)])
    check(np.array_equal(owner[p], owner[ids]), 'Token permutation')
    check(not coef[~train[owner]].any(), 'Held reward')
    heads = np.zeros((h.shape[1], 16))
    for start in range(0, len(ids), 8192):
        sl = slice(start, start + 8192)
        heads += normalize(h[ids[sl]]).T @ np.c_[coef[ids[sl]], coef[p[sl]]]
    norm = np.linalg.norm(heads, axis=0)
    check((norm > 0.).all(), 'No directional evidence')
    return heads / norm, norm


def response(h, owner, weight, heads):
    out = np.empty((len(owner), heads.shape[1]))
    for start in range(0, len(h), 8192):
        sl = slice(start, start + 8192)
        out[sl] = normalize(h[sl]) @ heads
    avg = np.zeros((int(owner.max()) + 1, heads.shape[1]))
    np.add.at(avg, owner, weight[:, None] * out)
    return out - avg[owner]


def choose(doc, token, scores):
    # All slots from one token have the same responses: only its
    # strongest slot can win the argmax. No cross-document features.
    index = np.arange(doc.nnz)
    valid = token >= 0
    strength = np.abs(scores.sum(1))
    value = np.where(valid, doc.data * strength[token], -1.)
    start = doc.indptr[:-1]
    peak = np.maximum.reduceat(value, start)
    best = np.minimum.reduceat(np.where(value == np.repeat(peak, np.diff(doc.indptr)),
                                        index, doc.nnz), start)
    response = scores[token[best]]
    sign = np.sign(response.sum(1)).astype(int)
    agree = (response * sign[:, None] > 0.).all(1)
    return best, sign, (peak > 0.), agree


def encode(doc, token, choice, gate, reverse=False):
    pos, sign, valid, agree = choice
    ids = np.flatnonzero(valid & (agree if gate else True))
    value = doc.data[pos[ids]].astype(float)
    direction = sign[ids] * (-1 if reverse else 1)
    step = inward(value, np.inf, direction)
    check((step > 0.).all() and (token[pos[ids]] >= 0).all(), 'Missing action')
    out = doc.copy()
    out.data[pos[ids]] = value + direction * step
    check((out.data > 0.).all() and np.array_equal(out.data, out.data.astype('e')), 'Support')
    return out, [len(ids), int((direction > 0).sum())]


def screen(table):
    a = table['dual']['arms']
    gate = {k: bool(np.all(np.array(a['effect']) > np.array(a[k]) + 1.e-12))
            for k in a if k != 'effect'}
    for task in ('agree', 'ordinary'):
        w = table[task]['arms']
        gate[task] = all(bool((np.asarray(w['effect'][0]) + 1.e-12 >= w[k][0]).all())
                         for k in ('lexical', 'live', 'soft'))
    return gate
