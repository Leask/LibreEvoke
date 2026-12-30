"""Query-only linear response over the frozen document dictionary."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.special import expit

from l1_encode import check
from l1109_jointgrad import center, similarities

SEED = 111001
HEADS = ('learned', 'prior', 'permuted', 'pressure')
ARMS = HEADS + ('remove', 'neighbor')


def pool(h, origin, weight):
    check((origin >= 0).all() and (weight > 0.).all(), 'Original features')
    # A token can own more than one atom.
    rows = np.broadcast_to(np.arange(len(origin))[:, None], origin.shape)
    mix = csr_matrix((weight.astype(float).ravel(), (rows.ravel(), origin.ravel())),
                     shape=(len(origin), len(h)))
    x = mix @ h.astype(float)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    check((norm > 0.).all(), 'Zero embedding')
    return x / norm


def responses(pairs, base, qi, di, doc, train, scale):
    a, b = pairs.T
    check(np.all(qi[a] == qi[b]) and scale > 0., 'Pairs')
    ix = np.searchsorted(train, qi[a])
    check(np.array_equal(train[ix], qi[a]), 'Non-training query')
    count = np.bincount(ix)[ix]
    w = expit((base[b] - base[a]) / scale)
    rows = np.tile(ix, 2)
    ids = np.r_[di[a], di[b]]
    for raw in (w, w - .5):
        v = raw / (count * scale)
        incidence = csr_matrix((np.r_[v, -v], (rows, ids)), shape=(len(train), doc.shape[0]))
        incidence.eliminate_zeros()
        y = (incidence @ doc).tocsr()
        y.eliminate_zeros()
        yield y


def ridge(x, held):
    mean = x.mean(0)
    c = x - mean
    gram = c.T @ c
    gram.flat[::len(gram) + 1] += 1.
    basis = cho_solve(cho_factor(gram), c.T)
    return (held - mean) @ basis


def contract(kernel, y, ids, perm):
    # Apply the linear head in factored form, not a product retrieval.
    table = y.T.tocsr()
    bias = np.asarray(y.mean(0)).ravel()[ids]
    ans = np.empty((3, *bias.shape))
    for j, (k, slots) in enumerate(zip(kernel, ids, strict=True)):
        block = table[slots]
        ans[0, j] = block @ k
        ans[1, j] = 0.
        ans[2, j] = block @ k[perm]
    return ans + bias[None]


def actions(pred, old, new, df, cols, extra):
    valid = (new > 0.) & (df[extra] > 0)
    u, v = np.where((df[cols, None] >= df[extra]) & valid)
    g = pred[:, len(cols) + v] * new[v] - pred[:, u] * old[u]
    check(np.isfinite(g).all(), 'Nonfinite predictions')
    return u, v, g


def choose(u, v, g, df, extra):
    picks = {name: [] for name in ARMS}
    for name, values in zip(HEADS, g, strict=True):
        if not len(values) or np.max(values) <= 0.:
            continue
        j = values.argmax()
        a, b = int(u[j]), int(v[j])
        picks[name] = [(a, b)]
        if name == 'learned':
            picks['remove'] = [(a, b)]
            other = v[(u == a) & (v != b)]
            if len(other):
                order = np.lexsort((extra[other], np.abs(df[extra[other]] - df[extra[b]])))
                b = int(other[order[0]])
            picks['neighbor'] = [(a, b)]
    return picks


def alignment(g, gold, u):
    full = np.stack([similarities(r, gold) for r in g])
    a = center(np.vstack((g, gold)), u)
    entry = np.stack([similarities(r, a[-1]) for r in a[:-1]])
    realized = [gold[r.argmax()] if len(r) and r.max() > 0. else 0. for r in g]
    return np.column_stack((entry, full, realized))


def aggregate(records):
    group, data = zip(*records, strict=True)
    _, back, counts = np.unique(group, return_inverse=True, return_counts=True)
    return dict(n=len(group), groups=len(counts), avg=np.mean(data, axis=0).tolist(),
                macro=np.average(data, axis=0, weights=1. / counts[back]).tolist())


def screen(full, outside, tables, big, history):
    views = [np.array(x) for x in (full['avg'], full['macro'], outside['avg'])]
    signal = all((x[0, :2] > np.maximum(0., x[1:, :2].max(0))).all() for x in views)
    dual = tables['dual']['arms']
    rank = all(x > y for key in (*ARMS[1:], 'lexical')
               for x, y in zip(dual['learned'], dual[key], strict=True))
    other = all(dual['learned'][i] - big['learned'][i] > dual['lexical'][i] - big['lexical'][i]
                for i in (0, 1))
    retain = all(tables[k]['arms']['learned'][i] >= tables[k]['arms']['lexical'][i]
                 for k in ('ordinary', 'agree') for i in (0, 2))
    exposure = sum(x['learned']['test'] for x in history.values()) <= 0
    return dict(signal=signal, rank=rank, outside=other, retain=retain, exposure=exposure)
