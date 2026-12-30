"""Exact discrete training on pre-rounded document postings."""

import numpy as np

from l1_encode import check

WORDS = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(bool)
PANELS = ('ordinary', 'agree', 'dual')
LEARNED = ('guard', 'free', 'pooled', 'permuted')
ARMS = ('lexical', 'grid', 'document', 'slack') + LEARNED
SEED = 111801


def permute(band, indptr, seed):
    rng = np.random.default_rng(seed)
    new = band.copy()
    for i, j in zip(indptr[:-1], indptr[1:], strict=True):
        rng.shuffle(new[i:j])
    return new


def panels(db, paired, held):
    result = {}
    for name in PANELS:
        data = paired[name][0] if name == 'agree' else db[name]
        rows = data[~held[data[:, 0]]]
        check(len(rows) and not held[rows].any(), 'Mixed training fold')
        g = db['group'][rows[:, 0]]
        ids, ix, n = np.unique(g, return_inverse=True, return_counts=True)
        links, cid, sizes = np.unique(db['links'][ids], return_inverse=True, return_counts=True)
        w = np.column_stack([np.full(len(g), 1. / len(g)), 1. / (n[ix] * len(n)),
                             1. / (n[ix] * sizes[cid[ix]] * len(links))])
        check(np.allclose(w.sum(0), 1.), 'Unbalanced')
        result[name] = rows, w
    return result


def score(z, inputs):
    """One row per policy. First six columns are safety metrics."""
    metrics = []
    for name in PANELS:
        rows, w = inputs[name]
        win = z[rows[:, 0]] > z[rows[:, 1]]
        if name == 'dual':
            loss = z[rows[:, 0]] < z[rows[:, 1]]
            loss &= z[rows[:, 2]] < z[rows[:, 3]]
        if name != 'ordinary':
            win &= z[rows[:, 2]] > z[rows[:, 3]]
        correct = win.T @ w
        metrics.append(correct)
        if name == 'dual':
            metrics.append((correct - loss.T @ w) / 2.)
    return np.column_stack(metrics)


def compile_cells(hit, slots, codes, doc, slack, n, held):
    row, _, left, _ = hit
    use = ~held[row]
    idx = slots[use]
    alpha = left[use].astype(float)
    base = np.bincount(row[use], alpha * doc[idx], minlength=n)
    change = alpha * (slack[idx].astype(float) - doc[idx])
    cell = row[use] * 9 + codes[idx]
    return base, np.bincount(cell, change, minlength=n * 9).reshape(n, 9)


def search(base, delta, lex, inputs):
    result = []
    for start in range(0, len(WORDS), 16):
        z = base[:, None] + delta @ WORDS[start:start + 16].T
        result.append(score(lex[:, None] + z, inputs))
    result = np.concatenate(result)
    check(result.shape == (512, 12) and np.isfinite(result).all(), 'Enumeration')
    return result


def choose(metrics, reference, arm):
    check(arm in LEARNED, 'Training objective')
    gap = np.round(metrics - reference, 12)
    safe, rank = gap[:, :6], gap[:, 6:]
    if arm == 'pooled':
        safe, rank = safe[:, ::3], rank[:, ::3]
    eligible = np.all(safe >= 0., axis=1)
    if arm == 'free':
        eligible[:] = True
    floor = rank.min(1)
    options = np.flatnonzero(eligible & (floor > 0.))
    word = -1
    if len(options):
        order = np.lexsort((options, WORDS[options].sum(1),
                            -np.round(rank[options].mean(1), 12), -floor[options]))
        word = int(options[order[0]])
    return dict(word=word, feasible=int(eligible.sum()), positive=len(options),
                best=float(floor[eligible].max()) if eligible.any() else None,
                strict=int((floor > 0.).sum()),
                train=gap[word].tolist() if word >= 0 else [0.] * 12)


def materialize(doc, slack, codes, word):
    check(0 <= word < len(WORDS), 'No fallback indexing')
    out = doc.copy()
    replace = WORDS[word, codes]
    out.data[replace] = slack.data[replace]
    check(np.isfinite(out.data).all() and out.data.min() > 0., 'Posting support')
    return out


def screen(tables, other):
    out = other['dual']['arms']
    rank = tables['dual']['arms']
    return dict(better={k: bool((np.array(rank['guard']) > np.array(rank[k]) + 1.e-12).all())
                        for k in ARMS if k != 'guard'},
                outside=all(out['guard'][j][0] > out['lexical'][j][0] for j in (0, 1)),
                retain={k: bool((np.array(tables[k]['arms']['guard'][0]) + 1.e-12
                                 >= tables[k]['arms']['lexical'][0]).all())
                        for k in ('agree', 'ordinary')})
