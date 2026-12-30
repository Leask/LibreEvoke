"""Leave-link-out supervision for nonliteral term pairs."""

from collections import defaultdict

import numpy as np
from scipy import sparse

from l1_encode import check

DRAWS = 511
SEED = 119901
EPS = 1.e-12
FIELDS = ('pairs', 'minimal', 'repeat', 'word', 'rows', 'reach', 'active',
          'row_gain', 'row_null', 'link_gain', 'link_null', 'worst')


def signed(a, b):
    return {word: 1 if word in a else -1 for word in a ^ b}


def design(words, titles, query, doc, links):
    vocab = {}
    indices, values, ptr = [], [], [0]
    pairs, swaps, seen = {}, defaultdict(set), defaultdict(set)
    for (i, j), (s, t), g in zip(query, doc, links, strict=True):
        a, b = words[i], words[j]
        x = signed(a, b)
        y = signed(titles[s] - a - b, titles[t] - a - b)
        p = tuple(sorted((i, j)))
        key = tuple(sorted(x)) if a & b and len(a - b) == len(b - a) == 1 else None
        check(p not in pairs or pairs[p][0] == g, 'Shared pair')
        pairs[p] = (g, key, tuple(x))
        if key is not None:
            swaps[key].add(g)
        for word in x:
            seen[word].add(g)
        if x and y:
            unit = 1. / np.sqrt(len(x) * len(y))
            for w in sorted(x):
                for v in sorted(y):
                    indices.append(vocab.setdefault((w, v), len(vocab)))
                    values.append(unit * x[w] * y[v])
        ptr.append(len(values))
    matrix = sparse.csr_matrix((values, indices, ptr), shape=(len(doc), len(vocab)))
    matrix.sort_indices()
    keys = [k for _, k, _ in pairs.values() if k is not None]
    repeated = sum(len(swaps[k]) > 1 for k in keys)
    shared = sum(any(len(seen[w]) > 1 for w in x) for g, k, x in pairs.values())
    return matrix, dict(pairs=len(pairs), minimal=len(keys), repeat=repeated, word=shared)


def average(group, links):
    ids, row, counts = np.unique(group, return_inverse=True, return_counts=True)
    _, cluster, size = np.unique(links[ids], return_inverse=True, return_counts=True)
    weight = 1. / (counts[row] * size[cluster[row]])
    index = cluster[row]
    pool = sparse.csr_matrix((weight, (index, np.arange(len(group)))))
    check(np.allclose(pool.sum(1), 1.), 'Link weights')
    return index, pool


def transport(matrix, index, pool):
    votes = (matrix @ (pool @ matrix).T).toarray()
    votes[np.arange(len(index)), index] = 0.
    # Structural reach, including cases with zero signed sum.
    features = matrix.copy()
    features.data[:] = 1.
    overlap = (features @ (pool @ features).T).toarray()
    overlap[np.arange(len(index)), index] = 0.
    return votes, (overlap > 0.).any(1)


def sign(x):
    return np.where(abs(x) <= EPS, 0, np.sign(x))


def effect(lex, value):
    baseline = sign(lex)
    return .5 * (np.sign(baseline + sign(value)) - baseline)


def measure(lex, votes, pool, seed):
    rng = np.random.default_rng(seed)
    score = votes.sum(1)
    delta = effect(lex, score)
    gains = pool @ delta
    check(len(gains) > 1, 'Single link')
    controls = []
    for start in range(0, DRAWS, 32):
        count = min(32, DRAWS - start)
        s = rng.choice([-1., 1.], size=(count, len(gains)))
        d = effect(lex[:, None], votes @ s.T)
        controls.append(np.c_[d.mean(0), (pool @ d).mean(0)])
    samples = np.vstack(controls)
    high = np.quantile(samples, .95, axis=0, method='higher')
    worst = (gains.sum() - gains.max()) / (len(gains) - 1)
    result = dict(rows=len(lex), active=int(np.count_nonzero(sign(score))),
                  links=len(gains), lexical=float(.5 + .5 * sign(lex).mean()),
                  lexical_link=float(.5 + .5 * (pool @ sign(lex)).mean()),
                  row_gain=float(delta.mean()), row_null=float(high[0]),
                  link_gain=float(gains.mean()), link_null=float(high[1]),
                  worst=float(worst), positive=int((delta > 0.).sum()),
                  negative=int((delta < 0.).sum()))
    result['passed'] = bool(worst > 0. and delta.mean() > max(0., high[0])
                            and gains.mean() > max(0., high[1]))
    return result, dict(value=score, lexical=lex, delta=delta, samples=samples, link=gains)
