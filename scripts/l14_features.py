"""Per-candidate features without labels, new embeddings or product IDs."""

from collections import Counter
import json
import re
import time
import unicodedata

import numpy as np
from scipy import sparse

from l1_encode import check, digest, write_json
from l13_scores import SIZE
from l14_data import DATA, LIMIT, OUT, base, bounds, inputs


def words(text):
    return re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold())


def bigrams(text):
    return set(zip(text, text[1:]))


def digits(text):
    s = unicodedata.normalize('NFKC', text).casefold()
    return set(re.findall(r'\d+(?:\.\d+)?', s))


def models(tokens):
    return {w for w in tokens if any(c.isdigit() for c in w)
            and any(c.isalpha() for c in w)}


def coverage(q, d):
    return len(q & d) / max(1, len(q))


def constraints(q, d):
    return [bool(q), bool(q and not d), coverage(q, d),
            bool(q - d and d - q), bool(q and q <= d)]


def lexical(query, document, idf):
    q, d = words(query), words(document)
    a, b = set(q), set(d)
    both = a & b
    weight = max(sum(idf[t] for t in sorted(a)), 1.e-6)
    loc = [i for i, t in enumerate(d) if t in a]
    span = loc[-1] - loc[0] + 1 if loc else 1
    pairs = bigrams(q)
    joined = ' ' + ' '.join(d) + ' '
    phrase = bool(q) and (' ' + ' '.join(q) + ' ') in joined
    t = [coverage(a, b), len(both) / max(len(b), 1), bool(a) and a <= b,
         sum(idf[w] for w in sorted(both)) / weight,
         max((idf[w] for w in a - b), default=0.) / weight,
         coverage(pairs, bigrams(d)), phrase, len(both) / span,
         1. / (1 + loc[0]) if loc else 0., len(q) / max(1, len(d) + len(q)),
         bool(q) and q[0] in b, bool(q) and q[-1] in b]
    x = constraints(digits(query), digits(document)) + constraints(models(a), models(b))
    return t, x


def atoms(q, hits):
    """One row per candidate, one column per retained query atom."""
    value = hits * q
    present = hits > 0
    mass = value.sum(1, keepdims=True)
    p = value / np.maximum(mass, 1.e-8)
    q = q / max(float(q.sum()), 1.e-8)
    df = present.sum(0)
    rare = np.log((1. + len(hits)) / (1. + df))
    unit = hits / np.maximum(hits.max(0), 1.e-8)
    supported = q * (df > 0)
    supported /= max(float(supported.sum()), 1.e-8)
    unique = present & (df == 1)
    lead = (unit == 1) & present
    return np.column_stack([
        present.mean(1), present @ q, present @ supported, p.max(1),
        (p * p).sum(1), p @ rare, unique @ q, unit @ q, unit @ supported,
        (unit * unit) @ supported, lead @ q, (unit > .5) @ q,
        np.max((1. - unit) * supported, axis=1), (1. - unit) @ (rare * q),
        np.sqrt(np.maximum(unit, 0.)) @ supported,
        ((unit - unit.mean(0)) * q).clip(min=0.).sum(1)])


def augment(x):
    values = np.asarray(x, dtype='f')
    z = (values - values.mean(0)) / np.maximum(values.std(0), .001)
    return np.pad(np.column_stack([values, z.clip(-4, 4)]),
                  ((0, SIZE - len(values)), (0, 0)))


def build(db, split, q, d, idf):
    ds = base(split)
    names = ('t', 'x', 'a')
    blocks = {k: [] for k in names}
    times = []
    for i, ids in zip(bounds(split), ds['ids']):
        start = time.perf_counter_ns()
        ids = ids[ids >= 0]
        t, x = zip(*(lexical(db['q'][i], db['d'][j], idf) for j in ids))
        mid = time.perf_counter_ns()
        a, b = q.indptr[i:i + 2]
        cols = q.indices[a:b]
        check(len(cols) > 0, 'Empty query')
        signal = atoms(q.data[a:b], d[ids][:, cols].toarray())
        end = time.perf_counter_ns()
        for k, part in zip(names, (t, x, signal)):
            blocks[k].append(augment(part))
        times.append([(mid - start) / 1.e6, (end - mid) / 1.e6])
    dest = DATA / f'{split}-features.npz'
    np.savez(dest, **blocks)
    return dict(sha=digest(dest), ids=digest(DATA / f'{split}-base.npz'),
                cpu_ms=np.percentile(times, [50, 95], axis=0).tolist())


def run():
    db = inputs()
    meta = json.loads((OUT / 'data.json').read_text())
    for name, sha in meta['parts'].items():
        check(digest(DATA / name) == sha, name)
    q, d = [sparse.vstack([sparse.load_npz(DATA / k) for k in sorted(meta['parts'])
                           if k.startswith(role)]) for role in ('query', 'document')]
    counts = Counter(t for doc in db['d'] for t in set(words(doc)))
    n = len(db['d'])
    vocab = {t for query in db['q'] for t in words(query)}
    idf = {t: np.log((1. + n) / (.5 + counts[t])) for t in vocab}
    results = {}
    for split in LIMIT:
        results[split] = build(db, split, q, d, idf)
        print(split, results[split])
    write_json(OUT / 'features.json', results)


if __name__ == '__main__':
    run()
