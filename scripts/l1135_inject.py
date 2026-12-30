"""Supplement identical historical soft grids with disjoint comparisons."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from l1_encode import check
from l11_metrics import lexical
from l14_data import US, raw
from l122_features import ALPHA
from l129_fields import FIELDS
from l143_phrases import tokens
from l149_role import predict, roles
from l156_response import hits
from l1124_softcells import design
from l1132_anchorbank import replay, roster
from l1132_run import metadata
from l1133_supply import BASE
from l1134_supervision import judgments, supply

N = 256
SEED = 113501
ARMS = BASE + ('recycle', 'source_a', 'source_b', 'null_a', 'null_b')


def choose(edges, rng, k):
    check(k in (1, 2), 'Unknown dose')
    pairs = np.asarray(edges, dtype=int)
    if not len(pairs):
        return None
    pairs = pairs[rng.permutation(len(pairs))]
    if k == 1:
        return pairs[:1]
    for i, (a, b) in enumerate(pairs):
        tail = pairs[i + 1:]
        ix = np.flatnonzero(np.all((tail != a) & (tail != b), axis=1))
        if len(ix):
            return np.vstack((pairs[i], tail[ix[0]]))
    return None


def intake(y, k, bank, n=N):
    rng = np.random.default_rng([SEED, bank])
    kept = []
    for i, grades in enumerate(y):
        pairs = np.argwhere(grades[:, None] > grades[None, :])
        take = choose(pairs, rng, k)
        if take is not None:
            kept.append(i * 8 + take)
        if len(kept) == n:
            break
    check(len(kept) == n, 'Bank shortfall')
    out = np.vstack(kept)
    check(len(np.unique(out)) == 2 * n * k, 'Duplicate products')
    noise = out.copy()
    flip = rng.permutation(n * k)[:n * k // 2]
    noise[flip] = out[flip, ::-1]
    return out, noise


def recycled(db, keys, held, k, fold, n=N):
    pairs = db['ordinary']
    eligible = pairs[~held[pairs[:, 0]]]
    check(not held[eligible].any(), 'Mixed pair')
    by = defaultdict(list)
    for a, b in eligible:
        by[keys[a, 0]].append((a, b))
    rng = np.random.default_rng([SEED, 2, fold])
    kept = []
    for q in rng.permutation(sorted(by)):
        take = choose(by[q], rng, k)
        if take is not None:
            check(np.all(keys[take, 0] == q), 'Mixed queries')
            check(len(np.unique(keys[take, 1])) == 2 * k, 'Repeated within query')
            kept.append(take)
        if len(kept) == n:
            break
    check(len(kept) == n, 'Insufficient recycling queries')
    return np.vstack(kept)


def augment(z, db, held, supplement, selected, k, n=N):
    pairs = db['ordinary']
    train = pairs[~held[pairs[:, 0]]]
    check(not held[train].any(), 'Held row')
    check(selected.shape == (k * n, 2), 'Selection')
    a = supplement[selected.ravel()]
    x = np.vstack((z, a))
    extra = len(z) + np.arange(len(a)).reshape(-1, 2)
    rows = np.vstack((train, extra))
    g = db['group']
    ids = np.concatenate((g, g.max() + 1 + np.repeat(np.arange(n), 2 * k)))
    omit = np.concatenate((held, np.zeros(len(a), dtype=bool)))
    hp = dict(groups=len(np.unique(g[train[:, 0]])), rows=len(np.unique(selected)),
              pairs=len(selected), selection=sha256(selected.astype('<i8').tobytes()).hexdigest())
    return x, dict(ordinary=rows, group=ids), omit, hp


def lexical_input(queries, titles, fields, keys):
    left, right = lexical([dict(text=t) for t in queries], [dict(text=t) for t in titles])
    row, col, qw, dw = hits(left, right, keys)
    # L1.1 lexical assigns IDs in first-occurrence order, documents first.
    vocab = list(dict.fromkeys(w for t in titles for w in tokens(t)))
    lut = [roles(t, f) for t, f in zip(titles, fields, strict=True)]
    seen = [set(tokens(t)) for t in queries]
    check(all(vocab[c] in seen[keys[i, 0]] for i, c in zip(row, col, strict=True)), 'Query ID')
    tag = [lut[keys[i, 1]][vocab[c]] for i, c in zip(row, col, strict=True)]
    term = qw.astype(float) * ALPHA
    expected = left[keys[:, 0]].astype(float).multiply(right[keys[:, 1]].astype(float))
    actual = np.bincount(row, term * dw, minlength=len(keys))
    check(np.max(abs(actual - ALPHA * np.asarray(expected.sum(1)).ravel())) < 1.e-11, 'BM25')
    return row, dw.astype(float), term, np.asarray(tag, dtype=int).reshape(-1, 3)


def prepare_extra():
    prior = Path('../supervision-v1134/results/fit.json')
    census = json.loads(prior.read_text())['scores']
    k = census['budget']
    check(k == 2, 'Budget drift')
    src = Path('../anchorbank-v1132')
    info = json.loads((src / 'results/fit.json').read_text())['scores']['info']
    banks = roster()
    names, titles = metadata(banks)
    extra = {}
    for i, key in enumerate('ab'):
        bank = banks[i]
        grades = judgments(bank)
        check(supply(grades) == census['banks'][i], 'Judgments')
        pairs, noise = intake(grades, k, i)
        ids = [p for _, row in bank for p in row]
        t = pq.read_table(raw('products'), columns=['product_id'] + FIELDS, use_threads=False,
                          filters=US[:1] + [('product_id', 'in', ids)])
        meta = {p: v for p, *v in zip(*t.to_pydict().values(), strict=True)}
        text = [names[q] for q, _ in bank]
        docs = [titles[p][:500] for p in ids]
        keys = np.column_stack([np.repeat(np.arange(len(text)), 8), np.arange(len(docs))])
        lex = lexical_input(text, docs, [meta[p] for p in ids], keys)
        codes = []
        for side in ['query', 'document']:
            name = key + '-' + side
            codes.append(replay(src / ('data/fit-' + name + '.npz'), info[name]))
        extra[key] = (hits(*codes, keys), lex, pairs, noise, len(keys))
    return extra, k


def treatments(db, keys, take, fold, z, ref, weight, extra, k):
    yield 'recycle', z, recycled(db, keys, take, k, fold)
    for key, (semantic, lexical_terms, pairs, noise, size) in extra.items():
        lex = predict(size, *lexical_terms, weight)
        grid = design(semantic, size, ref, 'both')
        sample = np.column_stack([lex, grid])
        yield 'source_' + key, sample, pairs
        yield 'null_' + key, sample, noise
