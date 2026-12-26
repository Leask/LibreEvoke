"""Shared evaluation contract for L1.1. No learner ever needs held-out qrels."""

from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_encode import PINS

BUDGET = (64, 384)
SEEDS = (41, 43, 47)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-8)


def cut(x, limit):
    x = x.tocsr(copy=True)
    x.eliminate_zeros()
    check(np.all(x.data >= 0), 'Negative sparse value')
    for start, end in zip(x.indptr[:-1], x.indptr[1:]):
        if end - start > limit:
            order = np.lexsort((x.indices[start:end], -x.data[start:end]))
            x.data[start + order[limit:]] = 0
    x.eliminate_zeros()
    x.sort_indices()
    return x


def load_vectors(panel, which, role, count):
    out = Path('out') / which / panel.stem
    binding = json.loads((out / 'binding.json').read_text())
    check(binding['panel'] == digest(panel) and binding['model'] == which
          and binding['pins'] == digest(PINS)
          and binding['source'] == digest(PINS.with_name('l11_encode.py')),
          'Mismatched encoding')
    check((out / 'done.json').exists(), 'Unfinished encoding')
    dense = which in ('pplx', '9B', '5B')
    parts = []
    for start in range(0, count, 512):
        path = out / f'{role}-{start:06}.npz'
        if dense:
            with np.load(path) as z:
                part = z['x']
        else:
            part = sparse.load_npz(path)
        check(part.shape[0] == min(count - start, 512), 'Truncated shard')
        parts.append(part)
    if dense:
        return unit(np.vstack(parts))
    return cut(sparse.vstack(parts), BUDGET[role == 'document'])


class Panel:
    def __init__(self, name):
        self.path = Path('data') / f'{name}.json'
        db = json.loads(self.path.read_text())
        self.q, self.d = db['query'], db['document']
        self.domain = np.array([q['domain'] for q in self.q])
        self.gold = np.zeros((len(self.q), len(self.d)), dtype=bool)
        for i, row in enumerate(self.q):
            self.gold[i, row['pos']] = True

    def ids(self, split, docs=False):
        return np.flatnonzero([r['split'] == split for r in (self.d if docs else self.q)])

    def vectors(self, name):
        return (load_vectors(self.path, name, 'query', len(self.q)),
                load_vectors(self.path, name, 'document', len(self.d)))


def lexical(queries, docs):
    """Corpus-local BM25, k1=1.2 b=.75; no stemming, one vote per query word."""
    vocab = {}

    def counts(rows):
        r, c, v = [], [], []
        for i, row in enumerate(rows):
            tokens = re.findall(r'\w+', row['text'].casefold())
            for tok, count in Counter(tokens).items():
                r.append(i)
                c.append(vocab.setdefault(tok, len(vocab)))
                v.append(count)
        return np.array(r, int), np.array(c, int), np.array(v, np.float32)

    rd, cd, vd = counts(docs)
    rq, cq, vq = counts(queries)
    n, width = len(docs), len(vocab)
    length = np.bincount(rd, weights=vd, minlength=n)
    df = np.bincount(cd, minlength=width)
    idf = np.log((1. + n) / (df + .5))
    weight = vd * 2.2 / (vd + 1.2 * (.25 + .75 * length[rd] / max(length.mean(), 1.)))
    d = sparse.csr_matrix((weight, (rd, cd)), shape=(n, width), dtype='f')
    q = sparse.csr_matrix((idf[cq], (rq, cq)), shape=(len(queries), width), dtype='f')
    return q, d


def work(q, d):
    df = np.bincount(d.indices, minlength=d.shape[1])
    return q.astype(bool).astype(np.int64) @ df


def top(scores, k=100):
    # Row-ID ties even at the cutoff. Full sort is cheap on the pilot.
    check(np.isfinite(scores).all(), 'Nonfinite scores')
    return np.argsort(-scores, axis=1, kind='stable')[:, :k]


def metrics(scores, gold, reference=None):
    order = top(scores)
    hits = np.take_along_axis(gold, order, axis=1)
    total = gold.sum(1)
    check((total > 0).all(), 'Missing positives')
    discount = 1. / np.log2(np.arange(2, 12))
    ideal = discount.cumsum()[np.minimum(total, 10) - 1]
    res = dict(ndcg=hits[:, :10] @ discount[:min(10, hits.shape[1])] / ideal,
               r10=hits[:, :10].sum(1) / total, r100=hits.sum(1) / total)
    if reference is not None:
        ref = reference[:, :10]
        res['overlap'] = (ref[:, :, None] == order[:, None, :10]).any(2).mean(1)
        res['top1'] = (ref[:, 0] == order[:, 0]).astype(float)
    return res


def macro(values, domains):
    return float(np.mean([np.mean(values[domains == k]) for k in np.unique(domains)]))


def interval(delta, domains):
    rng = np.random.default_rng(1101)
    samples = []
    for domain in np.unique(domains):
        v = np.asarray(delta)[domains == domain]
        samples.append(rng.choice(v, (4000, len(v))).mean(1))
    return np.quantile(np.mean(samples, axis=0), [.025, .975]).tolist()
