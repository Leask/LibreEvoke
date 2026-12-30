"""Fixed PolQA pool readout. No qrels, sources, or order in query scoring."""

from collections import Counter
from hashlib import sha256
import math

import numpy as np
from scipy.sparse import csr_matrix

from l3_polqa import normalized
from l3_supply import require


ALPHA = 0.004739119311605699
LIMIT = 10
D = np.r_[0., np.cumsum(1 / np.log2(np.arange(2, LIMIT + 2)))]
BANDS = ('within_high', 'within_low', 'within_both')


def sparse(dense_keys, dense_weights):
    require(dense_keys.shape == dense_weights.shape and dense_keys.ndim == 2
            and np.all(dense_keys[:, 1:] > dense_keys[:, :-1])
            and np.isfinite(dense_weights).all() and dense_weights.min() >= 0
            and dense_weights.max(axis=1).min() > 0, 'Postings')
    i, j = np.nonzero(dense_weights)
    return csr_matrix((dense_weights[i, j].astype(float), (i, dense_keys[i, j])),
                      shape=(len(dense_keys), 32768))


def fixed_dot(q, d):
    """Verify every row by ordered posting traversal and separate visit counts."""
    require(q.has_canonical_format and d.has_canonical_format and q.shape[1] == d.shape[1]
            and np.isfinite(q.data).all() and np.isfinite(d.data).all()
            and np.all(q.data > 0) and np.all(d.data > 0), 'Live weights')
    postings = d.tocsc()
    scores = (q @ postings.T).toarray()
    visits = np.empty(q.shape[0], dtype=np.int64)
    tmp = np.empty(d.shape[0])
    for i in range(q.shape[0]):
        tmp.fill(0.)
        count = 0
        for j in range(q.indptr[i], q.indptr[i + 1]):
            key = q.indices[j]
            sl = slice(postings.indptr[key], postings.indptr[key + 1])
            tmp[postings.indices[sl]] += q.data[j] * postings.data[sl]
            count += sl.stop - sl.start
        visits[i] = count
        require(np.allclose(tmp, scores[i], rtol=2e-14, atol=0), 'Dot replay')
        scores[i] = tmp
    require(np.array_equal(visits, q.sign() @ np.diff(postings.indptr)), 'Visit replay')
    return scores, visits


def bm25(texts):
    tf = [Counter(normalized(t).split()) for t in texts['document']]
    df = Counter(term for doc in tf for term in doc)
    key = {s: i for i, s in enumerate(sorted(df))}
    n = len(tf)
    avg = sum(t.total() for t in tf) / n
    rr, cc, vv = [], [], []
    for i, doc in enumerate(tf):
        base = 1.2 * (.25 + .75 * doc.total() / avg)
        for s, t in doc.items():
            rr.append(i)
            cc.append(key[s])
            vv.append(math.log1p((n - df[s] + .5) / (df[s] + .5)) * t * 2.2 / (base + t))
    d = csr_matrix((vv, (rr, cc)), shape=(n, len(key)))
    pairs = [(i, key[t]) for i, text in enumerate(texts['query'])
             for t in set(normalized(text).split()) if t in key]
    require(pairs, 'No shared words')
    q = csr_matrix((np.ones(len(pairs)), tuple(zip(*pairs))),
                   shape=(len(texts['query']), len(key)))
    return fixed_dot(q, d)


def allocate(q, d):
    """No arm can use another query's judgment or the document-source field."""
    n = d.shape[0]
    df = np.diff(d.tocsc().indptr)[q.indices].astype(np.int64)
    ids = np.repeat(np.arange(q.shape[0]), np.diff(q.indptr))
    count = np.diff(q.indptr)[ids]
    total = np.bincount(ids, q.data)[ids]
    share = q.data / total
    use = np.bincount(q.indices)[q.indices]
    prior = np.bincount(q.indices, share)[q.indices] - share
    lookup = np.where(use > 1, prior / np.maximum(use - 1, 1), 1. / count)
    high = df * 10 > n
    rarity = np.log((n + 1.) / (df + .5))

    def scale(proposal, mask):
        src = np.bincount(ids, np.where(mask, q.data, 0.))[ids]
        dst = np.bincount(ids, np.where(mask, proposal, 0.))[ids]
        return np.where(mask, proposal * (src / np.where(mask, dst, 1.)), q.data)

    full = np.ones(len(q.data), dtype=bool)
    hi, lo = scale(rarity, high), scale(rarity, ~high)
    values = dict(native=q.data, rarity=scale(rarity, full), flat=total / count,
                  lookup=scale(lookup, full), within_high=hi, within_low=lo,
                  within_both=np.where(high, hi, lo), masked=np.where(high, 0., q.data))
    arms = {}
    for name, v in values.items():
        if name != 'masked':
            require(v.min() > 0 and np.allclose(np.bincount(ids, v)[ids], total,
                                                atol=1e-12, rtol=0), 'Mass')
        if name in BANDS:
            require(np.allclose(np.bincount(ids, v * high), np.bincount(ids, q.data * high),
                                atol=1e-12, rtol=0), 'Band mass')
        x = q.copy()
        x.data[:] = v
        x.eliminate_zeros()
        arms[name] = x
    audit = dict(high_keys=len(np.unique(q.indices[high])), high_slots=int(high.sum()),
                 high_work=int(df[high].sum()), high_share=float(share[high].sum() / q.shape[0]),
                 high_only=int(np.sum(np.diff(arms['masked'].indptr) == 0)),
                 singleton_slots=int(sum(use == 1)))
    return arms, audit


def comparisons(slate):
    """One weight per source with cross-article contrasts, not one per pair."""
    groups = {}
    for source in 'NZ':
        pos = [(i, a) for i, a, s, grade in slate if grade and s == source]
        neg = [(i, a) for i, a, s, grade in slate if not grade and s == source]
        pairs = [(i, j) for i, a in pos for j, b in neg if a != b]
        if pairs:
            groups[source] = tuple(zip(*pairs))
    require(groups, 'No within-source pair')
    return groups


def ranks(scores, slate):
    """Expected gain of annotated items. Unknown positions are not training labels."""
    require(np.isfinite(scores).all() and scores.min() >= 0, 'Scores')
    labels = {j: g for j, _, _, g in slate}
    n = sum(labels.values())
    require(n > 0 and len(labels) == len(slate), 'Judgments')
    gain = recalled = pos = neg = 0.
    for j, g in labels.items():
        v = scores[j]
        if v == 0:
            continue
        above = int((scores > v).sum())
        ties = int((scores == v).sum())
        included = min(1., max(0, 10 - above) / ties)
        if g:
            gain += (D[min(above + ties, 10)] - D[min(above, 10)]) / ties
            recalled += min(1., max(0, 100 - above) / ties)
            pos += included
        else:
            neg += included
    slots = min(10, np.count_nonzero(scores))
    return np.array([gain / D[min(n, 10)], recalled / n, pos / 10, neg / 10,
                     (slots - pos - neg) / 10, 1 - slots / 10])


def rank_replay(scores, slate):
    sorted_ids = np.argsort(-scores, kind='stable')[:np.count_nonzero(scores)]
    tags = np.full(len(scores), -1, dtype=np.int8)
    for j, _, _, g in slate:
        tags[j] = g
    n = int((tags == 1).sum())
    vals = scores[sorted_ids]
    start = 0
    gain = recall = pos = neg = other = 0.
    while start < min(len(vals), 100):
        stop = start + 1
        while stop < len(vals) and vals[stop] == vals[start]:
            stop += 1
        group = tags[sorted_ids[start:stop]]
        p = (group == 1).mean()
        recall += p * (min(stop, 100) - start)
        if start < 10:
            length = min(stop, 10) - start
            gain += p * sum(1. / math.log2(r + 2) for r in range(start, start + length))
            pos += p * length
            neg += (group == 0).mean() * length
            other += (group == -1).mean() * length
        start = stop
    return np.array([gain / sum(1. / math.log2(r + 2) for r in range(min(n, 10))),
                     recall / n, pos / 10, neg / 10, other / 10,
                     1 - min(len(vals), 10) / 10])


METRICS = ('pair', 'N', 'Z', 'ndcg10', 'recall100', 'pos10', 'neg10', 'other10', 'missing10')


def read(scores, layout, pairs):
    records = []
    for row, slate, contrasts in zip(scores, layout, pairs, strict=True):
        by_source = {}
        for k, (a, b) in contrasts.items():
            delta = row[list(a)] - row[list(b)]
            by_source[k] = .5 + .5 * np.sign(delta).mean()
        rates = ranks(row, slate)
        require(np.allclose(rates, rank_replay(row, slate), atol=1e-12, rtol=0), 'Rank replay')
        records.append([np.mean(list(by_source.values())), by_source.get('N', np.nan),
                        by_source.get('Z', np.nan), *rates])
    return np.array(records)


def interval(x, draws):
    good = np.isfinite(x)
    require(good.any(), 'Empty rate')
    boot = np.nanmean(x[draws], axis=1)
    require(np.all(np.isfinite(boot)), 'Empty resample')
    return [float(x[good].mean()), *np.quantile(boot, (.025, .975)).tolist()]


def visits(x):
    return dict(total=int(x.sum()), mean=float(x.mean()),
                p95=int(np.quantile(x, .95, method='inverted_cdf')))


def effect(records, metric, draws):
    i = METRICS.index(metric)
    a, b, c, e, f = (records[k][:, i] for k in ('native', *BANDS, 'rarity'))
    terms = dict(high=.5 * ((a - b) + (c - e)), low=.5 * ((a - c) + (b - e)),
                 between=e - f)
    require(np.allclose(a - f, sum(terms.values()), atol=1e-12, rtol=0), 'Factorial')
    return {k: interval(x, draws) for k, x in terms.items()}


def experiment(texts, layout, query, docs):
    q, d = sparse(*query), sparse(*docs)
    arms, band = allocate(q, d)
    lex, lexwork = bm25(texts)
    pairs = list(map(comparisons, layout))
    require([sum(k in p for p in pairs) for k in 'NZ'] == [142, 204], 'Source coverage')
    sizes = {k: sum(len(p[k][0]) for p in pairs if k in p) for k in 'NZ'}
    records, data = {}, {}

    def observe(name, matrix, work):
        s = read(matrix, layout, pairs)
        records[name] = s
        data[name] = dict(summary=dict(zip(METRICS, np.nanmean(s, axis=0).tolist(), strict=True)),
                          score_pin=sha256(matrix.tobytes()).hexdigest(), work=visits(work),
                          admitted=int(np.count_nonzero(matrix)))

    observe('lexical', lex, lexwork)
    native, base = fixed_dot(q, d)
    observe('semantic', native, base)
    for key, model in arms.items():
        if key == 'native':
            scores, work = native, base
        else:
            scores, work = fixed_dot(model, d)
        if key == 'masked':
            require(np.all(work <= base) and int((base - work).sum()) == band['high_work'],
                    'Masked visits')
            lost = (native > 0) & (scores == 0)
            band['lost_semantic'] = int(lost.sum())
            band['lost_combined'] = int((lost & (lex == 0)).sum())
            band['lost_positive'] = sum(
                int(lost[i, j] and lex[i, j] == 0)
                for i, slate in enumerate(layout) for j, _, _, g in slate if g)
        else:
            require(np.array_equal(work, base) and np.array_equal(scores > 0, native > 0),
                    'Support changed')
        if key == 'rarity':
            observe('semantic_rarity', scores, work)
        observe(key, scores + ALPHA * lex, work + lexwork)

    n = len(layout)
    draws = np.random.default_rng(32201).integers(n, size=(4096, n), dtype=np.int32)
    differences = {}
    for name, s in records.items():
        if name == 'native':
            continue
        delta = records['native'] - s
        differences[name] = {
            metric: interval(delta[:, i], draws) for i, metric in enumerate(METRICS[:5])
        }
        differences[name]['changes'] = {
            metric: [int((delta[:, i] > 0).sum()), int((delta[:, i] < 0).sum())]
            for i, metric in enumerate(METRICS[:5])
        }
    stream = {m: effect(records, m, draws) for m in ('pair', 'ndcg10', 'recall100')}
    main = differences['rarity']
    passed = main['pair'][1] > 0 and min(main[k][0] for k in ('N', 'Z', 'ndcg10')) > 0
    return dict(band=band, pairs=sizes, q_nnz=q.nnz, d_nnz=d.nnz, results=data,
                known_positive=sum(g for row in layout for _, _, _, g in row),
                main_pass=passed, bootstrap=sha256(draws.tobytes()).hexdigest(),
                native_minus=differences, attribution=stream)
