"""Whole-corpus audit of every FIT lexical label and top-100 positive tie span."""

import numpy as np

from l1_encode import check
from l2_fiqa_run import parent, run
from l2_keepprice import feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import scale
from l2_marginal_run import SOURCE, inputs
from l2_word_context import ACTION

DISCOUNTS = 1. / np.log2(np.arange(2, 12))


def interval(scores, v):
    if v <= 0.:
        return 100, 100
    return min(100, np.count_nonzero(scores > v)), min(100, np.count_nonzero(scores >= v))


def assess(scores, use, gold):
    """Check every relevant tied interval, not only its aggregate gain."""
    hits = scores[use]
    dcg = recall = 0.
    for doc in gold:
        v = scores[doc]
        a, b = interval(scores, v)
        check((a, b) == interval(hits, v), 'Censored rank')
        if a == 100:
            continue
        check(use[doc], 'Missing positive')
        ties = np.count_nonzero(scores == v)
        check(ties == np.count_nonzero(hits == v), 'Censored tie width')
        dcg += DISCOUNTS[a:b].sum() / ties
        recall += (b - a) / ties
    return np.array([dcg / DISCOUNTS[:len(gold)].sum(), recall / len(gold)])


def audit(out):
    src, r = parent('i4001', ACTION)
    _, m = parent('m3901', MARGINAL)
    check(r['parent'] == MARGINAL and m['source'] == SOURCE, 'Inputs')
    q, large, d, lq, ld, win, roles, ids, _ = inputs()
    for x in (q, d, lq, ld, win):
        check(x.has_canonical_format and np.isfinite(x.data).all() and (x.data >= 0).all(), 'Support')
    # Scale uses only query and document postings; no relevance labels.
    alpha = .1 * scale(q, large, ids) / scale(lq, ld, ids)
    check(alpha == m['alpha'], 'Calibration')
    items = feature_set(q, d, lq, ld, win, alpha, ids)
    with np.load(src / 'fit.npz', allow_pickle=False) as z:
        check(np.array_equal(z['ids'], ids), 'Population')
        actions, anchors = z['actions'], z['scores'][:, 0]
    offset = spans = 0
    peak = 0.
    for j, (i, item) in enumerate(zip(ids, items, strict=True)):
        gold = roles['positives'][i]
        sem = q[i:i + 1].astype(float)
        sem.data *= select(item, 'SemanticCap')[:item[3]]
        base = (sem @ d.T).toarray()[0]
        sl = slice(lq.indptr[i], lq.indptr[i + 1])
        terms = lq.indices[sl]
        lex = ld[:, terms].astype(float)
        lex.data *= np.repeat(lq.data[sl].astype(float), np.diff(lex.indptr))
        lex.data *= alpha
        upper = base + lex.max(axis=1).toarray().ravel() if len(terms) else base
        threshold = np.partition(base, -100)[-100]
        use = (upper > 0) & (upper >= threshold)
        ref = assess(base, use, gold)
        peak = max(peak, float(np.max(abs(ref - anchors[j]))))
        for k in range(len(terms)):
            scores = base.copy()
            p = slice(lex.indptr[k], lex.indptr[k + 1])
            scores[lex.indices[p]] += lex.data[p]
            diff = assess(scores, use, gold) - ref
            peak = max(peak, float(np.max(abs(diff - actions[offset]))))
            offset += 1
        spans += (len(terms) + 1) * len(gold)
        check(peak < 1.e-12, 'Label drift')
        if j + 1 in (32, 256, 1024, 2048, len(ids)):
            print('All ranks', j + 1, offset, peak, flush=True)
    check(offset == len(actions) == 32852, 'Action count')
    return dict(summary=dict(verified=True, queries=len(ids), actions=offset, positive_spans=spans,
                             documents=d.shape[0], max_error=peak, alpha=alpha),
                source=SOURCE, action=ACTION, marginal=MARGINAL)


if __name__ == '__main__':
    run('L2.40c-rank', audit)
