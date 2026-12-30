"""Rebuild scores and posting work directly from L2.39b on-disk payloads."""

import json

import numpy as np
from scipy import sparse

from l1_encode import check
from l2_fiqa_run import parent, run
from l2_marginal_run import SOURCE

MARGINAL_PIN = 'f367bf7fbc00aae1aa1ecb3b4e7d54841db53f773b5aa96d92a9ffeff3ce61a0'

PRICE = '8d88401a796b821d6fca3aad913aaab61fd86de9826a206e6349ed4a1a9cfaf1'


def packed(path, original):
    n = original.shape[1] + 1
    with path.open('rb') as f:
        ptr = np.fromfile(f, '<i4', n)
        idx = np.fromfile(f, '<i4', int(ptr[-1]))
        values = np.fromfile(f, '<f2', int(ptr[-1]))
        check(not f.read(1), 'Trailing bytes')
    restored = sparse.csc_matrix((values.astype(float), idx, ptr), shape=original.shape)
    check((restored != original).nnz == 0, 'Posting mismatch')
    return restored


def direct(scores, gold):
    """Gather all ties at rank 100; order by score only, no gold ID tie break."""
    threshold = np.partition(scores, -100)[-100]
    ids = np.flatnonzero((scores >= threshold) & (scores > 0.))
    ids = ids[np.argsort(-scores[ids], kind='stable')]
    DCG = 1. / np.log2(2. + np.arange(10))
    hit = np.isin(ids, gold)
    dcg = recall = 0.
    order = scores[ids]
    for j in np.flatnonzero(hit):
        a = int(np.searchsorted(-order, -order[j], 'left'))
        b = int(np.searchsorted(-order, -order[j], 'right'))
        dcg += DCG[a:b].sum() / (b - a)
        recall += (min(b, 100) - min(a, 100)) / (b - a)
    return dcg / DCG[:len(gold)].sum(), recall / len(gold)


def audit(out):
    src, _ = parent('f3901', SOURCE)
    paper, p = parent('p3901', PRICE)
    _, m = parent('m3901', MARGINAL_PIN)
    check(p['source'] == SOURCE and p['marginal'] == MARGINAL_PIN, 'Versions')
    roles = json.loads((src / 'roles.json').read_text())
    held = np.flatnonzero(roles['held'])
    check(len(held) == len(set(np.take(roles['component'], held))) == 1000, 'Clusters')
    def load(k):
        return sparse.load_npz(src / (k + '.npz')).astype(float)

    full = packed(paper / 'd384.csc', load('d'))
    base = full.tocsr()
    for a, b in zip(base.indptr[:-1], base.indptr[1:], strict=True):
        if b - a > 192:
            rank = np.argsort(-base.data[a:b], kind='stable')
            base.data[a + rank[192:]] = 0
    base.eliminate_zeros()
    thin = packed(paper / 'd192.csc', base)
    lex = packed(paper / 'lex.csc', load('ld'))
    q, lq = load('q')[held], load('lq')[held]
    cap = 4 * (q.sign() @ np.diff(thin.indptr) + lq.sign() @ np.diff(lex.indptr)) // 5
    count = np.diff(q.indptr) + np.diff(lq.indptr)
    raw = {}
    for k in p['evaluation']:
        with np.load(paper / ('out-' + k + '.npz'), allow_pickle=False) as z:
            check(np.array_equal(z['ids'], held), 'Readout order')
            parts = np.split(z['keep'], count.cumsum()[:-1])
            v, w = q.copy(), lq.copy()
            v.data *= np.concatenate([a[:n] for a, n in zip(parts, np.diff(q.indptr), strict=True)])
            w.data *= np.concatenate([a[n:] for a, n in zip(parts, np.diff(q.indptr), strict=True)])
            mat = full if k in ('Full', 'Sparse384') else thin
            visits = v.sign() @ np.diff(mat.indptr) + w.sign() @ np.diff(lex.indptr)
            check(np.array_equal(visits, z['visits']), 'Visits')
            if k not in ('Full', 'Thin', 'Sparse384', 'Sparse192', 'BM25'):
                check((visits <= cap).all(), 'Overspend')
            check(np.isclose(visits.mean(), p['work'][k]['mean'])
                  and np.isclose(np.percentile(visits, 95), p['work'][k]['p95']), 'Work')
            scores = z['scores'].copy()
        for j in range(0, len(held), 16):
            sl = slice(j, j + 16)
            sem = (v[sl] @ mat.T).toarray()
            bm = (w[sl] @ lex.T).toarray()
            truth = [direct(x, roles['positives'][i])
                     for x, i in zip(sem + m['alpha'] * bm, held[sl], strict=True)]
            np.testing.assert_allclose(truth, scores[sl], atol=1.e-12, rtol=0.)
        raw[k] = scores
        print('Replayed', k, flush=True)
    sample = np.random.default_rng(23901).integers(len(held), size=(4096, len(held)))
    # The primary bootstrap indexes sorted components, not original query order.
    ordered = np.argsort(np.take(roles['component'], held))
    for k in p['delta']:
        for i, field in enumerate(('ndcg', 'recall')):
            diff = (raw['Learn'] - raw[k])[ordered, i]
            expected = p['delta'][k][field]
            check(abs(diff.mean() - expected['mean']) < 1.e-12, 'Paired effect')
            np.testing.assert_allclose(np.percentile(diff[sample].mean(1), [2.5, 97.5]),
                                       expected['ci'], atol=1.e-12, rtol=0.)
    return dict(price=PRICE, summary=dict(queries=len(held), arms=len(raw), paired=2 * len(p['delta']),
                                         document_rows=thin.shape[0], verified=True))


if __name__ == '__main__':
    run('L2.39b-audit', audit)
