"""Freeze label-independent FiQA anchor and hybrid frontiers before KD."""

import numpy as np

from l1_encode import check, digest
from l2_fiqa_run import parent, run
from l2_keepprice import feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import metric
from l2_marginal_run import SOURCE, inputs

ROUTE = '1df3216b000273b4e7bcf552fde12efa75ab7b31b77c3314d942c5ba825fc821'


def union(base, mix):
    def head(x):
        floor = np.partition(x, -min(12, len(x)))[-min(12, len(x))]
        return (x > 0.) & (x >= floor)

    first, second = head(base), head(mix)
    return np.flatnonzero(first | second), np.count_nonzero(first & second)


def grade(x, relevant, total):
    """Ties are uniform; the ideal includes known positives outside the pool."""
    check(len(x) == len(relevant) and total >= relevant.sum() and total > 0, 'Gains')
    check(np.isfinite(x).all(), 'Scores')
    discount = 1. / np.log2(np.arange(2, 12))
    gain = 0.
    for score in x[relevant]:
        above = np.count_nonzero(x > score)
        width = np.count_nonzero(x == score)
        gain += discount[above:above + width].sum() / width
    return gain / discount[:total].sum()


def experiment(out):
    root, r = parent('b4101', ROUTE)
    _, m = parent('m3901', MARGINAL)
    check(r['marginal'] == MARGINAL and r['source'] == m['source'] == SOURCE, 'Anchor versions')
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    with np.load(root / 'fit.npz', allow_pickle=False) as z:
        check(np.array_equal(z['ids'], ids), 'Fit order')
        reference = np.stack([z['None'], z['All']], axis=1)
    items = feature_set(q, d, lq, ld, win, m['alpha'], ids)
    anchor = q[ids].astype(float)
    anchor.data *= np.concatenate([select(t, 'SemanticCap')[:t[3]] for t in items])
    anchor.eliminate_zeros()
    blocks, overlap, gains, den, ceiling, rows = [], [], [], [], [], []
    for start in range(0, len(ids), 16):
        sl = slice(start, start + 16)
        base = (anchor[sl] @ d.T).toarray()
        hybrid = base + m['alpha'] * (lq[ids[sl]].astype(float) @ ld.T).toarray()
        for j, i in enumerate(ids[sl]):
            a, b = base[j], hybrid[j]
            chosen, common = union(a, b)
            check(10 <= len(chosen) <= 64, 'Pool support')
            blocks.append(chosen)
            overlap.append(common)
            rows.append(np.column_stack((a[chosen], b[chosen])))
            gold = roles['positives'][i]
            hit = np.isin(chosen, gold)
            gains.append(hit)
            den.append(len(gold))
            ceiling.append(grade(hit.astype(float), hit, len(gold)))
            for k, score in enumerate((a, b)):
                ref = reference[start + j, k]
                np.testing.assert_allclose(metric(score, gold)[0, :2], ref, atol=1.e-12, rtol=0.)
                np.testing.assert_allclose(grade(score[chosen], hit, len(gold)), ref[0], atol=1.e-12, rtol=0.)
    lengths = np.array(list(map(len, blocks)))
    ceiling = np.array(ceiling)
    possible = int((ceiling > reference[:, 0, 0] + 1.e-8).sum())
    covered = int((ceiling > 0).sum())
    path = out / 'pool.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, docs=np.concatenate(blocks), lengths=lengths, overlaps=overlap,
                 relevant=np.concatenate(gains), total=den, ceiling=ceiling, baseline=reference[:, :, 0],
                 scores=np.vstack(rows), components=np.take(roles['component'], ids))
    summary = dict(questions=len(ids), covered=covered, possible=possible, pairs=int(lengths.sum()),
                   ceiling=float(ceiling.mean()), overlap=float(np.mean(overlap)),
                   sizes=np.percentile(lengths, [0, 50, 95, 100]).tolist(), passed=covered >= 512 and possible >= 128)
    return dict(route=ROUTE, source=SOURCE, summary=summary, files={path.name: digest(path)})


if __name__ == '__main__':
    run('L2.42a-frontier', experiment)
