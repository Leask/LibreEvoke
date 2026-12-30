"""L2.52b frozen TRAIN anchors and exact CPU mining primitives."""

import json
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import parent, run
from l2_marginal import metric

VIEW = '6d48e5abf30dd370fedaca39f449f7e1a7678d501d39f1e6d8770b0b8e58ffb4'
DOMAINS = ('fever', 'nq', 'hotpotqa')


def substrate():
    root, r = parent('u5201', VIEW)
    roles = json.loads((root / 'roles.json').read_text())
    q, d, lq, ld = [sparse.load_npz(root / (k + '.npz')) for k in ('q', 'd', 'lq', 'ld')]
    check(r['summary']['pairs'] * 2 == roles['paired'] == 1706 and q.shape == (2474, 32768)
          and d.shape == (233009, 32768) and ld.shape == (d.shape[0], lq.shape[1]), 'Sizes')
    check(len(set(zip(roles['groups'], roles['folds']))) == len(set(roles['groups'])) == 1621,
          'Components')
    return roles, q, d, lq, ld


def calibration(power, folds, paired):
    result = []
    for f in range(5):
        mask = (folds != f) & (np.arange(len(folds)) < paired)
        semantic, lexical = power[mask].mean(axis=0)
        check(min(semantic, lexical) > 0., 'Invalid scale')
        result.append(.1 * np.sqrt(semantic / lexical))
    return np.array(result)


def front(score, k=16):
    """Exactly k strongest entries, ties broken by lower row index."""
    cutoff = np.partition(score, -k)[-k]
    better = np.flatnonzero(score > cutoff)
    tied = np.flatnonzero(score == cutoff)
    ids = np.r_[better, tied[:k - len(better)]]
    return ids[np.lexsort((ids, -score[ids]))]


def visit(q, dt):
    return np.asarray(q.sign().astype(float) @ np.diff(dt.indptr).astype(float)).ravel()


def cost(w):
    return [float(w.mean()), float(np.percentile(w, 95))]


def cohorts(roles):
    domain = np.array(roles['sources'])
    for name, train in [('Paired', True), ('Ordinary', False)]:
        valid = (np.arange(len(domain)) < roles['paired']) == train
        yield name, valid
        for value in DOMAINS:
            if (valid & (domain == value)).any():
                yield name + '-' + value, valid & (domain == value)


def table(roles, scores):
    return {name: {k: v[valid].mean(0).tolist() for k, v in scores.items()}
            for name, valid in cohorts(roles)}


def experiment(out):
    roles, q, d, lq, ld = substrate()
    q = cut(q, 64).astype(float)
    lq = lq.astype(float)
    dt, lt = d.T.tocsr(), ld.T.tocsr()
    folds = np.array(roles['folds'])
    n = q.shape[0]
    power = np.zeros((n, 2))
    w = visit(q, dt) + visit(lq, lt)
    control = {k: np.empty((n, 2)) for k in ('Semantic', 'Lexical', 'Hybrid')}
    temp = np.zeros((5, n))
    start = time.monotonic()
    for t in range(2):
        if t:
            alpha = calibration(power, folds, roles['paired'])
            print('Fold calibration', alpha, flush=True)
        for i in range(0, n, 16):
            xs = (q[i:i + 16] @ dt).toarray()
            ys = (lq[i:i + 16] @ lt).toarray()
            for j, (x, y) in enumerate(zip(xs, ys, strict=True)):
                row = i + j
                target = roles['gold'][row]
                if not t:
                    for h, (v, a, b, k) in enumerate(((x, q, d, 'Semantic'), (y, lq, ld, 'Lexical'))):
                        best = np.partition(v, -10)[-10:]
                        power[row, h] = np.mean(best ** 2)
                        control[k][row] = metric(v, target)[0, :2]
                        if row < 32:
                            ids = np.union1d(front(v), target)
                            direct = b[ids].astype(float) @ a[row].toarray().ravel()
                            np.testing.assert_allclose(v[ids], direct, rtol=1.e-12, atol=1.e-12)
                else:
                    for f in range(5):
                        mixed = x + alpha[f] * y
                        best = np.partition(mixed, -16)[-16:]
                        temp[f, row] = max(best.std(), .01 * best.max(), 1.e-6)
                        if folds[row] == f:
                            control['Hybrid'][row] = metric(mixed, target)[0, :2]
                            if row < 32:
                                ids = np.union1d(front(mixed), target)
                                left = d[ids].astype(float) @ q[row].toarray().ravel()
                                right = ld[ids].astype(float) @ lq[row].toarray().ravel()
                                np.testing.assert_allclose(mixed[ids], left + alpha[f] * right,
                                                           rtol=1.e-12, atol=1.e-12)
            if i + len(xs) in (32, 256, n):
                print('Stage', t, i + len(xs), round(time.monotonic() - start, 2), flush=True)
    check(np.isfinite(temp).all() and temp.min() > 0., 'Temperature')
    path = out / 'anchors.npz'
    with path.open('xb') as f:
        np.savez(f, ids=roles['ids'], folds=folds, components=roles['groups'],
                 power=power, alpha=alpha, temp=temp, visits=w, **control)
    return dict(parent=VIEW, files={path.name: digest(path)}, table=table(roles, control),
                summary=dict(n=n, paired=roles['paired'], docs=d.shape[0], alpha=alpha.tolist(),
                             visits=cost(w), temperature=np.percentile(temp, [0, 50, 100]).tolist()))


if __name__ == '__main__':
    run('L2.52b-anchors', experiment)
