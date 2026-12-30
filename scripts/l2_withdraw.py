"""Re-score frozen folds with lexical withdrawal and a mass-matched control."""

import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_account_background import TRAINING
from l2_background_data import matrix
from l2_channel_account import bootstrap
from l2_fiqa_run import parent, run
from l2_keepprice import FIELD, feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import metric
from l2_marginal_run import SOURCE, inputs

REFRESH = '5bd844a600742f265f64e8c16e837f942d71eef17ae0122473c2459f369f5d8a'
ARMS = ('Refresh', 'Static')


def split(a, b, c, d, e):
    semantic = .5 * (b - a + d - c)
    lexical = .5 * (c - a + d - b)
    np.testing.assert_allclose(semantic + lexical, d - a, rtol=0., atol=1.e-10)
    return dict(words=d - b, allocation=d - e, semantic_only=b - a, words_only=c - a,
                both=d - a, semantic=semantic, lexical=lexical)


def match(words, learned):
    check(np.array_equal(words.indptr, learned.indptr)
          and np.array_equal(words.indices, learned.indices), 'Lexical alignment')
    total = np.asarray(words.sum(1)).ravel()
    amount = np.asarray(learned.sum(1)).ravel()
    factor = np.divide(amount, total, out=np.zeros_like(amount), where=total > 0.)
    check((factor >= 0.).all() and (factor <= 1.000001).all(), 'Activation')
    control = words.copy()
    control.data *= np.repeat(factor, np.diff(words.indptr))
    np.testing.assert_allclose(control.sum(1), learned.sum(1), rtol=0., atol=1.e-12)
    return control, factor[total > 0.]


def read_folds(root, files, arm, folds, active):
    w = np.zeros(active.shape, dtype=float)
    for fold in range(5):
        path = root / f'{arm}-{fold}.npz'
        check(files[path.name] == digest(path), 'Freeze')
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z['held'], np.flatnonzero(folds == fold)), 'Owner')
            w[z['held']] = z['prediction']
    check(np.isfinite(w).all() and np.array_equal(w > 0, active), 'Support')
    return w


def visits(q, d):
    return np.asarray(q.sign() @ np.diff(d.indptr).astype(float)).ravel()


def gate(delta):
    def passes(x):
        return x['ndcg']['ci'][0] > 0 and x['recall']['ci'][0] >= -.002

    words = delta['Refresh-words']
    sem = delta['Refresh-semantic_only']
    return dict(useful=passes(words) and passes(delta['Refresh-allocation']),
                harm=words['ndcg']['ci'][1] < 0.,
                semantic=passes(sem) and sem['ndcg']['mean'] >= .005)


def audit(out):
    root, receipt = parent('t4602', REFRESH)
    _, t = parent('t4401', TRAINING)
    check(receipt['parent'] == TRAINING and t['source'] == SOURCE, 'Parents')
    freeze = json.loads((root / 'freeze.json').read_text())
    check(freeze['parent'] == TRAINING, 'Freeze parent')
    _, m = parent('m3901', MARGINAL)
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    comp = np.take(roles['component'], ids)
    folds = np.unique(comp, return_inverse=True)[1] % 5
    items = feature_set(q, d, lq, ld, win, m['alpha'], ids)
    anchor = q[ids].astype(float)
    anchor.data *= np.concatenate([select(x, 'SemanticCap')[:x[3]] for x in items])
    anchor.eliminate_zeros()
    words = lq[ids].astype(float) * m['alpha']
    base = sparse.hstack([anchor, words], format='csr')
    lengths = np.diff(base.indptr)
    cols = np.full((len(ids), lengths.max()), base.shape[1], dtype=np.int64)
    active = np.arange(cols.shape[1])[None, :] < lengths[:, None]
    cols[active] = base.indices
    sem = visits(anchor, d)
    both = sem + visits(words, ld)
    with np.load(root / 'oof.npz', allow_pickle=False) as z:
        for k, v in dict(ids=ids, components=comp, folds=folds, work=both).items():
            np.testing.assert_array_equal(z[k], v)
        refs = {k: z[k] for k in (*ARMS, 'Anchor')}
    factors, matrices, rows = {}, {}, {}
    for arm in ARMS:
        w = read_folds(root, freeze['files'], arm, folds, active)
        query = matrix(cols, w, base.shape[1])
        s = query[:, :d.shape[1]]
        v = query[:, d.shape[1]:]
        np.testing.assert_allclose(s.sum(1), anchor.sum(1), rtol=2.e-6, atol=0.)
        control, multiplier = match(words, v)
        factors[arm] = np.percentile(multiplier, [0, 5, 50, 95, 100]).tolist()
        matrices[arm] = s, v, control
        rows[arm] = []
    for lo in range(0, len(ids), 16):
        sl = slice(lo, lo + 16)
        a = (anchor[sl] @ d.T).toarray()
        for arm in ARMS:
            s, v, control = matrices[arm]
            b = (s[sl] @ d.T).toarray()
            add = (v[sl] @ ld.T).toarray()
            e = b + (control[sl] @ ld.T).toarray()
            for j, i in enumerate(ids[sl]):
                pos = roles['positives'][i]
                z = np.column_stack([a[j], b[j], a[j] + add[j], b[j] + add[j], e[j]])
                result = metric(z, pos)[:, :2]
                np.testing.assert_allclose(result[[0, 3]], [refs['Anchor'][lo + j], refs[arm][lo + j]],
                                           rtol=0., atol=1.e-12)
                rows[arm].append(result)
        if lo + len(a) in (32, 256, 1024, 2048, len(ids)):
            print('Replayed', lo + len(a), flush=True)
    effects, table = {}, {}
    for label, data in rows.items():
        values = np.array(data).transpose(1, 0, 2)
        table[label] = {k: dict(zip(FIELD, v.mean(0).tolist(), strict=True))
                        for k, v in zip('ABCDE', values, strict=True)}
        effects[label] = split(*values)
    effects['change'] = {k: effects['Refresh'][k] - effects['Static'][k] for k in effects['Static']}
    np.testing.assert_allclose(effects['change']['semantic'] + effects['change']['lexical'],
                               refs['Refresh'] - refs['Static'], rtol=0., atol=1.e-10)
    delta = bootstrap({a + '-' + k: v for a, arm in effects.items() for k, v in arm.items()}, comp)
    work = {k: [float(x.mean()), float(np.percentile(x, 95))] for k, x in [('semantic', sem), ('both', both)]}
    return dict(parent=REFRESH, table=table, delta=delta, work=work, factors=factors,
                summary=dict(queries=len(ids), **gate(delta)))


if __name__ == '__main__':
    run('L2.47-withdraw', audit)
