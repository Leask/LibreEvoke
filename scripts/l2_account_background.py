"""Two exact decompositions of held predictions, not a new policy."""

import json

import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from l1_encode import check, digest
from l2_background_data import frontier, matrix
from l2_background_run import contract
from l2_channel_account import bootstrap
from l2_fiqa_run import parent, run
from l2_frontier import ROUTE
from l2_keepprice import feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import metric
from l2_marginal_run import SOURCE, inputs

TRAINING = 'e1a028212acf10269163f2d9e1764767ba040b692de0d512864993a197f86d71'
ARMS = ('Global', 'Local')
NAMES = ('all_loss', 'pool_loss', 'mass_penalty', 'all_ndcg',
         'pool_ndcg', 'outsider', 'majority_contrast')


def partition(score, temperature, pool, pos):
    subset = np.union1d(pool, pos)
    logits = score / temperature
    baseline = logits[pos].mean()
    all_z = logsumexp(logits)
    pool_z = logsumexp(logits[subset])
    n, recall = metric(score, pos)[0, :2]
    within = metric(score[subset], np.searchsorted(subset, pos))[0, 0]
    check(within >= n - 1.e-12 and all_z >= pool_z - 1.e-12, 'Subset')
    return np.array([all_z - baseline, pool_z - baseline, all_z - pool_z,
                     n, within, n - within, within - .5 * n]), recall


def frozen(root, receipt, folds, arm, shape):
    archived = json.loads((root / 'freeze.json').read_text())
    check(archived['pins'] == receipt['pins'], 'Pin drift')
    weights = np.zeros(shape, dtype=np.float32)
    for fold in range(5):
        p = root / f'{arm}-{fold}.npz'
        check(digest(p) == archived['files'][p.name], 'Frozen predictions')
        with np.load(p, allow_pickle=False) as z:
            held = np.flatnonzero(folds == fold)
            check(np.array_equal(z['held'], held), 'Held identity')
            weights[held] = z['prediction']
    return weights


def aggregate(delta, comp):
    for a, b, c in [(0, 1, 2), (3, 4, 5)]:
        np.testing.assert_allclose(delta[:, a], delta[:, b] + delta[:, c], atol=1.e-12, rtol=0.)
    paired = {k: np.repeat(x[:, None], 2, axis=1) for k, x in zip(NAMES, delta.T, strict=True)}
    report = {k: v['ndcg'] for k, v in bootstrap(paired, comp).items()}
    for item in report.values():
        item['positive'] = item.pop('better')
        item['negative'] = item.pop('worse')
    conflict = (report['all_loss']['ci'][1] < 0. and report['pool_loss']['ci'][0] > 0.
                and report['mass_penalty']['ci'][1] < 0.)
    inside = report['majority_contrast']['ci'][1] < 0. and report['all_ndcg']['mean'] < 0.
    return report, conflict, inside


def audit(out):
    root, r = parent('t4401', TRAINING)
    check(r['source'] == SOURCE and contract() == r['pins'], 'Inputs')
    _, m = parent('m3901', MARGINAL)
    _, b = parent('b4101', ROUTE)
    check(b['marginal'] == MARGINAL, 'Coefficient')
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    comp = np.take(roles['component'], ids)
    folds = np.unique(comp, return_inverse=True)[1] % 5
    pool = frontier(ids, comp, None)
    items = feature_set(q, d, lq, ld, win, m['alpha'], ids)
    anchor = q[ids].astype(float)
    anchor.data *= np.concatenate([select(x, 'SemanticCap')[:x[3]] for x in items])
    anchor.eliminate_zeros()
    words = lq[ids].astype(float) * m['alpha']
    base = sparse.hstack([anchor, words], format='csr').astype(np.float32)
    docs = sparse.hstack([d, ld], format='csr')
    lengths = np.diff(base.indptr)
    cols = np.full((len(ids), lengths.max()), docs.shape[1], dtype=np.int64)
    active = np.arange(cols.shape[1])[None, :] < lengths[:, None]
    cols[active] = base.indices
    base.data[base.indices >= d.shape[1]] *= .5
    models = {}
    for arm in ARMS:
        weights = frozen(root, r, folds, arm, cols.shape)
        check(np.array_equal(weights > 0, active), 'Changed keys')
        models[arm] = matrix(cols, weights, docs.shape[1])
    rows = {k: [] for k in ARMS}
    with np.load(root / 'oof.npz', allow_pickle=False) as z:
        check(np.array_equal(z['ids'], ids) and np.array_equal(z['components'], comp)
              and np.array_equal(z['folds'], folds), 'Cross-fit identity')
        refs = {k: z[k] for k in ARMS}
    for lo in range(0, len(ids), 32):
        sl = slice(lo, lo + 32)
        initial = (base[sl].astype(float) @ docs.T).toarray()
        a = initial.max(axis=1)
        last = np.partition(initial, -100, axis=1)[:, -100]
        temp = np.maximum(.05 * a, (a - last) / np.log(100))
        check((temp > 0.).all(), 'Temperature')
        for k, mat in models.items():
            scores = (mat[sl] @ docs.T).toarray()
            for j, idx in enumerate(ids[sl]):
                t = lo + j
                subset = pool['frontier'][t, pool['mask'][t]]
                row, recall = partition(scores[j], temp[j], subset, roles['positives'][idx])
                np.testing.assert_allclose([row[3], recall], refs[k][t], atol=1.e-12, rtol=0.)
                rows[k].append(row)
        if lo + len(temp) in (32, 256, 1024, 2048, len(ids)):
            print('Replayed', lo + len(temp), flush=True)
    delta = np.subtract(*[rows[k] for k in ARMS])
    diff, conflict, inside = aggregate(delta, comp)
    table = {k: dict(zip(NAMES, np.mean(x, axis=0).tolist(), strict=True)) for k, x in rows.items()}
    return dict(parent=TRAINING, table=table, delta=diff,
                summary=dict(questions=len(ids), conflict=conflict, inside=inside))


if __name__ == '__main__':
    run('L2.45-account', audit)
