"""L2.49: compensate documents first, then measure on historic FiQA FIT."""

import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_channel_account import bootstrap
from l2_feedback import prefix, probes, project
from l2_fiqa_run import matrix, parent, run, save
from l2_keepprice import FIELD, feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import metric
from l2_marginal_run import SOURCE, inputs
from l2_withdraw import REFRESH, visits


def compress(out):
    folder, _ = parent('f3901', SOURCE)
    doc = cut(sparse.load_npz(folder / 'd.npz'), 192).astype(float)
    check(doc.shape == (57600, 32768), 'Document count')
    x = probes(doc)
    arms, bounds, report = project(doc, x)
    report['prefix'] = []
    for n in (32, 256):
        small, b, _ = project(doc[:n], x, block=512)
        for name, arm in small.items():
            check((arm != arms[name][:n]).nnz == 0, 'Chunk invariance')
        report['prefix'].append(prefix(doc, x, small, b, n))
        print(report['prefix'][-1], flush=True)
    for d in arms.values():
        np.testing.assert_array_equal(d.indices, arms['Cut'].indices)
        np.testing.assert_array_equal(d.indptr, arms['Cut'].indptr)
    files = {k + '.npz': matrix(out / (k + '.npz'), v) for k, v in arms.items()}
    files['freeze.json'] = save(out / 'freeze.json', dict(source=SOURCE, files=files))
    return dict(Original=doc, **arms), report, files


def evaluate(query, docs, gold):
    query = query.astype(float)
    check(query.shape[0] == len(gold) and len(gold) > 0, 'Query count')
    check('Original' in docs and all(d.shape == docs['Original'].shape for d in docs.values()), 'Background')
    refs = {k: d.tocsc() for k, d in docs.items()}
    cost, score, loss = {}, {}, {}
    for name, d in refs.items():
        work = visits(query, d)
        cost[name] = dict(mean=float(work.mean()), p95=float(np.percentile(work, 95)), count=int(d.nnz))
        score[name] = np.empty((len(gold), 2))
        loss[name] = np.zeros(2)
    for start in range(0, len(gold), 16):
        sl = slice(start, start + 16)
        q = query[sl]
        ref = (q @ refs['Original'].T).toarray()
        # Index ascending resolves ties only for the error diagnostic, never grading.
        top = np.argsort(-ref, axis=1, kind='stable')[:, :11]
        for name, d in refs.items():
            values = ref if name == 'Original' else (q @ d.T).toarray()
            diff = values - ref
            local = np.take_along_axis(diff, top, axis=1)
            loss[name] += np.array([(diff ** 2).sum(), ((local[:, :10] - local[:, 10:]) ** 2).sum()])
            for j, row in enumerate(values):
                score[name][start + j] = metric(row, gold[start + j])[0, :2]
    count = np.array([docs['Original'].shape[0], 10]) * len(gold)
    error = {k: np.sqrt(v / count).tolist() for k, v in loss.items()}
    return score, cost, error


def decide(delta, cost):
    def safe(label):
        return all(delta[label][m]['ci'][0] >= -.002 for m in FIELD)

    def wins(label):
        stat = delta[label]['ndcg']
        return stat['mean'] >= .001 and stat['ci'][0] > 0.

    expense = all(cost[p + 'Add'][k] <= .8 * cost[p + 'Original'][k]
                  for p in ('', 'Word') for k in ('count', 'mean', 'p95'))
    benefit = wins('Cut') and wins('Shuffle')
    safe_both = safe('Original') and safe('WordOriginal')
    return dict(budget=expense, primary=benefit, quality=safe_both,
                replicate=expense and benefit and safe_both)


def experiment(out):
    start = time.monotonic()
    docs, report, files = compress(out)
    report['seconds'] = time.monotonic() - start
    print('Frozen', report, flush=True)
    _, m = parent('m3901', MARGINAL)
    check(m['source'] == SOURCE, 'Inputs')
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    check((docs['Original'] != d).nnz == 0, 'Rebuilt index')
    a = m['alpha']
    items = feature_set(q, d, lq, ld, win, a, ids)
    keep = np.concatenate([select(item, 'SemanticCap')[:item[3]] for item in items])
    anchor = q[ids].astype(float)
    anchor.data[~keep] = 0.
    anchor.eliminate_zeros()
    gold = [roles['positives'][i] for i in ids]
    comp = np.take(roles['component'], ids)
    check(len(ids) == 3096 and len(np.unique(comp)) == 3095, 'FIT')
    root, _ = parent('t4602', REFRESH)
    scores, costs, errors, effects = {}, {}, {}, {}
    with np.load(root / 'oof.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['components'], comp)
        for pre, ref in (('', 'Anchor'), ('Word', 'All')):
            bank = {k: sparse.hstack([v, ld], format='csc') for k, v in docs.items()} if pre else docs
            query = sparse.hstack([anchor, lq[ids].astype(float) * a], format='csr') if pre else anchor
            s, cost, error = evaluate(query, bank, gold)
            np.testing.assert_allclose(s['Original'], z[ref], rtol=0., atol=1.e-12)
            check(cost['Cut'] == cost['Add'] == cost['Shuffle'], 'Matched work')
            for k in s:
                scores[pre + k] = s[k]
                costs[pre + k] = cost[k]
                errors[pre + k] = error[k]
                if k != 'Add':
                    effects[pre + k] = s['Add'] - s[k]
            print(ref, 'done', flush=True)
    delta = bootstrap(effects, comp)
    path = out / 'metrics.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, components=comp, **scores)
    files[path.name] = digest(path)
    table = {k: dict(zip(FIELD, v.mean(0).tolist(), strict=True)) for k, v in scores.items()}
    summary = dict(queries=len(ids), documents=d.shape[0], **decide(delta, costs))
    return dict(source=SOURCE, reference=REFRESH, marginal=MARGINAL, summary=summary,
                files=files, table=table, delta=delta, costs=costs, rmse=errors, compression=report)


if __name__ == '__main__':
    run('L2.49-document-feedback', experiment)
