"""L2.50: train on frozen fronts, compile each index, then evaluate all FIT rows."""

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_channel_account import bootstrap
from l2_feedback_run import evaluate
from l2_fiqa_run import parent, run, save
from l2_frontgap import SIZE, compile_index, contributions, design, groups, held_models
from l2_keepprice import FIELD, feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal_run import SOURCE, inputs
from l2_withdraw import REFRESH, visits

FEEDBACK = '049ca44af8b4e7a1253e6ac830a341a8c05548b52628e0e2c1c6d676d45b1953'


def candidates(row):
    top = np.argsort(-row, kind='stable')[:11]
    return top[row[top] > 0.]


def collect(q, original, head, label, folds):
    check(set(folds) == set(range(5)) and len(folds) == q.shape[0], 'Folds')
    stats = [[0, np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE)), np.zeros((3, SIZE))]
             for _ in range(5)]
    widths = []
    full_t = original.T.tocsr()
    cut_t = head.T.tocsr()
    seeds = np.random.SeedSequence(25001).spawn(q.shape[0])
    for i in range(0, len(folds), 16):
        batch = q[i:i + 16]
        a = (batch @ full_t).toarray()
        b = (batch @ cut_t).toarray()
        for j, row in enumerate(a):
            n = i + j
            ids = np.union1d(candidates(row), candidates(b[j]))
            x = design(head, label, ids, batch[j].toarray().ravel())
            np.testing.assert_allclose(x.sum(1), b[j, ids], atol=1.e-10, rtol=1.e-10)
            y = row[ids] - b[j, ids]
            check(y.min() >= -1.e-10, 'Cut increased score')
            values = contributions(x, y, np.random.default_rng(seeds[n]), verify=n < 256)
            dst = stats[folds[n]]
            dst[0] += 1
            for index, value in enumerate(values, start=1):
                dst[index] += value
            widths.append(len(ids))
    weights = held_models(stats)
    diagnostics = dict(width=np.percentile(widths, [0, 50, 100]).tolist(),
                       groups=np.bincount(label, minlength=SIZE).tolist(),
                       examples=[v[0] for v in stats])
    for name, w in weights.items():
        diagnostics[name] = dict(clipped=int((np.abs(w) >= .49999999).sum()),
                                 rms=float(np.sqrt(np.mean(w ** 2))), range=[float(w.min()), float(w.max())])
    return weights, diagnostics


def decision(delta, err, costs):
    def good(k):
        d = delta[k]['ndcg']
        return d['mean'] >= .001 and d['ci'][0] > 0.

    gains = all(good(k) for k in ('Point', 'Cut', 'Sham'))
    gap = all(err['Gap'][1] < err[k][1] for k in ('Point', 'Cut'))
    guard = all(delta[k][m]['ci'][0] >= -.002 for k in ('Original', 'WordOriginal') for m in FIELD)
    budget = all(costs[p + 'Cut'][m] <= .8 * costs[p + 'Original'][m]
                 for p in ('', 'Word') for m in ('count', 'mean', 'p95'))
    return dict(gains=gains, gap=gap, guard=guard, budget=budget,
                replicate=gains and gap and guard and budget)


def evaluate_models(weights, folds, anchor, d, head, label, lq, ld, gold, costs):
    scores, squared = {}, {}
    for pre in ('', 'Word'):
        query = sparse.hstack([anchor, lq], format='csr') if pre else anchor
        for fold in range(5):
            bank = dict(Original=d, Cut=head)
            for name, w in weights.items():
                bank[name] = compile_index(head, label, w[fold])
            if pre:
                bank = {k: sparse.hstack([v, ld], format='csc') for k, v in bank.items()}
            if fold == 0:
                for name in ('Cut', 'Original'):
                    idx = bank[name].tocsc()
                    work = visits(query, idx)
                    obj = dict(mean=float(work.mean()), p95=float(np.percentile(work, 95)), count=int(idx.nnz))
                    check(obj == costs[pre + name], 'Work drift')
            idx = np.flatnonzero(folds == fold)
            s, cost, error = evaluate(query[idx], bank, [gold[i] for i in idx])
            for k in s:
                check(k == 'Original' or cost[k] == cost['Cut'], 'Key budget')
                key = pre + k
                if key not in scores:
                    scores[key] = np.full((len(folds), 2), np.nan)
                    squared[key] = np.zeros(2)
                scores[key][idx] = s[k]
                squared[key] += len(idx) * np.square(error[k])
            print(pre or 'Semantic', fold, len(idx), flush=True)
    check(all(np.isfinite(v).all() for v in scores.values()), 'Missing result')
    return scores, {k: np.sqrt(v / len(folds)).tolist() for k, v in squared.items()}


def experiment(out):
    folder, audit = parent('h4901', FEEDBACK)
    check(audit['source'] == SOURCE and audit['reference'] == REFRESH and audit['marginal'] == MARGINAL,
          'Lineage')
    head = sparse.load_npz(folder / 'Cut.npz')
    add = sparse.load_npz(folder / 'Add.npz')
    _, m = parent('m3901', MARGINAL)
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    items = feature_set(q, d, lq, ld, win, m['alpha'], ids)
    keep = np.concatenate([select(item, 'SemanticCap')[:item[3]] for item in items])
    anchor = q[ids].astype(float)
    anchor.data[~keep] = 0.
    anchor.eliminate_zeros()
    comp = np.take(roles['component'], ids)
    root, _ = parent('t4602', REFRESH)
    with np.load(root / 'oof.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['components'], comp)
        folds = z['folds']
    check(len(ids) == 3096 and len(np.unique(comp)) == len(set(zip(comp, folds))) == 3095, 'FIT')
    label = groups(head, add, np.diff(d.indptr))
    weights, diagnostics = collect(anchor, d, head, label, folds)
    files = {}
    path = out / 'models.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, components=comp, folds=folds, **weights)
    files[path.name] = digest(path)
    files['freeze.json'] = save(out / 'freeze.json', dict(parent=FEEDBACK, files=files))
    print('Frozen', diagnostics['width'], diagnostics['examples'], flush=True)
    gold = [roles['positives'][i] for i in ids]
    lex = lq[ids].astype(float) * m['alpha']
    costs = {k: v for k, v in audit['costs'].items() if k.endswith(('Cut', 'Original'))}
    scores, errors = evaluate_models(weights, folds, anchor, d, head, label, lex, ld, gold, costs)
    with np.load(folder / 'metrics.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['components'], comp)
        for key in costs:
            np.testing.assert_allclose(scores[key], z[key], rtol=0., atol=1.e-12)
            np.testing.assert_allclose(errors[key], audit['rmse'][key], rtol=1.e-9, atol=1.e-11)
    path = out / 'metrics.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, components=comp, folds=folds, **scores)
    files[path.name] = digest(path)
    table = {k: dict(zip(FIELD, v.mean(0).tolist(), strict=True)) for k, v in scores.items()}
    effects = {p + k: scores[p + 'Gap'] - scores[p + k] for p in ('', 'Word')
               for k in ('Original', 'Cut', 'Point', 'Sham')}
    delta = bootstrap(effects, comp)
    summary = dict(queries=len(ids), documents=d.shape[0], **decision(delta, errors, costs))
    return dict(parent=FEEDBACK, summary=summary, files=files, table=table, rmse=errors,
                costs=costs, delta=delta, diagnostics=diagnostics)


if __name__ == '__main__':
    run('L2.50-front-gap', experiment)
