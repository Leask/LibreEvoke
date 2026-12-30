"""Apply the locked five-way L2.40b cross-fit, then replay all choices."""

import numpy as np

from l1_encode import check, digest
from l2_channel_account import bootstrap
from l2_fiqa_run import parent, run, save
from l2_keepprice import FIELD, feature_set, select
from l2_keepprice_run import MARGINAL
from l2_lexutility import BASES, HEADS, crossfit, decision, permutation, pick
from l2_marginal import columns, metric, total
from l2_marginal_run import SOURCE, inputs
from l2_word_context import ACTION

CONTEXT = '045ae0f2e9ad11fe6ea657db558f26f0ad2634f53c8300e45e3e7d57188c4c68'


def attributes(items, counts, lq):
    attrs, allowed, anchors = [], [], []
    for j, item in enumerate(items):
        x, df, impact, n = item
        anchor = select(item, 'SemanticCap')
        paid = df[anchor].sum()
        ceiling = 4 * int(df.sum()) // 5
        budget = ceiling - paid
        check(budget >= 0 and not anchor[n:].any(), 'Anchor')
        sl = slice(lq.indptr[j], lq.indptr[j + 1])
        idf = lq.data[sl]
        check(len(idf) == len(df) - n, 'Word identity')
        extra = np.column_stack([
            np.full(len(idf), anchor.sum() / n),
            np.full(len(idf), paid / max(df[:n].sum(), 1)),
            np.full(len(idf), budget / max(1, ceiling)),
            np.log1p(idf / max(1.e-10, impact[anchor].sum())),
            df[n:] / max(1, budget), np.log1p(counts[sl]), counts[sl] > 0])
        attrs.append(np.column_stack((x[n:], extra)))
        allowed.append((df[n:] > 0) & (df[n:] <= budget))
        anchors.append(anchor[:n])
    return np.vstack(attrs), np.concatenate(allowed), anchors


def infer(folder, files, x, context, gain, owners, folds, index, idf):
    order = permutation(owners)
    blocks = dict(Token=[x, context], Permuted=[x, context[order]], Attributes=[x])
    traces = {}
    chosen = dict(IDF=pick(idf, owners, index, len(folds)))
    for label in HEADS:
        pred, traces[label], weights = crossfit(blocks[label], gain, owners, folds)
        chosen[label] = pick(pred, owners, index, len(folds))
        path = folder / (label + '.npz')
        with path.open('xb') as f:
            np.savez(f, pred=pred, index=index, folds=folds, chosen=chosen[label], **weights)
        files[path.name] = digest(path)
        print(label, 'decisions', int((chosen[label] >= 0).sum()), flush=True)
    files['freeze.json'] = save(folder / 'freeze.json', dict(action=ACTION, context=CONTEXT, files=files))
    return chosen, traces, int((order != np.arange(len(order))).sum())


def replay(doc, q, ld, lq, alpha, gold, anchors, chosen, items):
    scores, work = [], []
    for j, (mask, item) in enumerate(zip(anchors, items, strict=True)):
        sem = columns(doc, q, j)
        base = total(sem[:, mask])
        df = item[1]
        n = item[3]
        used = int(df[:n][mask].sum())
        cap = 4 * int(df.sum()) // 5
        row = {'None': metric(base, gold[j])[0, :2], 'Complete': metric(total(sem), gold[j])[0, :2]}
        bill = {'None': used, 'Complete': int(df[:n].sum())}
        cache = {-1: (row['None'], used)}
        for k, action in chosen.items():
            idx = action[j]
            if idx not in cache:
                check(lq.indptr[j] <= idx < lq.indptr[j + 1], 'Word outside query')
                word = lq.indices[idx]
                sl = slice(ld.indptr[word], ld.indptr[word + 1])
                trial = base.copy()
                trial[ld.indices[sl]] += alpha * (float(lq.data[idx]) * ld.data[sl].astype(float))
                hits = sl.stop - sl.start
                check(used + hits <= cap and hits > 0, 'Bill')
                cache[idx] = metric(trial, gold[j])[0, :2], used + hits
            row[k], bill[k] = cache[idx]
        scores.append(row)
        work.append(bill)
        if j + 1 in (32, 256, 1024, 2048, len(items)):
            print('Replay', j + 1, flush=True)
    names = HEADS + BASES
    return ({k: np.array([v[k] for v in scores]) for k in names},
            {k: np.array([v[k] for v in work]) for k in names})


def experiment(out):
    ctx, cr = parent('k4002', CONTEXT)
    src, sr = parent('i4001', ACTION)
    _, mr = parent('m3901', MARGINAL)
    check(cr['action'] == ACTION and sr['parent'] == MARGINAL and mr['source'] == SOURCE, 'Sources')
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    alpha = mr['alpha']
    items = feature_set(q, d, lq, ld, win, alpha, ids)
    q, lq = q[ids], lq[ids]
    components = np.take(roles['component'], ids)
    groups, mapping = np.unique(components, return_inverse=True)
    folds = mapping % 5
    check(len(groups) == 3095, 'Component count')
    with np.load(src / 'fit.npz', allow_pickle=False) as a, np.load(ctx / 'context.npz', allow_pickle=False) as z:
        check(np.array_equal(z['ids'], ids) and np.array_equal(a['ids'], ids), 'Fit rows')
        check(np.array_equal(lq.indices, z['words']) and np.array_equal(lq.indptr, z['indptr']), 'Keys')
        check(np.array_equal(np.diff(lq.indptr), a['lengths']), 'Lengths')
        x, allowed, anchors = attributes(items, z['counts'], lq)
        check(np.array_equal(allowed, a['feasible']), 'Access')
        context = z['features'][allowed]
        labels, baseline = a['actions'], a['scores'][:, :2]
    index = np.flatnonzero(allowed)
    owners = np.repeat(np.arange(len(ids)), np.diff(lq.indptr))[allowed]
    files = {}
    chosen, traces, moved = infer(out, files, x[allowed], context, labels[allowed, 0],
                                 owners, folds, index, lq.data[allowed])
    scores, bills = replay(d, q, ld, lq, alpha, [roles['positives'][i] for i in ids], anchors, chosen, items)
    for j, k in enumerate(('None', 'Complete')):
        np.testing.assert_allclose(scores[k], baseline[:, j], atol=1.e-12, rtol=0.)
    for k, actions in chosen.items():
        expected = scores['None'].copy()
        active = actions >= 0
        expected[active] += labels[actions[active]]
        np.testing.assert_allclose(scores[k], expected, atol=1.e-12, rtol=0.)
    path = out / 'oof.npz'
    with path.open('xb') as f:
        np.savez(f, **scores, **{'visits_' + k: v for k, v in bills.items()}, ids=ids, folds=folds)
    files[path.name] = digest(path)
    work, table = {}, {}
    for k, v in scores.items():
        table[k] = dict(zip(FIELD, v.mean(0).tolist(), strict=True))
        if k in chosen:
            table[k]['accepted'] = int((chosen[k] >= 0).sum())
        work[k] = dict(mean=float(bills[k].mean()), p95=float(np.percentile(bills[k], 95)))
    delta = bootstrap({k: scores['Token'] - v for k, v in scores.items() if k != 'Token'}, components)
    summary = decision(delta, work)
    summary.update(queries=len(ids), components=len(groups), actions=len(index), permuted=moved,
                   fold_sizes=np.bincount(folds).tolist(), replayed=True)
    return dict(source=SOURCE, action=ACTION, context=CONTEXT, files=files, summary=summary,
                table=table, work=work, delta=delta, traces=traces)


if __name__ == '__main__':
    run('L2.40b-utility', experiment)
