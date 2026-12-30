"""L2.39c: fit-only attribution with the frozen selector and no refill."""

import json

import numpy as np
import torch
from torch import nn

from l1_encode import check, digest
from l2_fiqa import SEED
from l2_fiqa_run import ROOT, parent, run
from l2_keepprice import FIELD, feature_set, predict, select, standard
from l2_keepprice_run import MARGINAL
from l2_marginal import columns, metric, total
from l2_marginal_run import SOURCE, inputs

PRICE = '8d88401a796b821d6fca3aad913aaab61fd86de9826a206e6349ed4a1a9cfaf1'
ARMS = ('A', 'B', 'C', 'D', 'positive', 'nonpositive')


def split_effect(a, b, c, d):
    left = ((b - a) + (d - c)) * .5
    right = ((c - a) + (d - b)) * .5
    np.testing.assert_allclose(left + right, d - a, rtol=0., atol=1.e-12)
    return left, right, d - c - b + a


def effects(scores):
    a, b, c, d, pos, neg = scores.transpose(1, 0, 2)
    sem, lex, cross = split_effect(a, b, c, d)
    first, last, both = split_effect(b, pos, neg, d)
    return dict(change=d - a, removal=sem, addition=lex, interaction=cross,
                lex_on_B=d - b, positive=first, nonpositive=last,
                sign_interaction=both, positive_only=pos - b, nonpositive_only=neg - b)


def bootstrap(data, components):
    _, idx = np.unique(components, return_inverse=True)
    sizes = np.bincount(idx)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(sizes), size=(4096, len(sizes)))
    den = sizes[draws].sum(axis=1)
    report = {}
    for label, v in data.items():
        report[label] = {}
        for j, name in enumerate(FIELD):
            delta = v[:, j]
            sample = np.bincount(idx, weights=delta)[draws].sum(axis=1) / den
            report[label][name] = dict(mean=float(delta.mean()),
                                       ci=np.quantile(sample, [.025, .975]).tolist(),
                                       better=int((delta > 1.e-8).sum()),
                                       worse=int((delta < -1.e-8).sum()))
    return report


def trained(items):
    p = ROOT / 'results' / 'p3901'
    check(not (p / 'failure.json').exists() and digest(p / 'receipt.json') == PRICE
          and json.loads((p / 'done.json').read_text())['receipt'] == PRICE, 'Price')
    r = json.loads((p / 'receipt.json').read_text())
    check(r['source'] == SOURCE and r['marginal'] == MARGINAL
          and digest(p / 'lock.json') == r['lock'], 'Inputs')
    for name in ('freeze.json', 'Learn.npz', 'fit-Learn.npz'):
        check(digest(p / name) == r['files'][name], name)
    fixed = json.loads((p / 'freeze.json').read_text())
    check(fixed['parent'] == MARGINAL and
          fixed['files']['Learn.npz'] == r['files']['Learn.npz'], 'Weights')
    with np.load(p / 'Learn.npz', allow_pickle=False) as z, torch.no_grad():
        x, _ = standard(items, (z['mu'], z['std']))
        model = nn.Sequential(nn.Linear(x.shape[1], 24), nn.SiLU(),
                              nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1))
        for j, param in enumerate(model.parameters()):
            param.copy_(torch.from_numpy(z[f'arr_{j}']))
        y = predict(model.eval(), x)
    with np.load(p / 'fit-Learn.npz', allow_pickle=False) as z:
        return y, dict(z)


def parts(mask, value, width):
    sel = mask[width:]
    pos = value[width:] > 0.
    return mask[:width], sel, sel & pos, sel & ~pos


def score_one(sem, lex, alpha, gold, masks):
    keep, selected, positive, other = masks
    a, b = total(sem), total(sem[:, keep])
    l = alpha * total(lex[:, selected])
    pos, neg = alpha * total(lex[:, positive]), alpha * total(lex[:, other])
    np.testing.assert_allclose(pos + neg, l, rtol=1.e-12, atol=1.e-14)
    # Rank each column separately to avoid strided reductions over the corpus.
    return np.vstack([metric(v, gold)[0, :2] for v in (a, b, a + l, b + l, b + pos, b + neg)])


def experiment(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, r = parent('m3901', MARGINAL)
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    check(r['source'] == SOURCE and len(ids) == 3096, 'Fit source')
    alpha = r['alpha']
    items = feature_set(q, d, lq, ld, win, alpha, ids)
    pred, ref = trained(items)
    check(np.array_equal(ids, ref['ids']) and pred.shape == ref['keep'].shape, 'Fit order')
    results, counts, visits = [], [], []
    offset = 0
    for j, (i, item) in enumerate(zip(ids, items, strict=True)):
        _, df, _, width = item
        sl = slice(offset, offset + len(df))
        offset = sl.stop
        value, mask = pred[sl], ref['keep'][sl]
        check(np.array_equal(select(item, 'Learn', value), mask), 'Mask')
        check(df[mask].sum() == ref['visits'][j], 'Visits')
        masks = parts(mask, value, width)
        counts.append([int(m.sum()) for m in masks])
        visits.append([int(df[:width][masks[0]].sum())] +
                      [int(df[width:][m].sum()) for m in masks[1:]])
        score = score_one(columns(d, q, i), columns(ld, lq, i), alpha, roles['positives'][i], masks)
        results.append(score)
        if j + 1 in (32, 256, 1024, 2048, len(ids)):
            print('Fit', j + 1, flush=True)
    scores = np.array(results)
    check(len(pred) == offset and np.isfinite(scores).all(), 'Fit coverage')
    np.testing.assert_allclose(scores[:, 3], ref['scores'], rtol=0., atol=1.e-12)
    counts, visits = np.array(counts), np.array(visits)
    volume = {}
    for j, label in enumerate(('semantic', 'lexical', 'positive', 'nonpositive')):
        volume[label] = dict(keys=int(counts[:, j].sum()), queries=int((counts[:, j] > 0).sum()),
                             visits=float(visits[:, j].mean()))
    components = np.take(roles['component'], ids)
    delta = bootstrap(effects(scores), components)
    table = {k: dict(zip(FIELD, row.tolist(), strict=True))
             for k, row in zip(ARMS, scores.mean(0), strict=True)}
    path = out / 'fit-effects.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, scores=scores, counts=counts, visits=visits)
    summary = dict(queries=len(ids), components=len(np.unique(components)), checked=True,
                   documents=d.shape[0], positive_share=float(counts[:, 2].sum() / counts[:, 1].sum()),
                   removal=delta['removal']['ndcg']['mean'], addition=delta['addition']['ndcg']['mean'])
    return dict(summary=summary, source=SOURCE, marginal=MARGINAL, price=PRICE, volume=volume,
                score=table, effects=delta, files={path.name: digest(path)})


if __name__ == '__main__':
    run('L2.39c-accounting', experiment)
