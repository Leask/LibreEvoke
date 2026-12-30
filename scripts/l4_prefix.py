"""Post hoc A/B only. Count legal completions given a frozen student's prefix."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

from l4_axis import calibration, panel
from l4_axis_fit import SEEDS
from l4_choice import ARMS, K, choose, dictionary, features, restore, scores
from l4_decide import ROUTE
from l4_joint import matrix, requirements, view
from l4_repair import inputs, verified
from l4_response_fit import enable
from l4_run import check, save


def feasible_sets(effect, valid, limit, need, triples):
    """Enumerate exactly K nonzero full-amplitude keys; no extra zero fillers."""
    ids = triples[valid[triples].all(1)]
    for i in np.flatnonzero(need > 0):
        ids = ids[effect[i, ids].sum(1) >= need[i] - 1e-6]
    unguarded = len(ids)
    for i in np.flatnonzero(effect.sum(1) > limit):
        ids = ids[effect[i, ids].sum(1) <= limit[i] + 1e-6]
        if not len(ids):
            break
    return ids, unguarded


def prefixes(triples, selected):
    results = []
    for slot in selected:
        triples = triples[(triples == slot).any(1)]
        results.append(bool(len(triples)))
    return results


def audit(src, path, views, atoms, unit, idf, seed):
    with np.load(src / f'{seed}.npz', allow_pickle=False) as z:
        c, wanted, queries = z['c'], z['J'].any(1), (z['ua'], z['ub'])
    _, d, _, y, _, _ = views[0][2]
    values = inputs(d, y, idf, c, 'E')
    limits, gaps = zip(*(requirements(r, b / unit) for r, b, _ in views), strict=True)
    dual = wanted & gaps[0].any(0) & gaps[1].any(0)
    matrices = [matrix(v[2][2], y, u, c) for v, u in zip(views, queries, strict=True)]
    limit, need = np.vstack(limits), np.vstack(gaps)
    triples = np.array(list(combinations(range(c.shape[1]), K)))
    valid, reachable = {}, 0
    for p in np.flatnonzero(dual):
        effect = np.vstack([m[p] for m in matrices]) * np.abs(c[p])
        options, n = feasible_sets(effect, c[p] != 0, limit[:, p], need[:, p], triples)
        reachable += int(n > 0)
        if len(options):
            valid[p] = options
    check(valid, 'No three-key completions')
    counts = {}
    for arm in ARMS:
        key = f'{arm}{seed}'
        batch = features(values, atoms, y['keys'], seed, arm)
        net = restore(path, key, batch.shape[-1], seed)
        score = scores(net, batch, c)
        order = np.argsort(-np.where(c != 0, score, -np.inf), axis=1, kind='stable')
        prob = torch.from_numpy(score).softmax(1).numpy()
        with np.load(path / f'read{key}.npz', allow_pickle=False) as z:
            check(np.array_equal(choose(c, score, wanted), z['forced']), 'Key drift')
            opened = z['code'].any(1)
        first = np.asarray([prefixes(opts, order[p, :K]) for p, opts in valid.items()])
        indices = list(valid)
        counts[arm] = dict(prefix=first.sum(0).tolist(),
                           opened_prefix=first[opened[indices]].sum(0).tolist(),
                           p1=float(prob[indices].max(1).mean()),
                           effective=float((1 / (prob[indices] ** 2).sum(1)).mean()))
    sizes = [len(x) for x in valid.values()]
    return dict(dual=int(dual.sum()), reach=reachable, safe=len(valid),
                opened=int(opened[list(valid)].sum()), counts=counts,
                sizes=np.percentile(sizes, [0, 50, 100]).tolist())


def main(out, name, pin):
    enable()
    path, info = verified(name, pin)
    src, origin = verified(*info['source'])
    idf, unit = calibration('j18', ROUTE)
    docs, rows, q, d = panel(False)
    views = [view(docs, d, rows, q, idf),
             view(docs, d, rows, q, idf, origin['view'], 'B')]
    atoms = dictionary()
    results = {str(s): audit(src, path, views, atoms, unit, idf, s) for s in SEEDS}
    save(out / 'summary.json', dict(source=[name, pin], results=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
