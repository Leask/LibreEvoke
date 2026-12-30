"""Sensitivity of contrast to peer source and allocation among tied atoms."""

from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l118_gap import ordinary
from l122_contrast import intervene, priority
from l122_train import config, features

SEEDS = list(range(12230, 12246))


def neighbors(q, ids, block, pairs):
    rows = np.repeat(np.arange(len(q)), q.shape[1])
    x = sparse.csr_matrix((q.ravel(), (rows, ids.ravel())), shape=(len(q), 32768))
    unit = x.multiply(1. / np.linalg.norm(q, axis=1)[:, None])
    sim = (unit @ unit.T).toarray()
    np.fill_diagonal(sim, -np.inf)
    truth = np.zeros(sim.shape, bool)
    left, right = pairs.T
    truth[left, right] = truth[right, left] = True
    results, coverage = {}, {}
    for name in ('bank', 'held', 'nonpeer'):
        allowed = sim.copy()
        if name == 'held':
            allowed[block[:, None] == block] = -np.inf
        if name == 'nonpeer':
            allowed[truth] = -np.inf
        top = np.argsort(-allowed, kind='stable')[:, :4]
        check(np.isfinite(np.take_along_axis(allowed, top, axis=1)).all(), 'Missing peers')
        marked = np.take_along_axis(truth, top, axis=1)
        for k in (1, 4):
            near = top[:, :k]
            values = x[near.ravel()[:, None], np.repeat(ids, k, axis=0)].toarray()
            votes = np.minimum(1., values.reshape(len(q), k, -1) / q[:, None, :])
            results[name + str(k)] = -votes.mean(1)
            coverage[name + str(k)] = float(marked[:, :k].any(1).mean())
    return results, coverage


def ordered(value, noise):
    order = np.lexsort((noise, value), axis=1)
    return np.argsort(order, axis=1)


def score(f, data, mask, w):
    rows = f['row']
    m = ((f['x'] / f['q'][rows]) * w[rows]).sum(1) + f['alpha'] * f['lex'].ravel()
    joint = np.all((m > 0).reshape(-1, 2), axis=1)
    dual = np.bincount(f['g'], joint, minlength=len(f['links']))
    # Outside this envelope no legal move of the same mass can flip a sign.
    ix = np.flatnonzero(mask & data['live'])
    before = data['gap'][ix]
    change = np.einsum('ij,ij->i', (w - f['q'])[data['row'][ix]], data['x'][ix])
    net = (before + change > 0).astype(int) - (before > 0)
    group = f['group'][data['row'][ix]]
    return dict(dual=dual, ordinary=np.bincount(group, net, minlength=len(dual)))


def paired(delta, total, links):
    keep = total > 0
    x = delta[:, keep] / total[keep]
    seeds = x.mean(1)
    macro = x.mean(0)
    _, inv = np.unique(links[keep], return_inverse=True)
    size = np.bincount(inv)
    means = np.bincount(inv, macro) / size
    return dict(component=interval(macro), linked=interval(means),
                outside=float(macro[inv != size.argmax()].mean()), pooled=float(delta.sum(1).mean() / total.sum()),
                seeds=seeds.tolist(), net=float(delta.sum(1).mean()))


def main():
    check(receipt('fit')['config'] == config(), 'Parent code drift')
    path = OUT / 'peers.json'
    check(not path.exists(), 'Existing peer replay')
    f, db, data, ids, info = features()
    q, pairs = f['q'], f['row'].reshape(-1, 2)
    arms, _ = priority(q, ids, info, f['row'], f['block'], range(5))
    extra, coverage = neighbors(q, ids, f['block'], pairs)
    arms.update(extra, random=np.zeros_like(q))
    mask = ordinary(db)
    size = len(f['links'])
    total = dict(dual=np.bincount(f['g'], minlength=size),
                 ordinary=np.bincount(f['group'][data['row'][mask]], minlength=size))
    original = score(f, data, mask, q)
    for key in ('distinct', 'mismatch', 'student'):
        check_scores = score(f, data, mask, intervene(q, arms[key]))
        for label, v in check_scores.items():
            src = receipt('fit')['result'][label]['arms']
            check(int((v - original[label]).sum()) == src[key]['wins'] - src['frozen']['wins'], 'Count drift')
    stats = {k: {} for k in total}
    for seed in SEEDS:
        noise = np.random.default_rng(seed).random(q.shape)
        for key, priority_value in arms.items():
            step = intervene(q, ordered(priority_value, noise))
            for label, v in score(f, data, mask, step).items():
                stats[label].setdefault(key, []).append(v - original[label])
    result = {}
    for label, raw in stats.items():
        matrix = {key: np.stack(values) for key, values in raw.items()}
        matrix['frozen'] = np.zeros_like(matrix['distinct'])
        result[label] = {}
        for key, v in matrix.items():
            if key == 'frozen':
                continue
            result[label][key] = {}
            for ref in ('frozen', 'random', 'mismatch', 'nonpeer1'):
                if ref != key:
                    result[label][key][ref] = paired(v - matrix[ref], total[label], f['links'])
        print(label, {k: round(r['frozen']['component']['mean'] * 100, 4) for k, r in result[label].items()})
    bind(path, dict(code=digest(Path(__file__)), source=digest(OUT / 'fit.json'), seeds=SEEDS,
                    coverage=coverage, scores=result))


if __name__ == '__main__':
    main()
