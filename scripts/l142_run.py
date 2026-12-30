"""Exposure controls on a historical transductive query bank. No new training."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l115_run import inputs
from l123_run import margins, prepare, universe
from l133_run import dense_tables, partition
from l135_run import polarity
from l141_mining import SEED, mine, nearest, update

PARENT = '07694aa884b2959240879c451a7b4b1831170d138c5962201cfe9bf4a3f59155'
DRAWS = tuple('random' + str(j) for j in range(8))


def config():
    files = ['l1-42-exposure.md', 'l142_run.py', 'test_l142.py']
    check(digest(Path('../mining-v141/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def restricted(scores, peer, banned):
    a = np.arange(len(peer))
    check(((~banned).sum(1) >= 2).all(), 'No assignment')

    def best(j):
        values = scores[:, j].T.copy(order='C')
        values[banned] = -np.inf
        i = values.argmax(1)
        top = values[a, i]
        values[a, i] = -np.inf
        k = values.argmax(1)
        return i, k, top - values[a, k]

    i, alt, u = best(a)
    j, other, v = best(peer)
    same = i == j
    x = np.where(same & (u < v), alt, i)
    y = np.where(same & (u >= v), other, j)
    check(not (banned[a, x] | banned[a, y] | (x == y)).any(), 'Banned query')
    return np.sort(np.column_stack([x, y]), axis=1)


def matched(mask, allowed, seed):
    rng = np.random.default_rng(seed)
    result = np.zeros_like(mask)
    for i, n in enumerate(mask.sum(1)):
        result[i, rng.choice(allowed, n, replace=False)] = True
    check(np.array_equal(mask.sum(1), result.sum(1)), 'Size')
    return result


def summary(y, group, links):
    ids, ix = np.unique(group, return_inverse=True)
    _, label = np.unique(links[ids], return_inverse=True)

    def macro(x):
        return np.bincount(ix, x) / np.bincount(ix)

    def difference(x):
        return dict(component=interval(x), linked=interval(np.bincount(label, x) / np.bincount(label)))

    y['placebo'] = np.mean([y[k] for k in DRAWS], axis=0)
    result = {}
    for k, v in y.items():
        win, net = macro(v[:, 0]), macro(v[:, 2])
        result[k] = dict(counts=v.sum(0).tolist(), win=float(win.mean()), net=float(net.mean()),
                         frozen=difference(win - macro(y['frozen'][:, 0])),
                         placebo=difference(win - macro(y['placebo'][:, 0])))
    return result


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        src, f, raw, docs, lex = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    idx = np.unique(db['dual'])
    keys = pairs[idx]
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Pair drift')
    folds = db['block'][idx]
    links = db['links'][db['group'][idx]]
    _, matrix = dense_tables(keys)
    qi = np.unique(keys[:, 0])
    q = src[0][0][qi].astype(float)
    names = ('strict', 'all', 'anchor', 'both', *DRAWS)
    scores = {k: np.full(len(pairs), np.nan) for k in names}
    scores['frozen'] = db['sem'] + db['bm']
    stats = {k: np.zeros(4, int) for k in names}
    for block in ([1] if small else np.unique(folds)):
        probes, di = partition(keys, folds, links, block)
        bank = np.searchsorted(qi, probes)
        d = docs[di].astype(float)
        peer = nearest(d)
        teacher = np.vstack([matrix(qi[j:j + 64], di) for j in range(0, len(qi), 64)])
        lexical = (src[2][0][qi].astype(float) @ lex[di].astype(float).T).toarray()
        s = (q @ d.T).toarray() + lexical * float(f['alpha'])
        held = idx[folds == block]
        a, b = np.searchsorted(qi, pairs[held, 0]), np.searchsorted(di, pairs[held, 1])
        ties = np.random.default_rng(SEED + 10 + block).random((len(di), np.diff(d.indptr).max()))
        own = np.zeros((len(di), len(qi)), bool)
        own[b, a] = True
        either = own | own[peer]
        pool = np.unique(a)
        cases = dict(strict=mine(teacher, bank, peer), all=mine(teacher, np.arange(len(qi)), peer),
                     anchor=restricted(teacher, peer, own), both=restricted(teacher, peer, either))
        for j, key in enumerate(DRAWS):
            blocked = matched(either, pool, 14200 + j + 10 * block)
            cases[key] = restricted(teacher, peer, blocked)
        for k, ij in cases.items():
            code, _, moved = update(q, d, s, teacher, ij, peer, ties, 1.)
            scores[k][held] = np.asarray(q[a].multiply(code[b]).sum(1)).ravel() + db['bm'][held]
            seen = np.take_along_axis(either, ij, axis=1).sum(1)
            stats[k] += [*np.bincount(seen, minlength=3), moved]
        print(block, stats['all'], stats['both'])
    ix = db['dual']
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    y = {k: polarity(margins(v, ix)) for k, v in scores.items()}
    arms = summary(y, db['group'][ix[:, 0]], db['links'])
    if not small:
        for k, n in [('strict', 2965), ('all', 3049), ('frozen', 3040)]:
            check(arms[k]['counts'][0] == n, 'Replay drift')
    print({k: round(v['win'] * 100., 4) for k, v in arms.items()})
    return dict(arms=arms, stats={k: v.tolist() for k, v in stats.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(dest, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
