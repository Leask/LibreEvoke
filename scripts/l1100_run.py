"""Diagnostic only: gold-safe swaps shared across a whole query."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l123_run import prepare
from l127_router import match
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l162_prune import contribution
from l162_run import study
from l164_run import panel
from l171_refit import audit
from l198_sources import summary
from l1100_safeswap import choose, rebuild

PARENT = 'fd34d526a83145dd729f2667d3e49b296eaf6ddeb7f4bd5dc6fd5577eabaf551'
ARMS = ('swap', 'free', 'drop', 'remove')


def config():
    files = ['l1-100-safeswap.md', 'l1100_safeswap.py', 'l1100_run.py', 'test_l1100.py']
    check(digest(Path('../reserveq-v199/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, steps=4)


def reserve(ids):
    with chdir('../reserveq-v199'):
        path = DATA / 'fit-query.npz'
        check(digest(path) == receipt('fit')['features']['query']['sha'], 'Reserve')
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z['ids'], ids), 'Query IDs')
            return z['extra'], z['weight']


def ordered(rows, qi):
    x = rows.reshape(-1, 2)
    check(np.array_equal(qi[x[:, 0]], qi[x[:, 1]]), 'Split query')
    order = np.argsort(qi[x[:, 0]], kind='stable')
    ids = qi[x[order, 0]]

    def fetch(i):
        return order[np.searchsorted(ids, i):np.searchsorted(ids, i + 1)]

    return x, fetch


def run(small):
    db = prepare()
    original, paired, by = panel(db)
    q, d, keys, weak, cols, _, x = study(db)
    qi, di = keys.T
    extra, weight = reserve(np.unique(original[:, 0]))
    count = (weight > 0.).sum(1)
    z = np.zeros((len(keys), 64))
    for start in range(0, len(keys), 2048):
        sl = slice(start, start + 2048)
        z[sl] = contribution(d, di[sl], extra[qi[sl]], weight[qi[sl]])
    pair, reversals = ordered(db['dual'], qi)
    gen, other = ordered(np.vstack((db['ordinary'], paired['agree'][0].reshape(-1, 2))), qi)
    row, dw, qw, role, _ = evidence(db)
    scores = {k: np.full(len(qi), np.nan) for k in (*ARMS, 'lexical')}
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.array(by[str(fold)]['learned']['weights'])
        lexical = predict(len(qi), row, dw, qw, role, w)
        base = lexical + db['sem']
        scores['lexical'][held] = base[held]
        # A fixed paired query's answer is used only in this diagnostic.
        first, second = pair.T
        partner = (base[first] > base[second]).reshape(-1, 2)[:, ::-1].ravel()
        train_df, test_df = [np.bincount(d[np.unique(di[t])].indices, minlength=d.shape[1])
                             for t in (~held, held)]
        selected = np.unique(qi[held])
        check(not np.intersect1d(selected, qi[~held]).size, 'Crossed query')
        picks = {a: [[] for _ in range(q.shape[0])] for a in ARMS[:-1]}
        for i in selected:
            ix = reversals(i)
            left, right = np.vstack((pair[ix], gen[other(i)])).T
            avail = count[i]
            cost = train_df[extra[i, :avail]][None, :] - train_df[cols[i]][:, None]
            out = x[left] - x[right]
            inc = z[left, :avail] - z[right, :avail]
            for arm in picks:
                picks[arm][i] = choose(base[left] - base[right], len(ix), partner[ix],
                                       out, inc, cost, arm)
        picks['remove'] = picks['swap']
        hp = history[str(fold)] = {}
        for arm in ARMS:
            v = rebuild(q, weak, extra, weight, picks[arm], arm in ('drop', 'remove'))
            scores[arm][held] = match(v, d, keys[held]) + lexical[held]
            for ix in (pair, gen):
                l, r = ix[held[ix[:, 0]]].T
                if arm != 'remove':
                    check(not ((base[l] > base[r]) & (scores[arm][l] <= scores[arm][r])).any(), 'Harm')
            now, prior = v[selected].indices, q[selected].indices
            sizes = np.array(list(map(len, picks[arm])))
            hp[arm] = dict(actions=int(sizes.sum()), active=int((sizes > 0).sum()),
                           train=int(train_df[now].sum() - train_df[prior].sum()),
                           test=int(test_df[now].sum() - test_df[prior].sum()),
                           original=int(test_df[prior].sum()))
        check(hp['swap']['train'] <= 0, 'DF')
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['counts']['dual'], flush=True)
    mask = np.isfinite(scores['lexical'])
    return dict(history=history, tables=summary(db, paired, scores, mask))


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
