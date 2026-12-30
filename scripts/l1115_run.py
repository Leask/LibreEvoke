"""Exact matched activation placebos. Historical FIT only."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_bias import balance
from l123_run import prepare
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l162_prune import contribution
from l162_run import study
from l164_run import panel
from l1100_run import ordered, reserve
from l1105_portable import canonical
from l1105_run import slabs
from l1109_jointgrad import gradient
from l1113_horizon import horizon
from l1114_matchedhorizon import outcomes, weights
from l1115_triggernull import RULES, designs, inventory, joint, screen

PARENT = '6f2d971defe6fcb79cf4945a980afafc57a9d7bc96583323294fe20f90ed9012'
PRIOR = 'ee68a46ce8389de46dfa85830c08f5ff7bf0b8fa7d2f78a872ec8126aaf9ab15'


def config():
    files = ['l1-115-triggernull.md', 'l1115_triggernull.py', 'l1115_run.py', 'test_l1115.py']
    check(digest(Path('../matchedhorizon-v1114/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../horizon-v1113/results/fit.json')) == PRIOR, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, lexical=LEX, rules=list(RULES))


def tables(info, db, held):
    result = {}
    for key, (ix, scores) in info.items():
        use = held[ix[:, 0]]
        check(held[ix[use]].all(), 'Linked')
        parts = scores[use]
        check(np.isfinite(parts).all(), 'Missing sides')
        mass = balance(db['group'][ix[use, 0]])
        total = parts.sum(0)
        macro = np.einsum('i,ijk->jk', mass, parts)
        result[key] = dict(n=len(parts), arms=dict(zip(RULES, np.c_[total, macro].tolist(), strict=True)))
    return result


def run(small):
    with chdir('../matchedhorizon-v1114'):
        prior = receipt('fit')['scores']['history']
    db = prepare()
    original, paired, by = panel(db)
    side, sub, common = slabs(original, db, paired)
    q, d, keys, weak, cols, _, x = study(db)
    qi, di = keys.T
    check((qi[1:] >= qi[:-1]).all(), 'Query order')
    extra, weight = reserve(np.unique(original[:, 0]))
    z = np.zeros((len(keys), 64))
    for start in range(0, len(keys), 2048):
        sl = slice(start, start + 2048)
        z[sl] = contribution(d, di[sl], extra[qi[sl]], weight[qi[sl]])
    info = {}
    for key, ix in [('dual', sub['dual']), ('ordinary', sub['ordinary']), ('agree', common['agree'][0])]:
        shape = len(ix), len(RULES), 2
        info[key] = (ix, np.full(shape, np.nan))
    sides, lookup = ordered(np.vstack([ix.reshape(-1, 2) for ix, _ in info.values()]), qi)
    probs = np.full((len(sides), 2, 2), np.nan)
    units = np.full(len(sides), -1, dtype=int)
    row, dw, qw, role, _ = evidence(db)
    strict, by_query = ordered(canonical(sides), qi)
    history = {}
    live = np.zeros(len(keys), dtype=bool)
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        coef = np.array(by[str(fold)]['learned']['weights'])
        lexical = predict(len(qi), row, dw, qw, role, coef)
        base = lexical + db['sem']
        df = np.bincount(d[np.unique(di[~held])].indices, minlength=d.shape[1])
        selected = np.unique(qi[held])
        check(not np.intersect1d(selected, qi[~held]).size, 'Crossed query')
        test = np.bincount(d[np.unique(di[held])].indices, minlength=d.shape[1])
        train = strict[~held[strict[:, 0]]]
        check(not held[train].any(), 'Scale leakage')
        scale = np.sqrt(np.mean(np.square(base[train[:, 0]] - base[train[:, 1]])))
        data = np.zeros((2 * len(extra), 6))
        for i in selected:
            valid = (weight[i] > 0.) & (df[extra[i]] > 0)
            u, v = np.where((df[cols[i], None] >= df[extra[i]]) & valid)
            loc = lookup(i)
            pairs = strict[by_query(i)]
            check(held[pairs].all(), 'Mixed query')
            for j in range(2):
                idx = loc[side[sides[loc, 0]] != j]
                if not len(idx):
                    continue
                source = pairs[side[pairs[:, 0]] == j]
                check((side[source] == j).all() and (side[sides[idx]] != j).all(), 'Pool crossing')
                has, _ = horizon(source, db['sem'], lexical, x, z, u, v)
                g = gradient(source, base, x, z, u, v, scale)[0]
                p = weights(g)
                h = 2 * i + j
                units[idx] = h
                if p.any():
                    data[h, :4] = [1, has.any() and not has.all(), len(source), len(u)]
                    for m, freq in enumerate((df, test)):
                        data[h, m + 4] = p @ (freq[extra[i, v]] - freq[cols[i, u]])
                mix = np.stack((np.zeros_like(p), p))[None]
                probs[idx] = outcomes(sides[idx], db['sem'], lexical, x, z, u, v, mix)[:, 0]
        rules = list(designs(data))
        budget = {k: inventory(data, dsg) for k, dsg in zip(RULES, rules, strict=True)}
        check((data[:, 4] <= 0.).all(), 'Illegal cost')
        off = 0
        for ix, scores in info.values():
            stop = off + ix.size // 2
            subset = held[ix[:, 0]]
            ids = units[off:stop].reshape(len(ix), -1)[subset]
            check((ids >= 0).all(), 'Missing keys')
            p = probs[off:stop].reshape(len(ix), -1, 2, 2)[subset]
            for j, design in enumerate(rules):
                win, loss = joint(ids, p[:, :, 0], p[:, :, 1], design).T
                scores[subset, j] = np.stack((win, win - loss), axis=1)
            off = stop
        metrics = tables(info, db, held)
        prev = prior[str(fold)]
        for key, values in metrics.items():
            ref = prev['tables']['both'][key]['arms']
            for arm, old in [('base', 'base'), ('gate', 'allmix'), ('full', 'replay')]:
                check(np.allclose(values['arms'][arm], ref[old], atol=1.e-7, rtol=0.), 'Replay')
        for name, j in [('gate', 5), ('full', 6)]:
            check(budget[name]['active'] == prev['active'][0][j], 'Active')
        history[str(fold)] = dict(budget=budget, tables=metrics)
        live |= held
        print(fold, metrics['dual']['arms']['gate'], budget['gate']['active'], flush=True)
    result = tables(info, db, live)
    gates = None if small else screen(result, history['0']['tables']['dual']['arms'], history)
    return dict(history=history, tables=result, screen=gates)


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
