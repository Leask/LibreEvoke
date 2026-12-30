"""Cross-family logistic gradient and actual step audit. FIT only."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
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
from l1107_run import tables
from l1107_tiepolicy import RULES, effects, policies, probabilities
from l1109_jointgrad import alignment, finite, gradient, screen, summarize

PARENT = 'c580e14c6c67437c3da0c1cc26b09d07240c26114c24247cbd2524bb88b1da03'
PRIOR = '65b2e322cafe96cdcb208095735660d5b7e38e7a37daac74b399cd707b310cf4'


def config():
    files = ['l1-109-jointgrad.md', 'l1109_jointgrad.py', 'l1109_run.py', 'test_l1109.py']
    check(digest(Path('../witnesses-v1108/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../tiepolicy-v1107/results/fit.json')) == PRIOR, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, lexical=LEX, rules=list(RULES))


def run(small):
    with chdir('../tiepolicy-v1107'):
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
        shape = len(ix), ix.shape[1] // 2, len(RULES), 2
        info[key] = (ix, np.full(shape, np.nan))
    sides, lookup = ordered(np.vstack([ix.reshape(-1, 2) for ix, _ in info.values()]), qi)
    probs = np.full((len(sides), len(RULES), 2), np.nan)
    row, dw, qw, role, _ = evidence(db)
    strict, by_query = ordered(canonical(sides), qi)
    history = {}
    records, outside = [], []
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
        block = []
        exposure = np.zeros((2, len(RULES)))
        active = used = fired = 0
        moved = 0.
        for i in selected:
            valid = (weight[i] > 0.) & (df[extra[i]] > 0)
            u, v = np.where((df[cols[i], None] >= df[extra[i]]) & valid)
            loc = lookup(i)
            pairs = strict[by_query(i)]
            check(held[pairs].all(), 'Mixed query')
            views = [pairs[side[pairs[:, 0]] == j] for j in range(2)]
            directions = [gradient(r, base, x, z, u, v, scale) for r in views]
            impact = np.zeros(3)
            for j in range(2):
                incoming = extra[i, v]
                policy = policies(u, df[incoming], directions[j][0])
                impact += .5 * finite(views[1 - j], policy, base, x, z, u, v, scale)
                active += int(policy is not None)
                idx = loc[side[sides[loc, 0]] != j]
                if not len(idx):
                    continue
                check((side[sides[idx]] != j).all(), 'Pool crossing')
                used += 1
                if policy is not None:
                    fired += 1
                    moved += policy[1]
                    for k, freq in enumerate((df, test)):
                        exposure[k] += effects(policy[0], freq[cols[i, u]][None], freq[incoming][None])[0]
                probs[idx] = probabilities(sides[idx], db['sem'], lexical, x, z, u, v, policy)
            group = db['group'][np.searchsorted(qi, i)]
            block.append((group, alignment(*directions, u), impact))
        records.extend(block)
        if fold:
            outside.extend(block)
        off = 0
        for ix, prob in info.values():
            stop = off + len(ix) * prob.shape[1]
            prob[:] = probs[off:stop].reshape(prob.shape)
            off = stop
        metrics = tables(info, db, qi, held)
        for key, stats in metrics.items():
            ref = prior[str(fold)]['tables'][key]
            check(stats['n'] == ref['n'], 'Coverage')
            check(np.allclose(stats['arms']['base'], ref['arms']['base'], atol=1.e-10, rtol=0.), 'Base')
        history[str(fold)] = dict(active=active, used=used, fired=fired, moved=moved, scale=float(scale),
                                  exposure=exposure.tolist(), tables=metrics, signal=summarize(block))
        live |= held
        print(fold, metrics['dual']['arms']['ties'], flush=True)
    result = tables(info, db, qi, live)
    full, other = summarize(records), summarize(outside)
    gates = None if small else screen(full, other, result, history['0']['tables'])
    return dict(history=history, tables=result, full=full, outside=other, screen=gates)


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
