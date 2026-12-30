"""Does reachable supervision transfer better? Historical FIT only."""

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
from l1107_tiepolicy import joint
from l1113_horizon import RULES, SEED, align, decompose, policy, probabilities, screen, summarize

PARENT = '28fe1eaf6c0526cc3f28faeb0764d061c2ad64b48a19dccb4dcc949c46bc0255'
PRIOR = '2874056a20b1305497b695351793efd04cd2cfa3418586ad673a9a60282f331e'


def config():
    files = ['l1-113-horizon.md', 'l1113_horizon.py', 'l1113_run.py', 'test_l1113.py']
    check(digest(Path('../crossatom-v1112/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../jointgrad-v1109/results/fit.json')) == PRIOR, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, lexical=LEX, rules=list(RULES), seed=SEED)


def tables(info, db, qi, held):
    result = {}
    for key, (ix, prob) in info.items():
        use = held[ix[:, 0]]
        check(held[ix[use]].all(), 'Linked')
        x = joint(prob[use], qi[ix[use, ::2]])
        mass = balance(db['group'][ix[use, 0]])
        total = x.sum(0)
        macro = np.einsum('i,ijk->jk', mass, x)
        result[key] = dict(n=len(x), arms=dict(zip(RULES, np.c_[total, macro].tolist(), strict=True)))
    return result


def run(small):
    with chdir('../jointgrad-v1109'):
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
        counts = np.zeros(5, dtype=int)
        active = np.zeros(len(RULES), dtype=int)
        used = 0
        for i in selected:
            valid = (weight[i] > 0.) & (df[extra[i]] > 0)
            u, v = np.where((df[cols[i], None] >= df[extra[i]]) & valid)
            loc = lookup(i)
            pairs = strict[by_query(i)]
            check(held[pairs].all(), 'Mixed query')
            views = [pairs[side[pairs[:, 0]] == j] for j in range(2)]
            directions = []
            for j, source in enumerate(views):
                g, n = decompose(source, base, db['sem'], lexical, x, z, u, v, scale, [SEED, int(i), j])
                directions.append(g)
                counts += n
            for j in range(2):
                incoming = extra[i, v]
                p = policy(u, df[incoming], directions[j])
                idx = loc[side[sides[loc, 0]] != j]
                if not len(idx):
                    continue
                check((side[sides[idx]] != j).all(), 'Pool crossing')
                used += 1
                active += p.any(1)
                for k, freq in enumerate((df, test)):
                    change = p @ (freq[incoming] - freq[cols[i, u]])
                    change[-3] = -(p[-3] @ freq[cols[i, u]])
                    exposure[k] += change
                probs[idx] = probabilities(sides[idx], db['sem'], lexical, x, z, u, v, p)
            group = db['group'][np.searchsorted(qi, i)]
            block.append((group, *align(directions, u)))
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
            check(np.allclose(stats['arms']['all'], ref['arms']['ties'], atol=1.e-8, rtol=0.), 'Replay')
        check(np.isclose(exposure[0, 0], exposure[0, -1]), 'DF matching')
        history[str(fold)] = dict(active=active.tolist(), used=used, counts=counts.tolist(), scale=float(scale),
                                  exposure=exposure.tolist(), tables=metrics, signal=summarize(block))
        live |= held
        print(fold, metrics['dual']['arms']['reach'], flush=True)
    result = tables(info, db, qi, live)
    full, other = summarize(records), summarize(outside)
    gates = None if small else screen(full, other, result, history['0']['tables'], history)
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
