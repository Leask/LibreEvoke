"""Repeat a frozen discrete action on opposite family panels. FIT only."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import prepare
from l127_run import PARENT as WITNESS, witness
from l127_router import match
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l162_prune import contribution
from l162_run import study
from l164_run import panel
from l171_refit import audit
from l198_sources import summary
from l1100_run import ordered, reserve
from l1100_safeswap import rebuild
from l1105_portable import ARMS, HEADS, SEED, canonical, choose, evaluate_panel
from l1105_portable import outcomes, partition, partition_pairs

PARENT = 'cc8006930f44cde1d64b5f8f941f5ff2fc73246762bf5229081e5b43cb9251b3'


def config():
    files = ['l1-105-portable.md', 'l1105_portable.py', 'l1105_run.py', 'test_l1105.py']
    check(digest(Path('../peakchoice-v1104/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, seed=SEED, teacher=WITNESS)


def slabs(original, db, paired):
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    families = raw['family'][original[:, 1]]
    side = partition(families)
    check(not np.intersect1d(families[side == 1], families[side == 0]).size, 'Family overlap')
    part = {k: partition_pairs(ix, side) for k, ix in [
        ('dual', db['dual']), ('ordinary', db['ordinary']), ('agree', paired['agree'][0])]}
    sub = dict(db, dual=part['dual'], ordinary=part['ordinary'])
    return side, sub, dict(agree=(part['agree'],))


def run(small):
    db = prepare()
    original, paired, by = panel(db)
    teacher = witness(db, original)
    side, sub, common = slabs(original, db, paired)
    q, d, keys, weak, cols, _, x = study(db)
    qi, di = keys.T
    check((qi[1:] >= qi[:-1]).all(), 'Query order')
    extra, weight = reserve(np.unique(original[:, 0]))
    z = np.zeros((len(keys), 64))
    for start in range(0, len(keys), 2048):
        sl = slice(start, start + 2048)
        z[sl] = contribution(d, di[sl], extra[qi[sl]], weight[qi[sl]])
    sides = canonical(np.vstack([a.reshape(-1, 2) for a in
                                 (sub['dual'], sub['ordinary'], common['agree'][0])]))
    strict, lookup = ordered(sides, qi)
    row, dw, qw, role, _ = evidence(db)
    names = ['lexical'] + [p + k for k in ARMS for p in ('local_', 'cross_')]
    scores = {k: np.full(len(keys), np.nan) for k in names}
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        coef = np.array(by[str(fold)]['learned']['weights'])
        lexical = predict(len(qi), row, dw, qw, role, coef)
        base = lexical + db['sem']
        scores['lexical'][held] = base[held]
        df = np.bincount(d[np.unique(di[~held])].indices, minlength=d.shape[1])
        selected = np.unique(qi[held])
        check(not np.intersect1d(selected, qi[~held]).size, 'Crossed query')
        picks = [{k: [[] for _ in range(len(cols))] for k in ARMS} for _ in range(2)]
        tally = {k: np.zeros(8, dtype=np.int64) for k in HEADS}
        for i in selected:
            valid = (weight[i] > 0.) & (df[extra[i]] > 0)
            u, v = np.where((df[cols[i], None] >= df[extra[i]]) & valid)
            rows = np.arange(np.searchsorted(qi, i), np.searchsorted(qi, i + 1))
            pairs = strict[lookup(i)]
            panels, choices = [], []
            for j in range(2):
                obs = rows[side[rows] == j]
                gold = pairs[side[pairs[:, 0]] == j]
                part = evaluate_panel(obs, gold, base, teacher, x, z, u, v, SEED + 2 * int(i) + j)
                out = choose(part)
                for k, idx in out.items():
                    if idx is not None:
                        picks[j][k][i] = [(int(u[idx]), int(v[idx]))]
                picks[j]['remove'][i] = picks[j]['teacher'][i]
                panels.append(part)
                choices.append(out)
            for j in range(2):
                for k in HEADS:
                    tally[k] += outcomes(choices[j][k], panels[j][k], panels[1 - j][k])
        for j in range(2):
            for k in ARMS:
                vec = rebuild(q, weak, extra, weight, picks[j][k], k == 'remove')
                pred = match(vec, d, keys[held]) + lexical[held]
                local = side[held] == j
                ids = np.flatnonzero(held)
                scores['local_' + k][ids[local]] = pred[local]
                scores['cross_' + k][ids[~local]] = pred[~local]
        counts = audit(sub, common, scores, held)
        history[str(fold)] = dict(counts=counts, queries=len(selected),
                                  tally={k: a.tolist() for k, a in tally.items()})
        print(fold, counts['dual'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = summary(sub, common, scores, mask)
    for k, ix in [('dual', db['dual']), ('ordinary', db['ordinary']), ('agree', paired['agree'][0])]:
        tables[k]['total'] = int(mask[ix[:, 0]].sum())
    return dict(history=history, tables=tables)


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
