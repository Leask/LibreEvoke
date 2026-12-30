"""Audit cross-family overlap of all positive actions. FIT only."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import prepare
from l127_run import PARENT as WITNESS, witness
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l162_prune import contribution
from l162_run import study
from l164_run import panel
from l1100_run import ordered, reserve
from l1105_portable import HEADS, SEED, canonical, choose, outcomes
from l1105_run import slabs
from l1106_jointmoves import RULES, direction, ledger, overlap, passed, report

PARENT = '608ae39bf43fcbd312436255fe51669742738cbc419b406868145336dd0dfcf4'
SOURCES = dict(human='human', teacher='teacher', proxy='teacher')


def config():
    files = ['l1-106-jointmoves.md', 'l1106_jointmoves.py', 'l1106_run.py', 'test_l1106.py']
    check(digest(Path('../portable-v1105/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, seed=SEED, teacher=WITNESS, rules=list(RULES))


def run(small):
    with chdir('../portable-v1105'):
        prior = receipt('fit')['scores']['history']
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
    rows_by = {k: [] for k in SOURCES}
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        coef = np.array(by[str(fold)]['learned']['weights'])
        lexical = predict(len(qi), row, dw, qw, role, coef)
        base = lexical + db['sem']
        df = np.bincount(d[np.unique(di[~held])].indices, minlength=d.shape[1])
        selected = np.unique(qi[held])
        check(not np.intersect1d(selected, qi[~held]).size, 'Crossed query')
        counts = {k: np.zeros(6, dtype=int) for k in ('human', 'teacher')}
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
                part = ledger(obs, gold, base, teacher, x, z, u, v, SEED + 2 * int(i) + j)
                panels.append(part)
                choices.append(choose(part))
            for k in counts:
                counts[k] += overlap(panels[0][k], panels[1][k])
            g = db['group'][rows[0]]
            check((db['group'][rows] == g).all(), 'Crossed component')
            for j in range(2):
                for k in HEADS:
                    tally[k] += outcomes(choices[j][k], panels[j][k][:, :3], panels[1 - j][k][:, :3])
                for k, src in SOURCES.items():
                    dest = 'teacher' if k == 'teacher' else 'human'
                    stat = direction(panels[j][src], panels[1 - j][dest], u)
                    rows_by[k].append((int(fold), int(g), stat))
        check({k: a.tolist() for k, a in tally.items()} == prior[str(fold)]['tally'], 'Panel drift')
        history[str(fold)] = {k: v.tolist() for k, v in counts.items()}
        print(fold, history[str(fold)], flush=True)
    tables = {}
    for k, values in rows_by.items():
        full = report([(g, r) for _, g, r in values])
        outside = report([(g, r) for b, g, r in values if b])
        tables[k] = dict(full=full, outside=outside, screen=passed(full, outside) if not small else None)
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
