"""Compute joint human win probabilities for teacher-tied actions."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_bias import balance
from l123_run import prepare
from l127_run import PARENT as WITNESS, witness
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l162_prune import contribution
from l162_run import study
from l164_run import panel
from l1100_run import ordered, reserve
from l1105_portable import SEED
from l1105_run import slabs
from l1106_jointmoves import ledger
from l1107_tiepolicy import RULES, effects, joint, policies, probabilities

PARENT = 'd5da702932f29cddd1fd743d7754774944af07daeb93a89317ac2aeac4b752dc'
PRIOR = '608ae39bf43fcbd312436255fe51669742738cbc419b406868145336dd0dfcf4'
REPLAY = dict(base='lexical', first='cross_teacher', firstdrop='cross_remove')


def config():
    files = ['l1-107-tiepolicy.md', 'l1107_tiepolicy.py', 'l1107_run.py', 'test_l1107.py']
    check(digest(Path('../jointmoves-v1106/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../portable-v1105/results/fit.json')) == PRIOR, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, lexical=LEX, seed=SEED, teacher=WITNESS, rules=list(RULES))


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
    info = {}
    for key, ix in [('dual', sub['dual']), ('ordinary', sub['ordinary']), ('agree', common['agree'][0])]:
        shape = len(ix), ix.shape[1] // 2, len(RULES), 2
        info[key] = (ix, np.full(shape, np.nan))
    sides, lookup = ordered(np.vstack([ix.reshape(-1, 2) for ix, _ in info.values()]), qi)
    probs = np.full((len(sides), len(RULES), 2), np.nan)
    row, dw, qw, role, _ = evidence(db)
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
        exposure = np.zeros((2, len(RULES)))
        active = used = fired = 0
        moved = 0.
        for i in selected:
            valid = (weight[i] > 0.) & (df[extra[i]] > 0)
            u, v = np.where((df[cols[i], None] >= df[extra[i]]) & valid)
            rows = np.arange(np.searchsorted(qi, i), np.searchsorted(qi, i + 1))
            loc = lookup(i)
            for j in range(2):
                obs = rows[side[rows] == j]
                empty = np.empty((0, 2), dtype=int)
                vote = ledger(obs, empty, base, teacher, x, z, u, v, SEED + 2 * int(i) + j)
                incoming = extra[i, v]
                policy = policies(u, df[incoming], vote['teacher'][:, 0])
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
        off = 0
        for ix, prob in info.values():
            stop = off + len(ix) * prob.shape[1]
            prob[:] = probs[off:stop].reshape(prob.shape)
            off = stop
        metrics = tables(info, db, qi, held)
        ref = prior[str(fold)]
        check(active == ref['tally']['teacher'][0], 'Activation mismatch')
        for key, stats in metrics.items():
            counts = ref['counts'][key]
            check(stats['n'] == counts['n'], 'Coverage')
            for name, arm in REPLAY.items():
                a, b = counts[arm]
                check(stats['arms'][name][:2] == [a, a - b], 'Replay ' + name)
        history[str(fold)] = dict(active=active, used=used, fired=fired, moved=moved,
                                  exposure=exposure.tolist(), tables=metrics)
        live |= held
        print(fold, metrics['dual']['arms']['ties'], flush=True)
    return dict(history=history, tables=tables(info, db, qi, live))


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
