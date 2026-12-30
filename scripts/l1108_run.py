"""FIT inventory only: distinguish repeatable entries from removal effects."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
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
from l1108_witnesses import inventory, margins, ready, safe, summary

PARENT = '65b2e322cafe96cdcb208095735660d5b7e38e7a37daac74b399cd707b310cf4'
PRIOR = 'd5da702932f29cddd1fd743d7754774944af07daeb93a89317ac2aeac4b752dc'


def config():
    files = ['l1-108-witnesses.md', 'l1108_witnesses.py', 'l1108_run.py', 'test_l1108.py']
    check(digest(Path('../tiepolicy-v1107/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../jointmoves-v1106/results/fit.json')) == PRIOR, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, lexical=LEX)


def run(small):
    with chdir('../jointmoves-v1106'):
        prior = receipt('fit')['scores']['history']
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    db = prepare()
    original, paired, by = panel(db)
    family = raw['family'][original[:, 1]]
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
    pair, turns = ordered(db['dual'], qi)
    _, first = np.unique(qi, return_index=True)
    group = db['group'][first]
    check(np.array_equal(group[qi], db['group']), 'Group order')
    check(np.array_equal(qi[first], np.arange(len(cols))), 'Query IDs')
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        coef = np.array(by[str(fold)]['learned']['weights'])
        lexical = predict(len(qi), row, dw, qw, role, coef)
        base = lexical + db['sem']
        df = np.bincount(d[np.unique(di[~held])].indices, minlength=d.shape[1])
        selected = np.unique(qi[held])
        check(not np.intersect1d(selected, qi[~held]).size, 'Crossed query')
        l, r = pair.T
        other = (base[l] > base[r]).reshape(-1, 2)[:, ::-1].ravel()
        eligible = (base[l] <= base[r]) & other
        records = dict(train=[], held=[])
        for i in range(len(cols)):
            valid = (weight[i] > 0.) & (df[extra[i]] > 0)
            u, v = np.where((df[cols[i], None] >= df[extra[i]]) & valid)
            rows = strict[lookup(i)]
            ok = np.ones(len(u), dtype=bool)
            for j in range(2):
                view = rows[side[rows[:, 0]] == j]
                ok &= safe(view, base, x, z, u, v)
            idx = turns(i)
            miss = pair[idx[eligible[idx]]]
            check((held[rows] == held[first[i]]).all(), 'Split strict')
            check((held[miss] == held[first[i]]).all(), 'Split reversal')
            half = np.where(side[miss[:, 0]] == side[miss[:, 1]], side[miss[:, 0]], -1)
            flags = inventory(ok, *margins(miss, base, x, z), u, v, half, family[miss])
            records['held' if held[first[i]] else 'train'].append((group[i], flags))
        item = {k: summary(r, db['links']) for k, r in records.items()}
        check(item['held']['safe'][0] == prior[str(fold)]['human'][5], 'Safe count')
        history[str(fold)] = item
        print(fold, item['train']['repeat'], item['train']['shared'], flush=True)
    screen = {k: all(ready(v['train'][k]) for v in history.values())
              for k in ('repeat', 'pairs', 'shared')}
    return dict(history=history, screen=None if small else screen)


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
