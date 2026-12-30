"""Training-only directions; no ranking or validation data."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l154_run import data
from l156_response import hits, stats
from l1120_crossfit import check_split
from l1124_softcells import design
from l1127_spectrum import assess, combine, core, geometry, measure

PARENT = 'fe1e9a1cf12a8cef453b432270424a3ebc939c2d4e8d1c31bebbbdddb07e917e'


def config():
    files = ['l1-127-spectrum.md', 'l1127_spectrum.py', 'l1127_run.py', 'test_l1127.py']
    check(digest(Path('../cycles-v1126/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def run(small):
    db = prepare()
    q, d, _, keys = data(db)
    row, atom, a, b = hits(q, d, keys)
    ids = np.unique(db['ordinary'])
    with chdir('../cycles-v1126'):
        past = receipt('fit')['scores']['history']
    history = {}
    for i in ([1] if small else range(5)):
        held = check_split(db, keys, [i])
        train, test = ids[~held[ids]], ids[held[ids]]
        freq, dm = stats(d, keys[~held, 1])
        _, qm = stats(q, keys[~held, 0])
        directions = past[str(i)]['models']['cycle']['coef']
        hp = {}
        for side, left, right, avg in [('doc', a, b, dm), ('query', b, a, qm)]:
            z = design((row, atom, left, right), len(keys), (freq, avg), 'both')
            check(np.max(abs(z.sum(1) - db['sem'])) < 1.e-11, 'Grid drift')
            learned = assess(keys[train], z[train])
            check(learned['all']['info']['rank'] == past[str(i)]['graph']['rank'], 'Graph')
            target = assess(keys[test], z[test], learned)
            hp[side] = dict(source=learned, target=target)
            if side == 'doc':
                for name, subset in [('all', test), ('core', test[core(keys[test])])]:
                    g, h, _ = geometry(keys[subset], z[subset])
                    target[name]['trained'] = measure(g, h, np.asarray(directions) - 1.)
        history[str(i)] = hp
        print(i, hp['query']['target']['all']['transfer'], flush=True)
    records = list(history.values())
    outside = [v for k, v in history.items() if k != '0']
    pooled = {s: combine(records, s) for s in ('all', 'core')}
    passed = len(records) == 5 and all(v['better'] and v['wins'] >= 4 for v in pooled.values())
    return dict(history=history, pooled=pooled, passed=passed,
                outside={s: combine(outside, s) for s in ('all', 'core')})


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
