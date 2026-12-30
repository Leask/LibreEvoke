"""Test a perfect structural detector, not a deployable scoring rule."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits
from l164_run import panel
from l193_oraclehit import audit

PARENT = '82d7afa712cdf79713305ad358d0a0821620628728bbc42dd12af997a6b08724'
CONTROL = '3743dd6bd66df812e0ce1d1f6d031c638a7ab045fdad299e876adfb5452d1dea'


def config():
    files = ['l1-93-oraclehit.md', 'l193_oraclehit.py', 'l193_run.py', 'test_l193.py']
    check(digest(Path('../within-v192/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../corners-v188/results/fit.json')) == CONTROL, 'Control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL)


def run(small):
    db = prepare()
    _, paired, by = panel(db)
    q, d, _, keys = data(db)
    n = len(keys)
    r, atom, left, right = hits(q, d, keys)
    impact = left.astype(float) * right
    sem = np.bincount(r, impact, minlength=n)
    check(np.allclose(sem, db['sem'], atol=1.e-6, rtol=1.e-6), 'Semantic replay')
    order = np.argsort(r, kind='stable')
    ptr = np.r_[0, np.bincount(r, minlength=n).cumsum()]
    signals = ptr, atom[order], impact[order], np.ones_like(impact)
    row, item, term, role, _ = evidence(db)
    with chdir('../corners-v188'):
        ref = receipt('smoke' if small else 'fit')['scores']['tables']
    base = np.full(n, np.nan)
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        base[held] = (db['sem'] + predict(n, row, item, term, role, w))[held]
    tables = {}
    for k in ('dual', 'reverse', 'agree'):
        rows = db['dual'] if k == 'dual' else paired[k][0]
        if small:
            rows = rows[db['block'][rows[:, 0]] == 1]
        if k != 'agree':
            rows = rows[:, [0, 1, 3, 2]]
        check((keys[rows[:, :2], 1] == keys[rows[:, 2:], 1]).all(), 'Item mismatch')
        check(np.isfinite(base[rows]).all(), 'Missing score')
        record = audit(rows, signals, sem, base, db, k != 'agree')
        arms = record['scopes']['all']['arms']
        check(arms['lexical']['total'] == ref[k]['old'], 'Rank replay')
        check(record['atoms'] == ref[k]['atoms'], 'Support replay')
        check(np.allclose(record['mass'], ref[k]['mass'], rtol=1.e-10, atol=1.e-10), 'Mass replay')
        tables[k] = record
        print(k, {a: z['total'] for a, z in arms.items()})
    return dict(tables=tables)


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
