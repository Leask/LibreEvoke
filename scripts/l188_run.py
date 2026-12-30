"""Audit the support of a fixed angular score change, without fitting."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l123_run import prepare
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits
from l164_run import evaluate_all, panel
from l168_run import states
from l171_refit import audit
from l188_corners import products, summary

PARENT = 'bbeacc89ee8d50045458ba07deaee7f0f3b2c6e3531e6207efb60d8c2aedd2e2'
CONTROL = '14193e1276228d0330cfa90cc9058edbc93e9be388a9722edbc396afaed5354a'


def config():
    files = ['l1-88-corners.md', 'l188_corners.py', 'l188_run.py', 'test_l188.py']
    check(digest(Path('../kernel-v187/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../basis-v167/results/fit.json')) == CONTROL, 'Control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    query = states(q, ids, 'query')
    doc = states(d, np.unique(db['ids']), 'document')
    row, item, term, role, _ = evidence(db)
    hit = hits(q, d, keys)
    sem = np.bincount(hit[0], hit[2].astype(float) * hit[3], minlength=len(keys))
    check(np.allclose(sem, db['sem'], atol=1.e-6, rtol=1.e-6), 'Baseline semantic')
    idle()
    torch.use_deterministic_algorithms(True)
    signals = products(q, d, query, doc, keys, hit, 'cuda')
    ptr, _, impact, corr = signals
    n = len(keys)
    shift = np.bincount(np.repeat(np.arange(n), np.diff(ptr)), impact * corr, minlength=n)
    with chdir('../kernel-v187'):
        ref = receipt('smoke' if small else 'fit')['scores']
    history = {}
    scores = {k: np.full(n, np.nan) for k in ('lexical', 'learned')}
    scores['frozen'] = db['sem'] + db['bm']
    coef, norm = np.zeros(n), np.ones(n)
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        base = db['sem'] + predict(n, row, item, term, role, w)
        scores['lexical'][held] = base[held]
        hp = ref['history'][str(fold)]['learned']
        coef[held], norm[held] = hp['coef'], hp['norm']
        delta = (db['sem'] + shift) / norm - db['sem']
        scores['learned'][held] = (base + coef * delta)[held]
        counts = audit(db, paired, scores, held)
        for k, v in counts.items():
            check(v['learned'] == ref['history'][str(fold)]['counts'][k]['learned'], 'Replay')
        history[str(fold)] = dict(counts=counts)
    report = evaluate_all(db, scores, small, paired)
    tables = {}
    for k in ('dual', 'reverse', 'agree'):
        rows = db['dual'] if k == 'dual' else paired[k][0]
        if small:
            rows = rows[db['block'][rows[:, 0]] == 1]
        if k != 'agree':
            rows = rows[:, [0, 1, 3, 2]]
        check((keys[rows[:, :2], 1] == keys[rows[:, 2:], 1]).all(), 'Item mismatch')
        record = summary(rows, signals, scores['lexical'], scores['learned'],
                         coef, norm, db, k != 'agree')
        for a, b in [('new', 'learned'), ('old', 'lexical')]:
            check(record[a][0] == ref[k]['arms'][b]['wins'], 'Panel total')
        tables[k] = record
        print(k, record['old'], record['new'])
    return dict(report, history=history, tables=tables)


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
