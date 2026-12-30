"""Exact endpoint accounting: grade means vs teacher identity within grade."""

import json
from pathlib import Path
import sys

import numpy as np

from l1_encode import check, digest
from l2_assignment_fit import artifacts
from l2_order import ARMS
from l2_order_run import source
from l2_probe_run import read
import l2_screen as base


def split(z, target, grades):
    e = z.astype(float) - target
    x = e - e.mean()
    m = np.empty_like(x)
    for k in np.unique(grades):
        ix = grades == k
        m[ix] = x[ix].mean()
    return .5 * np.array([np.mean(m ** 2), np.mean((x - m) ** 2)])


def audit(train, evaluation):
    for p in (train, evaluation):
        check(not (p / 'failure.json').exists() and
              digest(p / 'receipt.json') == read(p / 'done.json')['receipt'], 'Invalid run')
    rc = read(evaluation / 'receipt.json')
    check(digest(train / 'receipt.json') == rc['parent'], 'Changed training')
    manifest = read(train / 'receipt.json')
    check(digest(train / 'lock.json') == manifest['lock'], 'Lock')
    lock = read(train / 'lock.json')
    grade = base.panel('jp', 2048, lock['config'])[3]
    rows = lock['training_rows']
    goals = source(rows, grade)[0]['Order']
    _, _, data = artifacts()
    for k in ARMS:
        file = train / (k + '.json')
        path = train / k / 'fit.npy'
        check(digest(file) == manifest['files'][k] and digest(path) == read(file)['files']['fit.npy'], k)
        data[k] = np.load(path, allow_pickle=False)
    result = {}
    for k, z in data.items():
        cuts = np.cumsum([len(g) for g in goals])[:-1]
        parts = np.array([split(x, g, grade[a:b]) for x, g, (_, a, b)
                          in zip(np.split(z, cuts), goals, rows, strict=True)])
        check(abs(parts.mean(0).sum() - rc['fit'][k]['error']) < 1.e-12, 'Decomposition')
        result[k] = dict(zip(('between', 'within'), parts.mean(0).tolist(), strict=True))
    return dict(code={Path(__file__).name: digest(Path(__file__))},
                parent=digest(evaluation / 'receipt.json'), values=result)


if __name__ == '__main__':
    a, b = sys.argv[1:]
    check(a.isalnum() and b.isalnum(), 'Run names')
    print(json.dumps(audit(base.ROOT / 'results' / a, base.ROOT / 'results' / b), allow_nan=False))
