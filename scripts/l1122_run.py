"""Use previous migration counts as a locked control for subsampling."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l154_run import data
from l156_response import hits
from l160_common import design
from l1120_crossfit import check_split
from l1122_rarefy import REPS, SEED, combine, sample

PARENT = 'f23a89f5282174c48568859c2f6923054095721250cf51fa222ae9d94b759e6d'


def config():
    files = ['l1-122-rarefy.md', 'l1122_rarefy.py', 'l1122_run.py', 'test_l1122.py']
    check(digest(Path('../drift-v1121/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                seed=SEED, reps=REPS, parent=PARENT)


def run(small):
    db = prepare()
    q, d, _, keys = data(db)
    with chdir('../drift-v1121'):
        previous = receipt('fit')['scores']
    history = {}
    for i in ([1] if small else range(1, 5)):
        take = check_split(db, keys, [i])
        big = np.unique(keys[db['block'] == 0, 1])
        other = np.unique(keys[~check_split(db, keys, [0, i]), 1])
        sub = keys[take].copy()
        ids, sub[:, 1] = np.unique(sub[:, 1], return_inverse=True)
        x = d[ids]
        hit = hits(q, x, sub)
        _, slots = design(hit, x, sub, np.zeros_like(x.indices))
        mass = np.bincount(slots, hit[2].astype(float) * hit[3], minlength=x.nnz)
        hp = sample(d, x, other, big, mass / mass.sum(), SEED + i)
        prior = previous['history'][str(i)]['0']['migration']
        check(x.nnz == prior['slots'] and np.isclose(mass.sum(), prior['mass']), 'Denominator')
        for k, key in enumerate(['cell', 'df', 'size']):
            check(abs(hp['actual'][2*k] - prior[key] / x.nnz) < 1.e-12, 'Migration')
            check(abs(hp['actual'][2*k+1] - prior[key + '_mass'] / prior['mass']) < 1.e-12, 'Hits')
        history[str(i)] = dict(hp, slots=x.nnz, mass=float(mass.sum()))
        print(i, hp['small'], hp['big'], hp['actual'][:2], np.mean(hp['mixed'], axis=0)[:2], flush=True)
    pooled = combine(history)
    if not small:
        for k, key in enumerate(['cell', 'df', 'size']):
            check(np.allclose(pooled['actual'][2*k:2*k+2], previous['drop']['migration'][key],
                              atol=1.e-12, rtol=0.), 'Pool')
    return dict(history=history, pooled=pooled)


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
