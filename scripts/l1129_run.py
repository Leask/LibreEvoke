"""Training-only query support check; no ranking screen."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l154_run import data
from l156_response import stats
from l1120_crossfit import check_split
from l1129_repeats import SEED, SOURCE, basis, measure, original

PARENT = 'c74c6adabc265b7425e78a1a0a701d21de759d61c6eb51f65b16673af46610cb'


def config():
    files = ['l1-129-repeats.md', 'l1129_repeats.py', 'l1129_run.py', 'test_l1129.py']
    check(digest(Path('../orient-v1128/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT,
                source=SOURCE, seed=SEED)


def run(small):
    db = prepare()
    q, d, _, keys = data(db)
    q, keys, ids, depth, h = original(q, keys)
    history = {}
    for i in ([1] if small else range(5)):
        held = check_split(db, keys, [i])
        freq, _ = stats(d, keys[~held, 1])
        _, avg = stats(q, keys[~held, 0])
        ix = np.unique(keys[held, 0])
        sl = (64 * ix[:, None] + np.arange(64)).ravel()
        a, values = basis(q[ix], (freq, avg), ids[ix], depth[sl], h[sl])
        result = measure(q[ix].data, a, depth[sl], values)
        history[str(i)] = result
        print(i, result['info']['exact'], flush=True)
    ok = all(v['info']['peak']['active'] >= .75 * v['n'] and v['info']['shuffle']['changed'] > .5
             for v in history.values())
    tight = all(v['info']['exact']['changed'] > .5 for v in history.values())
    return dict(history=history, passed=ok and not small, tight=tight and not small)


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
