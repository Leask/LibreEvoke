"""Test every relative source weight at the previously frozen budget."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES
from l1211_separate import CHUNK
from l1212_run import SOURCE, SHA, prefix
from l1213_rayfan import evaluate

GRID = Path('../reachgrid-v1212')
PARENT = 'd2ecbd2cc2e06a7a87b93fdc5cc81e2b945c114c6d40f5cab09da7264048b68a'


def config():
    files = ['l1-213-rayfan.md', 'l1213_rayfan.py', 'l1213_run.py', 'test_l1213.py']
    check(digest(SOURCE / 'results/fit.json') == SHA, 'Input')
    check(digest(GRID / 'results/fit.json') == PARENT, 'Bound')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={SOURCE.name: SHA, GRID.name: PARENT}, chunk=CHUNK)


def run(small):
    grid = json.loads((GRID / 'results/fit.json').read_text())['scores']
    source = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        path = SOURCE / 'data' / (loc + '.npz')
        check(digest(path) == source['hashes'][loc], 'Inputs')
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        path = GRID / 'data' / (loc + '.npy')
        check(digest(path) == grid['hashes'][loc], 'Grid moves')
        bound = np.load(path, allow_pickle=False)
        start[loc], steps = evaluate(prefix(data), bound[:2 * CHUNK])
        if small:
            print(loc, start[loc]['n'], start[loc]['gaps'], flush=True)
            continue
        check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot')
        info, best = evaluate(data, bound)
        check(np.array_equal(best[:2 * CHUNK], steps), 'Steps')
        for key in ('grid', 'four', 'union'):
            check(info['counts'][key] == grid['history'][loc]['counts'][key], 'Baseline')
        history[loc] = info
        out = DATA / (loc + '.npy')
        with out.open('xb') as f:
            np.save(f, best, allow_pickle=False)
        hashes[loc] = digest(out)
        print(loc, info['n'], info['gaps'], flush=True)
    if small:
        return dict(start=start)
    return dict(start=start, history=history, hashes=hashes,
                limited=all(v['limited'] for v in history.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    target = OUT / (mode + '.json')
    check(not target.exists(), 'Existing inventory')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Pilot drift')
        bind(OUT / 'lock.json', setup)
    bind(target, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
