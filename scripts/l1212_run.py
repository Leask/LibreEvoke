"""Measure privileged ceilings without opening any further labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES
from l1211_separate import CHUNK
from l1212_reachgrid import evaluate

SOURCE = Path('../separate-v1211')
SHA = '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3'


def config():
    files = ['l1-212-reachgrid.md', 'l1212_reachgrid.py', 'l1212_run.py', 'test_l1212.py']
    check(digest(SOURCE / 'results/fit.json') == SHA, 'Input')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={SOURCE.name: SHA}, chunk=CHUNK)


def prefix(data):
    def length(k):
        if k in ('di', 'dw'):
            return 10 * CHUNK
        return CHUNK if k in ('target', 'clean') else CHUNK * 2

    return {k: v[:length(k)] for k, v in data.items()}


def run(small):
    source = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        path = SOURCE / 'data' / (loc + '.npz')
        check(digest(path) == source['hashes'][loc], 'Inputs')
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        start[loc], steps = evaluate(prefix(data))
        if small:
            print(loc, start[loc]['n'], start[loc]['gaps'], flush=True)
            continue
        check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot')
        info, best = evaluate(data)
        check(np.array_equal(best[:2 * CHUNK], steps), 'Steps')
        parent = source['history'][loc]
        for key, col in [('base', 0), ('human', 3)]:
            row = parent['scores'][key]
            check(info['counts']['human']['side'][col] == row[3], 'Sides')
            check(info['counts']['human']['joint'][col] == row[0], 'Wins')
        history[loc] = info
        out = DATA / (loc + '.npy')
        with out.open('xb') as f:
            np.save(f, best, allow_pickle=False)
        hashes[loc] = digest(out)
        print(loc, info['n'], info['gaps'], flush=True)
    if small:
        return dict(start=start)
    return dict(start=start, history=history, hashes=hashes,
                missing=all(v['missing'] for v in history.values()))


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
