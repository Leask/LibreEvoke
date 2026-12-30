"""Check opposite-market TRAIN coverage on reachable margins."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK
from l1216_run import data
from l1227_run import OLD, PARENT
from l1231_visiblegap import THRESHOLDS, evaluate

CHECK = Path('../chosenreach-v1230')
PREV = '94f239d4bad4b02925430cac6d72f910cda059833c02004defe14ac48948c800'
LIMIT = Path('../slotreach-v1228')
BOUND = 'bacab4cb5443fa93c3bf85e23509cdf1a24da887e5963b22dc6b39d7c6e935f3'


def config():
    files = ['l1-231-visiblegap.md', 'l1231_run.py', 'l1231_visiblegap.py', 'test_l1231.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT, CHECK.name: PREV, LIMIT.name: BOUND}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files}, chunk=CHUNK,
                thresholds=list(THRESHOLDS))


def run(small):
    rows, _ = data(None)
    targets = data(CHUNK)[0] if small else rows
    parent = json.loads((OLD / 'results/fit.json').read_text())['scores']
    earlier = json.loads((CHECK / 'results/fit.json').read_text())['scores']
    check(not earlier['passed'], 'Previous result')
    bound = json.loads((LIMIT / 'results/fit.json').read_text())['scores']
    history, prefix, hashes = {}, {}, {}
    for record in parent['history'].values():
        loc, dst = record['source'], record['destination']
        path = OLD / 'data' / (loc + '.npz')
        check(digest(path) == parent['hashes'][loc], 'Locked directions')
        size = 2 * len(targets[dst]['target'])
        with np.load(path, allow_pickle=False) as f:
            step = f['step_full'][:size]
        path = LIMIT / 'data' / (dst + '.npz')
        check(digest(path) == bound['hashes'][dst], 'Ceilings')
        with np.load(path, allow_pickle=False) as f:
            result, saved = evaluate(rows[loc], targets[dst], step, f['margins'][:size // 2, :, 2])
        history[dst] = result
        prefix[dst] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, dst, result['history']['1'], result['majority'], flush=True)
        if not small:
            old = bound['history'][dst]['scores']['all']
            for row in result['history'].values():
                check(all(old[k] == v for k, v in row['oracle'].items()), 'Oracle replay')
            check(prefix[dst] == receipt('smoke')['scores']['prefix'][dst], 'Pilot mismatch')
            path = DATA / (dst + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[dst] = digest(path)
    check(set(history) == {'es', 'jp'}, 'Market coverage')
    return dict(history=history, hashes=hashes, prefix=prefix, majority=all(t['majority'] for t in history.values()))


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
