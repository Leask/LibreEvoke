"""Audit within-support ceilings for frozen selection methods."""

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
from l1230_chosenreach import METHODS, evaluate

CHECK = Path('../contrastmap-v1229')
PREV = 'fb9b373f2c6bdf4d970370681d0fc9bcd92079a1e236d4e3a0093a8bd415afc9'
LIMIT = Path('../slotreach-v1228')
BOUND = 'bacab4cb5443fa93c3bf85e23509cdf1a24da887e5963b22dc6b39d7c6e935f3'


def config():
    files = ['l1-230-chosenreach.md', 'l1230_run.py', 'l1230_chosenreach.py', 'test_l1230.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT, CHECK.name: PREV, LIMIT.name: BOUND}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files}, chunk=CHUNK)


def run(small):
    rows, _ = data(CHUNK if small else None)
    parent = json.loads((OLD / 'results/fit.json').read_text())['scores']
    earlier = json.loads((CHECK / 'results/fit.json').read_text())['scores']
    bound = json.loads((LIMIT / 'results/fit.json').read_text())['scores']
    history, prefix, hashes = {}, {}, {}
    for i, record in parent['history'].items():
        loc, dst = record['source'], record['destination']
        path = OLD / 'data' / (loc + '.npz')
        check(digest(path) == parent['hashes'][loc], 'Locked directions')
        size = 2 * len(rows[dst]['target'])
        with np.load(path, allow_pickle=False) as f:
            steps = {'prior': f['step_full'][:size]}
        path = CHECK / 'data' / (loc + '.npz')
        check(digest(path) == earlier['hashes'][loc], 'Frozen student')
        with np.load(path, allow_pickle=False) as f:
            steps.update({k: f['step_' + k][:size] for k in METHODS if k != 'prior'})
        path = LIMIT / 'data' / (dst + '.npz')
        check(digest(path) == bound['hashes'][dst], 'Ceilings')
        with np.load(path, allow_pickle=False) as f:
            result, saved = evaluate(rows[dst], steps, f['margins'][:size // 2])
        history[dst] = result
        prefix[dst] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, dst, result['scores']['full'], result['passed'], flush=True)
        if not small:
            scores = earlier['history'][i]['scores']
            for key, row in result['scores'].items():
                actual = scores['old_full' if key == 'prior' else key]
                check(all(actual[k] == v for k, v in row['observed'].items()), 'Observed')
            check(prefix[dst] == receipt('smoke')['scores']['prefix'][dst], 'Pilot mismatch')
            path = DATA / (dst + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[dst] = digest(path)
    check(set(history) == {'es', 'jp'}, 'Market coverage')
    return dict(history=history, hashes=hashes, prefix=prefix, passed=all(t['passed'] for t in history.values()))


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
