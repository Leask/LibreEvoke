"""Check human source corrections with exact TRAIN ranking replay."""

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
from l1232_labeldelta import DRAWS, METRICS, SEED, evaluate

CHECK = Path('../visiblegap-v1231')
PREV = '9d510d692a25a0cd3f7a4e42165396e4ac1e2be70f9dfba14e3d0cae9278fda4'
LIMIT = Path('../contrastmap-v1229')
BOUND = 'fb9b373f2c6bdf4d970370681d0fc9bcd92079a1e236d4e3a0093a8bd415afc9'


def config():
    files = ['l1-232-labeldelta.md', 'l1232_run.py', 'l1232_labeldelta.py', 'test_l1232.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT, CHECK.name: PREV, LIMIT.name: BOUND}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files}, chunk=CHUNK,
                draws=DRAWS, seed=SEED)


def run(small):
    rows, _ = data(None)
    targets = data(CHUNK)[0] if small else rows
    parent = json.loads((OLD / 'results/fit.json').read_text())['scores']
    earlier = json.loads((CHECK / 'results/fit.json').read_text())['scores']
    check(earlier['majority'], 'Previous result')
    bound = json.loads((LIMIT / 'results/fit.json').read_text())['scores']
    history, prefix, hashes = {}, {}, {}
    for i, record in parent['history'].items():
        loc, dst = record['source'], record['destination']
        path = OLD / 'data' / (loc + '.npz')
        check(digest(path) == parent['hashes'][loc], 'Locked directions')
        size = 2 * len(targets[dst]['target'])
        with np.load(path, allow_pickle=False) as f:
            step = f['step_full'][:size]
        path = LIMIT / 'data' / (loc + '.npz')
        check(digest(path) == bound['hashes'][loc], 'Frozen fit')
        with np.load(path, allow_pickle=False) as f:
            result, saved = evaluate(rows[loc], targets[dst], step, f)
        history[dst] = result
        prefix[dst] = {
            k: sha256((x if k in ('flags', 'bins') else x[:CHUNK]).tobytes()).hexdigest()
            for k, x in saved.items()
        }
        print(loc, dst, result, flush=True)
        if not small:
            old = bound['history'][i]['scores']['full']
            check(all(old[k] == result['scores'][k]['human'] for k in METRICS), 'Prior totals')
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
