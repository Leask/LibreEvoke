"""Separate slot selection, support and magnitude on frozen TRAIN movements."""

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
from l1228_slotreach import reach

CHECK = Path('../signlift-v1227')
PREV = 'a66deda580f3cc5549c31d9c698e6a06f10e14497c43d002ec2e1df3f8cef7c1'


def config():
    files = ['l1-228-slotreach.md', 'l1228_run.py', 'l1228_slotreach.py', 'test_l1228.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT, CHECK.name: PREV}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files}, chunk=CHUNK)


def run(small):
    rows, _ = data(CHUNK if small else None)
    parent = json.loads((OLD / 'results/fit.json').read_text())['scores']
    earlier = json.loads((CHECK / 'results/fit.json').read_text())['scores']['history']
    history, prefix, hashes = {}, {}, {}
    for record in parent['history'].values():
        loc, dst = record['source'], record['destination']
        path = OLD / 'data' / (loc + '.npz')
        check(digest(path) == parent['hashes'][loc], 'Locked directions')
        size = 2 * len(rows[dst]['target'])
        with np.load(path, allow_pickle=False) as f:
            result, saved = reach(rows[dst], f['step_full'][:size], f['margin_base'][:size])
        history[dst] = result
        prefix[dst] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, dst, result, flush=True)
        if not small:
            for k in ('wins', 'net'):
                check(result['scores']['sign'][k] == earlier[dst]['metrics'][k]['high'], 'Sign oracle')
            check(prefix[dst] == receipt('smoke')['scores']['prefix'][dst], 'Pilot mismatch')
            path = DATA / (dst + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[dst] = digest(path)
    check(set(history) == {'es', 'jp'}, 'Market coverage')
    modes = {r['mode'] for r in history.values()}
    mode = modes.pop() if len(modes) == 1 else 'mixed'
    return dict(history=history, hashes=hashes, prefix=prefix, mode=mode)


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
