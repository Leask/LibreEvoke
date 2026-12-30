"""Audit repair possibilities on frozen TRAIN actions."""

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
from l1236_wrongreach import KEYS, evaluate

PREV = Path('../splitfield-v1235')
SHA235 = 'cb73317d2bca7e9efb88ab470b7bcb34881aee822d1d038841ec6b0d2ca0dfd9'


def config():
    files = ['l1-236-wrongreach.md', 'l1236_run.py', 'l1236_wrongreach.py', 'test_l1236.py']
    inputs = {SOURCE.name: SHA, PREV.name: SHA235}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files},
                chunk=CHUNK, keys=list(KEYS))


def run(small):
    targets, _ = data(CHUNK if small else None)
    parent = json.loads((PREV / 'results/fit.json').read_text())['scores']
    check(not parent['direction']['passed'], 'Prior')
    history, prefix, hashes = {}, {}, {}
    for loc in ('es', 'jp'):
        path = PREV / 'data' / (loc + '.npz')
        check(digest(path) == parent['hashes'][loc], 'Previous steps')
        with np.load(path, allow_pickle=False) as f:
            result, saved = evaluate(targets[loc], f)
        history[loc] = result
        prefix[loc] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, result['negative']['ceiling'], result['few_wins'], result['little_sign'], flush=True)
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot mismatch')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    decision = {k: all(h[k] for h in history.values()) for k in ('few_wins', 'little_sign')}
    return dict(history=history, hashes=hashes, prefix=prefix, decision=decision)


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
