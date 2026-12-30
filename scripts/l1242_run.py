"""Bound stopping policies on frozen TRAIN actions."""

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
from l1242_stopbound import ARMS, FLOOR, MENUS, evaluate, gate

PREV = Path('../edgefit-v1241')
SHA241 = 'd4e7522bf90a186660581e516f8ac5510935e8d050011de3f2374f0053350eb9'


def config():
    files = ['l1-242-stopbound.md', 'l1242_run.py', 'l1242_stopbound.py', 'test_l1242.py']
    inputs = {SOURCE.name: SHA, PREV.name: SHA241}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files},
                chunk=CHUNK, arms=list(ARMS), floor=FLOOR,
                menus={k: list(v) for k, v in MENUS.items()})


def run(small):
    targets, _ = data(CHUNK if small else None)
    prior = json.loads((PREV / 'results/fit.json').read_text())['scores']
    check(not prior['passed'], 'Previous gate')
    history, prefix, hashes = {}, {}, {}
    for i, loc in enumerate(('es', 'jp')):
        path = PREV / 'data' / (loc + '.npz')
        check(digest(path) == prior['hashes'][loc], 'Frozen actions')
        with np.load(path, allow_pickle=False) as f:
            result, saved = evaluate(targets[loc], f)
        history[loc] = result
        prefix[loc] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, result['menus']['stop'], flush=True)
        if not small:
            ref = prior['history'][str(i)]
            check(ref['destination'] == loc, 'Destination')
            for k, obs in result['actual'].items():
                row = ref['learned'][k]
                check((obs['w'], obs['p'], obs['private']) ==
                      (row['wins'], row['net'], row['private']), 'Replay')
            result['gate'] = gate(result, ref['matched'])
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot mismatch')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    decision = {} if small else {k: all(h['gate'][k] for h in history.values())
                                 for k in ('stop', 'bank', 'first')}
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
