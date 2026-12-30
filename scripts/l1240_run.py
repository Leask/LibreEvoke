"""Check frozen position choices as literal single relocations."""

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
from l1236_run import PREV as RAW, SHA235
from l1240_physical import ARMS, BOUNDS, FLOOR, evaluate

PREV = Path('../headplace-v1239')
SHA239 = '00caab02aa20a5a1ece7fc982aebefa392b6222e38a63d2a9c48075ea3fce9c2'


def config():
    files = ['l1-240-physical.md', 'l1240_run.py', 'l1240_physical.py', 'test_l1240.py']
    inputs = {SOURCE.name: SHA, PREV.name: SHA239, RAW.name: SHA235}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files},
                chunk=CHUNK, arms=list(ARMS), bounds=list(BOUNDS), floor=FLOOR)


def run(small):
    targets, _ = data(CHUNK if small else None)
    earlier = json.loads((PREV / 'results/fit.json').read_text())['scores']
    raw = json.loads((RAW / 'results/fit.json').read_text())['scores']
    check(not any(earlier['direction'].values()), 'Previous gate')
    history, prefix, hashes = {}, {}, {}
    for i, loc in enumerate(('es', 'jp')):
        path = PREV / 'data' / (loc + '.npz')
        check(digest(path) == earlier['hashes'][loc], 'Frozen choices')
        with np.load(path, allow_pickle=False) as f:
            selected = f['picks'][:len(targets[loc]['qi'])]
        check(np.array_equal(selected, selected.astype(int)), 'Position')
        result, saved = evaluate(targets[loc], selected.astype(int))
        history[loc] = result
        prefix[loc] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, result['room'], flush=True)
        if not small:
            for k in ('raw', 'base'):
                ref = raw['history'][str(i)]['learned'][k]
                obs = result['actual'][k]
                check((obs['w'], obs['net'], obs['private']) ==
                      (ref['wins'], ref['net'], ref['private']), 'Raw replay')
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot mismatch')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    decision = {k: all(h['room'][k]['repair'] >= FLOOR for h in history.values())
                for k in ('largest', 'protected')}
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
