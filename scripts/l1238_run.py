"""Compare independent sources on TRAIN without changing any model."""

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
from l1238_opensignal import DRAWS, METRICS, MINIMUM, SEED, evaluate

PREV = Path('../oneentry-v1237')
SHA237 = '509d6a89fcdf2f1f4ae2a23060718e9a2746291c9eeb82bdaf7a08d7ebf3707c'


def config():
    files = ['l1-238-opensignal.md', 'l1238_run.py', 'l1238_opensignal.py', 'test_l1238.py']
    inputs = {SOURCE.name: SHA, PREV.name: SHA237}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files},
                chunk=CHUNK, seed=SEED, draws=DRAWS, minimum=MINIMUM, metrics=list(METRICS))


def run(small):
    targets, _ = data(CHUNK if small else None)
    earlier = json.loads((PREV / 'results/fit.json').read_text())['scores']
    check(all(earlier['decision'].values()), 'Previous gate')
    history, prefix, hashes = {}, {}, {}
    for loc in ('es', 'jp'):
        result, saved = evaluate(targets[loc])
        history[loc] = result
        prefix[loc] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, result['episodes'], result['mean'], result['position'], result['signed'], flush=True)
        if not small:
            path = PREV / 'data' / (loc + '.npz')
            check(digest(path) == earlier['hashes'][loc], 'Raw reference')
            with np.load(path, allow_pickle=False) as f:
                use = f['loss'].astype(bool)
                peak = saved['gains'][use, :, :128].max(2)
                bound = saved['base'][use, :, 0] + saved['local'][use, :, 0] + peak
                check(np.array_equal(bound, f['levels_raw'][use, :, 2]), 'Previous openings')
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot mismatch')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    decision = {k: all(h[k] for h in history.values()) for k in ('position', 'signed')}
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
