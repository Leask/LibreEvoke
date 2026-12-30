"""Count first-step evidence on distinct TRAIN episodes."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1216_companions import CHUNK
from l1242_run import PREV as STEPS, SHA241
from l1243_firstsupply import FLOOR, decision, evaluate

PREV = Path('../stopbound-v1242')
SHA242 = '8f73c44a1c82894e4b18f5cd6211a050ffbe2b6ceae452d17d23c62897714198'


def config():
    files = ['l1-243-firstsupply.md', 'l1243_run.py', 'l1243_firstsupply.py', 'test_l1243.py']
    inputs = {STEPS.name: SHA241, PREV.name: SHA242}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files},
                chunk=CHUNK, floor=FLOOR)


def run(small):
    prior, moves = [json.loads((p / 'results/fit.json').read_text())['scores']
                    for p in (PREV, STEPS)]
    check(prior['decision'] == dict(first=True, bank=False, stop=False), 'Previous gate')
    history, prefix, hashes = {}, {}, {}
    limit = CHUNK if small else None
    for loc in ('es', 'jp'):
        path, raw = [p / 'data' / (loc + '.npz') for p in (PREV, STEPS)]
        check(digest(path) == prior['hashes'][loc], 'Scores')
        check(digest(raw) == moves['hashes'][loc], 'Steps')
        with np.load(path, allow_pickle=False) as f, np.load(raw, allow_pickle=False) as steps:
            m = np.stack([f['scores_' + k][:limit] for k in ('base', 'raw')], axis=2)
            result, saved = evaluate(m, steps['step_raw'][:limit])
        history[loc] = result
        # Permutation probabilities depend on full stratum counts.
        prefix[loc] = {k: sha256(x[:CHUNK].tobytes()).hexdigest()
                       for k, x in saved.items() if not k.startswith('null_')}
        print(loc, result['episodes'], flush=True)
        if not small:
            ref = prior['history'][loc]
            for k, v in result['bounds']['all'].items():
                check(v == ref['menus']['first']['free'][k], 'Unrestricted replay')
            for k, v in result['base'].items():
                check(v == ref['actual']['base'][k], 'Unchanged replay')
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot mismatch')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    return dict(history=history, hashes=hashes, prefix=prefix,
                decision={} if small else decision(history))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    target = OUT / (mode + '.json')
    check(not target.exists(), 'Existing inventory')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Pilot drift')
        check(run(True) == receipt('smoke')['scores'], 'Pilot replay')
        bind(OUT / 'lock.json', setup)
    bind(target, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
