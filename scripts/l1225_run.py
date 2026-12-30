"""Measure directional coherence without opening any new labels."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1225_votecohere import ARMS, DRAWS, PILOT, SEED, inspect

PREV = Path('../netvote-v1224')
PARENT = '538f22e99dfd6cbb0f47f7453b1ce6148d1887b273a9f00ebff032907586039f'


def config():
    files = ['l1-225-votecohere.md', 'l1225_votecohere.py', 'l1225_run.py', 'test_l1225.py']
    check(digest(PREV / 'results/fit.json') == PARENT, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, inputs={PREV.name: PARENT},
                seed=SEED, draws=DRAWS, pilot=PILOT)


def run(small):
    parent = json.loads((PREV / 'results/fit.json').read_text())['scores']
    tables, history, hashes, prefix = {}, {}, {}, {}
    for loc, expected in parent['hashes'].items():
        path = PREV / 'data' / (loc + '.npz')
        check(digest(path) == expected, 'Source')
        with np.load(path, allow_pickle=False) as f:
            tables[loc] = {k: f['votes_' + k] for k in ARMS}
    for i, loc in enumerate(('es', 'jp')):
        other = 'jp' if loc == 'es' else 'es'
        report, saved = inspect(tables[loc], tables[other], SEED + i, PILOT if small else DRAWS)
        history[loc] = report
        prefix[loc] = {k: sha256(np.round(x[:PILOT], 12).tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, report['rows']['full'], report['rows']['free'], flush=True)
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    shared = {k: all(r['rows'][k]['signal'] for r in history.values()) for k in ('full', 'free')}
    return dict(history=history, hashes=hashes, prefix=prefix, shared=shared)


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
