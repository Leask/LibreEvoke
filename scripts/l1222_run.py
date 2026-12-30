"""Replay the source rule on an unchanged destination with no model selection."""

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
from l1221_excess import columns
from l1221_run import OLD, PARENT
from l1222_withinrate import analyze

EXCESS = Path('../excess-v1221')
CURRENT = 'b1ca8d368a701d280f15550951c93afc965e6a9156e0a7ae879f6c94b01fabf4'
SHAS = {SOURCE.name: SHA, OLD.name: PARENT, EXCESS.name: CURRENT}


def config():
    files = ['l1-222-withinrate.md', 'l1222_withinrate.py', 'l1222_run.py', 'test_l1222.py']
    for name, h in SHAS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, inputs=SHAS, pilot=CHUNK)


def run(small):
    source, _ = data(None)
    dest = data(CHUNK)[0] if small else source
    history, hashes, prefix = {}, {}, {}
    for i, loc in enumerate(('es', 'jp')):
        dst = 'jp' if loc == 'es' else 'es'
        target = dest[dst]
        phi = columns(target['qi'], source[loc]['qi'], target['qw'].astype(float), False)
        cache, history[loc] = {}, {}
        for k, path in [('raw', OLD), ('full', EXCESS)]:
            old = json.loads((path / 'results/fit.json').read_text())['scores']
            ref = old['history'][str(i)]
            check(ref['source'] == loc and ref['destination'] == dst, 'Market')
            beta = np.array(ref['learned']['full']['beta'])
            result, saved = analyze(target, phi[k], beta)
            history[loc][k] = result
            prev = path / 'data' / (loc + '.npz')
            check(digest(prev) == old['hashes'][loc], 'Archive')
            with np.load(prev, allow_pickle=False) as f:
                for key in ('step_full', 'margin_full'):
                    check(np.array_equal(f[key][:len(saved[key])], saved[key]), 'Replay')
            if not small:
                check(result['scores']['full'] == ref['scores']['full'], 'Metric')
            cache.update({k + '_' + name: val for name, val in saved.items()})
            cache[k + '_phi'] = phi[k]
            print(loc, k, result['effects']['reverse'], flush=True)
        prefix[loc] = {k: sha256(v[:2 * CHUNK].tobytes()).hexdigest() for k, v in cache.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Prefix')
            out = DATA / (loc + '.npz')
            with out.open('xb') as f:
                np.savez(f, **cache)
            hashes[loc] = digest(out)
    passed = {k: all(h[k]['passed'] for h in history.values()) for k in ('raw', 'full')}
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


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
