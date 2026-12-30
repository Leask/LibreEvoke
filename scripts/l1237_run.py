"""Check one-opening reach at matched movement on TRAIN."""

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
from l1236_run import PREV, SHA235
from l1237_oneentry import KEYS, evaluate

OLD = Path('../wrongreach-v1236')
SHA236 = 'b41cb9e7309084942cdbff86649a665a9cfee76cd4b2694cd5fc52d9a49b7a3f'


def config():
    files = ['l1-237-oneentry.md', 'l1237_run.py', 'l1237_oneentry.py', 'test_l1237.py']
    inputs = {SOURCE.name: SHA, PREV.name: SHA235, OLD.name: SHA236}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files},
                chunk=CHUNK, keys=list(KEYS))


def run(small):
    targets, _ = data(CHUNK if small else None)
    parent = json.loads((PREV / 'results/fit.json').read_text())['scores']
    earlier = json.loads((OLD / 'results/fit.json').read_text())['scores']
    check(all(earlier['decision'].values()), 'Earlier gate')
    history, prefix, hashes = {}, {}, {}
    for loc in ('es', 'jp'):
        path = PREV / 'data' / (loc + '.npz')
        check(digest(path) == parent['hashes'][loc], 'Previous steps')
        audit = OLD / 'data' / (loc + '.npz')
        check(digest(audit) == earlier['hashes'][loc], 'Unrestricted bounds')
        with np.load(audit, allow_pickle=False) as items:
            hi = items['bounds']
        with np.load(path, allow_pickle=False) as f:
            result, saved = evaluate(targets[loc], f, hi)
        history[loc] = result
        prefix[loc] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, result['correction']['hits'], flush=True)
        if not small:
            ref = earlier['history'][loc]['negative']
            for k in KEYS:
                check(result[k]['hits'][0] == ref[k]['best']['rescue'], 'Sign replay')
                check(result[k]['hits'][3] == ref['ceiling']['rescue'], 'Ceiling replay')
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot mismatch')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    gates = ('relocation', 'enough', 'selective')
    decision = {k: all(h['correction'][k] for h in history.values()) for k in gates}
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
