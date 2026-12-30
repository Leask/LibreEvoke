"""Replay source supervision without selecting the best action."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK
from l1216_run import data
from l1223_flipbudget import inventory

OLD = Path('../withinrate-v1222')
PARENT = '285a0e00bf7391eaa8a719690f341decf076236489eb75f07181213374c2e145'


def config():
    files = ['l1-223-flipbudget.md', 'l1223_run.py', 'l1223_flipbudget.py', 'test_l1223.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files}, chunk=CHUNK)


def run(small):
    rows, meta = data(CHUNK if small else None)
    history, prefix, hashes = {}, {}, {}
    for loc, source in rows.items():
        with np.load(SOURCE / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            bank = f['qi']
        result, saved = inventory(source, bank)
        history[loc] = result
        prefix[loc] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, result, flush=True)
        if not small:
            check(meta['history'][loc]['scores']['base'][0] == result['identity'], 'Original W')
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot mismatch')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    direct = {k: all(h[k]['sufficient'] for h in history.values()) for k in ('win', 'net')}
    return dict(history=history, hashes=hashes, prefix=prefix, direct=direct)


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
