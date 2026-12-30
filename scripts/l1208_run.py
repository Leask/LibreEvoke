"""Construct three-witness TRAIN episodes from previously observed ratings."""

import argparse
from pathlib import Path

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES
from l1202_crosscodes import SIZE
from l1206_run import BASE, SUPPLY, load
from l1206_witnesspack import CHUNK, MINIMUM, SEED
from l1208_triples import inventory

PAIRS = Path('../witnesspack-v1206')
INPUTS = {
    BASE.name: 'e59d2a4be24042da63022d844819eeea051947064f5da6afd637c8111ce3c4f0',
    SUPPLY.name: '06c2e354d790bc4ee08949bbb85f5972fd8585a92bfc8684ab1c5487e310e9e9',
    PAIRS.name: '07d9de007ddee860a665083e84622fbc80553d8de750f4fdcd5b7b0b7a521118',
    'pairedstep-v1207': '743a744a880f562785f9a77eba11c2f9b9c0ca5ecea7d5819e73e3edffac305f',
}


def config():
    files = ['l1-208-triples.md', 'l1208_triples.py', 'l1208_run.py', 'test_l1208.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, seed=SEED, minimum=MINIMUM, prefix=SIZE, chunk=CHUNK)


def run(small):
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        catalog, _ = load(BASE, loc)
        source, counts = load(SUPPLY, loc)
        earlier, _ = load(PAIRS, loc)
        prior = source['selected'][:SIZE], earlier['primary']
        grades = {(q, d): y for q, d, y in source['grades']}
        stub = dict(catalog, rows=catalog['rows'][:CHUNK])
        start[loc] = inventory(stub, grades, *prior)[0]
        if small:
            continue
        check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot')
        history[loc], rows = inventory(catalog, grades, *prior)
        check(history[loc]['double'] == counts['all']['repeated'], 'Census')
        path = DATA / (loc + '.json')
        bind(path, rows)
        hashes[loc] = digest(path)
    if small:
        print('pilot', start)
        return dict(start=start)
    return dict(start=start, history=history, hashes=hashes,
                passed=all(h['n'] >= MINIMUM for h in history.values()))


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
