"""Construct two-witness TRAIN episodes from previously observed ratings."""

import argparse
import json
from pathlib import Path

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES
from l1201_run import BASE, PARENT
from l1202_crosscodes import SIZE
from l1206_witnesspack import CHUNK, MINIMUM, SEED, inventory

SUPPLY = Path('../supply-v1201')
INPUTS = {
    BASE.name: PARENT,
    SUPPLY.name: '06c2e354d790bc4ee08949bbb85f5972fd8585a92bfc8684ab1c5487e310e9e9',
    'pairedcurve-v1205': 'da2c618bed693cceab6da0e83b002d3a41e752174a22c153e4891f3f88ff8ebf',
}


def config():
    files = ['l1-206-witnesspack.md', 'l1206_witnesspack.py', 'l1206_run.py', 'test_l1206.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, seed=SEED, minimum=MINIMUM, prefix=SIZE, chunk=CHUNK)


def load(path, loc):
    scores = json.loads((path / 'results/fit.json').read_text())['scores']
    p = path / 'data' / (loc + '.json')
    check(scores['passed'] and digest(p) == scores['hashes'][loc], 'Archive')
    return json.loads(p.read_text()), scores['history'][loc]


def run(small):
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        catalog, _ = load(BASE, loc)
        source, counts = load(SUPPLY, loc)
        earlier = source['selected'][:SIZE]
        grades = {(q, d): y for q, d, y in source['grades']}
        stub = dict(catalog, rows=catalog['rows'][:CHUNK])
        start[loc] = inventory(stub, grades, earlier)[0]
        if small:
            continue
        check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot')
        history[loc], rows = inventory(catalog, grades, earlier)
        check(history[loc]['repeated'] == counts['all']['repeated'], 'Census')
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
