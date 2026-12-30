"""Why does the fixed three-witness supply gate fail?"""

import argparse
import json
from pathlib import Path

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES
from l1202_crosscodes import SIZE
from l1206_run import BASE, SUPPLY, load
from l1206_witnesspack import CHUNK
from l1208_run import INPUTS as PRIOR
from l1208_run import PAIRS
from l1209_supplyloss import census

BASELINE = Path('../triples-v1208')
INPUTS = {**PRIOR, BASELINE.name: '048f6adc8603791a4e7c7dda54e8df5ce8bf5c0186d0ec8dfa5201785b80365d'}


def config():
    files = ['l1-209-supplyloss.md', 'l1209_supplyloss.py', 'l1209_run.py', 'test_l1209.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, prefix=SIZE, chunk=CHUNK)


def run(small):
    baseline = json.loads((BASELINE / 'results/fit.json').read_text())['scores']
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        catalog, _ = load(BASE, loc)
        source, counts = load(SUPPLY, loc)
        earlier, _ = load(PAIRS, loc)
        prior = source['selected'][:SIZE] + earlier['primary']
        grades = {(q, d): y for q, d, y in source['grades']}
        stub = dict(catalog, rows=catalog['rows'][:CHUNK])
        start[loc] = census(stub, grades, prior, source['selected'])[0]
        if small:
            continue
        check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot')
        history[loc], rows = census(catalog, grades, prior, source['selected'])
        info, parent = history[loc], baseline['history'][loc]
        check(info['units'] == counts['all']['packed'], 'Units')
        check(info['depth'][-1] == parent['triple'] and info['ceiling'] >= parent['n'], 'Census')
        path = DATA / (loc + '.json')
        bind(path, rows)
        hashes[loc] = digest(path)
    if small:
        print('pilot', start)
        return dict(start=start)
    return dict(start=start, history=history, hashes=hashes)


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
