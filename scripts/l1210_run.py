"""Verify the identity closure before acquiring per-query TRAIN grades."""

import argparse
import json
from pathlib import Path
import resource

import pyarrow as pa

from l1_encode import bind, check, digest
from l14_data import raw
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES, eligible, overlap, queries
from l1200_run import stream
from l1201_run import labels
from l1202_crosscodes import SIZE
from l1206_run import BASE, SUPPLY, load
from l1206_witnesspack import MINIMUM, SEED, endpoints
from l1208_run import INPUTS as PRIOR
from l1208_run import PAIRS
from l1208_triples import overlap as reuse
from l1210_privatepairs import CHUNK, pack, private

INPUTS = {
    **PRIOR,
    'supplyloss-v1209': '07da6b4a1569a116b1121f8eeba595f2a0367da47c22c9d4713a1a3108174565',
}


def config():
    files = ['l1-210-privatepairs.md', 'l1210_privatepairs.py', 'l1210_run.py', 'test_l1210.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, seed=SEED, minimum=MINIMUM, prefix=SIZE, chunk=CHUNK)


def prefix(rows, family, grades, products):
    small = rows[:CHUNK]
    counts, packed = pack(small, products, family, grades)
    return dict(counts=counts, packed=packed)


def run(small):
    by, banned = queries(stream('examples'))
    families, inventory = eligible(stream('products'), banned)
    parent = json.loads((BASE / 'results/fit.json').read_text())['scores']
    check(inventory == parent['inventory'], 'Closure')
    start, history, hashes = {}, {}, {}
    path = raw('examples')
    for loc in LOCALES:
        catalog, _ = load(BASE, loc)
        family = families[loc]
        check(overlap(by[loc], family)[1] == catalog, 'Family drift')
        source, _ = load(SUPPLY, loc)
        paired, _ = load(PAIRS, loc)
        targets = source['selected']
        prior = targets[:SIZE] + paired['primary']
        reserved = endpoints(targets + paired['primary'], family)[1]
        active = targets[:CHUNK] if small else targets
        products = private(active, by[loc], family, reserved)
        wanted = {(q, d) for q, docs in products.items() for d in docs}
        grades = labels(path, loc, wanted)
        old = {(q, d): y for q, d, y in source['grades']}
        check(all(old.get(k, y) == y for k, y in grades.items()), 'Grades')
        start[loc] = prefix(active, family, grades, products)
        if small:
            print(loc, start[loc]['counts'], flush=True)
            continue
        check(start[loc] == receipt('smoke')['scores']['start'][loc], 'Pilot')
        counts, roster = pack(active, products, family, grades)
        pilot = start[loc]['packed']
        check(roster[:len(pilot)] == pilot, 'Packing')
        clean = [not reuse([r], family, prior)['either'] for r in roster]
        counts.update(keys=len(wanted), existing=len(grades.keys() & old.keys()),
                      neither=sum(clean), prior=reuse(roster, family, prior))
        history[loc] = counts
        target_q = [q for r in active for q in r[:2]]
        seen = [[q, sorted({family[d] for d in by[loc][q] if d in family})] for q in target_q]
        used = {d for row in active for d in row[2:]} | {d for _, d in wanted}
        out = DATA / (loc + '.json')
        bind(out, dict(selected=roster, clean=clean, seen=seen, family={d: family[d] for d in sorted(used)},
                       grades=[[q, d, grades[q, d]] for q, d in sorted(wanted)]))
        hashes[loc] = digest(out)
        print(loc, counts, flush=True)
    if small:
        return dict(start=start)
    return dict(start=start, history=history, hashes=hashes, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                passed=all(h['packed'] >= MINIMUM for h in history.values()))


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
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
