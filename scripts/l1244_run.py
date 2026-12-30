"""Lock independent lists and inventory their actual human ratings."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pyarrow as pa

from l1_encode import bind, check, digest
from l13_data import SHA
from l14_data import raw
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES, eligible, overlap, queries
from l1200_run import stream
from l1201_run import BASE, PARENT, labels
from l1206_run import load
from l1244_freshslates import MIN_ITEMS, MIN_LISTS, PILOT, SEED, describe, passes, roster

PRIVATE = Path('../privatepairs-v1210')
PREV = Path('../firstsupply-v1243')
INPUTS = {
    BASE.name: PARENT,
    PRIVATE.name: '7a9e9a638877d674c88c51c9feb7926a8263cc18ce2204572a4c89dee7832d09',
    PREV.name: '3458a6f52854c2cc917673372d31d211cdfc90cf4f4cb34cc024a098557cc120',
}


def config():
    files = ['l1-244-freshslates.md', 'l1244_run.py', 'l1244_freshslates.py', 'test_l1244.py']
    for k, h in INPUTS.items():
        check(digest(Path('..') / k / 'results/fit.json') == h, 'Input')
    check(not json.loads((PREV / 'results/fit.json').read_text())['scores']['decision']['proceed'], 'Gate')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                source=SHA, items=MIN_ITEMS, minimum=MIN_LISTS, pilot=PILOT, seed=SEED)


def prepare():
    sizes = Counter()

    def records():
        for loc, split, q, text, p in stream('examples'):
            if loc in LOCALES and split == 'train':
                sizes[q] += 1
            yield loc, split, q, text, p

    by, banned = queries(records())
    families, inventory = eligible(stream('products'), banned)
    parent = json.loads((BASE / 'results/fit.json').read_text())['scores']
    check(parent['inventory'] == inventory, 'Closure')
    hashes = {}
    for loc in LOCALES:
        graph, _ = load(BASE, loc)
        old, _ = load(PRIVATE, loc)
        check(overlap(by[loc], families[loc])[1] == graph, 'Endpoint drift')
        packed = roster(by[loc], families[loc], graph, old, sizes)
        check(len(packed['rows']) >= PILOT, 'Pilot too small')
        path = DATA / (loc + '-identity.json')
        bind(path, packed)
        hashes[loc] = digest(path)
        print(loc, 'locked lists', len(packed['rows']), flush=True)
    bind(OUT / 'identities.json', hashes)
    return hashes


def run(small):
    identity = prepare() if small else receipt('smoke')['scores']['identity']
    check(receipt('identities') == identity, 'Identity drift')
    path = raw('examples')
    history, prefix, hashes = {}, {}, {}
    for loc in LOCALES:
        fp = DATA / (loc + '-identity.json')
        check(digest(fp) == identity[loc], 'Roster drift')
        data = json.loads(fp.read_text())
        rows = data['rows'][:PILOT] if small else data['rows']
        wanted = {(q, p) for q, _, goods in rows for p, _ in goods}
        grades = labels(path, loc, wanted)
        y = [''.join(grades[q, p] for p, _ in goods) for q, _, goods in rows]
        summary = describe(rows, y)
        history[loc] = dict(summary, excluded=len(data['excluded']), reserved=len(data['reserved']),
                            rejected=data['rejected'])
        prefix[loc] = sha256(json.dumps(y[:PILOT]).encode()).hexdigest()
        print(loc, history[loc], flush=True)
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot drift')
            target = DATA / (loc + '.json')
            bind(target, dict(rows=rows, grades=y))
            hashes[loc] = digest(target)
    return dict(history=history, identity=identity, hashes=hashes, prefix=prefix,
                passed=not small and all(passes(h) for h in history.values()))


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
