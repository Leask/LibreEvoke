"""Audit independent development identities without reading any judgments."""

import argparse
from pathlib import Path
import resource

import pyarrow.parquet as pq

from l1_encode import bind, check, digest
from l13_data import SHA
from l14_data import raw
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES, MINIMUM, PILOT, eligible, overlap, queries

PARENT = 'dd24183ee570f3597f89fc1fbdc4db4f195fb09b376520d5f99938b4b40f7e01'
COLUMNS = {
    'examples': ['product_locale', 'split', 'query_id', 'query', 'product_id'],
    'products': ['product_locale', 'product_id', 'product_title', 'product_color'],
}


def config():
    files = ['l1-200-locales.md', 'l1200_locales.py', 'l1200_run.py', 'test_l1200.py']
    check(digest(Path('../termbridge-v1199/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={'termbridge-v1199': PARENT}, columns=COLUMNS, source=SHA,
                pilot=PILOT, minimum=MINIMUM)


def stream(name):
    cols = COLUMNS[name]
    for b in pq.ParquetFile(raw(name)).iter_batches(columns=cols, use_threads=False):
        check(set(b.schema.names) == set(cols), 'Unexpected column')
        yield from zip(*(b.column(k).to_pylist() for k in cols), strict=True)


def precursor(pools):
    summary = {}
    for loc, by in pools.items():
        rows = list(by.items())[:PILOT]
        identity = {p: i for i, p in enumerate(sorted(set().union(*(s for _, s in rows))))}
        summary[loc] = overlap(dict(rows), identity)[0]
    return summary


def run(small):
    by, banned = queries(stream('examples'))
    start = precursor(by)
    print('Identity-only prefix', start, flush=True)
    if small:
        return dict(start=start)
    check(receipt('smoke')['scores']['start'] == start, 'Pilot drift')
    families, inventory = eligible(stream('products'), banned)
    history, hashes = {}, {}
    for loc in LOCALES:
        stats, data = overlap(by[loc], families[loc])
        path = DATA / (loc + '.json')
        bind(path, data)
        hashes[loc] = digest(path)
        history[loc] = stats
        print('metadata', loc, stats, flush=True)
    passed = all(s['packed'] >= MINIMUM for s in history.values())
    return dict(start=start, inventory=inventory, history=history, hashes=hashes,
                passed=passed, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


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
