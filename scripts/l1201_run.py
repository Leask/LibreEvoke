"""Count and pack cross-family human reversals from two extra TRAIN sources."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from l1_encode import bind, check, digest
from l14_data import raw
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES
from l1201_supply import CAP, MINIMUM, SEED, keys, statistics, unique_cases

PARENT = 'e59d2a4be24042da63022d844819eeea051947064f5da6afd637c8111ce3c4f0'
BASE = Path('../locales-v1200')


def config():
    files = ['l1-201-supply.md', 'l1201_supply.py', 'l1201_run.py', 'test_l1201.py']
    check(digest(BASE / 'results/fit.json') == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={BASE.name: PARENT}, seed=SEED, minimum=MINIMUM, cap=CAP)


def labels(path, loc, wanted):
    check(loc in LOCALES and wanted, 'Invalid TRAIN access')
    where = [('product_locale', '=', loc), ('split', '=', 'train')]
    fields = ['example_id', 'query_id', 'product_id']
    table = pq.read_table(path, columns=fields, filters=where, use_threads=False)
    identity = {i: (q, d) for i, q, d in zip(*table.to_pydict().values(), strict=True)
                if (q, d) in wanted}
    check(len(identity) == len(wanted) and set(identity.values()) == wanted, 'Missing keys')
    cols = [*fields, 'esci_label']
    mask = where + [('example_id', 'in', sorted(identity))]
    subset = pq.read_table(path, columns=cols, filters=mask, use_threads=False)
    out = {}
    for i, q, d, y in zip(*subset.to_pydict().values(), strict=True):
        check(identity[i] == (q, d) and (q, d) not in out, 'Unexpected label')
        out[q, d] = y
    check(set(out) == wanted, 'Incomplete rectangle')
    return out


def run(small):
    parent = json.loads((BASE / 'results/fit.json').read_text())['scores']
    check(parent['passed'], 'Insufficient support')
    path = raw('examples')
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        data = BASE / 'data' / (loc + '.json')
        check(digest(data) == parent['hashes'][loc], 'Manifest')
        catalog = json.loads(data.read_text())
        family = catalog['family']
        blind = catalog['packing']
        pilot = blind[:MINIMUM]
        sample = labels(path, loc, keys(pilot))
        start[loc] = statistics(pilot, sample, family)[0]
        if small:
            continue
        check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot')
        by = labels(path, loc, keys(unique_cases(catalog)))
        check(all(by[k] == v for k, v in sample.items()), 'Pilot grades')
        all_rows, train = statistics(unique_cases(catalog), by, family)
        base = statistics(blind, by, family)[0]
        n = sum(all_rows[k] for k in ('reverse', 'same', 'one_tie', 'both_tie'))
        check(n == parent['history'][loc]['rectangles'], 'Supply drift')
        out = DATA / (loc + '.json')
        bind(out, dict(**train, grades=[[q, d, by[q, d]] for q, d in sorted(by)]))
        hashes[loc] = digest(out)
        history[loc] = dict(keys=len(by), blind=base, all=all_rows)
    if small:
        print('first 32 TRAIN', start)
        return dict(start=start)
    size = min(CAP, *(s['all']['packed'] for s in history.values()))
    return dict(start=start, history=history, hashes=hashes, common=size, passed=size >= MINIMUM)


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
