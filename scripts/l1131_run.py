"""Inventory development references using US identities, never judgments."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from l1_encode import bind, check, digest
from l13_data import SHA
from l14_data import US, raw
from l15_slates import DATA, OUT, receipt
from l122_catalog import family_map, source
from l1131_banks import SEED, SIZE, WIDTH, allocate, audit, order, shortlist

PARENT = '4a85634a6767309aa56b7ba70ce010fcac7528c5bd7c129a62f4a98c00950544'
CATALOG = '745540fe5fe6e7d61858df668ed5b6b4ae664c1b30f702fadf9f266c44a082eb'
CODE = 'ba245961dbb81a265dd0abf72b590626ff190135d02d768984dd679d9d1106c9'


def config():
    files = ['l1-131-banks.md', 'l1131_banks.py', 'l1131_run.py', 'test_l1131.py']
    check(digest(Path('../corroborate-v1130/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../transfer-v122/results/catalog.json')) == CATALOG, 'Catalog')
    check(digest(Path(source.__code__.co_filename)) == CODE, 'Family method')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, catalog=CATALOG, code=CODE, source=SHA, seed=SEED, size=SIZE, width=WIDTH)


def run(small):
    edges, by, need, banned = source()
    check(len(edges) == 27552, 'Graph')
    cols = ['query_id', 'query', 'product_id', 'small_version', 'split']
    table = pq.read_table(raw('examples'), filters=US[:1], columns=cols, use_threads=False)
    rows = zip(*table.to_pydict().values(), strict=True)
    sample, blocked, names, forbidden = shortlist(rows, set(by), need | banned, 64 if small else 4096)
    del table, rows
    hp = dict(incident=len(by), blocked=len(blocked), excluded_keys=len(forbidden),
              prefix=order(sample[:64]).hex())
    if small:
        check(len(sample) == 64, 'Too few queries')
        return hp
    check(hp == receipt('smoke')['scores'], 'Pilot prefix')
    selected = {p for _, pool in sample for p in pool}
    check(selected.isdisjoint(blocked), 'Blocked product')
    families, empty = family_map(selected | blocked)
    banned = blocked | empty
    banks, skipped = allocate(sample, families, banned)
    summary = audit(sample, banks, names, set(by), forbidden, families, banned)
    path = DATA / 'banks.json'
    check(not path.exists(), 'Existing roster')
    bind(path, dict(banks=banks))
    return dict(**hp, **summary, candidates=len(sample), offered=len(selected),
                families=len(set(families.values())), empty=len(empty), skipped=skipped,
                inventory=digest(path), passed=summary['sizes'] == [SIZE, SIZE])


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    bind(dest, dict(config=setup, scores=scores))
    print(scores)


if __name__ == '__main__':
    main()
