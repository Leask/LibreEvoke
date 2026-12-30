"""Locked single-CPU inventory of unused historical TRAIN identities."""

import fcntl
import json
import os
import sys
import time
import traceback
from contextlib import chdir
from pathlib import Path

from l1_encode import check, digest
from l13_data import SHA, group
from l2_supply import SEED, eligible, families, pack

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OLD = ROOT.parent / 'L1'
PINS = {
    'l13_data': '0b9febc623f2a10ce04b0cf90834efc6fe4b49e4d21377b1abf7fb6c5963b9af',
    'l14_data': 'e2b9048c85452e3defad410692b2231cbcd0e2d46dcc0f04bbe21cd36d47295c',
    'l113_split': '81aac9de85b95116a79e4ee32c3432356e14370f78e5e6c0876cf418f83d6876',
    'l122_catalog': 'ba245961dbb81a265dd0abf72b590626ff190135d02d768984dd679d9d1106c9',
    'l1_encode': '3017e96ead32cb7fc6befcd16b90f9f9b24730f3f43b38ad44bc3923a67e128b',
}
LOCALES = 'e59d2a4be24042da63022d844819eeea051947064f5da6afd637c8111ce3c4f0'
BANKS = '32b81cafdb2f553f0f521c5766ebb8ba2be615128d30ec4ad959c3dfe347806d'


def save(path, obj):
    with path.open('x') as handle:
        json.dump(obj, handle, allow_nan=False, sort_keys=True)
    return digest(path)


def load(path, sha):
    check(digest(path) == sha, 'Hash ' + path.name)
    return json.loads(path.read_text())


def raw(name):
    path = OLD / 'select-v13/data' / f'shopping_queries_dataset_{name}.parquet'
    check(digest(path) == SHA[name], name)
    return path


def metadata(name, columns):
    import pyarrow.parquet as pq

    check('esci_label' not in columns, 'Forbidden projection')
    for batch in pq.ParquetFile(raw(name)).iter_batches(columns=columns, use_threads=False):
        yield from zip(*(batch.column(c).to_pylist() for c in columns), strict=True)


def inventory(out):
    for name in ('transfer-v122', 'consensus-v113', 'shift-v15', 'boundary-v110',
                 'cross-v111', 'atom-v112', 'encoder-v19', 'signals-v18',
                 'utility-v17', 'pairs-v16'):
        sys.path.append(str(OLD / name / 'code'))
    from l122_catalog import clusters, source, words

    for name, sha in PINS.items():
        check(digest(Path(sys.modules[name].__file__)) == sha, name)
    check(digest(OLD / 'locales-v1200/results/fit.json') == LOCALES, 'Catalog pin')
    bank = OLD / 'banks-v1131'
    pin = load(bank / 'results/fit.json', BANKS)['scores']['inventory']
    banks = load(bank / 'data/banks.json', pin)['banks']
    check([len(b) for b in banks] == [1024, 1024], 'Banks')
    with chdir(OLD / 'transfer-v122'):
        edges, graph, needed, small = source()
    check(len(edges) == 27552 and len(graph) == 24654, 'Graph')
    banned_q = set(graph) | {q for b in banks for q, _ in b}
    banned_p = needed | small | {p for b in banks for _, docs in b for p in docs}
    cols = ['product_locale', 'split', 'small_version', 'query_id', 'query', 'product_id']
    keys, pairs, forbidden, queries = eligible(
        metadata('examples', cols), group, banned_q, banned_p)
    check(all(s <= pairs[q] for q, s in graph.items()), 'Edge membership')
    check(all(len(d) == 8 and set(d) <= pairs[q] for b in banks for q, d in b), 'Bank membership')
    print('Metadata', queries)
    cols = ['product_locale', 'product_id', 'product_title', 'product_color']
    family, catalog = families(
        metadata('products', cols), forbidden, clusters, words, 1814924, 1506885)
    print('Families', catalog)
    rows, summary = pack(keys, pairs, family)
    pilot = save(out / 'pilot.json', rows[:32])
    roster = save(out / 'identities.json', rows)
    check(load(out / 'identities.json', roster)[:32] == load(out / 'pilot.json', pilot), 'Prefix')
    return dict(queries=queries, catalog=catalog, graph_queries=len(graph), edges=len(edges),
                inventory=pin, banks=BANKS, locales=LOCALES, roster=roster, pilot=pilot,
                summary=summary, deps=PINS)


def run(stage, function):
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    name, = sys.argv[1:]
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    check(name.isalnum() and name == CODE.name, 'Run ID')
    with (ROOT / 'gpu0.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
            meta = dict(stage=stage, run=name, seed=SEED, code=code, source=SHA)
            meta['lock'] = save(out / 'lock.json', meta)
            results = function(out)
            receipt = dict(**meta, **results, seconds=time.monotonic() - start)
            sha = save(out / 'receipt.json', receipt)
            save(out / 'done.json', dict(receipt=sha))
            print(sha, results['summary'])
        except Exception:
            save(out / 'failure.json', dict(traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    run('L2.37a', inventory)
