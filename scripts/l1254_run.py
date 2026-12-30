"""Audit the development reference universe without reading grades."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from l1_encode import bind, check, digest
from l13_data import SHA, group
from l15_slates import DATA, OUT, receipt
from l122_catalog import source
from l1132_anchorbank import replay, roster
from l1200_run import stream
from l1201_run import BASE, PARENT
from l1254_bankclosure import FLOOR, PILOT, closure, summary

BANK = Path('../anchorbank-v1132')
SLATES = Path('../freshslates-v1244')
INPUTS = {
    'banks-v1131': '32b81cafdb2f553f0f521c5766ebb8ba2be615128d30ec4ad959c3dfe347806d',
    BANK.name: '31fd1c716bc76f5acd607604206c5bef13ea8786597ea8e24c1c0e591079663e',
    BASE.name: PARENT,
    SLATES.name: 'a7264040a79c51e46d23dfbcc046203a30b6af9a0e256cc9dc7700cf0e633565',
    'spanprobe-v1253': 'a206c7f801f6dd4663476d7313eed8d91847d3c9a984a9f41dcc1a490e91d091',
}


def scores(path):
    return json.loads((path / 'results/fit.json').read_text())['scores']


def config():
    files = ['l1-254-bankclosure.md', 'l1254_bankclosure.py', 'l1254_run.py', 'test_l1254.py']
    for k, h in INPUTS.items():
        check(digest(Path('..') / k / 'results/fit.json') == h, 'Input')
    code = digest(Path(source.__code__.co_filename))
    check(code == 'ba245961dbb81a265dd0abf72b590626ff190135d02d768984dd679d9d1106c9', 'Identity method')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                source=SHA, method=code, floor=FLOOR, pilot=PILOT)


def matrices():
    info = scores(BANK)['info']
    return [replay(BANK / 'data' / ('fit-' + k + '.npz'), info[k]) for k in ('a-document', 'b-document')]


def identities(small):
    banks = roster()
    qs, products, pairs, wanted = set(), [], set(), {}
    for bank in banks:
        doc = []
        for q, ids in bank[:PILOT if small else 1024]:
            qs.add(q)
            doc.extend(ids)
            pairs.update(('us', q, p) for p in ids)
        products.append(doc)
    prev = scores(SLATES)
    for loc in ('es', 'jp'):
        path = SLATES / 'data' / (loc + '-identity.json')
        check(digest(path) == prev['identity'][loc], 'Slates')
        for q, _, goods in json.loads(path.read_text())['rows'][:PILOT if small else 2048]:
            qs.add(q)
            for p, g in goods:
                wanted[loc, p] = g
                pairs.add((loc, q, p))
    check(len(qs) == (4 * PILOT if small else 6144), 'Query overlap')
    check(len({p for _, _, p in pairs}) == len(pairs), 'Product overlap')
    return products, wanted, qs, pairs


def run(small):
    banks, wanted, qs, pairs = identities(small)
    prefix = sha256(json.dumps(sorted(identities(True)[3])).encode()).hexdigest()
    if small:
        check(all(m.shape[0] == 8192 for m in matrices()), 'Reference')
        return dict(prefix=prefix, pilot_products=len(pairs))
    check(receipt('smoke')['scores']['prefix'] == prefix, 'Roster prefix')
    edges, by, graph, small_ids = source()
    check(len(edges) == 27552 and set(by).isdisjoint(qs), 'Graph query overlap')
    forbidden = {p: 2 for p in graph}
    for p in small_ids:
        forbidden[p] = forbidden.get(p, 0) | 4
    names, seen = {}, set()
    for loc, split, q, text, p in stream('examples'):
        if loc == 'us' and split != 'train':
            forbidden[p] = forbidden.get(p, 0) | 8
        if q in qs:
            check(split == 'train', 'Unexpected split')
            check(names.setdefault(q, group(text)) == group(text), 'Query drift')
            if (loc, q, p) in pairs:
                seen.add((loc, q, p))
    check(seen == pairs and len(set(names.values())) == len(qs), 'Identity mismatch')
    print('identity membership', len(pairs), flush=True)
    saved = closure(stream('products'), banks, forbidden, wanted, scores(BASE)['inventory'])
    fp = DATA / 'certificate.npz'
    with fp.open('xb') as out:
        np.savez(out, **saved)
    report = dict(prefix=prefix, queries=len(qs), targets=len(wanted), archive=digest(fp), **summary(saved))
    print(report, flush=True)
    return report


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
        check(run(True) == receipt('smoke')['scores'], 'Pilot replay')
        bind(OUT / 'lock.json', setup)
    bind(target, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
