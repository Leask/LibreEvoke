"""Decompose calibrated lexical role weights on all original terms."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from l1_encode import bind, check, digest
from l14_data import US
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import prepare, universe
from l129_fields import FIELDS, catalog
from l147_run import evaluate
from l149_role import roles
from l151_within import contributions, variants

PARENT = '3938e5196b817613bfc593442f39f1a003226a68948b3a84e646ce996839f14b'


def config():
    files = ['l1-51-within.md', 'l151_within.py', 'l151_run.py', 'test_l151.py']
    check(digest(Path('../calibrated-v150/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=14901)


def evidence(db):
    with chdir('../exchange-v115'):
        src, f, raw, _, d = inputs()
    edge = raw['edges'].astype(int)
    keys, _, _ = universe(raw['rows'], edge)
    check(np.array_equal(keys[:, 1], db['ids']), 'Order')
    q = src[2][0]
    path, ids, titles, vocab = catalog(edge, q, d)
    selected = {ids[j]: j for j in np.unique(keys[:, 1])}
    rows = pq.read_table(path, columns=['product_id'] + FIELDS, use_threads=False,
                         filters=US[:1] + [('product_id', 'in', list(selected))])
    actual = np.full((d.nnz, 3), -1, dtype='i')
    perm = actual.copy()
    for pid, *fields in zip(*rows.to_pydict().values(), strict=True):
        j = selected.pop(pid)
        idx = slice(*d.indptr[j:j + 2])
        code = {vocab[t]: r for t, r in roles(titles[j], fields).items() if t in vocab}
        if len(d.indices[idx]):
            actual[idx] = [code[i] for i in d.indices[idx]]
            perm[idx] = np.random.default_rng(14901 + j).permutation(actual[idx])
    check(not selected, 'Missing field')
    lookup = d.copy().astype('int64')
    lookup.data = np.arange(d.nnz) + 1
    hits = q[keys[:, 0]].sign().multiply(lookup[keys[:, 1]]).tocoo()
    row = hits.row
    pos = hits.data.astype(int) - 1
    check((actual[pos] >= 0).all() and (pos >= 0).all(), 'Missing term')
    query = np.asarray(q[keys[row, 0], hits.col]).ravel().astype(float) * float(f['alpha'])
    return row, pos, query, d, actual, perm


def run(small):
    with chdir('../calibrated-v150'):
        parent = receipt('fit')['scores']
        history = parent['history']
    db = prepare()
    row, pos, query, d, roleset, perm = evidence(db)
    fold = db['block']
    by_doc = np.full(d.shape[0], -1)
    by_doc[db['ids']] = fold
    check((by_doc[db['ids']] == fold).all(), 'Split product')
    products = np.repeat(np.arange(len(by_doc)), np.diff(d.indptr))
    weight = d.data.astype(float)
    scores = dict(frozen=db['sem'] + db['bm'])
    ranges = {}
    for block in ([1] if small else np.unique(fold)):
        w = history[str(block)]
        coef = np.array(w['learned']['weights'])
        scalar = w['scalar']['weights'][0]
        col = np.flatnonzero(by_doc[products] == block)
        check((roleset[col] >= 0).all(), 'Missing role')
        mult = variants(products[col], weight[col], roleset[col], perm[col], coef, scalar)
        keep = fold == block
        hits = keep[row]
        local = np.searchsorted(col, pos[hits])
        check(np.array_equal(col[local], pos[hits]), 'Wrong match')
        u = mult['within']
        ranges[str(block)] = [float(u.min()), float(u.max()), int(len(col))]
        for k, v in mult.items():
            if k not in scores:
                scores[k] = np.full(len(fold), np.nan)
            projected = (weight[col] * v).astype('f')
            check((projected > 0.).all() and np.isfinite(projected).all(), 'Support')
            y = np.bincount(row[hits], query[hits] * projected[local], minlength=len(fold))
            scores[k][keep] = db['sem'][keep] + y[keep]
    result = evaluate(db, scores, small)
    credit = {}
    for key in ('dual', 'ordinary'):
        arms = result[key]['arms']
        for k in ('frozen', 'scalar', 'learned'):
            if not small:
                check(arms[k]['wins'] == parent[key]['arms'][k]['wins'], 'Replay drift')
        credit[key] = contributions({k: v['wins'] for k, v in arms.items()})
        credit[key + '_macro'] = contributions({k: v['mean'] for k, v in arms.items()})
    credit['signed'] = contributions({k: v['counts'][2] for k, v in result['detail'].items()})
    return dict(result, credit=credit, ranges=ranges)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(dest, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
