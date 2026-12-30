"""Privileged hard-pair replay on FIT only. Never use as validation."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l127_router import match
from l127_run import witness
from l133_run import dense_tables
from l135_run import breakdown, polarity
from l136_imprint import budget, dense_row, move

PARENT = '545ba776d7042f063941827ead9107a5eea2dcaeefb5adbc1c40936b0c0480a6'
SEED = 13901


def config():
    files = ['l1-39-ceiling.md', 'l139_run.py', 'test_l139.py']
    check(digest(Path('../frontier-v138/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def canonical(ix, keys):
    oriented = ix.reshape(-1, 2)
    check((keys[oriented[:, 0], 0] == keys[oriented[:, 1], 0]).all(), 'Mixed queries')
    ids = keys[oriented, 1]
    human = np.sign(ids[:, 1] - ids[:, 0])
    check((human != 0).all(), 'Self pair')
    pairs = np.where((human > 0)[:, None], oriented, oriented[:, ::-1])
    unique, keep, inv = np.unique(pairs, axis=0, return_index=True, return_inverse=True)
    check(np.array_equal(human[keep][inv], human), 'Conflicting preferences')
    return unique, human[keep]


def sources(t, r, human):
    rng = np.random.default_rng(SEED)
    both = np.where(t == r, t, 0)
    choice = rng.choice(np.flatnonzero(r), np.count_nonzero(both), replace=False)
    subset = np.zeros_like(r)
    subset[choice] = r[choice]
    return dict(learned=human, dense=t, qwen=r, consensus=both, subset=subset,
                flipped=rng.choice([-1., 1.], len(r)))


def directions(q, d, qi, di, z):
    mat = sparse.csr_matrix((np.column_stack((z, -z)).ravel(),
                             (di.ravel(), qi.repeat(2))), shape=(d.shape[0], q.shape[0]))
    w, row, col = dense_row(d)
    product = (mat @ q).tocsr()
    hits = product[row, d.indices]
    gradient = np.zeros_like(w)
    gradient[row, col] = np.asarray(hits).ravel()
    degree = np.bincount(di[z != 0].ravel(), minlength=d.shape[0])
    return gradient / np.maximum(degree[:, None], 1)


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        src, _, raw, docs, _ = inputs()
    keys, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(db['ids'], keys[:, 1]), 'Misalignment')
    ix = db['dual']
    dense = np.full(len(keys), np.nan)
    item = np.unique(ix)
    dense[item], _ = dense_tables(keys[item])
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    idx = np.unique(ix)
    edges, human = canonical(ix, keys)
    base = db['sem'] + db['bm']

    def orientation(score):
        return np.sign(score[edges[:, 0]] - score[edges[:, 1]])

    origin = orientation(base)
    target = sources(orientation(dense), orientation(witness(db, keys)), human)
    qi = keys[edges[:, 0], 0]
    docs_used = np.unique(keys[idx, 1])
    di = np.searchsorted(docs_used, keys[edges, 1])
    q = src[0][0].astype(float)
    d = docs[docs_used].astype(float)
    test = np.column_stack((keys[idx, 0], np.searchsorted(docs_used, keys[idx, 1])))
    check(np.allclose(match(q, d, test), db['sem'][idx], atol=1.e-12, rtol=0.), 'Replay drift')
    w, row, col = dense_row(d)
    limit = budget(w)
    rng = np.random.default_rng(SEED + 1)
    ties = rng.random(w.shape)
    scores = {'frozen': base}
    stats = {}
    for key in [*target, 'random']:
        if key == 'random':
            g = rng.normal(size=w.shape)
            actions = 0
        else:
            y = target[key]
            z = np.where(y * origin <= 0, y, 0)
            actions = int(np.count_nonzero(z))
            g = directions(q, d, qi, di, z)
        active = ((g != 0.) & (w > 0.)).any(1)
        step = move(w, g, ties, limit)
        step[~active] = 0.
        code = d.copy()
        code.data += step[row, col]
        value = np.full(len(keys), np.nan)
        value[idx] = match(q, code, test) + db['bm'][idx]
        scores[key] = value
        stats[key] = dict(active=int(active.sum()), errors=actions)
    for key, v in scores.items():
        stats.setdefault(key, {})['agree'] = {
            k: int((orientation(v) * y > 0).sum()) for k, y in target.items()}
    m = {k: margins(v, ix) for k, v in scores.items()}
    group = db['group'][ix[:, 0]]
    dual = compare(m, group, db['links'], True)
    check(dual['arms']['frozen']['wins'] == (98 if small else 3040), 'Baseline')
    detail = {k: breakdown(polarity(v), polarity(m['frozen']), group, db['links'])
              for k, v in m.items()}
    print(len(edges), len(docs_used), {k: v['counts'] for k, v in detail.items()})
    return dict(dual=dual, detail=detail, stats=stats, edges=len(edges), documents=len(docs_used),
                labels={k: int(np.count_nonzero(v)) for k, v in target.items()})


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
