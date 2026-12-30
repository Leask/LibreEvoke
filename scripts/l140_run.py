"""Privileged FIT experiment for extracting interaction rather than point scores."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l127_router import match
from l127_run import witness
from l133_run import dense_tables
from l135_run import breakdown, polarity
from l136_imprint import budget, dense_row, move
from l139_run import directions

PARENT = '5ed8df2eb665a7e46e192bbcfb4681cf2e740fb76ba5f04277adbdf5dc91f33e'
SEED = 14001


def config():
    files = ['l1-40-interaction.md', 'l140_run.py', 'test_l140.py']
    check(digest(Path('../ceiling-v139/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def canonical(ix, keys):
    q = keys[ix, 0]
    d = keys[ix, 1]
    check((q[:, ::2] == q[:, 1::2]).all() and (q[:, 0] != q[:, 2]).all(), 'Queries')
    check((d[:, :2] == d[:, 3:1:-1]).all() and (d[:, 0] != d[:, 1]).all(), 'Products')
    x = np.where((q[:, 0] < q[:, 2])[:, None], ix, ix[:, [2, 3, 0, 1]])
    y = np.sign(keys[x[:, 1], 1] - keys[x[:, 0], 1])
    return np.where((y > 0)[:, None], x, x[:, [1, 0, 3, 2]]), y


def orientation(t, r, dyad):
    a, b = [np.sign(v.sum(1)) for v in (t, r)]
    agree = np.where(a == b, a, 0.)
    both = ((t * agree[:, None] > 0.) & (r * agree[:, None] > 0.)).all(1)
    unique, ix = np.unique(dyad, axis=0, return_inverse=True)
    flips = np.random.default_rng(SEED).choice([-1., 1.], len(unique))[ix]
    return dict(learned=agree, dense=a, qwen=b, strict=agree * both,
                scrambled=agree * flips, independent=agree)


def force(y, baseline, independent):
    wrong = y[:, None] * baseline <= 0.
    use = wrong if independent else wrong.any(1, keepdims=True)
    return np.broadcast_to(y[:, None] * use, baseline.shape).ravel()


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
    origin = margins(base, edges)
    dyad = keys[edges[:, ::2], 0]
    target = orientation(margins(dense, edges), margins(witness(db, keys), edges), dyad)
    target['human'] = human
    qi = dyad.ravel()
    docs_used = np.unique(keys[idx, 1])
    di = np.searchsorted(docs_used, keys[edges.reshape(-1, 2), 1])
    q = src[0][0].astype(float)
    d = docs[docs_used].astype(float)
    test = np.column_stack((keys[idx, 0], np.searchsorted(docs_used, keys[idx, 1])))
    w, row, col = dense_row(d)
    limit = budget(w)
    rng = np.random.default_rng(SEED + 1)
    ties = rng.random(w.shape)
    scores = {'frozen': base}
    stats = {}
    for key in [*target, 'random']:
        if key == 'random':
            g = rng.normal(size=w.shape)
            count = 0
        else:
            z = force(target[key], origin, key == 'independent')
            count = int(np.count_nonzero(z))
            g = directions(q, d, qi, di, z)
        active = ((g != 0.) & (w > 0.)).any(1)
        step = move(w, g, ties, limit)
        step[~active] = 0.
        code = d.copy()
        code.data += step[row, col]
        value = np.full(len(keys), np.nan)
        value[idx] = match(q, code, test) + db['bm'][idx]
        scores[key] = value
        stats[key] = dict(active=int(active.sum()), forces=count)
    for key, v in scores.items():
        z = margins(v, edges)
        stats.setdefault(key, {})['orientation'] = int((z.sum(1) * target['learned'] > 0.).sum())
    m = {k: margins(v, ix) for k, v in scores.items()}
    group = db['group'][ix[:, 0]]
    dual = compare(m, group, db['links'], True)
    check(dual['arms']['frozen']['wins'] == (98 if small else 3040), 'Baseline')
    detail = {k: breakdown(polarity(v), polarity(m['frozen']), group, db['links'])
              for k, v in m.items()}
    labels = {k: int(np.count_nonzero(v)) for k, v in target.items()}
    if not small:
        check(labels['learned'] == 10257 and labels['strict'] == 1786, 'Coverage drift')
        check(int((target['learned'] == human).sum()) == 6917, 'Direction drift')
    print(labels, {k: v['counts'] for k, v in detail.items()})
    return dict(dual=dual, detail=detail, stats=stats, labels=labels)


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
