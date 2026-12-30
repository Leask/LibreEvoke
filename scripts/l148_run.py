"""Audit matched intent pairs and the ordinary judgment denominator."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import margins, prepare, universe
from l127_router import match
from l147_contrast import choose, edits, quantize
from l148_agreement import cases, partition, summarize

PARENT = '2d14e413acbf5f5eb352adecf47d601508be85b464027744b43fead51721f58f'


def config():
    files = ['l1-48-agreement.md', 'l148_agreement.py', 'l148_run.py', 'test_l148.py']
    check(digest(Path('../contrast-v147/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def run(small):
    from contextlib import chdir

    db = prepare()
    with chdir('../exchange-v115'):
        src, f, raw, docs, lex = inputs()
    keys, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    ids, first, qi = np.unique(keys[:, 0], return_index=True, return_inverse=True)
    fold = db['block'][first]
    check(np.array_equal(fold[qi], db['block']), 'Fold split')
    ix = qi[db['dual'][:, ::2]]
    q, t = src[0][0][ids].astype(float), src[2][0][ids].astype(float)
    peers = choose(q, ix, fold)
    take = db['block'] == 1 if small else np.ones(len(keys), bool)
    pairs = np.column_stack([qi[take], keys[take, 1]])
    alpha = float(f['alpha'])
    scores = dict(frozen=db['sem'] + db['bm'])
    check(np.allclose(match(q, docs, pairs) + alpha * match(t, lex, pairs), scores['frozen'][take],
                      rtol=0., atol=1.e-12), 'Replay mismatch')
    peer = peers['learned']
    sem, words = edits(q, peer), edits(t, peer)
    for mode in ('learned', 'signed'):
        s = sem[mode] if mode == 'signed' else quantize(sem[mode])
        scores[mode] = np.full(len(keys), np.nan)
        scores[mode][take] = match(s, docs, pairs) + alpha * match(words[mode], lex, pairs)
    ordinary = db['ordinary'][take[db['ordinary'][:, 0]]]
    dual = db['dual'][take[db['dual'][:, 0]]]
    subsets, rows, flip = cases(peer, qi, db['ids'], ordinary, dual)
    same_id = qi[ordinary[rows[:, 0], 0]]
    flip_id = qi[dual[flip][:, ::2]].min(1)
    shared = np.intersect1d(same_id, flip_id)
    base = margins(scores['frozen'], ordinary).ravel() > 0.
    expected = dict(frozen=(3040, 320852), learned=(3680, 316170), signed=(4284, 311059))
    out = {}
    for name, v in scores.items():
        m = margins(v, ordinary).ravel()
        p = margins(v, dual)
        check(np.isfinite(m).all() and np.isfinite(p).all(), 'Missing outcome')
        ok = m > 0.
        if not small:
            check(((p > 0.).all(1).sum(), ok.sum()) == expected[name], 'Replay drift')
        buckets = partition(base, ok, subsets)
        net = sum(saved - lost for n, saved, lost in buckets.values())
        check(net == ok.sum() - base.sum(), 'Incorrect partition')
        out[name] = dict(ordinary=buckets, same=summarize(m[rows], same_id, shared),
                         reverse=summarize(p[flip], flip_id, shared))
        print(name, buckets)
    return out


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
