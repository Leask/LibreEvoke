"""Vary only overlap and reference source with no product peer."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l127_router import match
from l135_run import breakdown, polarity
from l147_contrast import choose, edits, quantize

PARENT = '656b363de9c5bde110bb6a300e9ad2b65b987ceb9f1f88f1470e9c1ddd634cd3'


def config():
    files = ['l1-47-contrast.md', 'l147_contrast.py', 'l147_run.py', 'test_l147.py']
    check(digest(Path('../trigger-v146/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def evaluate(db, full, small):
    report = {}
    for name in ('dual', 'ordinary'):
        ix = db[name]
        if small:
            ix = ix[db['block'][ix[:, 0]] == 1]
        g = db['group'][ix[:, 0]]
        m = {k: margins(v, ix) for k, v in full.items()}
        check(all(np.isfinite(v).all() for v in m.values()), 'Incomplete evaluation')
        if name == 'dual':
            base = polarity(m['frozen'])
            report['detail'] = {k: breakdown(polarity(v), base, g, db['links']) for k, v in m.items()}
        report[name] = compare(m, g, db['links'], name == 'dual')
        arms = report[name]['arms']
        print(name, {k: round(v['mean'] * 100, 4) for k, v in arms.items()})
        if not small:
            check(arms['frozen']['wins'] == (3040 if name == 'dual' else 320852), 'Baseline')
    return report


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
    stats = {}
    for name, p in peers.items():
        sem, words = edits(q, p), edits(t, p)
        i, j = ix[fold[ix[:, 0]] == 1].T if small else ix.T
        stats[name] = [len(i), int(((p[i] == j) & (p[j] == i)).sum())]
        for mode in (sem if name == 'learned' else ['learned']):
            key = mode if name == 'learned' else name
            s = sem[mode] if mode == 'signed' else quantize(sem[mode])
            a, b = match(s, docs, pairs), alpha * match(words[mode], lex, pairs)
            scores[key] = np.full(len(keys), np.nan)
            scores[key][take] = a + b
            if key == 'learned':
                scores['semantic'] = db['bm'].copy()
                scores['semantic'][take] += a
                scores['lexical'] = db['sem'].copy()
                scores['lexical'][take] += b
    return dict(evaluate(db, scores, small), stats=stats)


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
