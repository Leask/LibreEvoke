"""Audit the exact choice set and training-side slot support, diagnostic only."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import compare, margins, prepare
from l135_run import breakdown, polarity
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l162_prune import changes
from l162_run import study
from l163_action import envelopes, masks, select, summarize

PARENT = 'e652b4f9a68064360cffc99061472e5105439755b0cb90a92ebd4841ed6775fb'


def config():
    files = ['l1-63-action.md', 'l163_action.py', 'l163_run.py', 'test_l163.py']
    check(digest(Path('../prune-v162/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX)


def run(small):
    db = prepare()
    q, d, keys, _, cols, _, x = study(db)
    qi, di = keys.T
    n, nq = len(keys), q.shape[0]
    row, dw, qw, role, _ = evidence(db)
    with chdir('../calibrated-v150'):
        check(digest(OUT / 'fit.json') == LEX, 'Lexical lock')
        prior = receipt('fit')['scores']['history']
    names = ('dual', 'ordinary')
    sets = {k: db[k][db['block'][db[k][:, 0]] == 1] if small else db[k] for k in names}
    pairs = np.vstack([ix.reshape(-1, 2) for ix in sets.values()])
    check(np.array_equal(qi[pairs[:, 0]], qi[pairs[:, 1]]), 'Split side')
    order = np.argsort(qi[pairs[:, 0]], kind='stable')
    who = qi[pairs[order, 0]]
    boundary = len(sets['dual']) * 2
    scores = {k: np.full(n, np.nan) for k in ('lexical', 'maximum', 'oracle', 'learned')}
    scores['frozen'] = db['sem'] + db['bm']
    bounds = {k: np.full((len(pairs), 2), np.nan) for k in ('all', 'seen', 'signal')}
    choices = {k: [] for k in bounds}
    moved = 0
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        w = np.array(prior[str(block)]['learned']['weights'])
        base = db['sem'] + predict(n, row, dw, qw, role, w)
        scores['lexical'][held] = base[held]
        y = changes(db, qi, nq, base, x, held)[0]
        used = np.unique(qi[~held])
        seen = np.bincount(cols[used].ravel(), minlength=d.shape[1]) > 0
        signal = np.bincount(cols[used][y[used] != 0.], minlength=d.shape[1]) > 0
        freq = np.bincount(d[np.unique(di[~held])].indices, minlength=d.shape[1])
        oracle = changes(db, qi, nq, base, x, ~held)[0]
        for i in np.unique(qi[held]):
            start, stop = np.searchsorted(qi, [i, i + 1])
            trip, saving, legal = masks(freq[cols[i]], seen[cols[i]], signal[cols[i]])
            for k, mask in legal.items():
                choices[k].append(int(mask.sum()))
            val = base[start:stop, None] - x[start:stop, trip].sum(2)
            rows = order[np.searchsorted(who, i):np.searchsorted(who, i + 1)]
            left, right = (pairs[rows] - start).T
            m = val[left] - val[right]
            for k, v in envelopes(m, legal).items():
                bounds[k][rows] = v
            utility = np.zeros(len(trip))
            for use in (rows < boundary, rows >= boundary):
                if use.any():
                    utility += .5 * (m[use] > 0.).mean(0)
            a = select(oracle[i, trip].sum(1), saving)
            b = select(utility, saving)
            check(utility[b] >= utility[a], 'Worse objective')
            moved += int(utility[b] > utility[a])
            scores['oracle'][start:stop] = val[:, a]
            scores['learned'][start:stop] = val[:, b]
            scores['maximum'][start:stop] = val[:, saving.argmax()]
    report = dict(improved=moved, choices={}, bounds={})
    for k, v in choices.items():
        report['choices'][k] = [len(v), v.count(1), float(np.median(v)), max(v)]
    for name, ix in sets.items():
        g = db['group'][ix[:, 0]]
        m = {k: margins(v, ix) for k, v in scores.items()}
        sl = slice(0, boundary) if name == 'dual' else slice(boundary, None)
        report['bounds'][name] = {
            k: summarize(v[sl].reshape(len(ix), ix.shape[1] // 2, 2), m['maximum'], g)
            for k, v in bounds.items()
        }
        if name == 'dual':
            ref = polarity(m['maximum'])
            report['detail'] = {k: breakdown(polarity(v), ref, g, db['links']) for k, v in m.items()}
        report[name] = compare(m, g, db['links'], name == 'dual')
        arms = report[name]['arms']
        print(name, {k: v['wins'] for k, v in arms.items()})
        for k in ('learned', 'oracle'):
            limit = bounds['all'][sl]
            check(np.all((limit[:, 0] <= m[k].ravel()) & (m[k].ravel() <= limit[:, 1])), 'Outside')
        if not small:
            for k, counts in dict(maximum=(3044, 323014), oracle=(3085, 323655)).items():
                check(arms[k]['wins'] == counts[int(name == 'ordinary')], 'Baseline mismatch')
    return report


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
