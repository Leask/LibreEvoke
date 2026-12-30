"""Counterfactual audit of the exact L1.27 FIT interventions."""

from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l112_data import inputs
from l123_run import margins
from l127_capacity import common, load
from l127_router import sketch, subset
from l127_run import config, fit_block, rescore, witness
from l128_attribution import dissect, paired, shapley, subsets, summarize

PARENT = '1b6376c623f20f1556bd1b16eca7a2b1594d88a623147b8ed6982933aeb382dd'


def replay():
    with chdir('../split-v127'):
        check(config() == receipt('lock') and digest(OUT / 'fit.json') == PARENT, 'Source drift')
        baseline = receipt('fit')['scores']
    db, q, d, edge, pairs, group, block = load()
    hits, _ = common(q, d, edge)
    teach = margins(witness(db, pairs), db['dual'])
    with chdir('../consensus-v113'):
        basis = np.asarray(inputs()[4])
    x, y = sketch(q, d, basis)
    dual = db['dual']
    terms = {}
    actual = {}
    for k in range(5):
        test = block == k
        routes, stats = fit_block(k, x, y, edge, group, ~test, hits, teach)
        check(stats == baseline['params'][str(k)], 'Router drift')
        idx, inverse = np.unique(dual[test].ravel(), return_inverse=True)
        inv = inverse.reshape(-1, 4)
        got = rescore(q, d, x, y, pairs[idx], routes, db['sem'][idx])
        for name, bank in routes.items():
            total = (db['sem'][idx] - got[name])[inv]
            cuts = dissect(q, d, x, y, edge[test], subset(hits, test), bank, total)
            terms.setdefault(name, np.zeros((3, len(edge), 4)))[:, test] = cuts
            values = (got[name] + db['bm'][idx])[inv]
            expected = (values[:, ::2] > values[:, 1::2]).all(1)
            actual.setdefault(name, np.zeros(len(edge), bool))[test] = expected
    out = {}
    outcomes = {}
    for name, cube in terms.items():
        win = subsets(db['sem'][dual], db['bm'][dual], cube)
        ref = baseline['dual']['arms']
        check(win[0].sum() == ref['frozen']['wins'], 'Frozen drift')
        check(np.array_equal(win[7], actual[name]) and win[7].sum() == ref[name]['wins'],
              'Different outcome')
        outcomes[name] = win
        stats = summarize(win, group)
        check(abs(sum(stats['macro']) - ref[name]['frozen']['component']['mean']) < 1.e-10,
              'Different aggregation')
        out[name] = dict(stats, mass=cube.sum(axis=(1, 2)).tolist())
        print(name, stats['macro'], stats['net'])
    learned, random = outcomes['learned'], outcomes['placebo']
    effects = shapley(learned)
    delta = effects - shapley(random)
    tests = {name: paired(v, group, db['links']) for name, v in
             [('A', effects[0]), ('A_vs_placebo', delta[0]), ('solo', learned[1] - learned[0]),
              ('solo_vs_placebo', learned[1] - random[1])]}
    return out, tests


if __name__ == '__main__':
    dest = OUT / 'audit.json'
    check(not dest.exists(), 'Existing audit')
    arms, contrast = replay()
    files = ['l1-28-attribution.md', 'l128_attribution.py', 'l128_run.py', 'test_l128.py']
    bind(dest, dict(parent=PARENT, arms=arms, contrast=contrast,
                    files={f: digest(Path(__file__).with_name(f)) for f in files}))
