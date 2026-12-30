"""Measure transfer on disjoint versus equally numerous exposed products."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import compare, prepare
from l135_run import breakdown, polarity
from l157_project import differences, measure, pick
from l157_run import SEED as REF, designs, panel
from l158_span import DRAWS, controls, strata

PARENT = 'c2911595383d9888e0b77a1b46d20ed3ab4eaada89d09e4de6ebed477e3c73da'
SEED = 15801


def config():
    files = ['l1-58-span.md', 'l158_span.py', 'l158_run.py', 'test_l158.py']
    check(digest(Path('../project-v157/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def run(small):
    db = prepare()
    keys, q, bucket, base, teacher = panel(db, small)
    scores = dict(lexical=base, teacher=teacher, frozen=db['sem'] + db['bm'])
    sets = {}
    for name in ('dual', 'ordinary'):
        ix = db[name]
        sets[name] = ix[np.isfinite(base[ix[:, 0]])]
    pairs = np.vstack([ix.reshape(-1, 2) for ix in sets.values()])
    check(np.array_equal(keys[pairs[:, 0], 0], keys[pairs[:, 1], 0]), 'Different queries')
    order = np.argsort(pairs[:, 0], kind='stable')
    span = np.full(len(pairs), np.nan)
    exposure = np.zeros((len(pairs), len(DRAWS)), int)
    sides = pairs[order, 0]
    which = pick(bucket, pairs)
    queries = 0
    for i, sl, w, x in designs(keys, q, db, base):
        rows = order[np.searchsorted(sides, sl.start):np.searchsorted(sides, sl.stop)]
        pred, _ = measure(w, x, base[sl], teacher[sl], bucket[sl], REF + i)
        sample, span[rows], exposure[rows] = controls(
            w, x, base[sl], teacher[sl], bucket[sl], SEED + i, pairs[rows] - sl.start, which[rows])
        sample.update(learned=pred['learned'], inside=pred['inside'])
        for k, v in sample.items():
            if k not in scores:
                scores[k] = np.full((len(keys), *v.shape[1:]), np.nan)
            scores[k][sl] = v
        queries += 1
    check(np.isfinite(span).all(), 'Incomplete comparisons')
    report = dict(queries=queries, coverage={}, exposure={})
    offset = 0
    for name, ix in sets.items():
        g = db['group'][ix[:, 0]]
        m = differences(scores, ix, bucket)
        end = offset + ix.size // 2
        h = span[offset:end].reshape(len(ix), -1)
        report['coverage'][name] = strata(m, h, g)
        report['exposure'][name] = np.bincount(exposure[offset:end].ravel(), minlength=3).tolist()
        offset = end
        if name == 'dual':
            ref = polarity(m['lexical'])
            report['detail'] = {k: breakdown(polarity(v), ref, g, db['links']) for k, v in m.items()}
        report[name] = compare(m, g, db['links'], name == 'dual')
        arms = report[name]['arms']
        print(name, {k: v['wins'] for k, v in arms.items()})
        if not small:
            for k, counts in dict(inside=(3251, 331921), lexical=(3047, 322995),
                                  learned=(3316, 328644)).items():
                check(arms[k]['wins'] == counts[int(name == 'ordinary')], 'Exposure drift')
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
