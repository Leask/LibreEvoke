"""Reproduce local margins and swap only the two diagnostic coordinates."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l135_run import polarity
from l157_project import PAIRS, differences, measure, pick
from l157_run import SEED, designs, panel
from l159_axes import analyze, spread

PARENT = '793769d0163ea1376188b9a2aaef4f1d26a6d579aab7ff4f50fd61b8232c5ccf'


def config():
    files = ['l1-59-axes.md', 'l159_axes.py', 'l159_run.py', 'test_l159.py']
    check(digest(Path('../span-v158/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def run(small):
    db = prepare()
    keys, q, bucket, base, teacher = panel(db, small)
    ix = db['dual']
    ix = ix[np.isfinite(base[ix[:, 0]])]
    group = db['group'][ix[:, 0]]
    scores, scales = {}, {}
    n = len(keys)
    for i, sl, w, x in designs(keys, q, db, base):
        p, _ = measure(w, x, base[sl], teacher[sl], bucket[sl], SEED + i)
        selected = dict(lexical=base[sl], teacher=teacher[sl], learned=p['learned'], inside=p['inside'])
        for k, v in selected.items():
            if k not in scores:
                scores[k] = np.full((n, *v.shape[1:]), np.nan)
                scales[k] = np.full((n, len(PAIRS)), np.nan)
            scores[k][sl] = v
            scales[k][sl] = spread(v, teacher[sl], bucket[sl])
    m = differences(scores, ix, bucket)
    sd = {k: v[ix[:, ::2], pick(bucket, ix)[:, None]] for k, v in scales.items()}
    counts = {k: polarity(v).sum(0).tolist() for k, v in m.items()}
    if not small:
        expected = dict(teacher=[3269, 4535, 2003], learned=[3316, 4975, 1657],
                        lexical=[3047, 4692, 1402], inside=[3251, 4776, 1726])
        check(counts == expected, 'Endpoint mismatch')
    print(counts)
    return dict(n=len(ix), counts=counts, axes=analyze(m, sd, group, db['links']),
                fallback={k: int(np.isnan(v).sum()) for k, v in sd.items()})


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
