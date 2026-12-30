"""Independent count audit for L2.38; do not revise the primary decision."""

from fractions import Fraction
from math import fsum, log2

import numpy as np

from l1_encode import check
from l2_supply_run import ROOT, load, run
from l2_wordorder_review import evidence

PARENT = '0d73599e533a435ebe8535f39647f568ee33052309febd057036c302f30be573'
GAINS = (0, 1, 10, 100)


def curve(grades, scores):
    # Gains are expressed in hundredths. Average an entire tie, even past rank ten.
    groups = {}
    for grade, score in zip(grades, scores, strict=True):
        groups.setdefault(score, []).append(GAINS[grade])
    result = []
    for score in sorted(groups, reverse=True):
        gains = groups[score]
        result.extend([Fraction(sum(gains), len(gains))] * len(gains))
    return tuple(result[:10])


def dcg(values):
    return fsum(float(v) / log2(2 + i) for i, v in enumerate(values))


def compare(grades, a, b):
    x = curve(grades, a)
    y = curve(grades, b)
    if x == y:
        return 'same', 0.
    diff = dcg([v - w for v, w in zip(x, y, strict=True)]) / dcg(curve(grades, grades))
    if abs(diff) <= 1.e-12:
        return 'near', diff
    return ('win' if diff > 0 else 'loss'), diff


def audit(out):
    folder = ROOT / 'results/w3801'
    r = load(folder / 'receipt.json', PARENT)
    z, sizes, grades = evidence(folder, r)
    results = {}
    for name in ('blank', 'lexical', 'english', 'multi'):
        counts = dict(win=0, loss=0, same=0, near=0)
        flat = [0] * 4
        delta = []
        for j, n in zip(sizes.cumsum(), sizes, strict=True):
            s = slice(j - n, j)
            g = grades[s]
            key, value = compare(g, z['teacher'][s], z[name][s])
            counts[key] += 1
            delta.append(value)
            if min(g) == max(g):
                flat[g[0]] += 1
                check(key == 'same', 'Flat grade drift')
        mean = fsum(delta) / len(delta)
        raw = r['changes']['vs_' + name]
        check(abs(mean - raw['mean']) < 1.e-12, 'Mean mismatch')
        results[name] = dict(**counts, mean=mean, raw_nonzero=raw['up'] + raw['down'])
    return dict(parent=PARENT, flat=flat, summary=results)


if __name__ == '__main__':
    run('L2.38a-counts', audit)
